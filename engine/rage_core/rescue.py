"""Oracle rescue: when the main model keeps failing a real check, the other model tries.

  1. The same check (tests, type check...) fails twice, with an edit in between.
  2. Re-run it to confirm. Then run it on a private copy of the files as they were when the task started.
     If it passes there, the main model broke it, so say that instead of starting a rescue.
  3. The other model does the task in that copy. The harness, not the model, decides if the check passes.
  4. The whole fix goes back: a readable diff, plus a patch that switches the workspace to the verified version.

The copy is a separate folder with its own git repo, so a rescue can never touch the user's files or history.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

RESCUE_TIMEOUT_SEC = 90.0
RESCUE_MAX_ROUNDS = 16
MAX_DIFF_CHARS = 30_000
PATCH_NAME = "studio-rescue.patch"
_DEP_DIRS = ("node_modules", ".venv", "venv")
_TEST_FILE_RE = re.compile(r"(^|/)(tests?|__tests__|e2e)/|\.(test|spec)\.[a-z]+$|(^|/)(test_[^/]+|conftest)\.py$")

# ---------------------------------------------------------------- which commands are checks, and did they pass

_PREFIX = r"(?:\w+=(?:\"[^\"]*\"|'[^']*'|\S*)\s+|(?:npx|bunx|yarn|pnpm(?:\s+(?:exec|dlx))?|(?:uv|poetry)\s+run|time|timeout\s+\S+|\S*python[\d.]*\s+-m)\s+(?:-\S+\s+)*)*"
_CHECK_RE = re.compile(
    rf"^{_PREFIX}(?:"
    r"(?:\S*/)?(?P<tool>pytest|vitest|jest|playwright(?=\s+test)|tsc|py_compile|unittest|mypy|pyright)\b"
    r"|(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?P<script>(?:test|check|typecheck|type-check|verify|build)[\w:-]*)"
    r"|(?P<lang>cargo\s+(?:test|check|build)|go\s+(?:test|vet|build)|node\s+--test|make\s+(?:test|check))\b)"
)
_FAIL_RE = re.compile(
    r"^\s*(?:Test Files|Tests|Test Suites|Snapshots):?\s.*\b[1-9]\d* failed"  # vitest, jest
    r"|\b[1-9]\d* (?:failed|errors?)\b.* in [\d.]+s"  # pytest
    r"|\berror TS\d+:"  # tsc
    r"|^FAILED \((?:failures|errors)="  # unittest
    r"|^\s+[1-9]\d* failed\s*$"  # playwright
    r"|^--- FAIL|^FAIL\s|^test result: FAILED"  # go, cargo
    r"|^No test files found",
    re.MULTILINE,
)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _split_shell(command: str) -> list[tuple[str, str]]:
    """Split on && || ; | and newlines outside quotes. Returns (operator before it, segment)."""
    out: list[tuple[str, str]] = []
    buf, quote, op, i = "", "", "", 0
    while i < len(command):
        ch = command[i]
        if quote:
            if ch == "\\" and quote == '"' and i + 1 < len(command):
                buf += command[i : i + 2]
                i += 2
                continue
            buf += ch
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
            buf += ch
        elif ch == "\\" and i + 1 < len(command):
            buf += command[i : i + 2]
            i += 1
        elif command[i : i + 2] in ("&&", "||"):
            out.append((op, buf.strip()))
            op, buf = command[i : i + 2], ""
            i += 1
        elif ch in ";|\n":
            out.append((op, buf.strip()))
            op, buf = ch, ""
        else:
            buf += ch
        i += 1
    out.append((op, buf.strip()))
    return [(o, s) for o, s in out if s]


def judge_command(command: str) -> str | None:
    """Only the checks in `command`, without `| tail` or `; echo` hiding the exit code. None if it has none."""
    if "<<" in command:
        return None
    parts: list[str] = []
    checks = 0
    for op, seg in _split_shell(command):
        if op in ("|", "||"):
            continue
        if re.match(r"(cd|export)\s", seg):
            parts.append(seg)
        elif _CHECK_RE.match(seg) and not re.search(r"\s--(version|help|watch|watchAll|ui)\b|\s&\s*$", seg):
            parts.append(re.sub(r"\s*2>&1\s*$", "", seg))
            checks += 1
    return " && ".join(parts) if checks else None


def check_names(judge: str) -> set[str]:
    names = set()
    for _, seg in _split_shell(judge):
        if m := _CHECK_RE.match(seg):
            names.add(re.sub(r"\s+", " ", next(g for g in m.groups() if g)))
    return names


def check_failed(command: str, ok: bool, output: str) -> bool | None:
    """Did the check in this command fail? None if it holds no check, or never really ran."""
    if judge_command(command) is None:
        return None
    if _FAIL_RE.search(_ANSI_RE.sub("", output)):
        return True
    if ok:
        return False
    code = re.match(r"exit_code=(-?\d+)", output)
    if not code or code.group(1) in ("124", "126", "127"):  # timed out, blocked by harness, or command not found
        return None
    if code.group(1) == "1" and re.search(r"\|\s*(?:grep|rg)\b[^|]*$", command):  # grep found nothing
        return False
    return True


# ---------------------------------------------------------------- git helpers (never touch the user's index)


def _git(root: Path, *args: str, index: str | None = None, work_tree: Path | None = None, timeout: float = 20) -> bytes:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    if index:
        env["GIT_INDEX_FILE"] = index
    cmd = ["git", "-C", str(work_tree or root)]
    if work_tree:
        git_dir = _git(root, "rev-parse", "--absolute-git-dir").decode().strip()
        cmd += [f"--git-dir={git_dir}", f"--work-tree={work_tree}"]
    cmd += ["-c", "user.name=studio", "-c", "user.email=studio@local", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false"]
    return subprocess.run([*cmd, *args], env=env, capture_output=True, check=True, timeout=timeout).stdout


def current_tree(ws: Path) -> str:
    """Git tree of the workspace right now, including uncommitted and new files (not ignored ones)."""
    with tempfile.TemporaryDirectory(prefix="v3_idx_") as td:
        idx = f"{td}/index"
        real = ws / _git(ws, "rev-parse", "--git-path", "index").decode().strip()
        if real.is_file():
            # Reuses git's file-change cache for speed. Keep the timestamp: git needs it to notice a same-size
            # edit made within the same second as the last index write.
            shutil.copy2(real, idx)
        new = [f for f in _git(ws, "ls-files", "-o", "--exclude-standard", "-z").decode(errors="replace").split("\0") if f]
        size = sum((ws / f).lstat().st_size for f in new[:3000] if (ws / f).exists() or (ws / f).is_symlink())
        too_big = len(new) > 3000 or size > 50_000_000
        _git(ws, "add", "-u" if too_big else "-A", "--", ".", index=idx)
        return _git(ws, "write-tree", index=idx).decode().strip()


def save_snapshot(workspace: str, session_id: str) -> str | None:
    """Record the starting files at refs/studio/<session>/pre."""
    ws = Path(workspace).expanduser().resolve()
    if not (ws / ".git").exists():
        return None
    sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(session_id or "s"))[:24] or "s"
    ref = f"refs/studio/{sid}/pre"
    try:
        tree = current_tree(ws)
        try:
            parent = ["-p", _git(ws, "rev-parse", "--verify", "-q", "HEAD").decode().strip()]
        except subprocess.CalledProcessError:
            parent = []  # repo with no commits yet
        sha = _git(ws, "commit-tree", tree, *parent, "-m", "studio: files before this task").decode().strip()
        _git(ws, "update-ref", ref, sha)
        return ref
    except Exception:
        return None


def _changed(ws: Path, a: str, b: str) -> list[str]:
    raw = _git(ws, "diff", "--name-only", "--no-renames", "-z", a, b).decode(errors="replace")
    return [f for f in raw.split("\0") if f]


def _dep_dirs(ws: Path) -> list[str]:
    found: list[str] = []
    for dp, dns, _ in os.walk(ws):
        rel = Path(dp).relative_to(ws)
        for d in [d for d in dns if d in _DEP_DIRS]:
            found.append(str(rel / d))
        dns[:] = [] if len(rel.parts) >= 2 else [d for d in dns if d not in _DEP_DIRS and d != ".git"]
    return found


def _clone_dir(src: Path, dst: Path) -> bool:
    """Instant copy-on-write clone on a Mac. False if that is not available here."""
    if sys.platform != "darwin":
        return False
    if subprocess.run(["cp", "-cR", str(src), str(dst)], capture_output=True, timeout=60).returncode == 0:
        return True
    shutil.rmtree(dst, ignore_errors=True)
    return False


def make_copy(
    ws: Path,
    tree: str,
    carry: list[str],
    dest: Path,
    *,
    deps_out: list[str] | None = None,
) -> str:
    """Put `tree` in `dest`, add the `carry` files from the workspace, link dependencies. Returns the base commit."""
    with tempfile.TemporaryDirectory(prefix="v3_idx_") as td:
        idx = f"{td}/index"
        _git(ws, "read-tree", tree, index=idx)
        _git(ws, "checkout-index", "-a", "-f", f"--prefix={dest}/", index=idx, timeout=60)
    for rel in carry:
        src, dst = ws / rel, dest / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        elif dst.exists():
            dst.unlink()
    _git(dest, "init", "-q", "--template=")
    _git(dest, "add", "-A", "-f", ".", timeout=60)
    _git(dest, "commit", "-q", "--allow-empty", "-m", "starting files", timeout=60)
    deps = [d for d in _dep_dirs(ws) if not (dest / d).exists() and not (dest / d).is_symlink()]
    if deps_out is not None:
        deps_out.extend(deps)
    (dest / ".git" / "info").mkdir(exist_ok=True)
    (dest / ".git" / "info" / "exclude").write_text("".join(f"/{d}\n" for d in deps), encoding="utf-8")
    for d in deps:
        (dest / d).parent.mkdir(parents=True, exist_ok=True)
        # node_modules holds tool caches that tests write to, so clone it rather than share it where possible.
        if d.endswith("node_modules") and _clone_dir(ws / d, dest / d):
            continue
        os.symlink((ws / d).resolve(), dest / d)
    return _git(dest, "rev-parse", "HEAD").decode().strip()


def _final_tree(ws: Path, copy: Path, start: str, deps: list[str] | None = None) -> str:
    """Store the rescued files as a tree in the workspace's repo, so they can be compared with the current files."""
    # Drop only the trusted dependency folders make_copy added, with strict containment inside `copy`.
    copy_root = copy.resolve()
    rel_list = deps if deps is not None else []
    for rel in rel_list:
        dep = copy_root / rel.lstrip("/")
        if dep.is_symlink():
            if dep.parent.resolve().is_relative_to(copy_root):
                dep.unlink()  # only the link, never the user's folder behind it
        elif dep.is_dir() and dep.resolve().is_relative_to(copy_root) and dep.resolve() != copy_root:
            shutil.rmtree(dep, ignore_errors=True)
    with tempfile.TemporaryDirectory(prefix="v3_idx_") as td:
        idx = f"{td}/index"
        _git(ws, "read-tree", start, index=idx)
        _git(ws, "add", "-A", "--", ".", index=idx, work_tree=copy, timeout=60)
        return _git(ws, "write-tree", index=idx).decode().strip()


# ---------------------------------------------------------------- the rescue


async def run_rescue(
    *,
    workspace: str,
    snapshot_ref: str,
    command: str,
    original_prompt: str,
    peer_name: str,
    run_shell: Callable[..., tuple[bool, str]],
    run_peer: Callable[[str, str, str], Awaitable[Any]],
    peer_cost: Callable[[], float] = lambda: 0.0,
) -> dict[str, Any]:
    """Returns {status, note, ...}. status: passed | failed | own_breakage | not_failing | error."""
    ws = Path(workspace).expanduser().resolve()
    judge = judge_command(command)
    t0 = time.perf_counter()
    info: dict[str, Any] = {"peer": peer_name, "check": (judge or command)[:200], "status": "error", "note": ""}

    def done(status: str, note: str = "", **extra: Any) -> dict[str, Any]:
        info.update(status=status, note=note, seconds=round(time.perf_counter() - t0, 1), **extra)
        return info

    if not judge:
        return done("not_failing")

    def judged(where: Path, cmd: str) -> tuple[bool, str]:
        ok, out = run_shell(str(where), cmd, 120)
        return check_failed(cmd, ok, out) is False, out

    copy = Path(tempfile.mkdtemp(prefix=f"v3_rescue_{peer_name}_")).resolve()
    try:
        passes_now, failure = await asyncio.to_thread(judged, ws, judge)
        if passes_now:
            return done("not_failing")

        start = _git(ws, "rev-parse", f"{snapshot_ref}^{{tree}}").decode().strip()
        now = await asyncio.to_thread(current_tree, ws)
        mine = _changed(ws, start, now)
        # Judge both models with the same test files, including ones the main model just wrote.
        carry = [f for f in mine if _TEST_FILE_RE.search(f) or f in judge]
        linked_deps: list[str] = []
        base = await asyncio.to_thread(make_copy, ws, start, carry, copy, deps_out=linked_deps)

        aliases = {str(ws), str(Path(workspace).expanduser())}
        aliases |= {a[len("/private"):] for a in aliases if a.startswith("/private/")}

        def here(text: str) -> str:
            """Point absolute workspace paths at the copy, so nothing runs against the user's files."""
            for a in sorted(aliases, key=len, reverse=True):
                text = re.sub(rf"(?<![\w/]){re.escape(a)}(?=[/\s'\";:),.`]|$)", lambda _: str(copy), text)
            return text

        check = here(judge)
        passes_at_start, _ = await asyncio.to_thread(judged, copy, check)
        if passes_at_start:
            return done(
                "own_breakage",
                f"[Harness] `{judge}` PASSES on the files as they were before you started, so your own edits broke it. "
                f"You changed: {', '.join(mine[:20])}. Find which edit causes the failure and fix or undo that one.",
            )

        prompt = (
            "RESCUE TASK: another model tried the task below in this workspace repo and could not get the check to pass. "
            "You have the original files, without its edits. Do the whole task your own way.\n\n"
            f"ORIGINAL TASK:\n{here(original_prompt)}\n\n"
            f"THE CHECK THAT MUST PASS: `{check}`\n"
            f"HOW IT FAILED FOR THE OTHER MODEL:\n{here(failure)[-3000:]}\n\n"
            "Fix the code, not the check: do not weaken, skip or delete tests. Run the check before you finish."
        )
        timed_out = False
        try:
            await asyncio.wait_for(run_peer(str(copy), prompt, peer_name), timeout=RESCUE_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            timed_out = True  # the fix may already be in place, so still judge it
        cost = peer_cost()
        fixed, _ = await asyncio.to_thread(judged, copy, check)
        if not fixed:
            return done("failed", timed_out=timed_out, cost_usd=cost)

        final = await asyncio.to_thread(_final_tree, ws, copy, start, linked_deps)
        base_tree = _git(copy, "rev-parse", f"{base}^{{tree}}").decode().strip()
        now = await asyncio.to_thread(current_tree, ws)
        # Carried files are the same objects in both repos, so the readable diff is taken in the copy.
        _git(copy, "add", "-A", ".", timeout=60)
        diff = _git(copy, "diff", "--cached", "--no-renames", base_tree).decode(errors="replace")
        files = [f for f in _git(copy, "diff", "--cached", "--name-only", "--no-renames", "-z", base_tree).decode(errors="replace").split("\0") if f]
        if not files:
            return done("not_failing", cost_usd=cost)  # passed without a change: the check is flaky

        patch = _git(ws, "diff", "--binary", "--full-index", "--no-renames", now, final)
        patch_file = ws / _git(ws, "rev-parse", "--git-path", PATCH_NAME).decode().strip()
        patch_file.write_bytes(patch)
        try:
            _git(ws, "apply", "--check", "--whitespace=nowarn", str(patch_file))
            applies = bool(patch)
        except subprocess.CalledProcessError:
            applies = False

        shown = os.path.relpath(patch_file, ws) if patch_file.is_relative_to(ws) else str(patch_file)
        undone = [f for f in mine if f not in files and f not in carry]
        touched_tests = [f for f in files if _TEST_FILE_RE.search(f) or f in judge]
        note = [
            f"[Peer Rescue PASSED] `{peer_name}` redid the task from your starting files. The harness confirmed that "
            f"`{judge}` fails on the starting files and passes on its version.",
            f"Files it changed: {', '.join(files)}",
        ]
        if touched_tests:
            note.append(f"CHECK THIS: it also changed test files ({', '.join(touched_tests)}). Make sure it did not weaken them.")
        if applies:
            note.append(f"To switch to exactly that verified version, run: `git apply --whitespace=nowarn '{shown}'`")
            if undone:
                note.append(f"That also undoes your edits in: {', '.join(undone[:20])}. Redo any the task still needs.")
        cut = len(diff) > MAX_DIFF_CHARS
        note.append(f"Its full change:\n```diff\n{diff[:MAX_DIFF_CHARS]}\n```")
        if cut:
            note.append("(Diff shortened for display only. The patch file has all of it.)")
        note.append("Read it, apply it if it is right, then re-run the check.")
        return done("passed", "\n".join(note), files=files, cost_usd=cost, timed_out=timed_out, patch=shown if applies else "")
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        detail = getattr(exc, "stderr", b"") or b""
        return done("error", error=f"{type(exc).__name__}: {detail.decode(errors='replace')} {exc}"[:900])
    finally:
        await asyncio.to_thread(shutil.rmtree, copy, True)
