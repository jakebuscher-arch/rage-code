"""The safety sandbox for shell commands: sandbox-exec on macOS, bubblewrap on Linux and WSL.

Writes under the home folder are limited to the project and tool caches. Credential folders cannot be read.
V3_SANDBOX_DENY_READ (colon separated, macOS only) hides more folders; a project inside a hidden folder stays usable.
Everything else behaves normally, the internet included. `autonomous` mode is not sandboxed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
WINDOWS_DRIVES = Path("/mnt")  # where WSL shows the Windows disks
_DENY_READ = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".gemini",
    ".config/rage-code",
    ".config/gcloud",
    ".azure",
    ".claude/.credentials.json",
    ".pypirc",
    ".codex/auth.json",
    ".netrc",
    ".git-credentials",
    ".config/gh",
    ".kube",
    ".docker/config.json",
    "Library/Keychains",
)
_ALLOW_WRITE = (
    ".npm",
    ".cache",
    "Library/Caches",
    ".local/share/uv",
    ".local/share/pnpm",
    ".cargo",
    ".bun",
)


def _q(p: Path | str) -> str:
    s = str(p).replace("\r", "").replace("\n", "")
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _git_common_dir(ws: Path) -> Path | None:
    """A git worktree keeps its metadata in the main repo, so that folder must stay writable."""
    if not (ws / ".git").is_file():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(ws), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, timeout=3,
        ).stdout.strip()
        return Path(out).resolve() if out else None
    except Exception:
        return None


def hide_rules(ws: Path, hidden: list[str]) -> list[str]:
    """Hide folders but keep the workspace open. Only contents and listings are denied, not stat(),
    because node resolves real paths by stat-ing every parent folder."""
    if not hidden:
        return []
    # The workspace is carved out inside the deny itself. A later `(allow file-read* ws)` would not work:
    # macOS checks the narrower file-read-data rule first, whatever the order.
    paths = " ".join(f"(subpath {_q(Path(p).expanduser().resolve())})" for p in hidden)
    return [f"(deny file-read-data file-write* (require-all (require-any {paths}) (require-not (subpath {_q(ws)}))))"]


def build_profile(workspace: str, policy_mode: str = "workspace_write") -> str:
    ws = Path(workspace).expanduser().resolve()
    home = Path.home().resolve()
    rules = ["(version 1)", "(allow default)", f"(deny file-write* (subpath {_q(home)}))"]
    readonly_mode = policy_mode in ("readonly", "qa_readonly")
    writable = [*(home / w for w in _ALLOW_WRITE)]
    if not readonly_mode:
        writable.insert(0, ws)
        common = _git_common_dir(ws)
        if common:
            writable.append(common)
    rules.append("(allow file-write* " + " ".join(f"(subpath {_q(p)})" for p in writable) + ")")
    if readonly_mode:
        # Physically block writes to the workspace in readonly / qa_readonly (even outside $HOME, e.g. /tmp).
        rules.append(f"(deny file-write* (subpath {_q(ws)}))")
    # Last match wins, so order matters from here on.
    rules += hide_rules(ws, [p for p in os.environ.get("V3_SANDBOX_DENY_READ", "").split(":") if p.strip()])
    secret = [home / d for d in _DENY_READ if not ws.is_relative_to(home / d)]
    rules.append("(deny file-read* file-write* " + " ".join(f"(subpath {_q(p)})" for p in secret) + ")")
    return "\n".join(rules)


def _windows_homes() -> list[Path]:
    """Under WSL the Windows disks are open to everything, so they get the same rules as the home folder."""
    out = []
    try:
        for d in WINDOWS_DRIVES.iterdir():
            if len(d.name) == 1 and (d / "Users").is_dir():
                out += [u for u in (d / "Users").iterdir() if u.is_dir() and not u.is_symlink()]
    except OSError:
        pass
    return out


def bwrap_argv(workspace: str, argv: list[str], policy_mode: str) -> list[str]:
    """The same rules for Linux. Later mounts win, so the order is: everything, homes read-only, the project, secrets."""
    ws, home = Path(workspace).expanduser().resolve(), Path.home().resolve()
    readonly_mode = policy_mode in ("readonly", "qa_readonly")
    win = _windows_homes()
    out = [shutil.which("bwrap") or "bwrap", "--dev-bind", "/", "/"]
    for d in sorted({h.parents[1] for h in win}) + [home]:
        out += ["--ro-bind", str(d), str(d)]
    for w in _ALLOW_WRITE:
        if (home / w).is_dir():
            out += ["--bind", str(home / w), str(home / w)]
    common = None if readonly_mode else _git_common_dir(ws)
    out += ["--ro-bind" if readonly_mode else "--bind", str(ws), str(ws)]
    if common:
        out += ["--bind", str(common), str(common)]
    for h in [home, *win]:
        for d in _DENY_READ:
            p = h / d
            try:
                if ws.is_relative_to(p) or not p.exists():
                    continue
                p = p.resolve()
                out += ["--tmpfs", str(p)] if p.is_dir() else ["--ro-bind", "/dev/null", str(p)]
            except OSError:
                continue
    return [*out, "--chdir", str(ws), "--", *argv]


@lru_cache(maxsize=64)
def _bwrap_works(prefix: tuple[str, ...]) -> bool:
    try:
        return subprocess.run([*prefix, "true"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


@lru_cache(maxsize=64)
def _works(profile: str) -> bool:
    try:
        return subprocess.run([SANDBOX_EXEC, "-p", profile, "/usr/bin/true"], capture_output=True, timeout=5).returncode == 0
    except Exception:
        return False


def sandbox_exec_argv(workspace: str, argv: list[str], policy_mode: str) -> list[str] | None:
    """Wrap `argv` in the system's sandbox, or None when it is switched off or cannot run here."""
    if policy_mode == "autonomous" or os.environ.get("V3_SHELL_SANDBOX") == "0":
        return None
    if sys.platform.startswith("linux"):
        prefix = bwrap_argv(workspace, [], policy_mode)
        return [*prefix, *argv] if _bwrap_works(tuple(prefix)) else None
    if sys.platform != "darwin" or not Path(SANDBOX_EXEC).exists():
        return None
    profile = build_profile(workspace, policy_mode)
    return [SANDBOX_EXEC, "-p", profile, *argv] if _works(profile) else None


def sandbox_argv(workspace: str, command: str, policy_mode: str) -> list[str] | None:
    """argv that runs `command` in the sandbox, or None when it should run without one."""
    return sandbox_exec_argv(workspace, ["/bin/sh", "-c", command], policy_mode)


def sandbox_status(workspace: str, policy_mode: str) -> str:
    if policy_mode == "autonomous":
        return "off (autonomous)"
    return "on" if sandbox_argv(workspace, "true", policy_mode) else "OFF (unavailable)"
