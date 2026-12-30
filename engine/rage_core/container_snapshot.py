"""Self-contained stdlib-only container workspace snapshot / restore / diff engine.

Enables clean, independent Best-of-N candidate harvesting inside any Linux container
(without requiring git and without losing large output checkpoints, symlinks, or small .git repos).
"""

from __future__ import annotations

import re

_EXCLUDED_ROOT_PREFIXES = (
    "/tmp",
    "/proc",
    "/sys",
    "/dev",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/usr/bin",
    "/usr/sbin",
    "/usr/lib",
    "/usr/lib64",
    "/usr/share",
    "/usr/include",
    "/etc/ssl",
    "/etc/pki",
    "/etc/alternatives",
    "/var/cache",
    "/var/lib/apt",
    "/var/lib/dpkg",
    "/var/log",
    "/var/tmp",
    "/run",
)

_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.:/-])(/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*)")


def _normalize_candidate_root(raw: str) -> str | None:
    p = raw.strip().rstrip(".,;:!?`'\"()[]{}<>")
    if not p.startswith("/"):
        return None
    # Collapse duplicate slashes
    p = re.sub(r"/{2,}", "/", p).rstrip("/")
    if not p or p == "/":
        return None
    # Reject URL-like fragments or excluded system prefixes
    for bad in _EXCLUDED_ROOT_PREFIXES:
        if p == bad or p.startswith(bad + "/"):
            return None
    parts = [seg for seg in p.split("/") if seg]
    if not parts:
        return None
    # Map deep file paths to a reasonable directory root prefix:
    # - For /home/<user>/... or /var/<sub...>: keep 2 segments (e.g. /home/alice, /var/www)
    # - For /data/foo.csv or /srv/app/x.py: keep 1 segment (/data, /srv)
    top = "/" + parts[0]
    if top in ("/home", "/var", "/etc", "/opt", "/usr") and len(parts) >= 2:
        if top == "/usr" and parts[1] != "local":
            return None
        return "/" + parts[0] + "/" + parts[1]
    if top in ("/usr",):
        return None
    return top


def extract_instruction_roots(instruction: str, pwd_dir: str, *, max_roots: int = 12) -> list[str]:
    """Return deduplicated workspace roots combining defaults with safe paths mentioned in `instruction`."""
    seeds = [pwd_dir, "/app", "/workspace", "/output", "/results"]
    roots: list[str] = []
    for raw in seeds:
        s = (raw or "").strip().rstrip("/")
        if s and s != "/" and s not in roots:
            # Skip excluded system roots for seeds too (except allow /app, /workspace, etc.)
            roots.append(s)

    for m in _ABS_PATH_RE.finditer(instruction or ""):
        cand = _normalize_candidate_root(m.group(1))
        if not cand:
            continue
        if any(cand == r or cand.startswith(r + "/") for r in roots):
            continue
        if cand not in roots:
            roots.append(cand)
        if len(roots) >= max_roots:
            break
    return roots[:max_roots]


def live_process_state_changed(t0_state: dict, after_state: dict) -> tuple[bool, str]:
    """Detect if `cand_1` altered pre-existing daemons or started/changed persistent listening sockets.

    Protects live-daemon tasks (e.g., hot server takeover) from destructive T0 snapshot restores.
    """
    if not isinstance(t0_state, dict) or not isinstance(after_state, dict):
        return False, ""
    if not t0_state.get("ok") or not after_state.get("ok"):
        return False, ""

    def _to_socket_map(state: dict) -> dict[str, str]:
        out: dict[str, str] = {}
        for item in state.get("listeners") or []:
            if isinstance(item, dict):
                key = f"{item.get('proto','')}:{item.get('addr','')}"
                out[key] = str(item.get("inode") or "")
            elif isinstance(item, str) and item.strip():
                parts = item.strip().split("|", 2)
                if len(parts) == 3:
                    out[f"{parts[0]}:{parts[1]}"] = parts[2]
                else:
                    out[item.strip()] = ""
        return out

    def _to_daemon_map(state: dict) -> dict[str, str]:
        out: dict[str, str] = {}
        for item in state.get("daemons") or []:
            if isinstance(item, dict):
                pid = str(item.get("pid") or "").strip()
                cmd = str(item.get("cmd") or "").strip()
                if pid:
                    out[pid] = cmd
            elif isinstance(item, str) and item.strip():
                parts = item.strip().split(None, 1)
                if len(parts) >= 1 and parts[0].isdigit():
                    out[parts[0]] = parts[1] if len(parts) > 1 else ""
        return out

    s0 = _to_socket_map(t0_state)
    s1 = _to_socket_map(after_state)

    for k, inode0 in s0.items():
        if k not in s1:
            return True, f"pre-existing listening socket disappeared: {k}"
        if inode0 and s1[k] and inode0 != s1[k]:
            return True, f"pre-existing listening socket changed inode: {k}"
    new_listeners = sorted(set(s1.keys()) - set(s0.keys()))
    if new_listeners:
        return True, f"new listening socket(s) started: {', '.join(new_listeners[:4])}"

    d0 = _to_daemon_map(t0_state)
    d1 = _to_daemon_map(after_state)
    for pid, cmd0 in d0.items():
        if pid not in d1:
            return True, f"pre-existing daemon PID {pid} exited ({cmd0[:60]})"
        if cmd0 and d1[pid] and cmd0 != d1[pid]:
            return True, f"pre-existing daemon PID {pid} changed command"

    return False, ""


CONTAINER_SNAPSHOT_SCRIPT = r'''#!/usr/bin/env python3
"""Minimal stdlib workspace snapshot/restore/diff utility for Best-of-N harvesting.

Usage:
  snap.py init   <snap_dir> <root1> [root2 ...]
  snap.py save   <snap_dir> <cand_name>
  snap.py restore <snap_dir> <target_name>   # "t0" or candidate name
  snap.py apply   <snap_dir> <cand_name>     # apply candidate delta onto fresh T0 container
  snap.py diff    <snap_dir> <cand_a> <cand_b>
"""

import difflib
import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path

IGNORE_DIRS = {
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
}
MAX_T0_BACKUP_BYTES = 100 * 1024 * 1024    # 100 MB per file for T0 original backup
MAX_T0_TOTAL_BYTES = 1024 * 1024 * 1024    # 1 GB cap on total T0 backup copy
MAX_FULL_HASH_BYTES = 50 * 1024 * 1024     # 50 MB threshold for sampled hash + hardlink save
MIN_FREE_DISK_BYTES = 256 * 1024 * 1024    # Always leave >= 256 MB free
MAX_GIT_FILES = 2000
MAX_GIT_BYTES = 100 * 1024 * 1024          # Snapshot .git dirs up to 100 MB / 2000 files
MAX_DIFF_TEXT_BYTES = 256 * 1024           # 256 KB text diff threshold
MAX_DIFF_PER_FILE_CHARS = 8000
MAX_DIFF_TOTAL_CHARS = 36000
SAMPLE_CHUNK_BYTES = 64 * 1024


def _sha256_full(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_sampled(p: Path, size: int) -> str:
    """Fast digest for huge files: size + first 64KB + middle 64KB + last 64KB."""
    h = hashlib.sha256()
    h.update(f"sampled:{size}:".encode("utf-8"))
    with p.open("rb") as f:
        h.update(f.read(SAMPLE_CHUNK_BYTES))
        if size > SAMPLE_CHUNK_BYTES * 2:
            mid = max(0, (size // 2) - (SAMPLE_CHUNK_BYTES // 2))
            f.seek(mid)
            h.update(f.read(SAMPLE_CHUNK_BYTES))
        if size > SAMPLE_CHUNK_BYTES:
            f.seek(max(0, size - SAMPLE_CHUNK_BYTES))
            h.update(f.read(SAMPLE_CHUNK_BYTES))
    return "s:" + h.hexdigest()


def _symlink_digest(target: str) -> str:
    return hashlib.sha256(("symlink:" + target).encode("utf-8", errors="replace")).hexdigest()


def _small_enough_git_dir(git_dir: Path) -> bool:
    file_count = 0
    total_bytes = 0
    try:
        for dp, dns, fns in os.walk(git_dir, followlinks=False):
            for fn in fns:
                file_count += 1
                if file_count > MAX_GIT_FILES:
                    return False
                try:
                    st = (Path(dp) / fn).lstat()
                    if stat.S_ISREG(st.st_mode):
                        total_bytes += st.st_size
                        if total_bytes > MAX_GIT_BYTES:
                            return False
                except OSError:
                    continue
    except OSError:
        return False
    return True


def _free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(probe).free)
    except OSError:
        return 0


def _scan_roots(roots: list[str]) -> tuple[dict[str, dict], list[str]]:
    """Scan regular files, symlinks, and dirs under roots."""
    manifest: dict[str, dict] = {}
    dirs: set[str] = set()
    seen_roots: list[Path] = []
    for raw in roots:
        p = Path(raw).resolve()
        if not p.exists() or not p.is_dir():
            continue
        if any(p == r or str(p).startswith(str(r) + "/") for r in seen_roots):
            continue
        seen_roots.append(p)

    for root in seen_roots:
        for dp, dns, fns in os.walk(root, followlinks=False):
            dirs.add(dp)
            kept_dns: list[str] = []
            for d in sorted(dns):
                if d in IGNORE_DIRS or d.startswith(".v3_"):
                    continue
                dp_child = Path(dp) / d
                try:
                    dst = dp_child.lstat()
                except OSError:
                    continue
                if stat.S_ISLNK(dst.st_mode):
                    # Track symlinked directory as a symlink entry; do not descend
                    try:
                        target = os.readlink(dp_child)
                    except OSError:
                        continue
                    manifest[str(dp_child)] = {
                        "type": "symlink",
                        "target": target,
                        "size": 0,
                        "mtime_ns": dst.st_mtime_ns,
                        "mode": stat.S_IMODE(dst.st_mode),
                        "sha256": _symlink_digest(target),
                        "large": False,
                        "backed_up": True,
                    }
                    continue
                if d == ".git" and not _small_enough_git_dir(dp_child):
                    continue
                kept_dns.append(d)
            dns[:] = kept_dns

            for fn in sorted(fns):
                fp = Path(dp) / fn
                try:
                    st = fp.lstat()
                except OSError:
                    continue
                if stat.S_ISLNK(st.st_mode):
                    try:
                        target = os.readlink(fp)
                    except OSError:
                        continue
                    manifest[str(fp)] = {
                        "type": "symlink",
                        "target": target,
                        "size": 0,
                        "mtime_ns": st.st_mtime_ns,
                        "mode": stat.S_IMODE(st.st_mode),
                        "sha256": _symlink_digest(target),
                        "large": False,
                        "backed_up": True,
                    }
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                is_large = st.st_size > MAX_FULL_HASH_BYTES
                try:
                    digest = _sha256_sampled(fp, st.st_size) if is_large else _sha256_full(fp)
                except OSError:
                    continue
                manifest[str(fp)] = {
                    "type": "file",
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "mode": stat.S_IMODE(st.st_mode),
                    "sha256": digest,
                    "large": is_large,
                }
    return manifest, sorted(dirs)


def _safe_rel(abs_path: str) -> str:
    return abs_path.lstrip("/")


def _remove_path_entry(p: Path) -> None:
    try:
        if p.is_symlink() or p.is_file():
            p.unlink()
    except OSError:
        pass


def _copy_preserving_mode(src: Path, dst: Path, mode: int | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        _remove_path_entry(dst)
    shutil.copy2(src, dst)
    if mode is not None:
        try:
            os.chmod(dst, mode)
        except OSError:
            pass


def _link_or_copy_file(src: Path, dst: Path, meta: dict) -> bool:
    """Save candidate file without arbitrary size drops: hardlink first for large files, else copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        _remove_path_entry(dst)
    if meta.get("large"):
        try:
            os.link(src, dst)
            return True
        except OSError:
            pass
        if _free_bytes(dst.parent) <= int(meta.get("size") or 0) + MIN_FREE_DISK_BYTES:
            return False
    try:
        shutil.copy2(src, dst)
        mode = meta.get("mode")
        if mode is not None:
            try:
                os.chmod(dst, mode)
            except OSError:
                pass
        return True
    except OSError:
        return False


def _restore_entry(meta: dict, backup_path: Path, dst: Path) -> bool:
    if meta.get("type") == "symlink":
        target = str(meta.get("target") or "")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            _remove_path_entry(dst)
        try:
            os.symlink(target, dst)
            return True
        except OSError:
            return False
    if not backup_path.exists():
        return False
    try:
        _copy_preserving_mode(backup_path, dst, meta.get("mode"))
        return True
    except OSError:
        return False


def _entries_differ(old: dict, new: dict) -> bool:
    if old.get("type", "file") != new.get("type", "file"):
        return True
    if old.get("type") == "symlink":
        return old.get("target") != new.get("target")
    if old.get("sha256") != new.get("sha256"):
        return True
    if old.get("size") != new.get("size"):
        return True
    if old.get("mode") != new.get("mode"):
        return True
    return False


def cmd_init(snap_dir: Path, roots: list[str]) -> None:
    snap_dir.mkdir(parents=True, exist_ok=True)
    t0_files_dir = snap_dir / "t0_files"
    if t0_files_dir.exists():
        shutil.rmtree(t0_files_dir)
    t0_files_dir.mkdir(parents=True, exist_ok=True)

    valid_roots = []
    for r in roots:
        p = Path(r).resolve() if Path(r).exists() else Path(r)
        s = str(p)
        if s and s != "/" and s not in valid_roots:
            valid_roots.append(s)

    manifest, dirs = _scan_roots(valid_roots)
    backed_up = 0
    total_bytes = 0
    skipped_large = 0
    for ap, meta in manifest.items():
        if meta.get("type") == "symlink":
            meta["backed_up"] = True
            backed_up += 1
            continue
        size = int(meta.get("size") or 0)
        if size > MAX_T0_BACKUP_BYTES:
            meta["backed_up"] = False
            skipped_large += 1
            continue
        if total_bytes + size > MAX_T0_TOTAL_BYTES:
            meta["backed_up"] = False
            skipped_large += 1
            continue
        if _free_bytes(t0_files_dir) <= size + MIN_FREE_DISK_BYTES:
            meta["backed_up"] = False
            skipped_large += 1
            continue
        src = Path(ap)
        dst = t0_files_dir / _safe_rel(ap)
        try:
            _copy_preserving_mode(src, dst, meta.get("mode"))
            meta["backed_up"] = True
            backed_up += 1
            total_bytes += size
        except OSError:
            meta["backed_up"] = False
            skipped_large += 1

    (snap_dir / "t0_manifest.json").write_text(
        json.dumps({"roots": valid_roots, "dirs": dirs, "files": manifest}, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ok": True,
                "roots": valid_roots,
                "total_files": len(manifest),
                "total_dirs": len(dirs),
                "backed_up": backed_up,
                "skipped_large": skipped_large,
                "backup_mb": round(total_bytes / 1e6, 2),
            }
        )
    )


def cmd_save(snap_dir: Path, cand_name: str) -> None:
    t0 = json.loads((snap_dir / "t0_manifest.json").read_text(encoding="utf-8"))
    roots = t0["roots"]
    t0_files = t0["files"]
    cur, _ = _scan_roots(roots)

    cand_dir = snap_dir / f"cand_{cand_name}"
    if cand_dir.exists():
        shutil.rmtree(cand_dir)
    files_dir = cand_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    created: dict[str, dict] = {}
    modified: dict[str, dict] = {}
    deleted: list[str] = []
    unsaved_count = 0
    modified_unbacked_t0 = 0

    for ap, meta in cur.items():
        if ap not in t0_files:
            if meta.get("type") == "symlink":
                meta["saved"] = True
            else:
                saved_ok = _link_or_copy_file(Path(ap), files_dir / _safe_rel(ap), meta)
                meta["saved"] = saved_ok
                if not saved_ok:
                    unsaved_count += 1
            created[ap] = meta
        else:
            old = t0_files[ap]
            if _entries_differ(old, meta):
                if not old.get("backed_up"):
                    modified_unbacked_t0 += 1
                if meta.get("type") == "symlink":
                    meta["saved"] = True
                else:
                    saved_ok = _link_or_copy_file(Path(ap), files_dir / _safe_rel(ap), meta)
                    meta["saved"] = saved_ok
                    if not saved_ok:
                        unsaved_count += 1
                modified[ap] = meta

    for ap in t0_files:
        if ap not in cur:
            if not t0_files[ap].get("backed_up"):
                modified_unbacked_t0 += 1
            deleted.append(ap)

    rec = {
        "name": cand_name,
        "created": created,
        "modified": modified,
        "deleted": sorted(deleted),
        "unsaved_count": unsaved_count,
        "modified_unbacked_t0": modified_unbacked_t0,
    }
    (cand_dir / "manifest.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": True,
                "candidate": cand_name,
                "created": len(created),
                "modified": len(modified),
                "deleted": len(deleted),
                "unsaved_count": unsaved_count,
                "modified_unbacked_t0": modified_unbacked_t0,
            }
        )
    )


def _prune_new_empty_dirs(roots: list[str], t0_dirs: set[str]) -> int:
    pruned = 0
    seen_roots: list[Path] = []
    for raw in roots:
        p = Path(raw).resolve()
        if not p.exists() or not p.is_dir():
            continue
        if any(p == r or str(p).startswith(str(r) + "/") for r in seen_roots):
            continue
        seen_roots.append(p)
    for root in seen_roots:
        for dp, dns, fns in os.walk(root, topdown=False, followlinks=False):
            if dp in t0_dirs:
                continue
            if dp == str(root):
                continue
            base = os.path.basename(dp)
            if base in IGNORE_DIRS or base.startswith(".v3_"):
                continue
            try:
                os.rmdir(dp)
                pruned += 1
            except OSError:
                pass
    return pruned


def _restore_to_t0(snap_dir: Path) -> tuple[bool, int]:
    t0 = json.loads((snap_dir / "t0_manifest.json").read_text(encoding="utf-8"))
    roots = t0["roots"]
    t0_dirs = set(t0.get("dirs") or [])
    t0_files = t0["files"]
    t0_backup = snap_dir / "t0_files"
    cur, _ = _scan_roots(roots)
    t0_incomplete = False

    # Remove any files/symlinks created since T0
    for ap in cur:
        if ap not in t0_files:
            _remove_path_entry(Path(ap))

    # Restore modified or deleted T0 entries from backup
    for ap, old in t0_files.items():
        changed_or_missing = (ap not in cur) or _entries_differ(old, cur[ap])
        if not changed_or_missing:
            continue
        if not old.get("backed_up"):
            t0_incomplete = True
            continue
        ok = _restore_entry(old, t0_backup / _safe_rel(ap), Path(ap))
        if not ok:
            t0_incomplete = True

    pruned_dirs = _prune_new_empty_dirs(roots, t0_dirs)
    return t0_incomplete, pruned_dirs


def cmd_restore(snap_dir: Path, target_name: str) -> None:
    t0_incomplete, pruned_dirs = _restore_to_t0(snap_dir)
    if target_name == "t0":
        print(json.dumps({"ok": True, "restored": "t0", "t0_incomplete": t0_incomplete, "pruned_dirs": pruned_dirs}))
        return

    cand_dir = snap_dir / f"cand_{target_name}"
    rec = json.loads((cand_dir / "manifest.json").read_text(encoding="utf-8"))
    files_dir = cand_dir / "files"
    restore_errors = 0

    for ap in rec.get("deleted") or []:
        _remove_path_entry(Path(ap))
    for group in (rec.get("created") or {}, rec.get("modified") or {}):
        for ap, meta in group.items():
            ok = _restore_entry(meta, files_dir / _safe_rel(ap), Path(ap))
            if not ok:
                restore_errors += 1

    print(
        json.dumps(
            {
                "ok": restore_errors == 0,
                "restored": target_name,
                "t0_incomplete": t0_incomplete,
                "pruned_dirs": pruned_dirs,
                "restore_errors": restore_errors,
            }
        )
    )


def _read_text_if_small(p: Path) -> str | None:
    if not p.exists() or p.is_symlink() or not p.is_file():
        return None
    try:
        if p.stat().st_size > MAX_DIFF_TEXT_BYTES:
            return None
        raw = p.read_bytes()
    except OSError:
        return None
    if len(raw) > MAX_DIFF_TEXT_BYTES or b"\x00" in raw[:4096]:
        return None
    return raw.decode("utf-8", errors="replace")


def cmd_diff(snap_dir: Path, cand_a: str, cand_b: str) -> None:
    t0 = json.loads((snap_dir / "t0_manifest.json").read_text(encoding="utf-8"))
    t0_backup = snap_dir / "t0_files"
    ra = json.loads((snap_dir / f"cand_{cand_a}" / "manifest.json").read_text(encoding="utf-8"))
    rb = json.loads((snap_dir / f"cand_{cand_b}" / "manifest.json").read_text(encoding="utf-8"))
    fa_dir = snap_dir / f"cand_{cand_a}" / "files"
    fb_dir = snap_dir / f"cand_{cand_b}" / "files"

    touched = sorted(
        set(ra["created"]) | set(ra["modified"]) | set(ra["deleted"])
        | set(rb["created"]) | set(rb["modified"]) | set(rb["deleted"])
    )

    def _entry_info(rec, fdir, ap):
        if ap in rec["deleted"]:
            return ("DELETED", None, None, None)
        if ap in rec["created"]:
            meta = rec["created"][ap]
            return ("CREATED", meta.get("sha256"), fdir / _safe_rel(ap), meta)
        if ap in rec["modified"]:
            meta = rec["modified"][ap]
            return ("MODIFIED", meta.get("sha256"), fdir / _safe_rel(ap), meta)
        if ap in t0["files"]:
            meta = t0["files"][ap]
            return ("UNCHANGED", meta.get("sha256"), t0_backup / _safe_rel(ap), meta)
        return ("ABSENT", None, None, None)

    identical_files = []
    differing_files = []
    diffs_text = []
    total_diff_chars = 0
    diff_truncated = False

    for ap in touched:
        st_a, h_a, p_a, m_a = _entry_info(ra, fa_dir, ap)
        st_b, h_b, p_b, m_b = _entry_info(rb, fb_dir, ap)
        if st_a == st_b and h_a == h_b:
            identical_files.append(ap)
            continue
        differing_files.append({"path": ap, cand_a: st_a, cand_b: st_b})
        if total_diff_chars >= MAX_DIFF_TOTAL_CHARS:
            diff_truncated = True
            continue
        is_sym_a = bool(m_a and m_a.get("type") == "symlink")
        is_sym_b = bool(m_b and m_b.get("type") == "symlink")
        if is_sym_a or is_sym_b:
            sa = f"symlink -> {m_a.get('target')}" if is_sym_a else st_a
            sb = f"symlink -> {m_b.get('target')}" if is_sym_b else st_b
            snippet = f"--- {cand_a}:{ap} ({sa})\n+++ {cand_b}:{ap} ({sb})"
            diffs_text.append(snippet)
            total_diff_chars += len(snippet)
            continue
        ta = _read_text_if_small(p_a) if p_a else ""
        tb = _read_text_if_small(p_b) if p_b else ""
        if ta is not None and tb is not None:
            ud = "".join(
                difflib.unified_diff(
                    ta.splitlines(keepends=True),
                    tb.splitlines(keepends=True),
                    fromfile=f"{cand_a}:{ap}",
                    tofile=f"{cand_b}:{ap}",
                    n=2,
                )
            )
            if len(ud) > MAX_DIFF_PER_FILE_CHARS:
                diff_truncated = True
                snippet = ud[:MAX_DIFF_PER_FILE_CHARS] + "\n... [diff truncated]"
            else:
                snippet = ud
            diffs_text.append(snippet)
            total_diff_chars += len(snippet)
        else:
            diffs_text.append(
                f"--- {cand_a}:{ap} ({st_a})\n+++ {cand_b}:{ap} ({st_b})\n[binary or >{MAX_DIFF_TEXT_BYTES // 1024}KB file]"
            )

    print(
        json.dumps(
            {
                "ok": True,
                "identical": len(differing_files) == 0,
                "identical_count": len(identical_files),
                "differing_files": differing_files,
                "diff_truncated": diff_truncated,
                "diff_summary": "\n".join(diffs_text),
            }
        )
    )


def cmd_apply(snap_dir: Path, target_name: str) -> None:
    """Apply a saved candidate delta onto a fresh T0 container (no t0_manifest required)."""
    cand_dir = snap_dir / f"cand_{target_name}"
    rec = json.loads((cand_dir / "manifest.json").read_text(encoding="utf-8"))
    files_dir = cand_dir / "files"
    apply_errors = 0

    deleted = rec.get("deleted") or []
    for ap in deleted:
        _remove_path_entry(Path(ap))
    written = 0
    for group in (rec.get("created") or {}, rec.get("modified") or {}):
        for ap, meta in group.items():
            ok = _restore_entry(meta, files_dir / _safe_rel(ap), Path(ap))
            if ok:
                written += 1
            else:
                apply_errors += 1

    print(
        json.dumps(
            {
                "ok": apply_errors == 0,
                "applied": target_name,
                "deleted": len(deleted),
                "written": written,
                "apply_errors": apply_errors,
            }
        )
    )


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: snap.py <init|save|restore|apply|diff> <snap_dir> ...")
    action = sys.argv[1]
    snap_dir = Path(sys.argv[2])
    if action == "init":
        cmd_init(snap_dir, sys.argv[3:])
    elif action == "save":
        cmd_save(snap_dir, sys.argv[3])
    elif action == "restore":
        cmd_restore(snap_dir, sys.argv[3])
    elif action == "apply":
        cmd_apply(snap_dir, sys.argv[3])
    elif action == "diff":
        cmd_diff(snap_dir, sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(f"Unknown action: {action}")


if __name__ == "__main__":
    main()
'''
