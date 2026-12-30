"""Two-Tier Memory Pre-Flight Manager for RAGE Code (macOS).

Before loading heavy local models (like Qwen 4 35B A3B on 48 GB Macs):
- Tier 1 (Auto-Clean): Safely and automatically reclaims obvious, non-problematic
  memory with zero data loss (unloads other LM Studio models, stops competing
  local LLM servers, clears stateless QuickLook preview helpers, and gracefully
  quits any apps the user explicitly saved in their Auto-Quit safelist).
- Tier 2 (Ask-First): Scans remaining heavy user applications (grouped by App
  with summed Helper/Renderer RAM) and returns a clean ranked list so coding harness
  or the Side Pane can ask the user which ones to close before retrying.

Strictly protected processes (coding harness, LM Studio, Finder, Dock, Terminals,
macOS system daemons, and this sidecar's own process tree) are NEVER terminated
and never even offered as termination candidates.
"""

from __future__ import annotations

import asyncio
import getpass
import os
import re
import signal
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .autotuner import load_saved_settings, save_settings
from .lmstudio import _run_lms, get_loaded_models

# Strictly protected apps/processes that must NEVER be terminated.
PROTECTED_APPS = {
    "coding harness",
    "LM Studio",
    "Finder",
    "Dock",
    "Terminal",
    "iTerm",
    "iTerm2",
    "Warp",
    "Ghostty",
    "Alacritty",
    "kitty",
    "System Settings",
    "System Preferences",
    "Activity Monitor",
    "Keychain Access",
    "Passwords",
    "1Password",
    "Bitwarden",
}

PROTECTED_CMD_SUBSTRINGS = (
    "coding harness.app",
    "LM Studio.app",
    "rage_core",
    "localharness",
    "language_server",
    "chrome-devtools-mcp",
    "sidecar-web-server",
    "/System/",
    "/usr/libexec/",
    "/usr/sbin/",
    "/sbin/",
)

# Tier 1: Truly stateless, non-problematic helpers safe to auto-reclaim
TIER1_STATELESS_HELPERS = {
    "QuickLookUIService",
    "QuickLookSatellite",
    "QLPreviewGenerationExtension",
    "QLThumbnailExtension",
}

# Tier 1: Competing local LLM runners that directly contend for GPU/Unified Memory
TIER1_COMPETING_LLM_PROCESSES = {
    "ollama",
    "llama-server",
    "llama-cli",
    "mlx_lm.server",
}

APP_BUNDLE_RE = re.compile(r"/([^/]+)\.app/")


@dataclass
class ProcessGroup:
    name: str
    kind: str  # "app" | "cli" | "helper" | "llm_server"
    total_mb: float
    process_count: int
    pids: list[int] = field(default_factory=list)
    app_bundle_name: str | None = None
    safe_auto_clean: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get_ancestor_pids() -> set[int]:
    """Collect current PID and its ancestors so we never touch our own process tree."""
    protected: set[int] = {os.getpid(), os.getppid()}
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid,ppid"], text=True, timeout=3
        )
        parent_map: dict[int, int] = {}
        for line in out.splitlines()[1:]:
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                parent_map[int(parts[0])] = int(parts[1])
        cur = os.getpid()
        for _ in range(16):
            p = parent_map.get(cur)
            if not p or p in protected:
                break
            protected.add(p)
            cur = p
    except Exception:
        pass
    return protected


def get_memory_summary() -> dict[str, Any]:
    """Return macOS unified memory & Metal GPU wired limit stats in GB."""
    total_bytes = 0
    wired_limit_mb = 0
    try:
        total_bytes = int(
            subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
        )
    except Exception:
        pass
    try:
        wired_limit_mb = int(
            subprocess.check_output(
                ["sysctl", "-n", "iogpu.wired_limit_mb"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
        )
    except Exception:
        pass

    page_size = 16384
    stats: dict[str, int] = {}
    try:
        vm = subprocess.check_output(["vm_stat"], text=True, timeout=2)
        m = re.search(r"page size of (\d+) bytes", vm)
        if m:
            page_size = int(m.group(1))
        for line in vm.splitlines()[1:]:
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            v_clean = v.strip().rstrip(".")
            if v_clean.isdigit():
                stats[k.strip()] = int(v_clean)
    except Exception:
        pass

    to_gb = lambda pages: round((pages * page_size) / (1024**3), 2)
    total_gb = round(total_bytes / (1024**3), 2) if total_bytes else 0.0
    free_gb = to_gb(stats.get("Pages free", 0))
    inactive_gb = to_gb(stats.get("Pages inactive", 0))
    purgeable_gb = to_gb(stats.get("Pages purgeable", 0))
    speculative_gb = to_gb(stats.get("Pages speculative", 0))
    active_gb = to_gb(stats.get("Pages active", 0))
    wired_gb = to_gb(stats.get("Pages wired down", 0))
    compressed_gb = to_gb(stats.get("Pages occupied by compressor", 0))

    reclaimable_gb = round(free_gb + inactive_gb + purgeable_gb + speculative_gb, 2)
    # Default macOS Metal GPU wired limit is ~75% of unified memory when iogpu.wired_limit_mb == 0
    effective_gpu_limit_gb = (
        round(wired_limit_mb / 1024.0, 2)
        if wired_limit_mb > 0
        else round(total_gb * 0.75, 2)
    )

    return {
        "total_gb": total_gb,
        "free_gb": free_gb,
        "reclaimable_gb": reclaimable_gb,
        "active_gb": active_gb,
        "wired_gb": wired_gb,
        "compressed_gb": compressed_gb,
        "iogpu_wired_limit_mb": wired_limit_mb,
        "effective_gpu_limit_gb": effective_gpu_limit_gb,
    }


def get_auto_quit_apps() -> list[str]:
    saved = load_saved_settings()
    apps = saved.get("auto_quit_apps")
    return list(apps) if isinstance(apps, list) else []


def add_auto_quit_apps(app_names: list[str]) -> list[str]:
    current = set(get_auto_quit_apps())
    for name in app_names:
        if name and name not in PROTECTED_APPS:
            current.add(name)
    updated = sorted(current)
    save_settings({"auto_quit_apps": updated})
    return updated


def scan_memory_candidates(min_candidate_mb: float = 80.0) -> dict[str, Any]:
    """Scan current user processes and separate Tier 1 (safe auto-clean) vs Tier 2 (ask-first)."""
    current_user = getpass.getuser()
    ancestor_pids = _get_ancestor_pids()
    user_auto_quit = set(get_auto_quit_apps())

    tier1_groups: dict[str, ProcessGroup] = {}
    tier2_groups: dict[str, ProcessGroup] = {}

    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid,user,rss,comm"], text=True, timeout=4
        )
    except Exception as exc:
        return {
            "memory": get_memory_summary(),
            "tier1_auto": [],
            "tier2_ask": [],
            "error": str(exc),
        }

    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        pid_s, user, rss_s, comm = parts
        if user != current_user or not pid_s.isdigit() or not rss_s.isdigit():
            continue
        pid = int(pid_s)
        if pid in ancestor_pids:
            continue
        rss_mb = int(rss_s) / 1024.0
        if rss_mb < 5.0:
            continue

        # Never touch coding harness, LM Studio, system binaries, etc.
        base_name = Path(comm).name
        if any(tok in comm for tok in PROTECTED_CMD_SUBSTRINGS):
            # Allow strictly listed stateless QuickLook helpers even if inside /System/
            if base_name not in TIER1_STATELESS_HELPERS:
                continue

        # Tier 1a: Stateless QuickLook cache helpers
        if base_name in TIER1_STATELESS_HELPERS:
            g = tier1_groups.setdefault(
                base_name,
                ProcessGroup(
                    name=base_name,
                    kind="helper",
                    total_mb=0.0,
                    process_count=0,
                    safe_auto_clean=True,
                    reason="Stateless macOS preview cache helper (auto-respawns on demand)",
                ),
            )
            g.total_mb = round(g.total_mb + rss_mb, 1)
            g.process_count += 1
            g.pids.append(pid)
            continue

        # Tier 1b: Competing local LLM servers
        if base_name in TIER1_COMPETING_LLM_PROCESSES:
            g = tier1_groups.setdefault(
                base_name,
                ProcessGroup(
                    name=base_name,
                    kind="llm_server",
                    total_mb=0.0,
                    process_count=0,
                    safe_auto_clean=True,
                    reason="Competing local LLM runtime using Unified Memory",
                ),
            )
            g.total_mb = round(g.total_mb + rss_mb, 1)
            g.process_count += 1
            g.pids.append(pid)
            continue

        # Group standalone heavy CLI tools like Claude Code CLI before generic .app matching
        if "/claude-code" in comm or base_name == "claude":
            label = "Claude Code CLI"
            is_auto = label in user_auto_quit
            bucket = tier1_groups if is_auto else tier2_groups
            g = bucket.setdefault(
                label,
                ProcessGroup(
                    name=label,
                    kind="cli",
                    total_mb=0.0,
                    process_count=0,
                    safe_auto_clean=is_auto,
                    reason="Background Claude Code CLI session(s)",
                ),
            )
            g.total_mb = round(g.total_mb + rss_mb, 1)
            g.process_count += 1
            g.pids.append(pid)
            continue

        # Identify macOS Application Bundle (group main app + all its Helper/Renderer processes)
        app_match = APP_BUNDLE_RE.search(comm)
        if app_match:
            app_name = app_match.group(1)
            if app_name in PROTECTED_APPS:
                continue

            is_auto = app_name in user_auto_quit
            bucket = tier1_groups if is_auto else tier2_groups
            g = bucket.setdefault(
                app_name,
                ProcessGroup(
                    name=app_name,
                    kind="app",
                    total_mb=0.0,
                    process_count=0,
                    app_bundle_name=app_name,
                    safe_auto_clean=is_auto,
                    reason=(
                        "In your Always Auto-Quit list for local Qwen"
                        if is_auto
                        else "Interactive macOS application (will quit gracefully if approved)"
                    ),
                ),
            )
            g.total_mb = round(g.total_mb + rss_mb, 1)
            g.process_count += 1
            g.pids.append(pid)
            continue

    tier1_list = sorted(tier1_groups.values(), key=lambda x: x.total_mb, reverse=True)
    tier2_list = sorted(
        [g for g in tier2_groups.values() if g.total_mb >= min_candidate_mb],
        key=lambda x: x.total_mb,
        reverse=True,
    )

    return {
        "memory": get_memory_summary(),
        "tier1_auto": [g.to_dict() for g in tier1_list],
        "tier2_ask": [g.to_dict() for g in tier2_list],
        "auto_quit_apps": sorted(user_auto_quit),
    }


async def _graceful_quit_app(app_name: str, fallback_pids: list[int]) -> bool:
    """Gracefully quit a macOS app via AppleScript so state/tabs are saved cleanly."""
    if app_name in PROTECTED_APPS:
        return False
    proc = await asyncio.create_subprocess_exec(
        "osascript",
        "-e",
        f'tell application "{app_name}" to quit',
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        await asyncio.wait_for(proc.communicate(), timeout=5.0)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()

    # Wait up to 3s for processes to exit gracefully
    for _ in range(6):
        await asyncio.sleep(0.5)
        still_alive = []
        for pid in fallback_pids:
            try:
                os.kill(pid, 0)
                still_alive.append(pid)
            except OSError:
                pass
        if not still_alive:
            return True

    # Gentle SIGTERM for stubborn helpers after AppleScript quit
    for pid in fallback_pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    await asyncio.sleep(0.5)
    return True


async def _terminate_pids(pids: list[int]) -> int:
    ancestor_pids = _get_ancestor_pids()
    count = 0
    for pid in pids:
        if pid in ancestor_pids:
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            count += 1
        except OSError:
            pass
    if count:
        await asyncio.sleep(0.4)
    return count


async def run_tier1_auto_clean(target_model_key: str) -> dict[str, Any]:
    """Automatically reclaim safe, non-problematic RAM before loading a heavy model."""
    actions: list[dict[str, Any]] = []
    reclaimed_mb = 0.0

    # 1. Unload any OTHER loaded LM Studio models (instant 15–25 GB win!)
    loaded = await get_loaded_models()
    other_models = [k for k in set(loaded.keys()) if k != target_model_key]
    if other_models:
        code, out, err = await _run_lms("unload", "--all", timeout=30.0)
        if code == 0:
            actions.append(
                {
                    "name": f"Unloaded LM Studio model(s): {', '.join(sorted(other_models))}",
                    "kind": "lmstudio_unload",
                    "reclaimed_mb": 0.0,
                    "detail": (out or "Unloaded previous local model(s) from GPU/RAM.").strip(),
                }
            )
            await asyncio.sleep(0.8)

    # 2. Terminate Tier 1 safe stateless helpers, competing local LLM servers, and user-approved auto-quit apps
    scan = scan_memory_candidates()
    for item in scan["tier1_auto"]:
        name = item["name"]
        kind = item["kind"]
        pids = item["pids"]
        mb = float(item["total_mb"])
        if kind == "app" and item.get("app_bundle_name"):
            ok = await _graceful_quit_app(item["app_bundle_name"], pids)
        else:
            ok = (await _terminate_pids(pids)) > 0
        if ok:
            reclaimed_mb = round(reclaimed_mb + mb, 1)
            actions.append(
                {
                    "name": name,
                    "kind": kind,
                    "reclaimed_mb": mb,
                    "detail": item.get("reason", "Auto-cleaned"),
                }
            )

    after_scan = scan_memory_candidates()
    return {
        "auto_cleaned": actions,
        "estimated_reclaimed_mb": reclaimed_mb,
        "memory": after_scan["memory"],
        "tier2_candidates": after_scan["tier2_ask"],
    }


async def quit_approved_candidates(
    app_names: list[str],
    remember_as_auto_clean: bool = False,
) -> dict[str, Any]:
    """Gracefully quit ONLY the user-approved Tier 2 apps/processes."""
    wanted = {n.strip() for n in app_names if n.strip()}
    scan = scan_memory_candidates(min_candidate_mb=10.0)
    all_groups = {g["name"]: g for g in scan["tier2_ask"] + scan["tier1_auto"]}

    closed: list[dict[str, Any]] = []
    skipped: list[str] = []
    reclaimed_mb = 0.0

    for name in sorted(wanted):
        if name in PROTECTED_APPS:
            skipped.append(f"{name} (protected)")
            continue
        group = all_groups.get(name)
        if not group:
            skipped.append(f"{name} (not running)")
            continue
        if group["kind"] == "app" and group.get("app_bundle_name"):
            await _graceful_quit_app(group["app_bundle_name"], group["pids"])
        else:
            await _terminate_pids(group["pids"])
        mb = float(group["total_mb"])
        reclaimed_mb = round(reclaimed_mb + mb, 1)
        closed.append({"name": name, "reclaimed_mb": mb, "process_count": group["process_count"]})

    if remember_as_auto_clean and closed:
        add_auto_quit_apps([c["name"] for c in closed])

    await asyncio.sleep(0.8)
    after = scan_memory_candidates()
    return {
        "ok": True,
        "closed": closed,
        "skipped": skipped,
        "estimated_reclaimed_mb": reclaimed_mb,
        "memory": after["memory"],
        "remaining_candidates": after["tier2_ask"],
        "auto_quit_apps": after["auto_quit_apps"],
    }


async def check_model_estimate(model_key: str, context_length: int = 32768) -> dict[str, Any]:
    """Ask LM Studio for its memory estimate & guardrail verdict without loading."""
    code, out, err = await _run_lms(
        "load", "--estimate-only", "-c", str(context_length), model_key, timeout=20.0
    )
    combined = (out + "\n" + err).strip()
    est_match = re.search(r"Estimated Total Memory:\s*([\d.]+)\s*GiB", combined)
    est_gib = float(est_match.group(1)) if est_match else None
    will_fail = "will fail to load" in combined.lower() or "guardrails" in combined.lower()
    return {
        "model_key": model_key,
        "context_length": context_length,
        "estimated_gib": est_gib,
        "guardrail_will_block": will_fail,
        "raw": combined,
    }
