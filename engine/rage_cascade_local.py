"""RAGE Concurrent Routing Cascade for local macOS folders (zero Docker required).

Reuses `rage_tiers.py` APFS copy-on-write clones, clash-safe `apply()`, and sandboxed `one_run()`.

Flow (`--mode auto`):
  - If `RAGE_PRIVATE_ONLY=1` (e.g. `--private`): bypasses unapproved models and runs
    Ember-only 2x + Ember judge (strictly respecting `APPROVED_OPENROUTER_HOSTS`, no W3).
  - Otherwise (ZDR hosts across Ember, Mistral 5 Nano/Flash, DeepSeek `river`/`deepinfra/fp8`):
    1. Zero-delay `t = 0.0s`: Writer A (Ember) starts in copy A alongside the ~0.8s conservative
       Mistral 5 Nano classifier (`obviously_tiny` + `domain`).
    2. `obviously_tiny=True` (and not `--read-only`): Writer A runs solo with zero forced tests.
       Live watcher polls `controls.jsonl` and escalates to Writer B ONLY if elapsed>60s, steps>15,
       failed_tools>=2, or modified_files>3. Clean tiny edits apply directly with zero judge cost.
    3. Non-tiny (or escalated): Writer B launches concurrently in copy B using `ROUTING_TABLE`.
    4. Agreement short-circuit: identical normalized changes skip judging ($0, 0s).
    5. Domain-aware 2-phase Judge (`Mistral 5 Flash` for `code_swe`/`frontend_ui`/`business_ops`/
       `default`, `DeepSeek` for `systems_tb`) supporting `PICK: A | B | NEITHER` with a strict
       proof gate (`PROVEN_FAILURES:` must cite concrete failing checks for BOTH sides).
    6. Strict `max_escalations = 1`: proven `NEITHER` deterministically picks `patch_closest`
       (>10KB diff or >4 modified source files) vs `fresh_writer`, launches Writer C (`DeepSeek`
       for `code_swe`/`frontend_ui`/`business_ops`/`default`, `Mistral 5 Flash` for `systems_tb`,
       or Opus 5.6 with `--frontier-rescue`), and runs `judge_final` (`C | BEST_AB | ALL_FAILED`).
    7. `ALL_FAILED` leaves the original folder untouched, preserves the closest copy, and prints
       an honest structured report.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from rage_core.proxy import private_only
from rage_tiers import NOISE, SHARED, apply, changes, copy_tree, one_run, real

EMBER_MODEL = "openrouter:meta/muse-ember-1.1"
DEEPSEEK_MODEL = "openrouter:deepseek/deepseek-v4.1-flash"
NANO_MODEL = "openrouter:mistralai/mistral-5-nano"
FLASH_MODEL = "openrouter:mistralai/mistral-5-flash"
OPUS_MODEL = "openrouter:anthropic/claude-opus-5.6"

VALID_DOMAINS = ("code_swe", "frontend_ui", "systems_tb", "business_ops", "default")

ROUTING_TABLE: dict[str, dict[str, str]] = {
    "code_swe": {"w1": EMBER_MODEL, "w2": NANO_MODEL, "w3": DEEPSEEK_MODEL, "judge": FLASH_MODEL},
    "business_ops": {"w1": NANO_MODEL, "w2": EMBER_MODEL, "w3": DEEPSEEK_MODEL, "judge": FLASH_MODEL},
    "frontend_ui": {"w1": EMBER_MODEL, "w2": NANO_MODEL, "w3": DEEPSEEK_MODEL, "judge": FLASH_MODEL},
    "systems_tb": {"w1": EMBER_MODEL, "w2": DEEPSEEK_MODEL, "w3": FLASH_MODEL, "judge": DEEPSEEK_MODEL},
    "default": {"w1": EMBER_MODEL, "w2": NANO_MODEL, "w3": DEEPSEEK_MODEL, "judge": FLASH_MODEL},
}

DIFF_EXCLUDES = sorted(NOISE | {"node_modules", ".venv", ".hypothesis", ".coverage"})
DIFF_INLINE_LIMIT = 16000
DIFF_TRUNC_LEN = 12000

_LOG_LOCK = threading.Lock()


def choose_judge(domain: str) -> str:
    """Domain-aware judge selection based on empirical NEITHER calibration."""
    return ROUTING_TABLE.get(str(domain or "default"), ROUTING_TABLE["default"])["judge"]


def choose_models(classification: dict[str, Any], *, frontier_rescue: bool = False) -> dict[str, str]:
    dom = str(classification.get("domain") or "default")
    cfg = dict(ROUTING_TABLE.get(dom, ROUTING_TABLE["default"]))
    if frontier_rescue:
        cfg["w3"] = OPUS_MODEL
    return cfg


def append_routing_log(log_path: Path, entry: dict[str, Any]) -> None:
    """Append-only structured telemetry log for future self-honing (log-only)."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}
        with _LOG_LOCK:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
    except Exception:
        pass


def build_repo_snapshot(files: list[str]) -> dict[str, Any]:
    """Deterministic, zero-cost repo feature extraction from a list of relative paths."""
    top_level: set[str] = set()
    exts: dict[str, int] = {}
    manifests: set[str] = set()
    manifest_names = {
        "package.json", "tsconfig.json", "pyproject.toml", "setup.py", "setup.cfg",
        "requirements.txt", "Dockerfile", "docker-compose.yml", "docker-compose.yaml",
        "Makefile", "CMakeLists.txt", "Cargo.toml", "go.mod", "pom.xml", "build.gradle",
    }
    for raw in files:
        p = raw.strip().lstrip("./")
        if not p:
            continue
        parts = p.split("/")
        top_level.add(parts[0])
        base = parts[-1]
        if base in manifest_names or base.startswith("Dockerfile"):
            manifests.add(base)
        if "." in base:
            ext = "." + base.rsplit(".", 1)[-1].lower()
            if len(ext) <= 8:
                exts[ext] = exts.get(ext, 0) + 1

    ui_score = sum(exts.get(e, 0) for e in (".tsx", ".jsx", ".css", ".scss", ".html", ".vue", ".svelte"))
    sys_score = sum(exts.get(e, 0) for e in (".c", ".cc", ".cpp", ".h", ".rs", ".go", ".sh", ".asm"))
    if any(m in manifests for m in ("Dockerfile", "CMakeLists.txt", "Makefile")) and sys_score > 0:
        hint = "systems_tb"
    elif ui_score >= 3 and "package.json" in manifests:
        hint = "frontend_ui"
    elif exts.get(".py", 0) > 0 or "pyproject.toml" in manifests or "setup.py" in manifests:
        hint = "code_swe"
    else:
        hint = "default"

    top_exts = sorted(exts.items(), key=lambda kv: -kv[1])[:8]
    return {
        "top_level": sorted(top_level)[:20],
        "manifests": sorted(manifests),
        "top_exts": dict(top_exts),
        "file_count_seen": len(files),
        "heuristic_domain": hint,
    }


def snapshot_local_repo(folder: str | Path, max_depth: int = 3, max_entries: int = 250) -> dict[str, Any]:
    """Walk `folder` up to depth 3 skipping heavy/noise dirs and return a compact snapshot."""
    root = Path(folder).expanduser().resolve()
    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    files: list[str] = []
    for cur, dirs, names in os.walk(root):
        rel_dir = Path(cur).relative_to(root)
        depth = 0 if str(rel_dir) == "." else len(rel_dir.parts)
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        if depth >= max_depth:
            dirs[:] = []
        for n in sorted(names):
            if n == ".DS_Store" or n.endswith(".pyc"):
                continue
            rel = str((rel_dir / n) if depth > 0 else Path(n))
            files.append(rel)
            if len(files) >= max_entries:
                return build_repo_snapshot(files)
    return build_repo_snapshot(files)


CLASSIFY_SYSTEM = """You are a fast, conservative task router for a coding agent.
Output ONLY a single JSON object with keys:
  "obviously_tiny": boolean
  "domain": "code_swe" | "frontend_ui" | "systems_tb" | "business_ops" | "default"
  "confidence": "high" | "med" | "low"
  "reason": short string (max 15 words)

STRICT rubric for "obviously_tiny":
- true ONLY for trivial, unambiguous, localized surface edits: changing a button color/CSS class, fixing a typo/label/copy text, updating a docstring/comment, renaming a visible string, or flipping a single constant/port/config value with ZERO algorithmic, parsing, concurrency, compiler, or multi-module bug logic.
- false for ALL bug fixes, feature requests, behavioral changes, refactors, performance optimizations, or short sneaky-hard prompts like "fix the race condition" or "make this pass tests".
- When in doubt, set obviously_tiny=false.

Rubric for "domain":
- "frontend_ui": UI layout, React/Vue/CSS/HTML/DOM components, visual styling, browser behavior.
- "systems_tb": Docker, Linux/kernel/CLI tools, C/C++/Rust/Go low-level systems, compilers, DB/SQL perf, ML/scientific pipelines, benchmarks, build/infra/DevOps.
- "code_swe": Python/JS/TS library or backend bug fixes, parsers, APIs, business logic inside a software repo.
- "business_ops": CRM, email, invoices, spreadsheets, SaaS/office document workflows.
- "default": ambiguous, cross-domain, or does not cleanly fit one category above."""


def parse_classification(raw_text: str, repo_snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    """Parse and strictly validate classifier JSON with safe conservative defaults."""
    fallback = {
        "obviously_tiny": False,
        "domain": "default",
        "confidence": "low",
        "reason": "parse_fallback",
        "source": "fallback",
    }
    if not raw_text:
        return fallback
    m = re.search(r"\{.*\}", raw_text, re.S)
    if not m:
        return fallback
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return fallback
    if not isinstance(obj, dict):
        return fallback

    dom = str(obj.get("domain") or "default").strip().lower()
    if dom not in VALID_DOMAINS:
        dom = "default"
    conf = str(obj.get("confidence") or "low").strip().lower()
    if conf not in ("high", "med", "low"):
        conf = "low"
    tiny = bool(obj.get("obviously_tiny") is True)
    if conf == "low":
        tiny = False
        if dom not in ("code_swe", "frontend_ui", "systems_tb", "business_ops"):
            dom = "default"
    return {
        "obviously_tiny": tiny,
        "domain": dom,
        "confidence": conf,
        "reason": str(obj.get("reason") or "")[:120],
        "source": "llm",
    }


def classify_task(
    prompt: str,
    repo_snapshot: dict[str, Any] | None = None,
    *,
    model_slug: str = "mistralai/mistral-5-nano",
) -> dict[str, Any]:
    """Fast (~0.8s, ~$0.00004) conservative task classifier with ZDR host and safe fallback."""
    t0 = time.time()
    snap = repo_snapshot or {}
    user_msg = (
        f"REPO SNAPSHOT:\n{json.dumps(snap, ensure_ascii=False)}\n\n"
        f"TASK PROMPT:\n{prompt[:2500]}"
    )
    body = {
        "model": model_slug,
        "messages": [
            {"role": "system", "content": CLASSIFY_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": 256,
        "reasoning": {"effort": "minimal"},
        "provider": {"zdr": True, "data_collection": "deny"},
    }
    try:
        from rage_core.autotuner import get_openrouter_api_key
        key = get_openrouter_api_key()
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            d = json.loads(resp.read())
        msg = ((d.get("choices") or [{}])[0]).get("message") or {}
        raw = str(msg.get("content") or "")
        if not raw and msg.get("reasoning"):
            raw = str(msg.get("reasoning"))
        parsed = parse_classification(raw, snap)
        parsed["elapsed_sec"] = round(time.time() - t0, 3)
        parsed["cost_usd"] = round(float((d.get("usage") or {}).get("cost") or 0.0), 6)
        parsed["classifier_model"] = model_slug
        return parsed
    except Exception as e:
        return {
            "obviously_tiny": False,
            "domain": "default",
            "confidence": "low",
            "reason": f"api_error:{type(e).__name__}",
            "heuristic_domain": snap.get("heuristic_domain", "default"),
            "source": "error_fallback",
            "elapsed_sec": round(time.time() - t0, 3),
            "cost_usd": 0.0,
            "classifier_model": model_slug,
        }


def should_escalate_live(
    elapsed_sec: float,
    steps: int,
    failed_tools: int,
    modified_files: int,
    *,
    finished: bool = False,
    ran_verification: bool = False,
) -> tuple[bool, str | None]:
    """Deterministic live escalation policy for tasks initially labeled `obviously_tiny`."""
    if elapsed_sec > 60.0:
        return True, f"elapsed>60s ({elapsed_sec:.1f}s)"
    if steps > 15:
        return True, f"steps>15 ({steps})"
    if failed_tools >= 2:
        return True, f"failed_tools>=2 ({failed_tools})"
    if modified_files > 3:
        return True, f"modified_files>3 ({modified_files})"
    if finished and modified_files > 3 and not ran_verification:
        return True, f"unverified_large_diff ({modified_files} files)"
    return False, None


def _read_live_stats(logs_dir: Path, started_at: float) -> dict[str, Any]:
    steps = 0
    failed_tools = 0
    modified_files: set[str] = set()
    ran_verify = False
    cp = logs_dir / "controls.jsonl"
    if cp.exists():
        try:
            for ln in cp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                steps += 1
                if r.get("failed") or r.get("error"):
                    failed_tools += 1
                for t in (r.get("tools") or []):
                    if isinstance(t, dict):
                        if t.get("failed") or t.get("ok") is False:
                            failed_tools += 1
                        nm = str(t.get("name") or "")
                        args = t.get("args") or {}
                        if nm in ("edit_file", "write_file") and isinstance(args, dict):
                            p = str(args.get("path") or args.get("file_path") or "")
                            if p:
                                modified_files.add(p)
                        if nm == "run_shell" and isinstance(args, dict):
                            cmd = str(args.get("command") or "")
                            if re.search(r"\b(pytest|unittest|npm test|vitest|jest|cargo test|go test)\b", cmd):
                                ran_verify = True
        except Exception:
            pass
    return {
        "elapsed_sec": round(time.time() - started_at, 1),
        "steps": steps,
        "failed_tools": failed_tools,
        "modified_files": len(modified_files),
        "ran_verification": ran_verify,
    }


def _file_priority(header_line: str) -> tuple[int, str]:
    low = header_line.lower()
    if any(k in low for k in ["/tests/", "/test/", "test_", "_test.", ".spec.", ".test."]):
        return (2, low)
    if any(k in low for k in ["/docs/", "/doc/", "/examples/", "readme", ".md", ".rst", ".txt"]):
        return (3, low)
    return (0, low)


def reorder_diff_source_first(diff_txt: str, dir_a: str = "", dir_b: str = "", diff_file: str = "ab.diff") -> tuple[str, str]:
    if not diff_txt.strip():
        return "(no differences)", "(empty unified diff)"
    chunks: list[tuple[str, str]] = []
    cur_hdr = ""
    cur_lines: list[str] = []
    for ln in diff_txt.splitlines(keepends=True):
        if ln.startswith(("diff -ru ", "Only in ", "diff --git ")):
            if cur_lines:
                chunks.append((cur_hdr, "".join(cur_lines)))
            cur_hdr = ln.strip()
            cur_lines = [ln]
        else:
            cur_lines.append(ln)
    if cur_lines:
        chunks.append((cur_hdr, "".join(cur_lines)))

    chunks.sort(key=lambda ch: _file_priority(ch[0]))
    a_pref = str(dir_a).rstrip("/")
    b_pref = str(dir_b).rstrip("/")
    stat_lines = []
    for hdr, body in chunks:
        if hdr.startswith("Only in "):
            s = hdr.replace(a_pref, "A").replace(b_pref, "B") if a_pref and b_pref else hdr
            stat_lines.append(f"  {s}")
        else:
            adds = sum(1 for l in body.splitlines() if l.startswith("+") and not l.startswith("+++"))
            dels = sum(1 for l in body.splitlines() if l.startswith("-") and not l.startswith("---"))
            fname = hdr
            if a_pref and b_pref and a_pref in hdr:
                m = re.search(rf"{re.escape(a_pref)}/?(\S*)", hdr)
                if m and m.group(1):
                    fname = m.group(1)
            stat_lines.append(f"  {fname} (+{adds} -{dels})")
    reordered = "".join(body for _, body in chunks)
    stat_str = "\n".join(stat_lines[:80]) + (f"\n  ... ({len(stat_lines) - 80} more)" if len(stat_lines) > 80 else "")
    preview = (
        reordered
        if len(reordered) <= DIFF_INLINE_LIMIT
        else reordered[:DIFF_TRUNC_LEN] + f"\n\n[Diff truncated at {DIFF_TRUNC_LEN} of {len(reordered)} chars; full diff is at {diff_file}]"
    )
    return stat_str, preview


def diff_folders_unified(dir_a: Path, dir_b: Path, diff_file: Path | None = None) -> tuple[str, str, str]:
    """Run unified `diff -ru` between two local folders excluding noise, returning (stat, preview, raw)."""
    excl = []
    for pat in DIFF_EXCLUDES + ["*.pyc"]:
        excl.extend(["--exclude", pat])
    cp = subprocess.run(["diff", "-ru", *excl, str(dir_a), str(dir_b)], capture_output=True, text=True)
    raw = cp.stdout or ""
    if diff_file is not None:
        diff_file.write_text(raw, encoding="utf-8")
    stat_str, preview = reorder_diff_source_first(raw, str(dir_a), str(dir_b), str(diff_file or "ab.diff"))
    return stat_str, preview, raw


DEEP_V2_NEITHER_PROMPT_LOCAL = """Two engineers each solved the request below independently. Their finished copies of the project folder are:
  A: {path_a}
  B: {path_b}
The original, untouched project is the current folder (read-only). {answers}

Follow this strict TWO-PHASE audit:

PHASE 1 — Diff A vs B:
1. Focus first on where A and B differ (stat summary and source-first diff below; full diff at {diff_file}).
2. Test BOTH A and B on the differing behavior using ONE concise script in /tmp/cmp_ab (use copies in /tmp if you need writable files; never modify A, B, or the original folder) to identify the stronger candidate.

PHASE 2 — Shared Blind-Spot Check (CRITICAL):
3. After picking the stronger candidate from Phase 1, check that winner against EVERY explicit requirement sentence and edge case in THE REQUEST — including behaviors where A and B did NOT differ! Test any suspicious edge case against BOTH A and B.
4. Only pick NEITHER if you have PROVEN with concrete failing test output that BOTH A and B violate an explicit requirement of the request. If one version passes all explicit requirements, pick that version (do NOT nitpick unrequested extras or style).
5. NEVER poll with `sleep`. Stop as soon as the evidence settles the verdict.

End your last message with this exact block:
PICK: A | B | NEITHER
CLOSEST: A | B
PROVEN_FAILURES:
- [A] <exact command & failure / expected vs observed / spec requirement>  (include if A fails)
- [B] <exact command & failure / expected vs observed / spec requirement>  (include if B fails)

(If one version passes everything, write `NONE` under PROVEN_FAILURES for that version.)

CHANGED FILES SUMMARY (source files first):
{diff_stat}

UNIFIED DIFF (source files first; full diff at {diff_file}):
{diff_preview}

THE REQUEST:
{req}
"""

DEEP_V2_FINAL_PROMPT_LOCAL = """An emergency 3rd attempt (C) was run after both earlier attempts failed a proven check. Compare:
  BEST_AB (closest earlier attempt): {path_a}
  C (new attempt): {path_b}
The original, untouched project is the current folder (read-only). Full diff at {diff_file}.

Test BOTH BEST_AB and C (use copies in /tmp if you need writable files; never modify either folder) on:
1. The previously proven failing edge case(s) listed below, AND
2. Any core requirements where BEST_AB and C differ.

End your last message with this exact block:
PICK: C | BEST_AB | ALL_FAILED
CLOSEST: C | BEST_AB
PROVEN_FAILURES:
- [C] <exact command & failure if C still fails, else NONE>
- [BEST_AB] <exact command & failure if BEST_AB fails, else NONE>

PREVIOUSLY PROVEN FAILURES:
{prev_failures}

CHANGED FILES SUMMARY (A=BEST_AB, B=C):
{diff_stat}

UNIFIED DIFF (A=BEST_AB, B=C):
{diff_preview}

THE REQUEST:
{req}
"""


def parse_judge_verdict(answer: str, *, mode: str = "ab") -> dict[str, Any]:
    """Parse judge verdict and enforce strict proof gate for NEITHER / ALL_FAILED."""
    text = answer or ""
    if mode == "ab":
        picks = re.findall(r"PICK:\s*(A|B|NEITHER)\b", text, re.I)
        raw_pick = picks[-1].upper() if picks else None
        closests = re.findall(r"CLOSEST:\s*(A|B)\b", text, re.I)
        closest = closests[-1].upper() if closests else (raw_pick if raw_pick in ("A", "B") else "A")
    else:
        picks = re.findall(r"PICK:\s*(C|BEST_AB|ALL_FAILED)\b", text, re.I)
        raw_pick = picks[-1].upper() if picks else None
        closests = re.findall(r"CLOSEST:\s*(C|BEST_AB)\b", text, re.I)
        closest = closests[-1].upper() if closests else (raw_pick if raw_pick in ("C", "BEST_AB") else "BEST_AB")

    m_pf = re.search(r"PROVEN_FAILURES:\s*(.*)", text, re.S | re.I)
    pf_text = m_pf.group(1).strip() if m_pf else ""

    def _has_real_proof(side: str) -> bool:
        lines = [ln.strip() for ln in pf_text.splitlines() if re.match(rf"^[-*]\s*\[{side}\]", ln.strip(), re.I)]
        if not lines:
            return False
        joined = " ".join(lines)
        if re.search(r"\bNONE\b", joined, re.I) and len(joined) < 40:
            return False
        return len(joined) >= 25 and bool(
            re.search(r"(fail|error|assert|expected|got|mismatch|exception|traceback|!=|==|rc=[1-9]|missing|reject|accept|wrong|raises)", joined, re.I)
        )

    proof_valid = False
    if mode == "ab" and raw_pick == "NEITHER":
        proof_valid = _has_real_proof("A") and _has_real_proof("B")
        if not proof_valid:
            return {
                "raw_pick": raw_pick,
                "pick": closest,
                "closest": closest,
                "neither_rejected_ungrounded": True,
                "proof_valid": False,
                "proven_failures": pf_text[:2000],
            }
    elif mode == "final" and raw_pick == "ALL_FAILED":
        proof_valid = _has_real_proof("C") and _has_real_proof("BEST_AB")
        if not proof_valid:
            return {
                "raw_pick": raw_pick,
                "pick": closest,
                "closest": closest,
                "neither_rejected_ungrounded": True,
                "proof_valid": False,
                "proven_failures": pf_text[:2000],
            }

    return {
        "raw_pick": raw_pick,
        "pick": raw_pick or closest,
        "closest": closest,
        "neither_rejected_ungrounded": False,
        "proof_valid": proof_valid,
        "proven_failures": pf_text[:2000],
    }


def choose_w3_strategy_local(start_dir: Path, closest_dir: Path) -> tuple[str, str]:
    """Deterministically choose `patch_closest` vs `fresh_writer` for Writer #3.
    - Large mostly-working diff (>10,000B OR >4 non-test/non-doc source files) -> `patch_closest`.
    - Small diff -> `fresh_writer` (clean start avoids inheriting a broken design).
    """
    _, _, raw_diff = diff_folders_unified(start_dir, closest_dir)
    diff_bytes = len(raw_diff.encode("utf-8", errors="replace"))
    mod_paths = real(changes(start_dir, closest_dir))
    src_files = [
        p for p in mod_paths
        if not p.startswith(("docs/", "doc/", "tests/", "test/", "changelog.d/"))
        and not p.endswith(".pyc")
        and "node_modules" not in p.split(os.sep)
    ]
    n_src = len(src_files)
    if diff_bytes > 10_000 or n_src > 4:
        return "patch_closest", f"large_diff ({diff_bytes}B, {n_src} src files)"
    return "fresh_writer", f"small_diff ({diff_bytes}B, {n_src} src files)"


def format_all_failed_report(
    closest_label: str,
    proven_failures: str,
    attempts: list[dict[str, Any]],
    total_wall_sec: float,
    total_cost_usd: float,
    saved_copy: str | None = None,
) -> dict[str, Any]:
    """Structured honest report when all 3 writers fail (never silently overwrites folder)."""
    lines = [
        f"All 3 attempts failed proven checks (closest: {closest_label}). The original folder was left untouched.",
        f"Total time: {total_wall_sec:.1f}s | Total cost: ${total_cost_usd:.4f}",
    ]
    if saved_copy:
        lines.append(f"Closest copy saved at: {saved_copy}")
    lines += [
        "",
        "Proven failures:",
        proven_failures.strip() or "(no details captured)",
        "",
        "Attempts:",
    ]
    for a in attempts:
        lines.append(
            f"- {a.get('slot')} ({a.get('model')}): {a.get('stopped', 'unknown')} "
            f"in {a.get('sec', 0):.1f}s, {a.get('steps', '?')} steps, ${a.get('cost_usd', 0):.4f}"
        )
    return {
        "status": "all_failed",
        "closest_candidate": closest_label,
        "proven_failures": proven_failures.strip(),
        "attempts": attempts,
        "total_wall_sec": round(total_wall_sec, 1),
        "total_cost_usd": round(total_cost_usd, 6),
        "saved_copy": saved_copy,
        "message": "\n".join(lines),
    }


def _w3_prompt(task: str, strategy: str, proven_failures: str) -> str:
    if strategy == "patch_closest":
        return (
            f"{task}\n\n"
            "NOTE: This folder already contains the closest earlier attempt, which gets most of the task right "
            "but FAILED the following proven checks. Fix those exact failures without regressing working behavior, "
            "and verify your fix before finishing.\n\n"
            f"PROVEN FAILURES TO FIX:\n{proven_failures.strip()}"
        )
    return (
        f"{task}\n\n"
        "NOTE: Two earlier independent attempts failed the proven checks below. Start fresh from this clean repo "
        "and make sure your solution handles these exact cases cleanly.\n\n"
        f"PROVEN FAILURES TO AVOID:\n{proven_failures.strip()}"
    )


async def _call_go(go, folder, task, logs, level, read_only=False, hide=None, model=None):
    return await go(folder, task, logs, level, read_only, hide=hide, model=model)


async def run_cascade_local(
    folder: str | Path,
    task: str,
    logs: str | Path,
    *,
    read_only: bool = False,
    think: str | None = None,
    judge_think: str | None = None,
    frontier_rescue: bool = False,
    go=None,
    classify_fn=None,
    home: str | Path | None = None,
    poll_sec: float = 1.5,
) -> dict[str, Any]:
    """Run the Concurrent Routing Cascade directly on a local macOS folder using APFS clones."""
    go = go or one_run
    classify_fn = classify_fn or classify_task
    w_level = think or "high"
    j_level = judge_think or "high"
    folder = Path(folder).expanduser().resolve()
    logs = Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    routing_log = logs.parent / "routing_log.jsonl"
    t0 = time.time()

    base = Path(home or os.environ.get("RAGE_TRIES") or Path.home() / ".rage-code" / "tries").resolve()
    box = base / uuid.uuid4().hex[:8]
    start = box / "start" / folder.name
    place: dict[str, Path] = {"A": box / "A" / folder.name}
    copy_tree(folder, start)
    copy_tree(start, place["A"])

    is_private = private_only()
    cost = 0.0
    runs: dict[str, dict[str, Any]] = {}
    models_used: dict[str, str] = {}
    escalated_live = False
    escalation_reason: str | None = None
    cls: dict[str, Any]

    def _task_for(label: str, shared_n: int = 2) -> str:
        note = SHARED.format(n=shared_n) if shared_n > 1 else ""
        return task.replace(str(folder), str(place[label])) + note

    if is_private:
        # Strict --private lock: Ember only, never touches unapproved models.
        cls = {"obviously_tiny": False, "domain": "private_ember", "confidence": "high", "reason": "RAGE_PRIVATE_ONLY=1", "source": "private_lock", "cost_usd": 0.0}
        models = {"w1": EMBER_MODEL, "w2": EMBER_MODEL, "w3": EMBER_MODEL, "judge": EMBER_MODEL}
        place["B"] = box / "B" / folder.name
        copy_tree(start, place["B"])
        models_used["A"], models_used["B"] = models["w1"], models["w2"]
        res_a, res_b = await asyncio.gather(
            _call_go(go, place["A"], _task_for("A", 2), logs / "run-A", w_level, read_only, hide=base, model=models["w1"]),
            _call_go(go, place["B"], _task_for("B", 2), logs / "run-B", w_level, read_only, hide=base, model=models["w2"]),
        )
        runs["A"], runs["B"] = res_a, res_b
        cost += (res_a.get("cost_usd") or 0) + (res_b.get("cost_usd") or 0)
    else:
        # t = 0.0s: start Writer A (Ember) AND ~0.8s conservative Nano classifier concurrently!
        snap = snapshot_local_repo(start)
        w1_started = time.time()
        models_used["A"] = EMBER_MODEL
        task_a = asyncio.create_task(
            _call_go(go, place["A"], _task_for("A", 1), logs / "run-A", w_level, read_only, hide=base, model=EMBER_MODEL)
        )
        cls = await asyncio.to_thread(classify_fn, task, snap)
        cost += float(cls.get("cost_usd") or 0.0)
        models = choose_models(cls, frontier_rescue=frontier_rescue)
        # Preserve Ember+Nano diversity on business_ops without discarding Ember's t=0 head start.
        w2_model = NANO_MODEL if cls.get("domain") == "business_ops" else models["w2"]
        task_b: asyncio.Task | None = None

        if cls.get("obviously_tiny") and not read_only:
            # Solo fast-exit path with live churn escalation watcher.
            while not task_a.done():
                await asyncio.sleep(poll_sec)
                if task_a.done():
                    break
                st = _read_live_stats(logs / "run-A", w1_started)
                esc, why_esc = should_escalate_live(
                    st["elapsed_sec"], st["steps"], st["failed_tools"], st["modified_files"]
                )
                if esc:
                    escalated_live = True
                    escalation_reason = why_esc
                    place["B"] = box / "B" / folder.name
                    copy_tree(start, place["B"])
                    models_used["B"] = w2_model
                    task_b = asyncio.create_task(
                        _call_go(go, place["B"], _task_for("B", 2), logs / "run-B", w_level, read_only, hide=base, model=w2_model)
                    )
                    break
            res_a = await task_a
            runs["A"] = res_a
            cost += float(res_a.get("cost_usd") or 0.0)
            if task_b is None:
                st = _read_live_stats(logs / "run-A", w1_started)
                diff_a_fin = real(changes(start, place["A"]))
                esc, why_esc = should_escalate_live(
                    float(res_a.get("sec") or st["elapsed_sec"]),
                    int(res_a.get("steps") or st["steps"]),
                    st["failed_tools"],
                    max(st["modified_files"], len(diff_a_fin)),
                    finished=True,
                    ran_verification=st["ran_verification"],
                )
                if esc or res_a.get("stopped") != "completed":
                    escalated_live = True
                    escalation_reason = why_esc or f"w1_stopped:{res_a.get('stopped')}"
                    place["B"] = box / "B" / folder.name
                    copy_tree(start, place["B"])
                    models_used["B"] = w2_model
                    res_b = await _call_go(go, place["B"], _task_for("B", 1), logs / "run-B", w_level, read_only, hide=base, model=w2_model)
                    runs["B"] = res_b
                    cost += float(res_b.get("cost_usd") or 0.0)
            else:
                res_b = await task_b
                runs["B"] = res_b
                cost += float(res_b.get("cost_usd") or 0.0)
        else:
            place["B"] = box / "B" / folder.name
            copy_tree(start, place["B"])
            models_used["B"] = w2_model
            task_b = asyncio.create_task(
                _call_go(go, place["B"], _task_for("B", 2), logs / "run-B", w_level, read_only, hide=base, model=w2_model)
            )
            res_a, res_b = await asyncio.gather(task_a, task_b)
            runs["A"], runs["B"] = res_a, res_b
            cost += float(res_a.get("cost_usd") or 0.0) + float(res_b.get("cost_usd") or 0.0)

    t_runs = time.time()
    good = [l for l in ("A", "B") if l in runs and runs[l].get("stopped") == "completed"]
    diff = {l: changes(start, place[l]) for l in runs}
    out: dict[str, Any] = {
        "mode": "auto",
        "effort": f"auto({cls.get('domain')})",
        "judge": None,
        "pick": None,
        "why": "",
        "error": None,
        "copies": None,
        "routing": {
            "domain": cls.get("domain"),
            "obviously_tiny": bool(cls.get("obviously_tiny")),
            "confidence": cls.get("confidence"),
            "reason": cls.get("reason"),
            "private_only": is_private,
            "escalated_live": escalated_live,
            "escalation_reason": escalation_reason,
            "models": models_used,
            "judge_model": models["judge"],
            "w3_model": None,
            "w3_strategy": None,
            "neither_proven": False,
        },
    }

    winner: str | None = None
    all_failed_report: dict[str, Any] | None = None

    if not good:
        out.update(
            stopped="no run finished",
            why="No run finished, so the folder was left as it was.",
            error="; ".join(str(runs[l].get("error") or runs[l].get("stopped")) for l in runs),
        )
    elif len(good) == 1 and "B" not in runs:
        # Clean tiny fast-exit!
        winner = good[0]
        out.update(pick=winner, why=f"Fast-exit: trivial edit completed cleanly by Writer {winner} ({models_used[winner]}), zero judge needed.")
    elif len(good) == 1:
        winner = good[0]
        out.update(pick=winner, why=f"Only Writer {winner} finished, so there was nothing to judge.")
    elif any(real(diff[l]) for l in good) and not real(changes(place["A"], place["B"])):
        winner = "A"
        out.update(pick="A", why="Writers A and B made the same changes, so no judge was needed.")
    else:
        # Domain-aware 2-phase Judge with proof-gated NEITHER
        answers = ""
        if read_only or any(not real(diff[l]) for l in good):
            for l in good:
                (box / f"answer-{l}.md").write_text(runs[l].get("answer") or "(no closing message)", encoding="utf-8")
            answers = "What each engineer reported back is in " + ", ".join(str(box / f"answer-{l}.md") for l in good) + "."
        diff_file = box / "ab.diff"
        stat_str, preview, _ = diff_folders_unified(place["A"], place["B"], diff_file)
        ask_ab = DEEP_V2_NEITHER_PROMPT_LOCAL.format(
            path_a=place["A"],
            path_b=place["B"],
            diff_file=diff_file,
            answers=answers,
            diff_stat=stat_str,
            diff_preview=preview,
            req=task,
        )
        j_model = models["judge"]
        jv = await _call_go(go, folder, ask_ab, logs / "judge", j_level, True, hide=None, model=j_model)
        cost += float(jv.get("cost_usd") or 0.0)
        out["judge"] = f"{j_level} ({j_model.split('/')[-1]})"
        out["judge_sec"] = jv.get("sec")
        if jv.get("stopped") != "completed":
            winner = good[0]
            out.update(pick=winner, why=f"Judge stopped early ({jv.get('stopped')}); defaulting to Writer {winner}.")
        else:
            verdict = parse_judge_verdict(jv.get("answer") or "", mode="ab")
            out["routing"]["verdict_ab"] = {k: verdict.get(k) for k in ("raw_pick", "pick", "closest", "proof_valid", "neither_rejected_ungrounded")}
            if verdict["pick"] in ("A", "B"):
                winner = verdict["pick"]
                note_rej = " (ungrounded NEITHER rejected)" if verdict.get("neither_rejected_ungrounded") else ""
                out.update(pick=winner, why=f"Judge ({j_model.split('/')[-1]}) picked Writer {winner} ({models_used[winner]}){note_rej}.")
            elif is_private:
                winner = verdict["closest"]
                out.update(pick=winner, why=f"Private mode: Judge flagged issues in both; returning closest Writer {winner} without external W3.")
            else:
                # Proven NEITHER -> strict max_escalations = 1 Writer C!
                out["routing"]["neither_proven"] = True
                closest = verdict["closest"]
                strat, strat_reason = choose_w3_strategy_local(start, place[closest])
                out["routing"]["w3_strategy"] = f"{strat}: {strat_reason}"
                place["C"] = box / "C" / folder.name
                copy_tree(place[closest] if strat == "patch_closest" else start, place["C"])
                w3_model = models["w3"]
                models_used["C"] = w3_model
                out["routing"]["w3_model"] = w3_model
                w3_task = _w3_prompt(task.replace(str(folder), str(place["C"])), strat, verdict.get("proven_failures") or "")
                res_c = await _call_go(go, place["C"], w3_task, logs / "run-C", w_level, read_only, hide=base, model=w3_model)
                runs["C"] = res_c
                diff["C"] = changes(start, place["C"])
                cost += float(res_c.get("cost_usd") or 0.0)

                if res_c.get("stopped") != "completed":
                    all_failed_report = format_all_failed_report(
                        closest,
                        verdict.get("proven_failures") or f"Writer C stopped: {res_c.get('stopped')}",
                        [{"slot": s, "model": models_used.get(s), **runs[s]} for s in ("A", "B", "C") if s in runs],
                        time.time() - t0,
                        cost,
                        saved_copy=str(place[closest]),
                    )
                    out.update(
                        stopped="all_failed",
                        pick=None,
                        copies=str(place[closest]),
                        why=f"NEITHER proven ({strat}); Writer C failed ({res_c.get('stopped')}). Folder untouched.",
                        answer=all_failed_report["message"],
                    )
                else:
                    cf_diff = box / "final.diff"
                    f_stat, f_prev, _ = diff_folders_unified(place[closest], place["C"], cf_diff)
                    ask_fin = DEEP_V2_FINAL_PROMPT_LOCAL.format(
                        path_a=place[closest],
                        path_b=place["C"],
                        diff_file=cf_diff,
                        prev_failures=verdict.get("proven_failures") or "(see earlier judge log)",
                        diff_stat=f_stat,
                        diff_preview=f_prev,
                        req=task,
                    )
                    jf = await _call_go(go, folder, ask_fin, logs / "judge-final", j_level, True, hide=None, model=j_model)
                    cost += float(jf.get("cost_usd") or 0.0)
                    out["judge_final_sec"] = jf.get("sec")
                    fv = parse_judge_verdict(jf.get("answer") or "", mode="final") if jf.get("stopped") == "completed" else {"pick": "BEST_AB", "closest": "BEST_AB", "proven_failures": ""}
                    out["routing"]["verdict_final"] = {k: fv.get(k) for k in ("raw_pick", "pick", "closest", "proof_valid", "neither_rejected_ungrounded")}
                    if fv["pick"] == "C":
                        winner = "C"
                        out.update(pick="C", why=f"NEITHER proven -> W3 {strat} ({w3_model.split('/')[-1]}) rescued and won final judge.")
                    elif fv["pick"] == "BEST_AB":
                        winner = closest
                        out.update(pick=closest, why=f"NEITHER proven -> W3 {strat} did not beat closest; keeping Writer {closest}.")
                    else:
                        all_failed_report = format_all_failed_report(
                            closest,
                            fv.get("proven_failures") or verdict.get("proven_failures") or "",
                            [{"slot": s, "model": models_used.get(s), **runs[s]} for s in ("A", "B", "C") if s in runs],
                            time.time() - t0,
                            cost,
                            saved_copy=str(place[closest]),
                        )
                        out.update(
                            stopped="all_failed",
                            pick=None,
                            copies=str(place[closest]),
                            why=f"All 3 attempts failed proven checks (closest: {closest}). Folder untouched.",
                            answer=all_failed_report["message"],
                        )

    if winner:
        out.update(stopped="completed", answer=runs[winner].get("answer"))
        clash = [] if read_only else apply(start, place[winner], folder, logs / "before")
        if clash:
            out.update(
                stopped="folder changed meanwhile",
                copies=str(place[winner]),
                error=f"These files changed in the real folder during the run, so nothing was written: {', '.join(clash[:10])}. The finished work is in {place[winner]}.",
            )
    elif out.get("stopped") is None:
        out["answer"] = None

    for l in runs:
        for p in real(diff.get(l, [])):
            q = place[l] / p
            if q.is_file() and not q.is_symlink():
                (logs / f"run-{l}" / "changed" / p).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(q, logs / f"run-{l}" / "changed" / p)

    if not out.get("copies"):
        shutil.rmtree(box, ignore_errors=True)

    out.update(
        sec=round(time.time() - t0, 1),
        runs_sec=round(t_runs - t0, 1),
        cost_usd=round(cost, 6),
        steps=sum(int(runs[l].get("steps") or 0) for l in runs),
        runs={l: {k: runs[l].get(k) for k in ("stopped", "sec", "steps", "cost_usd", "error")} for l in runs},
    )
    (logs / "result.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    append_routing_log(routing_log, {
        "folder": str(folder),
        "mode": "auto",
        "domain": cls.get("domain"),
        "obviously_tiny": bool(cls.get("obviously_tiny")),
        "private_only": is_private,
        "escalated_live": escalated_live,
        "escalation_reason": escalation_reason,
        "models": models_used,
        "judge_model": models["judge"] if out.get("judge") else None,
        "w3_strategy": out["routing"].get("w3_strategy"),
        "neither_proven": out["routing"].get("neither_proven"),
        "pick": out.get("pick"),
        "stopped": out.get("stopped"),
        "sec": out.get("sec"),
        "steps": out.get("steps"),
        "cost_usd": out.get("cost_usd"),
    })
    return out
