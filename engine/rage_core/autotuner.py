"""Auto-Tuned Super-User Engine for RAGE Code.

Inspects the target project workspace and user task, then acts as a super-user
tuning engineer to select optimal sampling parameters (temperature, top_p, top_k,
min_p, repeat_penalty), thinking level, context window, and harness mode —
skewed slightly toward quality with an optimal speed/quality balance.

Supports three tuning sources:
1. Main-agent Gemini 4 Neon profile passed directly via MCP delegation
2. Standalone Gemini (Neon) API call via `google-genai` when GEMINI_API_KEY is available
3. Qwen-calibrated super-user local heuristic engine (instant zero-key fallback)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

CONFIG_PATH = Path(os.environ.get("RAGE_CONFIG") or Path.home() / ".config" / "rage-code" / "config.json")
_WORKSPACE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}

ThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]
HarnessMode = Literal["full", "lightweight"]


class TuningProfile(BaseModel):
    """Super-user inference & harness tuning profile for local Qwen models."""

    temperature: float = Field(default=0.4, ge=0.0, le=1.5)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    top_k: int = Field(default=20, ge=1, le=120)
    min_p: float = Field(default=0.05, ge=0.0, le=0.5)
    repeat_penalty: float = Field(default=1.04, ge=0.9, le=1.5)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    thinking_level: ThinkingLevel = Field(default="medium")
    max_tokens: int = Field(default=8192, ge=512, le=32768)
    context_length: int = Field(default=32768, ge=16384, le=262144)
    compaction_threshold: int = Field(default=24576, ge=8192, le=196608)
    harness_mode: HarnessMode = Field(default="full")
    enable_subagents: bool = Field(default=True)
    task_category: str = Field(default="general_engineering")
    routed_packets: list[str] = Field(default_factory=list)
    tuner_source: str = Field(default="local-heuristic")
    tuner_model: str = Field(default="qwen-superuser-rules")
    rationale: str = Field(
        default="Balanced quality-skewed engineering preset tuned for Qwen MoE."
    )


def load_saved_settings() -> dict[str, Any]:
    if CONFIG_PATH.exists():
        try:
            raw = CONFIG_PATH.read_text(encoding="utf-8")
            # Tolerate macOS TextEdit smart quotes cleanly
            raw = raw.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
            return json.loads(raw)
        except Exception:
            return {}
    return {}


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    current = load_saved_settings()
    current.update(updates)
    CONFIG_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")
    try:
        os.chmod(CONFIG_PATH, 0o600)
    except OSError:
        pass
    return current


def get_gemini_api_key() -> str | None:
    saved = load_saved_settings()
    return (
        saved.get("gemini_api_key")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or None
    )


def get_brave_api_key() -> str | None:
    saved = load_saved_settings()
    return str(saved.get("brave_api_key") or os.environ.get("BRAVE_API_KEY") or "").strip() or None


def get_wolfram_app_id() -> str | None:
    saved = load_saved_settings()
    return str(saved.get("wolfram_app_id") or os.environ.get("WOLFRAM_APP_ID") or "").strip() or None


def get_fred_api_key() -> str | None:
    saved = load_saved_settings()
    return str(saved.get("fred_api_key") or os.environ.get("FRED_API_KEY") or "").strip() or None


def get_openrouter_api_key() -> str | None:
    saved = load_saved_settings()
    return str(saved.get("openrouter_api_key") or os.environ.get("OPENROUTER_API_KEY") or "").strip() or None


def get_neon_model_id() -> str:
    saved = load_saved_settings()
    return saved.get("neon_model") or os.environ.get("QWEN_STUDIO_NEON_MODEL") or "gemini-4-neon"


def inspect_workspace(workspace_path: str | None) -> dict[str, Any]:
    """Gather a fast (<80ms, cached 30s) project fingerprint for Auto-Tuning."""
    if not workspace_path:
        return {"present": False, "summary": "No workspace selected."}

    root = Path(workspace_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        return {"present": False, "path": str(root), "summary": "Workspace path does not exist."}

    cache_key = str(root)
    now = time.time()
    cached = _WORKSPACE_CACHE.get(cache_key)
    if cached and (now - cached[0]) < 30.0:
        return cached[1]

    # Never recursively walk the user's home directory or filesystem root!
    if root in (Path.home().resolve(), Path("/")):
        info = {
            "present": True,
            "path": str(root),
            "name": root.name,
            "file_count_sampled": 0,
            "top_entries": [],
            "top_extensions": {},
            "manifests_present": [],
            "manifest_excerpts": {},
            "git_branch": None,
            "git_changed_files": None,
            "note": "Home directory selected; skipped recursive scan for speed.",
        }
        _WORKSPACE_CACHE[cache_key] = (now, info)
        return info

    ignore = {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".next",
        "dist",
        "build",
        "target",
        ".turbo",
        "Library",
        "Applications",
        "Movies",
        "Music",
        "Pictures",
        "Downloads",
    }

    top_entries: list[str] = []
    ext_counts: dict[str, int] = {}
    file_count = 0
    deadline = time.perf_counter() + 0.08  # Hard 80ms budget so Auto-Tune is instant

    try:
        for entry in sorted(root.iterdir()):
            if entry.name.startswith(".") and entry.name not in {".agents", ".github"}:
                continue
            if entry.name in ignore:
                continue
            top_entries.append(entry.name + ("/" if entry.is_dir() else ""))
            if len(top_entries) >= 35:
                break

        # Shallow scan (max depth 2) within 80ms budget
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            if time.perf_counter() > deadline or file_count >= 500:
                break
            cur_depth = len(Path(dirpath).parts) - base_depth
            if cur_depth >= 2:
                dirnames[:] = []
            else:
                dirnames[:] = [
                    d for d in dirnames if d not in ignore and not d.startswith(".")
                ]
            for fn in filenames:
                file_count += 1
                ext = Path(fn).suffix.lower() or fn
                ext_counts[ext] = ext_counts.get(ext, 0) + 1
                if file_count >= 500:
                    break
    except PermissionError:
        pass

    manifests: dict[str, str] = {}
    for name in (
        "package.json",
        "pyproject.toml",
        "Cargo.toml",
        "go.mod",
        "tsconfig.json",
        "AGENTS.md",
        "GEMINI.md",
        "README.md",
    ):
        p = root / name
        if p.is_file():
            try:
                manifests[name] = p.read_text(encoding="utf-8", errors="replace")[:700]
            except OSError:
                pass

    git_branch = None
    git_dirty = None
    if (root / ".git").exists():
        try:
            git_branch = subprocess.check_output(
                ["git", "-C", str(root), "branch", "--show-current"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1,
            ).strip()
            status = subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1,
            ).strip()
            git_dirty = len(status.splitlines()) if status else 0
        except Exception:
            pass

    top_exts = sorted(ext_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
    info = {
        "present": True,
        "path": str(root),
        "name": root.name,
        "file_count_sampled": file_count,
        "top_entries": top_entries,
        "top_extensions": dict(top_exts),
        "manifests_present": list(manifests.keys()),
        "manifest_excerpts": manifests,
        "git_branch": git_branch,
        "git_changed_files": git_dirty,
    }
    _WORKSPACE_CACHE[cache_key] = (now, info)
    return info


def _heuristic_auto_tune(
    prompt: str,
    workspace_info: dict[str, Any],
    model_key: str,
) -> TuningProfile:
    """Qwen-calibrated super-user tuning rules skewed toward quality + crisp speed."""
    text = prompt.lower()
    file_count = int(workspace_info.get("file_count_sampled") or 0)
    is_large_repo = file_count >= 120

    # Classify task intent — NO `low` in Auto-Tune: `medium` is the floor, `high` is standard, `xhigh` for hard tasks
    if re.search(
        r"\b(architect|design|plan|system|migrat|security|audit|race condition|deadlock|root cause|debug|investigat|complex|algorithm|hard|difficult|prove|proof|derive|optimize|optimal|best way|maximum|minimize|simulate|model|dcf|valuation|stress|torque|truss|bridge|span|theology|philosophy)\b",
        text,
    ):
        category = "deep_reasoning_and_debugging"
        temp, top_p, top_k, min_p, rep = 0.60, 0.95, 20, 0.0, 1.0
        is_xhigh = bool(
            re.search(
                r"\b(prove|proof|derive|optimal|best way|maximum|minimize|race condition|deadlock|hard|difficult|deep|simulate)\b",
                text,
            )
            and not workspace_info.get("present")
        ) or bool(
            re.search(r"\b(xhigh|maximum thinking|think extra hard|architect from scratch)\b", text)
        )
        thinking: ThinkingLevel = "xhigh" if is_xhigh else "high"
        max_tokens = 32768 if is_xhigh else 24576
        ctx = 49152 if is_large_repo else 32768
        enable_subagents = True
        harness: HarnessMode = "full"
        rationale = (
            f"Hard/analytical task: {thinking} thinking with uncapped headroom ({max_tokens:,} max) "
            f"and {ctx:,} context."
        )
    elif re.search(
        r"\b(refactor|implement|build|create|feature|endpoint|component|test|qa|fix|patch|rewrite|sql|schema|migration|calculate|compute|size|estimate|analyze|evaluate|compare|contrast)\b",
        text,
    ):
        category = "code_implementation"
        temp, top_p, top_k, min_p, rep = 0.60, 0.95, 20, 0.0, 1.0
        thinking = "high"
        max_tokens = 24576
        ctx = 32768
        enable_subagents = is_large_repo
        harness = "full"
        rationale = (
            "Coding/QA/analysis task: high thinking with generous output headroom (24K max)."
        )
    elif re.search(
        r"\b(review|pr|diff|summarize|explain|doc|documentation|readme)\b",
        text,
    ):
        category = "analysis_and_review"
        temp, top_p, top_k, min_p, rep = 0.60, 0.95, 20, 0.0, 1.0
        thinking = "medium"
        max_tokens = 24576
        ctx = 49152 if is_large_repo else 32768
        enable_subagents = False
        harness = "lightweight"
        rationale = (
            "Review/explanation task: medium thinking with generous output headroom."
        )
    elif re.search(
        r"\b(brainstorm|creative|copy|naming|story|design ideas|marketing|pitch|tagline|concept)\b",
        text,
    ):
        category = "creative_ideation"
        temp, top_p, top_k, min_p, rep = 0.72, 0.95, 24, 0.0, 1.0
        thinking = "medium"
        max_tokens = 24576
        ctx = 32768
        enable_subagents = False
        harness = "lightweight"
        rationale = (
            "Creative ideation task: opened temperature (0.72) with medium thinking."
        )
    else:
        category = "general_engineering"
        temp, top_p, top_k, min_p, rep = 0.60, 0.95, 20, 0.0, 1.0
        thinking = "high"
        max_tokens = 24576
        ctx = 32768
        enable_subagents = is_large_repo
        harness = "full"
        rationale = (
            f"Quality-first default for {model_key}: high thinking with generous headroom."
        )

    # Deterministic archetype packet routing (<2 ms) — only raises thinking, never downgrades below medium
    routed_ids: list[str] = []
    packet_thinking: ThinkingLevel | None = None
    packet_max_tokens: int | None = None
    _THINK_RANK = {"off": 0, "minimal": 1, "low": 2, "medium": 3, "high": 4, "xhigh": 5, "max": 6}
    try:
        from .packets import route_packets

        rt = route_packets(prompt, workspace=workspace_info.get("path"))
        top = rt.get("top_matches") or []
        routed_ids = [m["id"] for m in top]
        if top and top[0].get("confidence") in ("high", "medium"):
            best = top[0]
            pt = str(best.get("thinking_level") or "high")
            if pt in _THINK_RANK:
                packet_thinking = pt  # type: ignore[assignment]
            packet_max_tokens = int(best.get("max_tokens") or 24576)
    except Exception:
        pass

    # Qwen 4 thinking models perform best at temp 0.60, top_p 0.95, top_k 20, presence_penalty 1.15
    # (official Qwen guidance uses higher presence_penalty to break repetitive reasoning loops)
    is_qwen4 = "qwen4" in model_key.lower()
    if is_qwen4:
        temp = max(temp, 0.60)
        top_p = max(top_p, 0.95)
        top_k = 20
        min_p = 0.0
        rep = 1.0
        presence = 1.15
        if packet_thinking is not None and _THINK_RANK.get(packet_thinking, 0) > _THINK_RANK.get(thinking, 0):
            thinking = packet_thinking
        # Never drop below medium in Auto-Tune on Qwen 4
        if _THINK_RANK.get(thinking, 0) < _THINK_RANK["medium"]:
            thinking = "medium"
        # No tight token caps — user has ■ Stop; only keep a high sanity ceiling
        max_tokens = max(max_tokens, packet_max_tokens or 0, 32768 if thinking == "xhigh" else 24576)
    else:
        presence = 0.0
        if packet_thinking is not None and _THINK_RANK.get(packet_thinking, 0) > _THINK_RANK.get(thinking, 0):
            thinking = packet_thinking

    # Scale context generously to avoid tripping CORTEX_STEP_TYPE_CHECKPOINT compaction mid-audit
    if category in ("deep_reasoning_and_debugging", "code_implementation") and file_count >= 80:
        ctx = max(ctx, 49152)
    else:
        ctx = min(max(ctx, 32768), 49152)

    # Set compaction threshold high (~82% of context) so multi-file reads don't stall on checkpoint summarization
    compaction = max(16384, int(ctx * 0.82))
    return TuningProfile(
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        repeat_penalty=rep,
        presence_penalty=presence,
        thinking_level=thinking,
        max_tokens=max_tokens,
        context_length=ctx,
        compaction_threshold=compaction,
        harness_mode=harness,
        enable_subagents=enable_subagents,
        task_category=category,
        routed_packets=routed_ids,
        tuner_source="local-heuristic",
        tuner_model="qwen-superuser-rules",
        rationale=rationale,
    )


async def compute_auto_tune(
    prompt: str,
    workspace_path: str | None,
    model_key: str,
    explicit_profile: dict[str, Any] | None = None,
) -> TuningProfile:
    """Compute an Auto-Tuned super-user profile for this project + task.

    Priority:
    1. Explicit profile supplied by the main agent session (via MCP)
    2. Live Gemini (Neon) structured-output call via `google-genai` if GEMINI_API_KEY is set
    3. Local Qwen-calibrated super-user heuristic engine
    """
    if explicit_profile:
        merged = dict(explicit_profile)
        merged.setdefault("tuner_source", "main-agent-neon")
        merged.setdefault("tuner_model", "gemini-4-neon")
        return TuningProfile.model_validate(merged)

    import asyncio
    workspace_info = await asyncio.to_thread(inspect_workspace, workspace_path)
    api_key = get_gemini_api_key()
    neon_model = get_neon_model_id()

    # Never send OpenRouter cloud prompts to direct Gemini API (cloud workers use proxy.py MODEL_PROFILES)
    if api_key and not str(model_key or "").startswith("openrouter:"):
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            system_prompt = (
                "You are a super-user LLM inference engineer tuning a local Qwen model "
                "running inside a coding harness. "
                "Inspect the workspace fingerprint, target local model, and user task. "
                "Choose the optimal sampling parameters (temperature 0.58-0.70 for Qwen 4, top_p 0.95, "
                "top_k 20, min_p 0.0, repeat_penalty 1.0, presence_penalty 0.5-0.8), thinking_level "
                "(off/minimal/low/medium/high/xhigh), max_tokens, context_length (32768-49152 for Qwen 4), "
                "compaction_threshold (~82% of context_length), harness_mode (full or lightweight), "
                "and enable_subagents. Skew slightly toward output quality while preserving a strong "
                "balance of speed and quality for the exact task type. Return JSON matching the schema."
            )
            user_payload = json.dumps(
                {
                    "target_local_model": model_key,
                    "task_prompt": prompt[:2000],
                    "workspace": workspace_info,
                },
                indent=2,
            )

            interaction = await client.aio.interactions.create(
                model=neon_model,
                input=user_payload,
                system_instruction=system_prompt,
                generation_config={"temperature": 0.2},
                response_format=TuningProfile.model_json_schema(),
                store=False,
            )
            if interaction.output_text:
                profile = TuningProfile.model_validate_json(interaction.output_text)
                profile.tuner_source = "gemini-neon"
                profile.tuner_model = neon_model
                return profile
        except Exception as exc:
            fallback = _heuristic_auto_tune(prompt, workspace_info, model_key)
            fallback.rationale += f" (Neon API fallback: {type(exc).__name__})"
            return fallback

    return _heuristic_auto_tune(prompt, workspace_info, model_key)
