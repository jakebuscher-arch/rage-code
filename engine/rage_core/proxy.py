"""OpenAI-compatible Tuning, Multi-Model Cloud Profiles & Tool-Call Proxy.

Sits between the V3 Fast Runner and either:
- LM Studio (`http://127.0.0.1:1234/v1`) for local Qwen models (with XML/JSON
  `<tool_call>` normalization & super-user sampling injection), OR
- OpenRouter (`https://openrouter.ai/api/v1`) for cloud workers (`openrouter:<slug>`),
  with per-model `MODEL_PROFILES` parameter compatibility, smart task-based auto-routing
  (`openrouter:auto` -> Muse Ember 1.1 vs. DeepSeek V4.1 Flash 1214), Free -> Paid fallback,
  split streaming timeouts, and turn-cumulative cache/reasoning/cost telemetry.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse

from .autotuner import TuningProfile, get_openrouter_api_key
from .lmstudio import LMSTUDIO_BASE_URL

OPENROUTER_PREFIX = "openrouter:"
OPENROUTER_BASE_URL = (os.environ.get("RAGE_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
OPENROUTER_AUTO_KEY = f"{OPENROUTER_PREFIX}auto"
MUSE_EMBER_PAID_SLUG = "meta/muse-ember-1.1"
MUSE_EMBER_MODEL_KEY = f"{OPENROUTER_PREFIX}{MUSE_EMBER_PAID_SLUG}"
DEEPSEEK_V41_FLASH_SLUG = "deepseek/deepseek-v4.1-flash-1214"
DEEPSEEK_V41_FLASH_MODEL_KEY = f"{OPENROUTER_PREFIX}{DEEPSEEK_V41_FLASH_SLUG}"

# Single source of truth for OpenRouter privacy & host locks (fail-closed).
# Bar: no Chinese servers, no training, zero data retention (`zdr: True`, `data_collection: "deny"`).
# Never allow `:free` tiers, unlisted models, or silent host fallbacks.
APPROVED_OPENROUTER_HOSTS: dict[str, str] = {
    MUSE_EMBER_PAID_SLUG: "google-vertex/global",
    DEEPSEEK_V41_FLASH_SLUG: "fireworks/us",
}

# Default zero-data-retention provider pins used ONLY when RAGE_PRIVATE_ONLY is off
# (e.g. personal everyday coding with RAGE Concurrent Routing Cascade).
# RAGE_PRIVATE_ONLY=1 never consults this map and stays fail-closed on APPROVED_OPENROUTER_HOSTS.
DEFAULT_ZDR_PROVIDERS: dict[str, dict[str, Any]] = {
    "deepseek/deepseek-v4.1-flash": {
        "only": ["river", "deepinfra/fp8"],
        "allow_fallbacks": False,
        "zdr": True,
        "data_collection": "deny",
    },
    "mistralai/mistral-5-nano": {"zdr": True, "data_collection": "deny"},
    "mistralai/mistral-5-flash": {"zdr": True, "data_collection": "deny"},
    "anthropic/claude-opus-5.6": {"zdr": True, "data_collection": "deny"},
}


class OpenRouterPolicyError(ValueError):
    """Raised before any network call when an OpenRouter model or host violates the approved privacy lock."""


def private_only() -> bool:
    """On: only the models above, each locked to its private host."""
    return str(os.environ.get("RAGE_PRIVATE_ONLY") or "").strip().lower() in ("1", "true", "yes", "on")


def get_approved_openrouter_provider(model_key: str | None) -> tuple[str, dict[str, Any]]:
    """Return `(slug, provider_block)`. Models on the private list are always locked to their private host.
    Any other OpenRouter model works too when private-only is off, using DEFAULT_ZDR_PROVIDERS when listed."""
    slug = strip_openrouter_prefix(str(model_key or "")).strip()
    host = APPROVED_OPENROUTER_HOSTS.get(slug)
    if host:
        return slug, {"only": [host], "allow_fallbacks": False, "data_collection": "deny", "zdr": True}
    if private_only():
        approved = ", ".join(f"{m} -> {h}" for m, h in APPROVED_OPENROUTER_HOSTS.items())
        raise OpenRouterPolicyError(
            f"Blocked unapproved OpenRouter model `{slug or model_key}` (private-only is on). Approved models/hosts only: {approved}."
        )
    if not re.fullmatch(r"[\w.-]+/[\w.:-]+", slug):
        raise OpenRouterPolicyError(f"`{slug or model_key}` is not an OpenRouter model name. It should look like maker/model.")
    return slug, dict(DEFAULT_ZDR_PROVIDERS.get(slug, {}))


_MODEL_SIZES: dict[str, tuple[int, int]] = {MUSE_EMBER_PAID_SLUG: (1_048_576, 943_718)}


async def model_size(slug: str) -> tuple[int, int]:
    """(context tokens, longest reply) for a model, from OpenRouter's public list. A careful guess if the list can't be read."""
    if slug not in _MODEL_SIZES:
        try:
            async with httpx.AsyncClient(timeout=15) as c:
                for m in (await c.get(f"{OPENROUTER_BASE_URL}/models")).json()["data"]:
                    ctx = int((m.get("top_provider") or {}).get("context_length") or m.get("context_length") or 128_000)
                    _MODEL_SIZES.setdefault(m["id"], (ctx, int((m.get("top_provider") or {}).get("max_completion_tokens") or ctx)))
        except Exception:
            return 128_000, 32_000
    return _MODEL_SIZES.get(slug, (128_000, 32_000))


# Per-model cloud capability & parameter profiles (prevents 400s like Mistral's locked top_p).
MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "mistralai/mistral-5": {
        "drop_params": (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repeat_penalty",
            "chat_template_kwargs",
            "max_completion_tokens",
        ),
        "effort_map": {
            "off": "none",
            "none": "none",
            "minimal": "low",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh",
        },
        "default_effort": "medium",
        "max_tokens": 65536,
        "compact_chars": 450000,
        "supports_vision": True,
        "fallback_slug": None,
        "provider": {"zdr": True, "data_collection": "deny"},
    },
    "meta/muse-ember": {
        "drop_params": (
            "min_p",
            "repeat_penalty",
            "chat_template_kwargs",
            "max_completion_tokens",
        ),
        "effort_map": {
            "off": "minimal",
            "none": "minimal",
            "minimal": "minimal",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh",
            "max": "max",
        },
        "default_effort": "high",
        "max_tokens": 943718,
        "context_length": 1048576,
        "compact_chars": 450000,
        "supports_vision": True,
        "fallback_slug": None,
    },
    "openai/gpt-6-luna": {
        "drop_params": (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repeat_penalty",
            "chat_template_kwargs",
            "max_completion_tokens",
        ),
        "effort_map": {
            "off": "none",
            "none": "none",
            "minimal": "minimal",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh",
        },
        "default_effort": "medium",
        "max_tokens": 65536,
        "compact_chars": 450000,
        "supports_vision": True,
        "fallback_slug": None,
    },
    "deepseek/deepseek-v4.1-flash": {
        "drop_params": (
            "min_p",
            "repeat_penalty",
            "chat_template_kwargs",
            "max_completion_tokens",
        ),
        "effort_map": {
            "off": "none",
            "none": "none",
            "minimal": "low",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "high",
            "max": "high",
        },
        "default_effort": "high",
        "max_tokens": 943718,
        "context_length": 1048576,
        "compact_chars": 450000,
        "supports_vision": True,
        "fallback_slug": None,
    },
}
MODEL_PROFILES.setdefault("mistralai/mistral-5-flash", MODEL_PROFILES["mistralai/mistral-5"])

DEFAULT_OPENROUTER_PROFILE: dict[str, Any] = {
    "drop_params": (
        "min_p",
        "repeat_penalty",
        "chat_template_kwargs",
        "max_completion_tokens",
    ),
    "effort_map": {
        "off": "none",
        "none": "none",
        "minimal": "minimal",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
    },
    "default_effort": "high",
    "max_tokens": 65536,
    "compact_chars": 450000,
    "supports_vision": False,
    "fallback_slug": None,
}

# Deterministic routing cues for `openrouter:auto` (two models: Muse Ember 1.1 and DeepSeek V4.1 Flash 1214).
_BROWSER_SAAS_RE = re.compile(
    r"(\b(playwright|browser|e2e|ui\s*qa|qa\s*audit|visual\s*(check|audit|qa|verify)|screenshot|"
    r"saas|web\s*app\s*(test|qa|audit|walkthrough)|click\s+through|portal\s+ui|live\s+browser|"
    r"dom\s+audit|chrome\s*devtools|headless\s+chromium|interactive\s+ui)\b|"
    r"https?://(127\.0\.0\.1|localhost):\d+)",
    re.IGNORECASE,
)
_DOCS_BRIEFCASE_RE = re.compile(
    r"(\.(pdf|docx|xlsx|xls|pptx)\b|"
    r"\b(pdf|10-k|10-q|sec\s+filing|earnings\s+(report|release)|annual\s+report|"
    r"contract\s+review|compliance|policy\s+doc|rfp|sop\b|briefcase|executive\s+summary|"
    r"financial\s+model|dcf|valuation|memo|spreadsheet|due\s+diligence|knowledge\s+work)\b)",
    re.IGNORECASE,
)
_REVIEWER_RE = re.compile(
    r"\b(adversarial\s+(prosecutor|fix-breaker|review|audit)|fix-breaker|second\s+opinion|"
    r"code\s+review|pr\s+review|review\s+(this|the)\s+(diff|pr|commit|branch|changes)|"
    r"audit\s+(this|the)\s+(diff|pr|commit|branch|changes)|shippable|independent\s+qa)\b",
    re.IGNORECASE,
)


def is_openrouter_model(model_key: str | None) -> bool:
    return str(model_key or "").startswith(OPENROUTER_PREFIX)


def strip_openrouter_prefix(model_key: str) -> str:
    s = str(model_key or "")
    return s[len(OPENROUTER_PREFIX):] if s.startswith(OPENROUTER_PREFIX) else s


def get_model_profile(model_key: str | None) -> dict[str, Any]:
    """Return the OpenRouter profile for `model_key` (prefix match, falling back to default)."""
    slug = strip_openrouter_prefix(str(model_key or "")).lower()
    for prefix, prof in MODEL_PROFILES.items():
        if slug.startswith(prefix):
            return prof
    return DEFAULT_OPENROUTER_PROFILE


_CODING_EDIT_CUE_RE = re.compile(
    r"\b(fix|implement|refactor|build|create|add\s+a\s+|update\s+the\s+code|edit\s+the|patch|write\s+(a\s+)?(function|helper|test|component|endpoint)|server\.mjs|app\.js|\.tsx?\b|\.py\b)\b",
    re.IGNORECASE,
)


def resolve_cloud_model(
    model_key: str,
    prompt: str,
    *,
    packet_route: dict[str, Any] | None = None,
    policy_mode: str = "workspace_write",
) -> tuple[str, str]:
    """Resolve `openrouter:auto` to Muse Ember 1.1 (coding, terminal, docs/PDF, fix-then-check-in-browser)
    or DeepSeek V4.1 Flash 1214 (read-only browser QA, code review). Either can call the other via ask_peer.
    """
    mk = str(model_key or "").strip()
    if mk not in (OPENROUTER_AUTO_KEY, "auto:cloud"):
        return mk, "explicit"

    top_id = str((((packet_route or {}).get("top_matches") or [{}])[0]).get("id") or "")

    # PDF / Office documents: Ember scores higher than DeepSeek on GDP.pdf (43.8% vs 35.0% at high effort, Dec 2026)
    if _DOCS_BRIEFCASE_RE.search(prompt) or top_id.startswith("economics-and-finance/"):
        return MUSE_EMBER_MODEL_KEY, "auto:docs_briefcase_pdf -> muse-ember-1.1"

    # Browser QA goes to DeepSeek (LiveBench browser use 70.8 vs 63.7 for Ember); "fix code + test in browser" stays with
    # Ember, which can call `ask_peer(peer='deepseek', mode='qa_readonly')` for an independent browser check.
    if _BROWSER_SAAS_RE.search(prompt) or top_id == "engineering/software/browser-e2e-and-ui-verification":
        if policy_mode in ("workspace_write", "autonomous") and _CODING_EDIT_CUE_RE.search(prompt):
            return MUSE_EMBER_MODEL_KEY, "auto:mixed_code_and_browser -> muse-ember-1.1 (peer: deepseek)"
        return DEEPSEEK_V41_FLASH_MODEL_KEY, "auto:saas_browser_qa -> deepseek-v4.1-flash-1214"

    # Pure-text adversarial code/PR reviews go to DeepSeek V4.1 Flash 1214 (5/5 in ~40s)
    if policy_mode == "qa_readonly" or _REVIEWER_RE.search(prompt):
        return DEEPSEEK_V41_FLASH_MODEL_KEY, "auto:adversarial_code_reviewer -> deepseek-v4.1-flash-1214"

    return MUSE_EMBER_MODEL_KEY, "auto:coding_terminal -> muse-ember-1.1"


TOOL_CALL_WRAPPER_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


@dataclass
class SessionProxyState:
    profile: TuningProfile = field(default_factory=TuningProfile)
    loaded_context_length: int = 32768
    workspace: str = ""
    # Latest-request fields (kept for backwards compatibility)
    last_tokens_per_sec: float = 0.0
    last_prompt_tokens: int = 0
    last_completion_tokens: int = 0
    last_elapsed_sec: float = 0.0
    last_cost_usd: float = 0.0
    last_resolved_model: str = ""
    total_requests: int = 0
    # Turn-cumulative telemetry fields (accurate across multi-round tool loops)
    turn_rounds: int = 0
    turn_prompt_tokens: int = 0
    turn_cached_tokens: int = 0
    turn_completion_tokens: int = 0
    turn_reasoning_tokens: int = 0
    turn_cost_usd: float = 0.0
    turn_llm_sec: float = 0.0
    turn_ttft_secs: list[float] = field(default_factory=list)

    def reset_turn(self) -> None:
        self.turn_rounds = 0
        self.turn_prompt_tokens = 0
        self.turn_cached_tokens = 0
        self.turn_completion_tokens = 0
        self.turn_reasoning_tokens = 0
        self.turn_cost_usd = 0.0
        self.turn_llm_sec = 0.0
        self.turn_ttft_secs = []
        self.last_tokens_per_sec = 0.0
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_elapsed_sec = 0.0
        self.last_cost_usd = 0.0
        self.last_resolved_model = ""

    def record_usage(
        self,
        *,
        usage: dict[str, Any] | None,
        elapsed: float,
        resolved_model: str = "",
        fallback_completion_chunks: int = 0,
    ) -> None:
        el = max(elapsed, 0.001)
        self.last_elapsed_sec = round(el, 2)
        self.turn_llm_sec += el
        if resolved_model:
            self.last_resolved_model = resolved_model
        if isinstance(usage, dict):
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            reas = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            self.last_prompt_tokens = pt
            self.last_completion_tokens = ct
            self.turn_prompt_tokens += pt
            self.turn_cached_tokens += cached
            self.turn_completion_tokens += ct
            self.turn_reasoning_tokens += reas
            if usage.get("cost") is not None:
                try:
                    c = float(usage["cost"])
                    self.last_cost_usd = c
                    self.turn_cost_usd += c
                except Exception:
                    pass
            if ct > 0:
                self.last_tokens_per_sec = round(ct / el, 1)
        elif fallback_completion_chunks > 0 and self.last_completion_tokens == 0:
            self.last_completion_tokens = fallback_completion_chunks
            self.turn_completion_tokens += fallback_completion_chunks
            self.last_tokens_per_sec = round(fallback_completion_chunks / el, 1)

    def turn_telemetry_dict(self) -> dict[str, Any]:
        avg_tps = (
            round(self.turn_completion_tokens / self.turn_llm_sec, 1)
            if self.turn_llm_sec > 0 and self.turn_completion_tokens > 0
            else self.last_tokens_per_sec
        )
        cache_pct = (
            round(100.0 * self.turn_cached_tokens / self.turn_prompt_tokens, 1)
            if self.turn_prompt_tokens > 0
            else 0.0
        )
        avg_ttft = (
            round(sum(self.turn_ttft_secs) / len(self.turn_ttft_secs), 2)
            if self.turn_ttft_secs
            else 0.0
        )
        return {
            "tokens_per_sec": avg_tps,
            "last_tokens_per_sec": self.last_tokens_per_sec,
            "rounds": self.turn_rounds,
            "prompt_tokens": self.turn_prompt_tokens or self.last_prompt_tokens,
            "cached_tokens": self.turn_cached_tokens,
            "cache_hit_pct": cache_pct,
            "completion_tokens": self.turn_completion_tokens or self.last_completion_tokens,
            "reasoning_tokens": self.turn_reasoning_tokens,
            "elapsed_sec": round(self.turn_llm_sec, 2) if self.turn_llm_sec > 0 else self.last_elapsed_sec,
            "avg_ttft_sec": avg_ttft,
            "cost_usd": round(self.turn_cost_usd, 6),
            "resolved_model": self.last_resolved_model,
        }


_SESSION_PROXIES: dict[str, SessionProxyState] = {}


def set_session_profile(
    session_id: str,
    profile: TuningProfile,
    loaded_context_length: int | None = None,
    workspace: str | None = None,
) -> SessionProxyState:
    state = _SESSION_PROXIES.setdefault(session_id, SessionProxyState())
    state.profile = profile
    if loaded_context_length:
        state.loaded_context_length = loaded_context_length
    if workspace is not None:
        state.workspace = workspace
    return state


def get_session_proxy_state(session_id: str) -> SessionProxyState:
    return _SESSION_PROXIES.setdefault(session_id, SessionProxyState())


def reset_turn_stats(session_id: str) -> SessionProxyState:
    state = _SESSION_PROXIES.setdefault(session_id, SessionProxyState())
    state.reset_turn()
    return state


def _map_qwen_reasoning_effort(model_name: str, thinking_level: str) -> tuple[str, bool]:
    """Map our unified thinking_level to LM Studio's OpenAI `reasoning_effort` enum."""
    if thinking_level == "off":
        return "none", False
    if thinking_level in ("minimal", "low", "medium", "high", "xhigh"):
        return thinking_level, True
    return "low", True


def _apply_tuning_to_payload(
    payload: dict[str, Any],
    profile: TuningProfile,
    loaded_ctx: int,
) -> dict[str, Any]:
    """Inject super-user sampling & LM Studio-compatible thinking settings."""
    tuned = dict(payload)
    model_name = str(tuned.get("model") or "")
    tuned["temperature"] = profile.temperature
    tuned["top_p"] = profile.top_p
    tuned["top_k"] = profile.top_k
    tuned["min_p"] = profile.min_p
    tuned["repeat_penalty"] = profile.repeat_penalty
    if profile.presence_penalty:
        tuned["presence_penalty"] = profile.presence_penalty

    safe_max = max(1024, min(profile.max_tokens, max(loaded_ctx - 2048, 4096)))
    tuned.pop("max_completion_tokens", None)
    tuned["max_tokens"] = safe_max

    explicit_effort = str(tuned.get("reasoning_effort") or "").strip().lower()
    if explicit_effort == "none":
        tuned.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
        return tuned
    if explicit_effort in ("minimal", "low", "medium", "high", "xhigh"):
        return tuned

    level = profile.thinking_level
    if "qwen4" in model_name.lower() and loaded_ctx <= 12288 and level == "medium":
        level = "low"

    effort, enable_thinking = _map_qwen_reasoning_effort(model_name, level)
    tuned["reasoning_effort"] = effort
    if not enable_thinking:
        tuned.setdefault("chat_template_kwargs", {})["enable_thinking"] = False

    return tuned


def build_openrouter_payload(
    payload: dict[str, Any],
    profile: TuningProfile,
    is_stream: bool,
) -> dict[str, Any]:
    """Translate V3 Harness chat payload into a fail-closed, host-locked OpenRouter API request.

    Enforces `APPROVED_OPENROUTER_HOSTS`: only approved models on their approved ZDR host are permitted.
    `:free` models, unlisted models, multi-model `models` fallbacks, and caller-supplied weaker `provider`
    blocks are all rejected or overwritten before any network request is made.
    """
    tuned = dict(payload)
    raw_model = str(tuned.get("model") or "")
    slug, provider_lock = get_approved_openrouter_provider(raw_model)
    mprof = get_model_profile(slug)

    tuned["model"] = slug
    tuned.pop("models", None)

    drop_set = set(mprof.get("drop_params") or ())
    for k in drop_set:
        tuned.pop(k, None)

    if "temperature" not in drop_set:
        tuned["temperature"] = tuned.get("temperature", profile.temperature)
    if "top_p" not in drop_set:
        tuned["top_p"] = tuned.get("top_p", profile.top_p)

    max_cap = int(mprof.get("max_tokens") or 65536)
    req_max = int(tuned.get("max_tokens") or profile.max_tokens or 32768)
    tuned["max_tokens"] = max(1, min(req_max, max_cap))

    explicit_effort = str(tuned.pop("reasoning_effort", "") or "").strip().lower()
    raw_effort = explicit_effort or str(profile.thinking_level or mprof.get("default_effort") or "high").strip().lower()
    mapped = (mprof.get("effort_map") or {}).get(raw_effort, raw_effort)
    if mapped in ("none", "off"):
        tuned["reasoning"] = {"enabled": False}
    else:
        if mapped not in ("minimal", "low", "medium", "high", "xhigh", "max"):
            mapped = str(mprof.get("default_effort") or "high")
        tuned["reasoning"] = {"effort": mapped}

    # Unconditionally lock provider routing (never let a caller weaken or override it)
    tuned.pop("provider", None)
    if provider_lock:
        tuned["provider"] = dict(provider_lock)
    tuned["usage"] = {"include": True}
    if is_stream:
        tuned.setdefault("stream_options", {})["include_usage"] = True
    return tuned


# Backwards-compatible alias
_build_openrouter_payload = build_openrouter_payload


def _coerce_param_value(raw: str) -> Any:
    """Coerce XML parameter text into JSON types when appropriate (bool/int/list/dict)."""
    s = raw.strip()
    if s in ("true", "false", "null"):
        try:
            return json.loads(s)
        except Exception:
            return s
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            return s
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except Exception:
            return s
    return raw.strip("\n")


def _parse_single_tool_call_body(body: str) -> list[dict[str, Any]]:
    """Parse either Qwen 4 XML `<function=...>` format or legacy JSON format."""
    results: list[dict[str, Any]] = []

    func_matches = list(XML_FUNC_RE.finditer(body))
    if func_matches:
        for fm in func_matches:
            name = fm.group(1).strip()
            inner = fm.group(2)
            args: dict[str, Any] = {}
            for pm in XML_PARAM_RE.finditer(inner):
                pname = pm.group(1).strip()
                pval = _coerce_param_value(pm.group(2))
                args[pname] = pval
            if name:
                results.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                )
        return results

    try:
        parsed = json.loads(body.strip())
        if isinstance(parsed, dict) and parsed.get("name"):
            arguments = parsed.get("arguments", {})
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments)
            results.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": parsed["name"], "arguments": arguments},
                }
            )
    except json.JSONDecodeError:
        pass
    return results


def extract_qwen_tool_calls(content: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract all `<tool_call>...</tool_call>` blocks (XML or JSON) into OpenAI tool_calls."""
    matches = list(TOOL_CALL_WRAPPER_RE.finditer(content))
    if not matches:
        if "<function=" in content and "</function>" in content:
            extracted = _parse_single_tool_call_body(content)
            if extracted:
                cleaned = XML_FUNC_RE.sub("", content).strip()
                return cleaned, extracted
        return content, []

    tool_calls: list[dict[str, Any]] = []
    for match in matches:
        tool_calls.extend(_parse_single_tool_call_body(match.group(1)))

    cleaned = TOOL_CALL_WRAPPER_RE.sub("", content).strip()
    return cleaned, tool_calls


def _repair_workspace_paths(tool_calls: list[dict[str, Any]], workspace: str) -> list[dict[str, Any]]:
    """Restore trailing spaces in workspace folder names (e.g. `My App `) if stripped by the model."""
    if not workspace or workspace == workspace.rstrip():
        return tool_calls
    stripped = workspace.rstrip()
    for tc in tool_calls:
        fn = tc.get("function")
        if not isinstance(fn, dict):
            continue
        raw_args = fn.get("arguments")
        if not isinstance(raw_args, str) or stripped not in raw_args:
            continue
        try:
            parsed = json.loads(raw_args)
        except Exception:
            continue
        changed = False
        if isinstance(parsed, dict):
            for k, v in list(parsed.items()):
                if isinstance(v, str) and v.startswith(stripped) and not v.startswith(workspace):
                    rest = v[len(stripped):]
                    if rest == "" or rest.startswith("/"):
                        parsed[k] = workspace + rest
                        changed = True
        if changed:
            fn["arguments"] = json.dumps(parsed)
    return tool_calls


def _normalize_non_streaming_response(data: dict[str, Any], workspace: str = "") -> dict[str, Any]:
    """Normalize `<tool_call>` blocks and repair trailing-space workspace paths."""
    choices = data.get("choices") or []
    for choice in choices:
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue
        content = msg.get("content") or ""
        if content and not msg.get("tool_calls"):
            cleaned, extracted = extract_qwen_tool_calls(content)
            if extracted:
                msg["content"] = cleaned or None
                msg["tool_calls"] = _repair_workspace_paths(extracted, workspace)
                choice["finish_reason"] = "tool_calls"
        elif msg.get("tool_calls"):
            msg["tool_calls"] = _repair_workspace_paths(msg["tool_calls"], workspace)
    return data


def create_proxy_router() -> APIRouter:
    router = APIRouter()

    @router.get("/lmstudio-proxy/{session_id}/v1/models")
    async def proxy_models(session_id: str) -> Response:
        async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
            upstream = await client.get(f"{LMSTUDIO_BASE_URL}/v1/models")
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
            )

    @router.post("/lmstudio-proxy/{session_id}/v1/chat/completions")
    async def proxy_chat_completions(session_id: str, request: Request) -> Response:
        state = get_session_proxy_state(session_id)
        raw_body = await request.json()
        use_openrouter = is_openrouter_model(raw_body.get("model"))
        is_stream = bool(raw_body.get("stream", False))
        has_tools = bool(raw_body.get("tools"))
        t0 = time.perf_counter()
        state.total_requests += 1
        state.turn_rounds += 1
        state.last_completion_tokens = 0
        state.last_prompt_tokens = 0
        state.last_tokens_per_sec = 0.0
        state.last_elapsed_sec = 0.0
        state.last_cost_usd = 0.0

        # Split streaming idle timeouts: generous enough for long deep-thinking pauses,
        # while still catching genuinely dead sockets (read timeout is per-chunk idle, not total wall time).
        no_read_timeout = request.headers.get("x-rage-no-read-timeout", "").strip().lower() in ("1", "true", "yes")
        if no_read_timeout:
            req_timeout = httpx.Timeout(connect=15.0, read=None, write=60.0, pool=15.0)
        else:
            req_timeout = (
                httpx.Timeout(connect=12.0, read=180.0, write=30.0, pool=15.0)
                if use_openrouter
                else httpx.Timeout(connect=12.0, read=300.0, write=30.0, pool=15.0)
            )

        if use_openrouter:
            or_key = get_openrouter_api_key()
            if not or_key:
                err_msg = "No OpenRouter key yet. Run `rage --set-key`, or set OPENROUTER_API_KEY."
                if is_stream:
                    async def _no_key_stream() -> AsyncIterator[bytes]:
                        yield f"data: {json.dumps({'error': {'status': 401, 'message': err_msg}})}\n\n".encode("utf-8")
                        yield b"data: [DONE]\n\n"
                    return StreamingResponse(_no_key_stream(), media_type="text/event-stream")
                return Response(content=json.dumps({"error": {"message": err_msg}}), status_code=401, media_type="application/json")
            upstream_url = f"{OPENROUTER_BASE_URL}/chat/completions"
            upstream_headers = {
                "Authorization": f"Bearer {or_key}",
                "X-Title": "RAGE Code",
                "Content-Type": "application/json",
            }
            try:
                tuned_body = build_openrouter_payload(raw_body, state.profile, is_stream)
            except OpenRouterPolicyError as pol_exc:
                err_msg = str(pol_exc)
                if is_stream:
                    async def _policy_err_stream() -> AsyncIterator[bytes]:
                        yield f"data: {json.dumps({'error': {'status': 403, 'message': err_msg}})}\n\n".encode("utf-8")
                        yield b"data: [DONE]\n\n"
                    return StreamingResponse(_policy_err_stream(), media_type="text/event-stream")
                return Response(content=json.dumps({"error": {"message": err_msg}}), status_code=403, media_type="application/json")
            trust_env_flag = True
        else:
            upstream_url = f"{LMSTUDIO_BASE_URL}/v1/chat/completions"
            upstream_headers = {}
            tuned_body = _apply_tuning_to_payload(
                raw_body, state.profile, state.loaded_context_length
            )
            if is_stream:
                tuned_body.setdefault("stream_options", {})["include_usage"] = True
            trust_env_flag = False

        if not is_stream:
            async with httpx.AsyncClient(timeout=req_timeout, trust_env=trust_env_flag) as client:
                upstream = None
                for _conn_try in range(4):
                    try:
                        upstream = await client.post(
                            upstream_url,
                            headers=upstream_headers,
                            json=tuned_body,
                        )
                        if use_openrouter and (upstream.status_code >= 500 or upstream.status_code in (408, 429)) and _conn_try < 3:
                            ra = upstream.headers.get("retry-after")
                            delay = min(float(ra), 15.0) if (ra and ra.replace(".", "", 1).isdigit()) else (2.0 * (2**_conn_try) + random.uniform(0.2, 1.0))
                            await asyncio.sleep(delay)
                            continue
                        break
                    except (httpx.ConnectTimeout, httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError) as exc:
                        if _conn_try < 2:
                            await asyncio.sleep(1.5 * (_conn_try + 1))
                            continue
                        return Response(content=json.dumps({"error": {"message": f"{type(exc).__name__}: {exc}"}}), status_code=502, media_type="application/json")
                assert upstream is not None
            elapsed = max(time.perf_counter() - t0, 0.001)
            if upstream.status_code == 200:
                data = upstream.json()
                if has_tools:
                    data = _normalize_non_streaming_response(data, state.workspace)
                state.record_usage(
                    usage=data.get("usage"),
                    elapsed=elapsed,
                    resolved_model=str(data.get("model") or tuned_body.get("model") or ""),
                )
                return Response(
                    content=json.dumps(data),
                    status_code=200,
                    media_type="application/json",
                )
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
            )

        # Streaming SSE passthrough with Qwen XML/JSON adapter + profile fallback + cumulative telemetry
        async def stream_generator() -> AsyncIterator[bytes]:
            buffer_content = ""
            saw_native_tool_calls = False
            holding_tool_call = False
            saw_first_token = False
            recorded_usage = False
            completion_chunks = 0
            last_chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            last_model = str(tuned_body.get("model", ""))

            attempts = [tuned_body]

            async with httpx.AsyncClient(timeout=req_timeout, trust_env=trust_env_flag) as client:
                for attempt_idx, req_payload in enumerate(attempts):
                    # Backoff retry on pre-send network failures & transient 429/502/503 (zero double-billing risk)
                    stream_ctx = None
                    upstream = None
                    last_conn_err: Exception | None = None
                    rate_retries = 0
                    while True:
                        for _conn_try in range(3):
                            try:
                                stream_ctx = client.stream(
                                    "POST",
                                    upstream_url,
                                    headers=upstream_headers,
                                    json=req_payload,
                                )
                                upstream = await stream_ctx.__aenter__()
                                last_conn_err = None
                                break
                            except (httpx.ConnectTimeout, httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError) as c_exc:
                                last_conn_err = c_exc
                                stream_ctx = None
                                upstream = None
                                if _conn_try < 2:
                                    await asyncio.sleep(1.5 * (_conn_try + 1))
                                    continue
                        if last_conn_err is None and stream_ctx is not None and upstream is not None:
                            if (
                                use_openrouter
                                and (upstream.status_code >= 500 or upstream.status_code in (408, 429))
                                and attempt_idx + 1 >= len(attempts)
                                and rate_retries < 3
                            ):
                                ra = upstream.headers.get("retry-after")
                                await upstream.aread()
                                await stream_ctx.__aexit__(None, None, None)
                                stream_ctx = None
                                upstream = None
                                delay = min(float(ra), 15.0) if (ra and ra.replace(".", "", 1).isdigit()) else (2.0 * (2**rate_retries) + random.uniform(0.3, 1.2))
                                rate_retries += 1
                                await asyncio.sleep(delay)
                                continue
                        break
                    if last_conn_err is not None or stream_ctx is None or upstream is None:
                        if attempt_idx + 1 < len(attempts):
                            continue
                        err_event = {
                            "error": {
                                "status": 504,
                                "message": f"Upstream connect failed ({type(last_conn_err).__name__}): {last_conn_err}",
                            }
                        }
                        yield f"data: {json.dumps(err_event)}\n\n".encode("utf-8")
                        yield b"data: [DONE]\n\n"
                        return
                    try:
                        if upstream.status_code != 200:
                            err_body = (await upstream.aread()).decode("utf-8", errors="replace")
                            err_lower = err_body.lower()
                            is_reasoning_replay = (
                                upstream.status_code == 400
                                and ("invalid_reasoning_replay" in err_lower or "encrypted reasoning" in err_lower)
                            )
                            if (
                                attempt_idx + 1 < len(attempts)
                                and (upstream.status_code >= 500 or upstream.status_code in (402, 408, 429) or is_reasoning_replay)
                            ):
                                continue
                            err_event = {
                                "error": {
                                    "status": upstream.status_code,
                                    "message": err_body[:1500],
                                }
                            }
                            yield f"data: {json.dumps(err_event)}\n\n".encode("utf-8")
                            yield b"data: [DONE]\n\n"
                            return

                        async for line in upstream.aiter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            payload_str = line[5:].strip()
                            if payload_str == "[DONE]":
                                break

                            try:
                                chunk = json.loads(payload_str)
                            except json.JSONDecodeError:
                                yield f"{line}\n\n".encode("utf-8")
                                continue

                            if isinstance(chunk, dict) and chunk.get("error"):
                                yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                                yield b"data: [DONE]\n\n"
                                return

                            last_chunk_id = chunk.get("id") or last_chunk_id
                            last_model = str(chunk.get("model") or last_model)
                            usage = chunk.get("usage")
                            if isinstance(usage, dict):
                                recorded_usage = True
                                state.record_usage(
                                    usage=usage,
                                    elapsed=time.perf_counter() - t0,
                                    resolved_model=last_model,
                                )

                            choices = chunk.get("choices") or []
                            suppress_chunk = False
                            if choices:
                                delta = choices[0].get("delta") or {}
                                if not saw_first_token and (
                                    delta.get("content")
                                    or delta.get("reasoning_content")
                                    or delta.get("reasoning")
                                    or delta.get("tool_calls")
                                ):
                                    saw_first_token = True
                                    state.turn_ttft_secs.append(time.perf_counter() - t0)
                                if delta.get("tool_calls"):
                                    saw_native_tool_calls = True
                                if delta.get("reasoning_content") or delta.get("reasoning"):
                                    completion_chunks += 1
                                piece = delta.get("content") or ""
                                if piece:
                                    completion_chunks += 1
                                    buffer_content += piece
                                    if has_tools and not saw_native_tool_calls and not use_openrouter:
                                        if (
                                            holding_tool_call
                                            or "<tool_call" in buffer_content
                                            or "<function=" in buffer_content
                                        ):
                                            holding_tool_call = True
                                            suppress_chunk = True
                                if holding_tool_call and choices[0].get("finish_reason") == "stop":
                                    suppress_chunk = True

                            if not suppress_chunk:
                                yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")

                        # Flush held XML tool calls & fallback usage on BOTH `[DONE]` and clean upstream EOF
                        if has_tools and holding_tool_call and not saw_native_tool_calls:
                            _, extracted = extract_qwen_tool_calls(buffer_content)
                            extracted = _repair_workspace_paths(extracted, state.workspace)
                            if extracted:
                                tc_chunk = {
                                    "id": last_chunk_id,
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": last_model,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {
                                                "tool_calls": [
                                                    {
                                                        "index": idx,
                                                        "id": tc["id"],
                                                        "type": "function",
                                                        "function": tc["function"],
                                                    }
                                                    for idx, tc in enumerate(extracted)
                                                ]
                                            },
                                            "finish_reason": "tool_calls",
                                        }
                                    ],
                                }
                                yield f"data: {json.dumps(tc_chunk)}\n\n".encode("utf-8")
                        if not recorded_usage:
                            state.record_usage(
                                usage=None,
                                elapsed=time.perf_counter() - t0,
                                resolved_model=last_model,
                                fallback_completion_chunks=completion_chunks,
                            )
                        yield b"data: [DONE]\n\n"
                        return
                    finally:
                        await stream_ctx.__aexit__(None, None, None)

        return StreamingResponse(stream_generator(), media_type="text/event-stream")

    return router
