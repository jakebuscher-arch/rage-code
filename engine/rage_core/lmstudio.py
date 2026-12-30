"""LM Studio CLI and HTTP API controller for RAGE Code."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from dataclasses import asdict, dataclass
from typing import Any

import httpx

LMSTUDIO_BASE_URL = os.environ.get("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234")
DEFAULT_MODEL_KEY = "qwen/qwen4-35b-a3b"
MULTITASKING_FALLBACK_MODEL = "qwen/qwen3.8-27b"


def find_lms_binary() -> str:
    """Locate the LM Studio CLI (`lms`) binary."""
    env_bin = os.environ.get("LMS_BIN")
    if env_bin and os.path.exists(env_bin):
        return env_bin
    for candidate in (
        shutil.which("lms"),
        os.path.expanduser("~/.lmstudio/bin/lms"),
        "/usr/local/bin/lms",
        "/opt/homebrew/bin/lms",
    ):
        if candidate and os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "LM Studio CLI (`lms`) not found. Install LM Studio or set LMS_BIN."
    )


@dataclass
class LocalModelInfo:
    model_key: str
    display_name: str
    params: str
    architecture: str
    size_gb: float
    quantization: str
    max_context_length: int
    vision: bool
    trained_for_tool_use: bool
    loaded: bool = False
    loaded_context_length: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def _run_lms(*args: str, timeout: float = 180.0) -> tuple[int, str, str]:
    lms = find_lms_binary()
    proc = await asyncio.create_subprocess_exec(
        lms,
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        return 124, "", f"lms {' '.join(args)} timed out after {timeout}s"
    return (
        proc.returncode or 0,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


async def is_server_running() -> bool:
    """Return True if LM Studio's OpenAI-compatible HTTP server is reachable."""
    try:
        async with httpx.AsyncClient(timeout=2.5, trust_env=False) as client:
            resp = await client.get(f"{LMSTUDIO_BASE_URL}/v1/models")
            return resp.status_code == 200
    except Exception:
        return False


async def ensure_server_running() -> dict[str, Any]:
    """Start LM Studio's local server if it is not already running."""
    if await is_server_running():
        return {"ok": True, "already_running": True, "base_url": LMSTUDIO_BASE_URL}

    code, out, err = await _run_lms("server", "start", timeout=30.0)
    if code == 0 and await is_server_running():
        return {
            "ok": True,
            "already_running": False,
            "base_url": LMSTUDIO_BASE_URL,
            "message": out.strip() or "LM Studio server started.",
        }
    return {
        "ok": False,
        "error": (err or out or "Failed to start LM Studio server.").strip(),
    }


async def get_loaded_models() -> dict[str, dict[str, Any]]:
    """Return a mapping of actively loaded model keys to metadata."""
    loaded: dict[str, dict[str, Any]] = {}

    # Prefer LM Studio's live REST API (/api/v0/models) for exact real-time loaded state
    if await is_server_running():
        try:
            async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
                resp = await client.get(f"{LMSTUDIO_BASE_URL}/api/v0/models")
                if resp.status_code == 200:
                    for item in resp.json().get("data", []):
                        if item.get("state") == "loaded" and item.get("type") != "embeddings":
                            mid = item.get("id")
                            if mid:
                                loaded[mid] = {
                                    "identifier": mid,
                                    "modelKey": mid,
                                    "contextLength": item.get("loaded_context_length") or 0,
                                }
                    if loaded:
                        return loaded
        except Exception:
            pass

    code, out, _ = await _run_lms("ps", "--json", timeout=15.0)
    if code == 0 and out.strip():
        try:
            items = json.loads(out)
            for item in items:
                status = str(item.get("status") or "loaded").lower()
                if status not in ("loaded", "idle", ""):
                    continue
                key = item.get("modelKey") or item.get("identifier") or ""
                if key:
                    loaded[key] = item
                ident = item.get("identifier")
                if ident:
                    loaded[ident] = item
        except json.JSONDecodeError:
            pass

    return loaded


async def list_models() -> list[LocalModelInfo]:
    """List all local LLM models downloaded in LM Studio with live load status."""
    code, out, err = await _run_lms("ls", "--json", timeout=15.0)
    if code != 0:
        raise RuntimeError(f"Failed to list LM Studio models: {err or out}")

    raw_models = json.loads(out)
    loaded_map = await get_loaded_models()

    models: list[LocalModelInfo] = []
    for item in raw_models:
        if item.get("type") != "llm":
            continue
        key = item.get("modelKey") or item.get("indexedModelIdentifier") or ""
        loaded_entry = loaded_map.get(key)
        quant = item.get("quantization") or {}
        quant_name = quant.get("name", "") if isinstance(quant, dict) else str(quant)
        models.append(
            LocalModelInfo(
                model_key=key,
                display_name=item.get("displayName") or key,
                params=item.get("paramsString") or "",
                architecture=item.get("architecture") or "",
                size_gb=round((item.get("sizeBytes") or 0) / (1024**3), 2),
                quantization=quant_name,
                max_context_length=int(item.get("maxContextLength") or 32768),
                vision=bool(item.get("vision", False)),
                trained_for_tool_use=bool(item.get("trainedForToolUse", False)),
                loaded=loaded_entry is not None,
                loaded_context_length=(
                    loaded_entry.get("contextLength") if loaded_entry else None
                ),
            )
        )

    # Sort preferred Qwen 4 35B A3B first, then Qwen 3.8 27B (multitasking fallback), then loaded
    def sort_key(m: LocalModelInfo) -> tuple[int, int, str]:
        if m.model_key == DEFAULT_MODEL_KEY:
            rank = 0
        elif m.model_key == MULTITASKING_FALLBACK_MODEL:
            rank = 1
        else:
            rank = 2
        is_loaded = 0 if m.loaded else 1
        return (rank, is_loaded, m.model_key)

    models.sort(key=sort_key)
    return models


async def resolve_sticky_model(requested_model: str) -> tuple[str, bool]:
    """Resolve `auto` / `smart` model selection with zero mid-session reload penalty.

    If a local LLM is already loaded in LM Studio, stick with it to preserve the
    hot KV cache and avoid a 15-25s reload tax. Otherwise target DEFAULT_MODEL_KEY.
    Returns (resolved_model_key, was_already_loaded).
    """
    if requested_model not in ("auto", "smart", "sticky"):
        loaded = await get_loaded_models()
        return requested_model, requested_model in loaded

    loaded = await get_loaded_models()
    for key in loaded:
        if "embed" not in key.lower():
            return key, True
    return DEFAULT_MODEL_KEY, False


async def load_model(
    model_key: str,
    context_length: int = 32768,
    unload_others: bool = True,
) -> dict[str, Any]:
    """Ensure server is running and load a model in LM Studio."""
    srv = await ensure_server_running()
    if not srv.get("ok"):
        return srv

    loaded = await get_loaded_models()
    if model_key in loaded:
        current_ctx = int(loaded[model_key].get("contextLength") or 0)
        # Keep hot with 0s reload tax ONLY if loaded context satisfies Auto-Tuned's requirement
        if current_ctx >= context_length or (current_ctx >= 16384 and context_length <= current_ctx):
            return {
                "ok": True,
                "already_loaded": True,
                "model_key": model_key,
                "context_length": current_ctx or context_length,
            }
        # Otherwise unload and reload at the exact context length Auto-Tuned requested
        await _run_lms("unload", "--all", timeout=30.0)
    elif unload_others and loaded:
        await _run_lms("unload", "--all", timeout=30.0)

    args = ["load", model_key, "-c", str(context_length), "-y"]
    code, out, err = await _run_lms(*args, timeout=240.0)
    combined = (out + "\n" + err).strip()

    if code == 0 and "Error:" not in combined:
        return {
            "ok": True,
            "already_loaded": False,
            "model_key": model_key,
            "context_length": context_length,
            "message": combined.splitlines()[-1] if combined else "Model loaded.",
        }

    # Detect LM Studio resource guardrail specifically so UI gives one-step guidance
    guardrail_hit = "insufficient system resources" in combined.lower() or "guardrails" in combined.lower()
    hint = None
    if guardrail_hit:
        hint = (
            "LM Studio's Model Loading Guardrails blocked this model because its conservative "
            "memory estimate exceeded the default safety margin. In LM Studio, go to "
            "Settings → Hardware → Model Loading Guardrails and set it to 'Off' (or enable "
            "'Always Allow Load Anyway'), then click Retry. On 48 GB Macs you can also raise "
            "the Metal wired memory ceiling with: sudo sysctl iogpu.wired_limit_mb=40960"
        )

    return {
        "ok": False,
        "model_key": model_key,
        "guardrail_blocked": guardrail_hit,
        "error": combined or f"Failed to load {model_key} (exit {code}).",
        "hint": hint,
    }
