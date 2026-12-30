"""RAGE Code: the working loop. Asks the model what to do next and runs commands in the project folder."""

from __future__ import annotations

import asyncio
import contextvars
import base64
import hashlib
import io
import json
import os
import re
import shlex
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter, deque
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI
from rage_base import AgentCapabilities, AgentContext, BaseAgent, BaseEnvironment

HARNESS_ROOT = Path(__file__).resolve().parent.parent
if (HARNESS_ROOT / "rage_core").is_dir() and str(HARNESS_ROOT) not in sys.path:
    sys.path.insert(0, str(HARNESS_ROOT))


def _get_loaded_commit() -> str:
    """Return short git SHA (with +dirty if modified) for the checkout supplying this module."""
    search_roots = [HARNESS_ROOT]
    env_root = os.environ.get("RAGE_REPO_ROOT")
    if env_root:
        search_roots.append(Path(env_root))
    for root in search_roots:
        if not (root / "rage_core").is_dir():
            continue
        try:
            r = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
            sha = r.stdout.strip() if r.returncode == 0 else ""
            if sha:
                d = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True, timeout=5)
                return sha + ("+dirty" if d.returncode == 0 and d.stdout.strip() else "")
        except Exception:
            pass
    return "unknown"

from rage_core.autotuner import TuningProfile
import rage_switches as RS
from rage_core.container_snapshot import (
    CONTAINER_SNAPSHOT_SCRIPT,
    extract_instruction_roots,
    live_process_state_changed,
)
from rage_core.harbor_mcp_bridge import (
    CONTAINER_MCP_BRIDGE_SCRIPT,
    mcp_tools_to_openai_schemas,
    parse_mcp_call_result,
    serialize_mcp_server_configs,
)
from rage_core.harvest import (
    parse_harvest_suite_score,
    run_disagreement_adjudicator,
    run_t0_blind_test_author,
)
from rage_core.multi_muse import (
    _BACKOFF_DELAYS,
    _RETRYABLE_HTTP_STATUSES,
    SubMuseTelemetry,
    _step_down_effort,
    extract_repro_commands,
    is_retryable_http_status,
    run_divergent_parallel_rescue,
    run_fresh_skeptic_audit,
    run_parallel_dual_skeptic_audit,
    run_requirements_checklist,
    run_single_edge_verifier,
    run_targeted_recheck_audit,
    verify_repro_commands,
)
from rage_core.proxy import (
    MUSE_EMBER_MODEL_KEY,
    create_proxy_router,
    get_approved_openrouter_provider,
    model_size,
    get_model_profile,
    get_session_proxy_state,
    reset_turn_stats,
    set_session_profile,
)
from rage_core.v2_fast_runner import (
    PARALLEL_SAFE_TOOLS,
    V2_WORKSPACE_READ_TOOLS,
    V2_WORKSPACE_WRITE_TOOLS,
    _cap_tool_output,
    _compact_old_tool_messages,
    _format_numbered_lines_bounded,
    _line_clean_head_tail,
    _line_clean_tail,
    _segment_mutates_workspace,
    _shell_command_mutates_tail,
    _strip_heredoc_bodies,
    _ws_edit_file_batch,
)

# Shared host-side proxy.py server (holds OpenRouter key & enforces fail-closed ZDR locks)
_PROXY_LOCK = threading.Lock()
_PROXY_PORT: int | None = None


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _ensure_proxy_server() -> int:
    global _PROXY_PORT
    if _PROXY_PORT is not None:
        return _PROXY_PORT
    with _PROXY_LOCK:
        if _PROXY_PORT is not None:
            return _PROXY_PORT
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        app = FastAPI()
        app.include_router(create_proxy_router())
        cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(cfg)
        threading.Thread(target=server.run, daemon=True, name="rage-proxy").start()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.05)
        _PROXY_PORT = port
        return port


# Ember 1.1 real OpenRouter limits (queried from /api/v1/models)
EMBER_CONTEXT_LIMIT = 1_048_576
EMBER_MAX_COMPLETION_TOKENS = 943_718
CONTEXT_WARN_LEFT = 100_000
CONTEXT_WARN_RESET = 150_000
CONTEXT_LAST_RESORT_THRESHOLD = 8_192
CONTEXT_LAST_RESORT_TARGET = 32_768
OVERSIZED_RESULT_RESERVE = 4_096
_LLM_SLOW_LOG_SEC = 600.0
_MAX_NET_RETRIES: int | None = None
_INFRA_PROBE_INTERVAL_SEC = 12.0
_INFRA_PROBE_MAX_FAILS = 5


_CTX: contextvars.ContextVar[tuple[int, int]] = contextvars.ContextVar("rage_model_size", default=(1_048_576, 943_718))


def _detect_repetition_loop(text: str, *, chunk_len: int = 120, min_repeats: int = 8) -> bool:
    """Return True only when the tail of `text` contains an identical block of length >= chunk_len
    repeated consecutively >= min_repeats times (neural infinite loop; never triggers on real thinking)."""
    if not text or len(text) < chunk_len * min_repeats:
        return False
    tail = text[-(chunk_len * (min_repeats + 6) + 2000):]
    # Check several period lengths covering short-to-medium looping phrases (120..480 chars)
    # plus an exact trailing block check for longer periods up to 600 chars.
    max_p = min(600, len(tail) // min_repeats)
    for step in range(chunk_len, max_p + 1, 10):
        block = tail[-step:]
        if not block.strip():
            continue
        repeats = 1
        pos = len(tail) - step
        while pos - step >= 0 and tail[pos - step:pos] == block:
            repeats += 1
            pos -= step
            if repeats >= min_repeats:
                return True
    # Also catch exact duplicate chunk periods even if not aligned to 10-char step
    probe_size = 64
    probe = tail[-probe_size:]
    if probe.strip():
        idx = tail.rfind(probe, 0, len(tail) - chunk_len)
        if idx != -1:
            period = (len(tail) - probe_size) - idx
            if chunk_len <= period <= max_p:
                block = tail[-period:]
                repeats = 1
                pos = len(tail) - period
                while pos - period >= 0 and tail[pos - period:pos] == block:
                    repeats += 1
                    pos -= period
                    if repeats >= min_repeats:
                        return True
    return False


def _merge_sse_delta_into_acc(acc: dict[str, Any], chunk: dict[str, Any]) -> None:
    """Merge a single OpenAI-compatible SSE chunk into the accumulated completion dict."""
    if chunk.get("model"):
        acc["model"] = chunk["model"]
    if chunk.get("provider"):
        acc["provider"] = chunk["provider"]
    if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
        acc["usage"] = chunk["usage"]
    choices = chunk.get("choices") or []
    if not choices:
        return
    ch = choices[0]
    if ch.get("finish_reason"):
        acc["finish_reason"] = ch["finish_reason"]
    delta = ch.get("delta") or {}
    if delta.get("role"):
        acc["role"] = delta["role"]
    if delta.get("content"):
        acc["content"].append(str(delta["content"]))
    if delta.get("refusal"):
        acc["refusal"].append(str(delta["refusal"]))
    r_txt = delta.get("reasoning")
    if r_txt:
        acc["reasoning"].append(str(r_txt))
    rc_txt = delta.get("reasoning_content")
    if rc_txt:
        acc["reasoning_content"].append(str(rc_txt))
    if isinstance(delta.get("reasoning_details"), list):
        acc["reasoning_details"].extend(delta["reasoning_details"])
    for tc in (delta.get("tool_calls") or []):
        if not isinstance(tc, dict):
            continue
        idx = int(tc.get("index") or 0)
        slot = acc["tool_calls"].setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
        if tc.get("id"):
            slot["id"] = tc["id"]
        if tc.get("type"):
            slot["type"] = tc["type"]
        fn = tc.get("function") or {}
        if fn.get("name"):
            slot["function"]["name"] += str(fn["name"])
        if fn.get("arguments"):
            slot["function"]["arguments"] += str(fn["arguments"])


def _finalize_sse_acc(acc: dict[str, Any]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": acc.get("role") or "assistant"}
    content_s = "".join(acc["content"])
    msg["content"] = content_s if content_s else None
    refusal_s = "".join(acc["refusal"])
    if refusal_s:
        msg["refusal"] = refusal_s
    reas_s = "".join(acc["reasoning"])
    rc_s = "".join(acc["reasoning_content"])
    if reas_s:
        msg["reasoning"] = reas_s
    elif rc_s:
        msg["reasoning_content"] = rc_s
    if acc["reasoning_details"]:
        msg["reasoning_details"] = acc["reasoning_details"]
    if acc["tool_calls"]:
        msg["tool_calls"] = [acc["tool_calls"][k] for k in sorted(acc["tool_calls"])]
    out: dict[str, Any] = {
        "model": acc.get("model") or "",
        "choices": [{"index": 0, "message": msg, "finish_reason": acc.get("finish_reason") or "stop"}],
        "usage": acc.get("usage") or {},
    }
    if acc.get("provider"):
        out["provider"] = acc["provider"]
    return out


async def _stream_chat_with_loop_guard(
    client: httpx.AsyncClient,
    url: str,
    req_body: dict[str, Any],
    headers: dict[str, str],
) -> tuple[int, dict[str, Any] | None, str, bool, dict[str, str]]:
    """POST chat completion with SSE streaming and degenerate reasoning-loop abort.
    Returns (status_code, parsed_json_or_none, raw_text_on_error, loop_aborted, resp_headers)."""
    s_body = dict(req_body)
    s_body["stream"] = True
    s_body["stream_options"] = {"include_usage": True}
    acc: dict[str, Any] = {
        "model": "",
        "provider": "",
        "role": "assistant",
        "finish_reason": "",
        "content": [],
        "refusal": [],
        "reasoning": [],
        "reasoning_content": [],
        "reasoning_details": [],
        "tool_calls": {},
        "usage": {},
    }
    reas_chars = 0
    last_checked_at = 0
    async with client.stream("POST", url, json=s_body, headers=headers) as resp:
        rh = dict(resp.headers)
        if resp.status_code != 200:
            body_bytes = await resp.aread()
            return resp.status_code, None, body_bytes.decode("utf-8", errors="replace"), False, rh
        ctype = str(resp.headers.get("content-type") or "").lower()
        if "text/event-stream" not in ctype:
            body_bytes = await resp.aread()
            txt = body_bytes.decode("utf-8", errors="replace")
            try:
                return 200, json.loads(txt), "", False, rh
            except Exception:
                return 502, None, txt[:2000], False, rh
        async for line in resp.aiter_lines():
            ln = line.strip()
            if not ln or not ln.startswith("data:"):
                continue
            payload = ln[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except Exception:
                continue
            if not isinstance(chunk, dict):
                continue
            _merge_sse_delta_into_acc(acc, chunk)
            # Check tail only every ~1,000 new reasoning chars for near-zero CPU overhead
            if chunk.get("choices"):
                delta = (chunk["choices"][0] or {}).get("delta") or {}
                r_add = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if r_add:
                    reas_chars += len(str(r_add))
                    if reas_chars >= 1200 and (reas_chars - last_checked_at) >= 500:
                        last_checked_at = reas_chars
                        combined_r = "".join(acc["reasoning"] or acc["reasoning_content"])
                        if _detect_repetition_loop(combined_r):
                            return 200, _finalize_sse_acc(acc), "", True, rh
    return 200, _finalize_sse_acc(acc), "", False, rh


def _compute_req_max_tokens(room_left: int, delta_tokens: int) -> int:
    """Keep back only an estimate margin, and never ask for less than 8,192 when room allows."""
    if room_left <= 0:
        return 1
    margin = max(2048, room_left // 50, delta_tokens // 2)
    floor_tok = min(8192, room_left)
    return min(_CTX.get()[1], max(floor_tok, room_left - margin))

_TB_SHELL_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": (
            "Run a shell command inside the Linux container in its own session (</dev/null). "
            "Waits up to `wait_sec` (default 120s, no maximum). If it outlasts your wait, `when_wait_ends='keep_running'` "
            "(default) leaves it running and returns its PID, stdout path, and stderr path; pass `when_wait_ends='stop'` "
            "to stop only that job when the wait ends. Shows full output by default unless you pass `show_first` / `show_last` "
            "(character counts; full logs are always saved to disk)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "wait_sec": {"type": "integer", "default": 120},
                "when_wait_ends": {
                    "type": "string",
                    "enum": ["keep_running", "stop"],
                    "default": "keep_running",
                },
                "show_first": {"type": "integer", "description": "Optional: show only the first N characters of output (full log saved)."},
                "show_last": {"type": "integer", "description": "Optional: show only the last N characters of output (full log saved)."},
                "wait_until": {
                    "type": "string",
                    "description": "Optional: shell check retried about once a second; returns as soon as it succeeds, the command ends, or wait_sec runs out (command keeps running).",
                },
            },
            "required": ["command"],
        },
    },
}

_TB_READ_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List files and folders inside the workspace (relative path, default '.'), "
                "including file sizes and WxH dimensions for image files. Omit `max_depth` for full depth."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "max_depth": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a workspace file with line numbers (reads the whole file unless `start_line` and/or `end_line` are given). "
                "Batch multiple read_file calls in parallel! Images are attached at full size."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to workspace root."},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": (
                "Search text/regex across workspace files with surrounding context lines; returns file:line snippets. "
                "Optional `max_count` (per file) and `max_lines` (total) have no hidden maximum."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "context_lines": {"type": "integer", "default": 2},
                    "max_count": {"type": "integer"},
                    "max_lines": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
]

_TB_WRITE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Surgically replace text in a workspace file. Pass a single `target`+`replacement`, "
                "OR batch multiple hunks in one atomic call via `edits: [{target, replacement}, ...]`. "
                "Pass `replace_all: true` to replace all occurrences of `target` (default false)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string", "description": "Exact existing text to replace (include surrounding lines so it is unique)."},
                    "replacement": {"type": "string"},
                    "replace_all": {"type": "boolean", "default": False, "description": "Replace all occurrences of target (default false)."},
                    "edits": {
                        "type": "array",
                        "description": "Atomic list of {target, replacement} edits to apply to this file in one call.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "target": {"type": "string"},
                                "replacement": {"type": "string"},
                            },
                            "required": ["target", "replacement"],
                        },
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean", "default": True},
                },
                "required": ["path", "content"],
            },
        },
    },
]

_TB_SET_ASIDE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "set_aside",
        "description": (
            "Inspect memory usage or move old steps (thinking, long commands, tool results, and images) to files under "
            "`/tmp/v3_scratch/`, leaving compact file-path pointers so you can read them back later. "
            "Omit `step_numbers` (or pass `[]`) to list every step with its token size without moving anything. "
            "Pass optional `note` to leave your own summary in place of what you moved."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "step_numbers": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "1-based step numbers to set aside. Omit or pass [] to list all steps and their sizes.",
                },
                "note": {
                    "type": "string",
                    "description": "Optional summary of your own to leave in place of what you moved.",
                },
            },
        },
    },
}

# Lean V3 coding tool schemas (no bloat; identical contract to local V3 + set_aside)
_TB_TOOLS: list[dict[str, Any]] = [
    *_TB_READ_TOOLS,
    *_TB_WRITE_TOOLS,
    _TB_SHELL_TOOL,
    _TB_SET_ASIDE_TOOL,
]

_TB_SUBAGENT_READONLY_TOOLS: list[dict[str, Any]] = [
    *_TB_READ_TOOLS,
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Run a strictly NON-DESTRUCTIVE inspection/verification shell command. "
                "NEVER modify workspace files — only write temporary test files inside your assigned `/tmp/...` scratch folder."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {"type": "integer", "default": 90},
                },
                "required": ["command"],
            },
        },
    },
]

_SYSTEM_PROMPT = (
    "You are RAGE Code, a coding agent working alone in a Linux container. Nobody will answer questions, so decide for yourself and finish the task.\n\n"
    "You are in control:\n"
    "- Commands are never killed unless you ask. If one outlasts your wait, it keeps running and you get its log paths and process ID.\n"
    "- Use wait_until to continue as soon as something is ready.\n"
    "- You see full output unless you ask for less.\n"
    "- Every result shows its size and how much room is left. Use set_aside to clear anything you no longer need. You can read it back later.\n"
    "- You can call several tools at once.\n"
    "- read_file shows you images.\n\n"
    "Meet every requirement in the task: exact paths, formats, permissions, running services and edge cases. Check your work the way the task will be judged."
)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def _probe_image_dimensions(raw: bytes) -> tuple[int, int]:
    """Read (width, height) from image bytes using stdlib headers (with PIL fallback)."""
    n = len(raw)
    try:
        # PNG
        if n >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
            w, h = struct.unpack(">II", raw[16:24])
            return int(w), int(h)
        # GIF
        if n >= 10 and raw[:6] in (b"GIF87a", b"GIF89a"):
            w, h = struct.unpack("<HH", raw[6:10])
            return int(w), int(h)
        # BMP
        if n >= 26 and raw[:2] == b"BM":
            w, h = struct.unpack("<ii", raw[18:26])
            return int(abs(w)), int(abs(h))
        # WebP
        if n >= 30 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            chunk = raw[12:16]
            if chunk == b"VP8X" and n >= 30:
                w = 1 + int.from_bytes(raw[24:27], "little")
                h = 1 + int.from_bytes(raw[27:30], "little")
                return w, h
            if chunk == b"VP8L" and n >= 25:
                bits = int.from_bytes(raw[21:25], "little")
                return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
            if chunk == b"VP8 " and n >= 30 and raw[23:26] == b"\x9d\x01\x2a":
                w, h = struct.unpack("<HH", raw[26:30])
                return int(w & 0x3FFF), int(h & 0x3FFF)
        # JPEG
        if n >= 4 and raw[:2] == b"\xff\xd8":
            idx = 2
            while idx + 4 < n:
                if raw[idx] != 0xFF:
                    idx += 1
                    continue
                while idx < n and raw[idx] == 0xFF:
                    idx += 1
                if idx >= n:
                    break
                marker = raw[idx]
                idx += 1
                if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
                    continue
                if idx + 2 > n:
                    break
                seg_len = struct.unpack(">H", raw[idx : idx + 2])[0]
                if seg_len < 2 or idx + seg_len > n:
                    break
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF) and seg_len >= 7:
                    h, w = struct.unpack(">HH", raw[idx + 3 : idx + 7])
                    return int(w), int(h)
                idx += seg_len
    except Exception:
        pass
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:
        return 0, 0


def _encode_image_data_url_detailed(
    raw: bytes,
    ext: str,
    *,
    shrink: bool = False,
    max_dim: int = 1800,
) -> tuple[str, str, dict[str, Any]]:
    """Encode image bytes as a data URL (full size by default; shrink only when requested)."""
    ext_l = ext.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
    }.get(ext_l, "image/png")
    w, h = _probe_image_dimensions(raw)
    would_resize = len(raw) > 1_200_000 or max(w, h) > 2048
    dim_str = f"{w}x{h}" if (w and h) else ""
    payload = raw
    out_w, out_h = w, h
    if shrink and would_resize:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as im:
                ow, oh = im.size
                im = im.convert("RGB") if ext_l in (".jpg", ".jpeg", ".bmp") else im
                im.thumbnail((max_dim, max_dim))
                buf = io.BytesIO()
                fmt = "JPEG" if ext_l in (".jpg", ".jpeg") else "PNG"
                im.save(buf, format=fmt, optimize=True)
                payload = buf.getvalue()
                mime = "image/jpeg" if fmt == "JPEG" else "image/png"
                out_w, out_h = int(im.size[0]), int(im.size[1])
                dim_str = f"{out_w}x{out_h} (resized from {ow}x{oh})"
        except Exception:
            pass
    b64 = base64.b64encode(payload).decode("ascii")
    kb = max(1, len(payload) // 1024)
    meta = {
        "width": out_w,
        "height": out_h,
        "orig_width": w,
        "orig_height": h,
        "orig_bytes": len(raw),
        "sent_bytes": len(payload),
        "would_resize": would_resize,
        "resized": payload is not raw,
        "mime": mime,
    }
    return f"data:{mime};base64,{b64}", f"{dim_str + ', ' if dim_str else ''}{kb} KB", meta


def _encode_image_data_url(raw: bytes, ext: str, *, shrink: bool = False) -> tuple[str, str]:
    """Encode image bytes as a data URL (full size by default) and return (data_url, summary)."""
    url, summary, _ = _encode_image_data_url_detailed(raw, ext, shrink=shrink)
    return url, summary


def _estimate_text_tokens(text: str) -> int:
    return 0 if not text else max(1, (len(text) + 3) // 4)


def _estimate_image_tokens(width: int = 0, height: int = 0) -> int:
    """Estimate image token cost from pixel dimensions (NEVER from base64 length)."""
    if width > 0 and height > 0:
        return max(256, min(4096, (width * height) // 750))
    return 1500


def _estimate_message_tokens(
    msg: dict[str, Any],
    *,
    image_dims: list[tuple[int, int]] | None = None,
    reasoning_tokens_override: int | None = None,
) -> int:
    total = 4
    content = msg.get("content")
    if isinstance(content, str):
        total += _estimate_text_tokens(content)
    elif isinstance(content, list):
        img_i = 0
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text":
                total += _estimate_text_tokens(str(part.get("text") or ""))
            elif ptype == "image_url":
                w = int(part.get("_width") or 0)
                h = int(part.get("_height") or 0)
                if (w <= 0 or h <= 0) and image_dims and img_i < len(image_dims):
                    w, h = image_dims[img_i]
                total += _estimate_image_tokens(w, h)
                img_i += 1
    if msg.get("tool_calls"):
        try:
            total += _estimate_text_tokens(json.dumps(msg["tool_calls"], default=str))
        except Exception:
            pass
    has_reasoning = bool(msg.get("reasoning") or msg.get("reasoning_details"))
    if has_reasoning:
        if reasoning_tokens_override is not None and reasoning_tokens_override > 0:
            total += int(reasoning_tokens_override)
        else:
            if msg.get("reasoning"):
                total += _estimate_text_tokens(str(msg.get("reasoning") or ""))
            if msg.get("reasoning_details"):
                try:
                    total += _estimate_text_tokens(json.dumps(msg["reasoning_details"], default=str))
                except Exception:
                    pass
    return total


def _measure_history_chars(messages: list[dict[str, Any]]) -> tuple[int, int]:
    """Return `(raw_chars_like_old_compactor, text_only_chars)` for silent `limits.jsonl` tracking."""
    raw_total = 0
    text_total = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            ln = len(content)
            raw_total += ln
            text_total += ln
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    ln = len(str(part.get("text") or ""))
                    raw_total += ln
                    text_total += ln
                elif part.get("type") == "image_url":
                    iu = part.get("image_url") or {}
                    raw_total += len(str(iu.get("url") or ""))
    return raw_total, text_total


def _format_time_used(sec: float) -> str:
    s_tot = max(0, int(sec))
    if s_tot >= 3600:
        return f"{s_tot // 3600}h {(s_tot % 3600) // 60:02d}m {s_tot % 60:02d}s"
    return f"{s_tot // 60}m {s_tot % 60:02d}s"


def _format_result_footer(res_tokens: int, room_left: int, step: int, time_used_sec: float = 0.0) -> str:
    return (
        f"\n[this result: {res_tokens:,} tokens | room left: {room_left:,} of {_CTX.get()[0]:,} "
        f"| time used: {_format_time_used(time_used_sec)} | step {step}]"
    )


_CONTROL_DEFAULTS: dict[str, dict[str, Any]] = {
    "run_shell": {
        "wait_sec": 120,
        "when_wait_ends": "keep_running",
        "show_first": None,
        "show_last": None,
        "wait_until": None,
    },
    "read_file": {
        "start_line": None,
        "end_line": None,
    },
    "search_text": {
        "context_lines": 2,
        "max_count": None,
        "max_lines": None,
    },
    "list_files": {
        "max_depth": None,
    },
    "edit_file": {
        "replace_all": False,
    },
    "set_aside": {
        "step_numbers": [],
        "note": None,
    },
}


def _extract_non_default_controls(
    tname: str,
    targs: dict[str, Any],
    *,
    wait_until_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return every control Ember explicitly set to a non-default value (with its default & target key)."""
    defaults = _CONTROL_DEFAULTS.get(tname) or {}
    out: list[dict[str, Any]] = []
    target_key = str(targs.get("command") if tname == "run_shell" else (targs.get("path") or targs.get("query") or ""))
    for param, default_val in defaults.items():
        if param not in targs:
            if tname == "run_shell" and param == "wait_sec" and "timeout_sec" in targs and targs["timeout_sec"] is not None:
                val = targs["timeout_sec"]
            else:
                continue
        else:
            val = targs[param]
        if val is None and default_val is None:
            continue
        if val == default_val:
            continue
        rec: dict[str, Any] = {
            "tool": tname,
            "param": param,
            "value": val,
            "default": default_val,
            "target": target_key,
        }
        if tname == "run_shell" and param == "wait_until" and wait_until_meta:
            rec["ended_by"] = wait_until_meta.get("ended_by")
            rec["waited_sec"] = wait_until_meta.get("waited_sec")
        out.append(rec)
    return out


def _is_image_or_payload_rejection(status_code: int, body_text: str) -> bool:
    if status_code == 413:
        return True
    if status_code != 400:
        return False
    low = (body_text or "").lower()
    return any(tok in low for tok in ("image", "pixel", "dimension", "payload", "too large", "request entity"))


def _is_context_overflow_error(status_code: int, body_text: str) -> bool:
    if status_code != 400:
        return False
    low = (body_text or "").lower()
    return (
        ("context" in low and ("length" in low or "limit" in low or "exceed" in low or "maximum" in low))
        or ("maximum context" in low)
        or ("token" in low and "exceed" in low)
    )


def _decode_data_url(url: str) -> tuple[str, bytes] | None:
    if not url.startswith("data:") or ";base64," not in url:
        return None
    header, b64 = url.split(";base64,", 1)
    mime = header[5:].strip().lower()
    try:
        return mime, base64.b64decode(b64)
    except Exception:
        return None


def _shrink_oversized_images_in_messages(
    messages: list[dict[str, Any]],
    *,
    max_dim: int = 1800,
) -> tuple[int, int]:
    """Shrink any unshrunk oversized inline image data URLs in `messages` after a provider rejection.

    Returns `(shrunk_count, max_orig_dim)`.
    """
    shrunk = 0
    max_orig_dim = 0
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            iu = part.get("image_url")
            if not isinstance(iu, dict):
                continue
            url = str(iu.get("url") or "")
            decoded = _decode_data_url(url)
            if not decoded:
                continue
            mime, raw = decoded
            ext = {
                "image/jpeg": ".jpg",
                "image/png": ".png",
                "image/webp": ".webp",
                "image/gif": ".gif",
                "image/bmp": ".bmp",
            }.get(mime, ".png")
            new_url, _, meta = _encode_image_data_url_detailed(raw, ext, shrink=True, max_dim=max_dim)
            if meta.get("resized"):
                iu["url"] = new_url
                shrunk += 1
                max_orig_dim = max(max_orig_dim, int(meta.get("orig_width") or 0), int(meta.get("orig_height") or 0))
    return shrunk, max_orig_dim


def _ext_for_mime(mime: str) -> str:
    return {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
        "image/gif": ".gif",
        "image/bmp": ".bmp",
    }.get((mime or "").lower(), ".png")


def _command_mutates_any_workspace_segment(cmd: str) -> bool:
    """Return True if ANY statement in `cmd` mutates paths outside `/tmp/` (for read-only sub-agents)."""
    cleaned = _strip_heredoc_bodies(cmd or "")
    for seg in re.split(r"(?:&&|\|\||;|\n)", cleaned):
        if seg.strip() and _segment_mutates_workspace(seg):
            return True
    return False


async def _exec(env: BaseEnvironment, cmd: str, timeout_sec: int | None = None) -> tuple[int, str, str]:
    res = await env.exec(cmd, timeout_sec=timeout_sec)
    return int(res.return_code), str(res.stdout or ""), str(res.stderr or "")


async def _read_container_bytes(
    env: BaseEnvironment,
    path: str,
    *,
    step: int = 0,
    log_limit: Any = None,
) -> tuple[bool, bytes, str]:
    q = shlex.quote(path)
    t0 = time.monotonic()
    rc, out, err = await _exec(
        env,
        f"test -f {q} && base64 -w0 {q} 2>/dev/null || (test -f {q} && base64 < {q} | tr -d '\\n')",
        timeout_sec=None,
    )
    dt = time.monotonic() - t0
    if log_limit is not None and dt > 30.0:
        log_limit(step, "internal_timeout_read_bytes", 30, round(dt, 2), path=path)
    if rc != 0:
        return False, b"", (err or out or f"File not found: {path}").strip()
    try:
        return True, base64.b64decode(out.strip()), ""
    except Exception as exc:
        return False, b"", f"Failed to decode {path}: {exc}"


async def _write_container_bytes(
    env: BaseEnvironment,
    path: str,
    data: bytes,
    *,
    step: int = 0,
    log_limit: Any = None,
) -> tuple[bool, str]:
    b64 = base64.b64encode(data).decode("ascii")
    q = shlex.quote(path)
    parent = str(Path(path).parent)
    qp = shlex.quote(parent)
    tmp = f"/tmp/.v3_wr_{uuid.uuid4().hex[:8]}"
    qt = shlex.quote(tmp)
    chunk_size = 48000
    parts = [b64[i : i + chunk_size] for i in range(0, len(b64), chunk_size)] or [""]
    t0 = time.monotonic()
    rc, _, err = await _exec(env, f"mkdir -p {qp} && : > {qt}.b64", timeout_sec=None)
    if rc != 0:
        return False, f"mkdir failed for {path}: {err}"
    for chunk in parts:
        rc, _, err = await _exec(env, f"printf %s {shlex.quote(chunk)} >> {qt}.b64", timeout_sec=None)
        if rc != 0:
            return False, f"write chunk failed for {path}: {err}"
    rc, _, err = await _exec(
        env,
        f"base64 -d < {qt}.b64 > {qt} && "
        f"(if [ -e {q} ] || [ -L {q} ]; then cat {qt} > {q} && rm -f {qt} {qt}.b64; "
        f"else mv {qt} {q} && rm -f {qt}.b64; fi)",
        timeout_sec=None,
    )
    dt = time.monotonic() - t0
    if log_limit is not None and dt > 20.0:
        log_limit(step, "internal_timeout_write_bytes", 20, round(dt, 2), path=path)
    if rc != 0:
        return False, f"decode/mv failed for {path}: {err}"
    return True, ""


_LIST_FILES_PY = r"""
import os, struct, sys

root = sys.argv[1]
max_depth_raw = sys.argv[2]
max_depth = int(max_depth_raw) if max_depth_raw != "" else None
skip_dirs = {".git", "node_modules", "__pycache__"}
img_exts = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}

def fmt_size(b):
    if b < 1024:
        return f"{b} B"
    if b < 1024 * 1024:
        return f"{b/1024:.1f} KB"
    if b < 1024 * 1024 * 1024:
        return f"{b/(1024*1024):.1f} MB"
    return f"{b/(1024*1024*1024):.2f} GB"

def img_dims(path):
    try:
        with open(path, "rb") as f:
            raw = f.read(65536)
        n = len(raw)
        if n >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
            w, h = struct.unpack(">II", raw[16:24])
            return int(w), int(h)
        if n >= 10 and raw[:6] in (b"GIF87a", b"GIF89a"):
            w, h = struct.unpack("<HH", raw[6:10])
            return int(w), int(h)
        if n >= 26 and raw[:2] == b"BM":
            w, h = struct.unpack("<ii", raw[18:26])
            return int(abs(w)), int(abs(h))
        if n >= 30 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            ch = raw[12:16]
            if ch == b"VP8X" and n >= 30:
                return 1 + int.from_bytes(raw[24:27], "little"), 1 + int.from_bytes(raw[27:30], "little")
            if ch == b"VP8L" and n >= 25:
                bits = int.from_bytes(raw[21:25], "little")
                return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
            if ch == b"VP8 " and n >= 30 and raw[23:26] == b"\x9d\x01\x2a":
                w, h = struct.unpack("<HH", raw[26:30])
                return int(w & 0x3FFF), int(h & 0x3FFF)
        if n >= 4 and raw[:2] == b"\xff\xd8":
            idx = 2
            while idx + 4 < n:
                if raw[idx] != 0xFF:
                    idx += 1
                    continue
                while idx < n and raw[idx] == 0xFF:
                    idx += 1
                if idx >= n:
                    break
                m = raw[idx]; idx += 1
                if m in (0xD8, 0xD9) or (0xD0 <= m <= 0xD7):
                    continue
                if idx + 2 > n:
                    break
                slen = struct.unpack(">H", raw[idx:idx+2])[0]
                if slen < 2 or idx + slen > n:
                    break
                if m in (0xC0,0xC1,0xC2,0xC3,0xC5,0xC6,0xC7,0xC9,0xCA,0xCB,0xCD,0xCE,0xCF) and slen >= 7:
                    h, w = struct.unpack(">HH", raw[idx+3:idx+7])
                    return int(w), int(h)
                idx += slen
    except Exception:
        pass
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:
        return 0, 0

if not os.path.exists(root):
    sys.stderr.write(f"Path not found: {root}\n")
    sys.exit(2)

entries = []
max_seen_depth = 0
if os.path.isfile(root):
    sz = os.path.getsize(root)
    ext = os.path.splitext(root)[1].lower()
    if ext in img_exts:
        w, h = img_dims(root)
        dim = f", {w}x{h}" if (w and h) else ""
        entries.append((root, f"{root}  ({fmt_size(sz)}{dim})"))
    else:
        entries.append((root, f"{root}  ({fmt_size(sz)})"))
else:
    root_clean = root.rstrip("/") or "/"
    def walk(cur, depth):
        global max_seen_depth
        if max_depth is not None and depth >= max_depth:
            return
        try:
            names = sorted(os.listdir(cur))
        except OSError as exc:
            entries.append((cur, f"{cur}/  (could not read: {exc.strerror or exc})"))
            return
        for name in names:
            full = os.path.join(cur, name)
            rel_depth = depth + 1
            if rel_depth > max_seen_depth:
                max_seen_depth = rel_depth
            try:
                is_dir = os.path.isdir(full) and not os.path.islink(full)
                if is_dir and name in skip_dirs and not root_in_skip:
                    n_files = 0
                    unreadable = 0
                    def _on_err(_e):
                        nonlocal unreadable
                        unreadable += 1
                    for _, _, files in os.walk(full, followlinks=False, onerror=_on_err):
                        n_files += len(files)
                    extra = f", {unreadable} unreadable subdir(s)" if unreadable else ""
                    entries.append((full, f"{full}/  ({n_files:,} files, not expanded; list it by path to see inside{extra})"))
                elif is_dir:
                    entries.append((full, f"{full}/"))
                    walk(full, rel_depth)
                else:
                    sz = os.path.getsize(full)
                    ext = os.path.splitext(name)[1].lower()
                    if ext in img_exts:
                        w, h = img_dims(full)
                        dim = f", {w}x{h}" if (w and h) else ""
                        entries.append((full, f"{full}  ({fmt_size(sz)}{dim})"))
                    else:
                        entries.append((full, f"{full}  ({fmt_size(sz)})"))
            except Exception as exc:
                entries.append((full, f"{full}  (could not read: {exc})"))
    norm_parts = set(os.path.normpath(root).split(os.sep))
    root_in_skip = bool(norm_parts & skip_dirs)
    entries.append((root_clean, f"{root_clean}/"))
    walk(root, 0)

entries.sort(key=lambda t: t[0])
sys.stdout.write(f"__RAGE_META__:{max_seen_depth}:{len(entries)}\n")
for _, line in entries:
    sys.stdout.write(line + "\n")
"""


def _build_wait_rc_command(rc_path: str, wait_sec: float) -> str:
    """Return a single container command that waits up to `wait_sec` for `rc_path` to appear."""
    q_rc = shlex.quote(rc_path)
    w = max(0.05, float(wait_sec))
    py_wait = (
        "import os, sys, time\n"
        "p = sys.argv[1]\n"
        "w = float(sys.argv[2])\n"
        "t0 = time.monotonic()\n"
        "deadline = t0 + w\n"
        "while True:\n"
        "    if os.path.exists(p):\n"
        "        sys.exit(0)\n"
        "    now = time.monotonic()\n"
        "    if now >= deadline:\n"
        "        sys.exit(1)\n"
        "    el = now - t0\n"
        "    step = 0.05 if el < 1.0 else (0.2 if el < 5.0 else 0.5)\n"
        "    time.sleep(min(step, max(0.01, deadline - now)))\n"
    )
    w_int = max(1, int(round(w)))
    return (
        f"if command -v python3 >/dev/null 2>&1; then "
        f"python3 -c {shlex.quote(py_wait)} {q_rc} {w:.3f}; "
        f"else i=0; while [ $i -lt {w_int} ]; do "
        f"[ -e {q_rc} ] && exit 0; sleep 1; i=$((i+1)); done; "
        f"[ -e {q_rc} ] && exit 0 || exit 1; fi"
    )


def _slice_output_head_tail(
    text: str,
    *,
    show_first: int | None = None,
    show_last: int | None = None,
) -> tuple[str, bool]:
    """Optionally slice `text` to first/last N characters as requested by Ember."""
    if show_first is None and show_last is None:
        return text, False
    f_n = max(0, int(show_first)) if show_first is not None else None
    l_n = max(0, int(show_last)) if show_last is not None else None
    n = len(text)
    if f_n is not None and l_n is not None:
        if f_n + l_n >= n:
            return text, False
        head = text[:f_n] if f_n > 0 else ""
        tail = text[-l_n:] if l_n > 0 else ""
        omitted = n - f_n - l_n
        return f"{head}\n... [omitted {omitted:,} chars] ...\n{tail}", True
    if f_n is not None:
        if f_n >= n:
            return text, False
        return f"{text[:f_n]}\n... [omitted {n - f_n:,} chars]", True
    assert l_n is not None
    if l_n >= n:
        return text, False
    return f"[omitted {n - l_n:,} chars] ...\n{text[-l_n:] if l_n > 0 else ''}", True


def _build_wait_until_command(rc_path: str, until_path: str, wait_sec: float) -> str:
    """Poll `until_path` (~1/s) until it exits 0, `rc_path` exists, or `wait_sec` elapses.

    No separate hidden timeout on the check: `wait_sec` bounds the whole wait and kills ONLY the hung check's PGID.
    """
    q_rc = shlex.quote(rc_path)
    q_un = shlex.quote(until_path)
    w = max(0.05, float(wait_sec))
    py_wait = (
        "import os, signal, shutil, subprocess, sys, time\n"
        "rc_p, un_p, w = sys.argv[1], sys.argv[2], float(sys.argv[3])\n"
        "shell = 'bash' if shutil.which('bash') else 'sh'\n"
        "t0 = time.monotonic()\n"
        "deadline = t0 + w\n"
        "def _kill_pg(proc):\n"
        "    try: os.killpg(proc.pid, signal.SIGTERM)\n"
        "    except Exception: pass\n"
        "    time.sleep(0.2)\n"
        "    try: os.killpg(proc.pid, signal.SIGKILL)\n"
        "    except Exception: pass\n"
        "    try: proc.wait(timeout=1.0)\n"
        "    except Exception: pass\n"
        "while True:\n"
        "    if os.path.exists(rc_p):\n"
        "        print('__RAGE_WAIT__:command_exited'); sys.exit(0)\n"
        "    if time.monotonic() >= deadline:\n"
        "        print('__RAGE_WAIT__:wait_sec_elapsed'); sys.exit(1)\n"
        "    proc = subprocess.Popen([shell, un_p], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
        "    while True:\n"
        "        rc = proc.poll()\n"
        "        if rc is not None:\n"
        "            if rc == 0:\n"
        "                print('__RAGE_WAIT__:condition_met'); sys.exit(0)\n"
        "            break\n"
        "        if os.path.exists(rc_p):\n"
        "            _kill_pg(proc)\n"
        "            print('__RAGE_WAIT__:command_exited'); sys.exit(0)\n"
        "        if time.monotonic() >= deadline:\n"
        "            _kill_pg(proc)\n"
        "            print('__RAGE_WAIT__:wait_sec_elapsed'); sys.exit(1)\n"
        "        time.sleep(min(0.15, max(0.01, deadline - time.monotonic())))\n"
        "    # Wait up to ~1s between retries, checking .rc & deadline along the way\n"
        "    sleep_end = min(deadline, time.monotonic() + 1.0)\n"
        "    while time.monotonic() < sleep_end:\n"
        "        if os.path.exists(rc_p):\n"
        "            print('__RAGE_WAIT__:command_exited'); sys.exit(0)\n"
        "        time.sleep(min(0.15, max(0.01, sleep_end - time.monotonic())))\n"
    )
    w_int = max(1, int(round(w)))
    return (
        f"if command -v python3 >/dev/null 2>&1; then "
        f"python3 -c {shlex.quote(py_wait)} {q_rc} {q_un} {w:.3f}; "
        f"else i=0; while [ $i -lt {w_int} ]; do "
        f"[ -e {q_rc} ] && {{ echo __RAGE_WAIT__:command_exited; exit 0; }}; "
        f"if sh {q_un} </dev/null >/dev/null 2>&1; then echo __RAGE_WAIT__:condition_met; exit 0; fi; "
        f"sleep 1; i=$((i+1)); done; "
        f"[ -e {q_rc} ] && {{ echo __RAGE_WAIT__:command_exited; exit 0; }} || {{ echo __RAGE_WAIT__:wait_sec_elapsed; exit 1; }}; fi"
    )


async def _run_shell_job(
    env: BaseEnvironment,
    cmd: str,
    wait_sec: int | float,
    job_id: str,
    *,
    when_wait_ends: str = "keep_running",
    wait_until: str | None = None,
    scratch_dir: str = RS.SCRATCH,
    step: int = 0,
    log_limit: Any = None,
) -> dict[str, Any]:
    """Run `cmd` detached in its own session (`</dev/null`), returning PID + `.out` + `.err`.

    When `wait_until` is set, returns as soon as the check exits 0, the command exits, or `wait_sec` elapses.
    """
    wait_f = max(1.0, float(wait_sec))
    stop_on_expire = str(when_wait_ends or "keep_running").strip().lower() == "stop"
    wait_until_s = str(wait_until).strip() if wait_until else ""
    sh_p = f"{scratch_dir}/job_{job_id}.sh"
    wrap_p = f"{scratch_dir}/job_{job_id}.wrap.sh"
    until_p = f"{scratch_dir}/job_{job_id}.until.sh"
    pid_p = f"{scratch_dir}/job_{job_id}.pid"
    out_p = f"{scratch_dir}/job_{job_id}.out"
    err_p = f"{scratch_dir}/job_{job_id}.err"
    rc_p = f"{scratch_dir}/job_{job_id}.rc"
    rc_tmp_p = f"{scratch_dir}/job_{job_id}.rc.tmp"

    if "one_trip" in RS.ON and not wait_until_s and not stop_on_expire and len(cmd) < 60_000:
        t_one = time.monotonic()
        _rc1, _o1, _e1 = await _exec(env, RS.one_trip_script(cmd, scratch_dir, job_id, wait_f), timeout_sec=None)
        got = RS.parse_one_trip(_o1)
        if got is not None:
            return {
                "ok": True, "finished": got["rc"] is not None, "still_running": got["rc"] is None, "stopped": False,
                "wait_ended_by": "command_exited" if got["rc"] is not None else ("idle" if got["idle"] else "wait_sec_elapsed"),
                "rc": got["rc"], "stdout": got["out"], "stderr": got["err"], "elapsed": time.monotonic() - t_one, "hw": got["hw"],
                "job_id": job_id, "pid": got["pid"], "sh_path": sh_p, "pid_path": pid_p, "out_path": out_p, "err_path": err_p, "rc_path": rc_p,
            }
        return {"ok": False, "finished": True, "rc": _rc1 or 1, "stdout": _o1, "stderr": _e1 or "Could not start the command", "elapsed": time.monotonic() - t_one, "still_running": False, "stopped": False, "pid": "", "wait_ended_by": "command_exited", "out_path": out_p, "err_path": err_p, "pid_path": pid_p, "rc_path": rc_p, "sh_path": sh_p}
    ok1, err1 = await _write_container_bytes(env, sh_p, cmd.encode("utf-8"), step=step, log_limit=log_limit)
    if not ok1:
        return {"ok": False, "finished": True, "rc": 1, "stdout": "", "stderr": err1, "elapsed": 0.0, "still_running": False, "stopped": False, "pid": "", "wait_ended_by": "command_exited"}

    if wait_until_s:
        ok_u, err_u = await _write_container_bytes(env, until_p, wait_until_s.encode("utf-8"), step=step, log_limit=log_limit)
        if not ok_u:
            return {"ok": False, "finished": True, "rc": 1, "stdout": "", "stderr": err_u, "elapsed": 0.0, "still_running": False, "stopped": False, "pid": "", "wait_ended_by": "command_exited"}

    wrap_script = (
        "#!/bin/sh\n"
        f"echo $$ > {shlex.quote(pid_p)}\n"
        + RS.hw_before(f"{scratch_dir}/job_{job_id}") +
        "if command -v bash >/dev/null 2>&1; then\n"
        f"  bash {shlex.quote(sh_p)} </dev/null >{shlex.quote(out_p)} 2>{shlex.quote(err_p)}\n"
        "else\n"
        f"  sh {shlex.quote(sh_p)} </dev/null >{shlex.quote(out_p)} 2>{shlex.quote(err_p)}\n"
        "fi\n"
        "rc=$?\n"
        + RS.hw_after(f"{scratch_dir}/job_{job_id}") +
        f"printf '%s\\n' \"$rc\" > {shlex.quote(rc_tmp_p)}\n"
        f"mv {shlex.quote(rc_tmp_p)} {shlex.quote(rc_p)}\n"
    )
    ok2, err2 = await _write_container_bytes(env, wrap_p, wrap_script.encode("utf-8"), step=step, log_limit=log_limit)
    if not ok2:
        return {"ok": False, "finished": True, "rc": 1, "stdout": "", "stderr": err2, "elapsed": 0.0, "still_running": False, "stopped": False, "pid": "", "wait_ended_by": "command_exited"}

    py_setsid = RS.PY_SETSID
    launch_cmd = (
        f"mkdir -p {shlex.quote(scratch_dir)} && : > {shlex.quote(out_p)} && : > {shlex.quote(err_p)} && "
        f"chmod +x {shlex.quote(wrap_p)} && "
        f"if command -v setsid >/dev/null 2>&1; then "
        f"setsid sh {shlex.quote(wrap_p)} </dev/null >/dev/null 2>&1 & "
        f"elif command -v python3 >/dev/null 2>&1; then "
        f"python3 -c {shlex.quote(py_setsid)} {shlex.quote(wrap_p)} </dev/null >/dev/null 2>&1 & "
        f"else nohup sh {shlex.quote(wrap_p)} </dev/null >/dev/null 2>&1 & fi"
    )
    t_start = time.monotonic()
    rc_l, _, err_l = await _exec(env, launch_cmd, timeout_sec=None)
    if rc_l != 0:
        return {
            "ok": False,
            "finished": True,
            "rc": rc_l,
            "stdout": "",
            "stderr": err_l or "Failed to launch detached shell job",
            "elapsed": time.monotonic() - t_start,
            "still_running": False,
            "stopped": False,
            "pid": "",
            "wait_ended_by": "command_exited",
        }

    if wait_until_s:
        wait_rc, wait_out, _ = await _exec(env, _build_wait_until_command(rc_p, until_p, wait_f), timeout_sec=None)
        wait_ended_by = "wait_sec_elapsed"
        for wln in (wait_out or "").splitlines():
            if wln.startswith("__RAGE_WAIT__:"):
                wait_ended_by = wln.split(":", 1)[1].strip()
                break
    else:
        wait_rc, _, _ = await _exec(env, _build_wait_rc_command(rc_p, wait_f), timeout_sec=None)
        wait_ended_by = "command_exited" if wait_rc == 0 else "wait_sec_elapsed"
    elapsed = time.monotonic() - t_start

    # Read job PID (brief retry if wrapper is still writing .pid)
    pid_str = ""
    for _ in range(6):
        ok_p, p_bytes, _ = await _read_container_bytes(env, pid_p, step=step, log_limit=log_limit)
        if ok_p and p_bytes.strip():
            cand = p_bytes.decode("utf-8", errors="replace").strip().splitlines()[0].strip()
            if cand.isdigit():
                pid_str = cand
                break
        await asyncio.sleep(0.05)

    finished = False
    job_rc: int | None = None
    ok_r, rc_bytes, _ = await _read_container_bytes(env, rc_p, step=step, log_limit=log_limit)
    if ok_r and rc_bytes.strip():
        try:
            job_rc = int(rc_bytes.decode("utf-8", errors="replace").strip().splitlines()[0])
            finished = True
            if wait_ended_by != "condition_met":
                wait_ended_by = "command_exited"
        except ValueError:
            pass

    stopped = False
    if not finished and wait_ended_by == "wait_sec_elapsed" and stop_on_expire and pid_str:
        # Stop ONLY this job's isolated process group (setsid guarantees PGID == pid_str; fallback to children + pid)
        stop_cmd = (
            f"p={shlex.quote(pid_str)}; "
            f"pg=$(ps -o pgid= -p \"$p\" 2>/dev/null | tr -d ' '); "
            f"if [ -n \"$pg\" ] && [ \"$pg\" = \"$p\" ]; then "
            f"  kill -TERM -\"$p\" 2>/dev/null || true; "
            f"else "
            f"  if command -v pkill >/dev/null 2>&1; then pkill -TERM -P \"$p\" 2>/dev/null || true; fi; "
            f"  kill -TERM \"$p\" 2>/dev/null || true; "
            f"fi; "
            f"sleep 0.5; "
            f"if [ -n \"$pg\" ] && [ \"$pg\" = \"$p\" ]; then "
            f"  kill -KILL -\"$p\" 2>/dev/null || true; "
            f"else "
            f"  if command -v pkill >/dev/null 2>&1; then pkill -KILL -P \"$p\" 2>/dev/null || true; fi; "
            f"  kill -KILL \"$p\" 2>/dev/null || true; "
            f"fi; "
            f"exit 0"
        )
        await _exec(env, stop_cmd, timeout_sec=None)
        stopped = True

    ok_o, out_bytes, _ = await _read_container_bytes(env, out_p, step=step, log_limit=log_limit)
    ok_e, err_bytes, _ = await _read_container_bytes(env, err_p, step=step, log_limit=log_limit)
    stdout_raw = out_bytes.decode("utf-8", errors="replace") if ok_o else ""
    stderr_raw = err_bytes.decode("utf-8", errors="replace") if ok_e else ""

    return {
        "ok": True,
        "finished": finished,
        "still_running": (not finished and not stopped),
        "stopped": stopped,
        "wait_ended_by": wait_ended_by,
        "rc": job_rc,
        "stdout": stdout_raw,
        "stderr": stderr_raw,
        "elapsed": elapsed,
        "job_id": job_id,
        "pid": pid_str,
        "sh_path": sh_p,
        "pid_path": pid_p,
        "out_path": out_p,
        "err_path": err_p,
        "rc_path": rc_p,
    }


async def _check_still_running_jobs(
    env: BaseEnvironment,
    active_shell_jobs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return jobs in `active_shell_jobs` that have no `.rc` file and whose PID is still alive."""
    if not active_shell_jobs:
        return []
    still: list[dict[str, Any]] = []
    for jid, info in list(active_shell_jobs.items()):
        rc_p = shlex.quote(str(info["rc_path"]))
        pid_p = shlex.quote(str(info["pid_path"]))
        check_cmd = (
            f"if [ -e {rc_p} ]; then echo DONE; "
            f"elif [ -f {pid_p} ]; then p=$(cat {pid_p} 2>/dev/null); "
            f"if [ -n \"$p\" ] && {RS.JOB_ALIVE}; then echo RUN:$p; else echo DONE; fi; "
            f"else echo DONE; fi"
        )
        try:
            rc, out, _ = await _exec(env, check_cmd, timeout_sec=None)
            line = (out or "").strip().splitlines()[-1] if (rc == 0 and (out or "").strip()) else "DONE"
            if line.startswith("RUN:"):
                pid_s = line.split(":", 1)[1].strip()
                still.append({**info, "job_id": jid, "pid": pid_s})
            else:
                active_shell_jobs.pop(jid, None)
        except Exception:
            pass
    return still


def _format_step_sizes_table(
    messages: list[dict[str, Any]],
    step_msg_records: dict[int, list[dict[str, Any]]],
    *,
    msg_image_dims: dict[int, list[tuple[int, int]]] | None = None,
    current_est_tokens: int = 0,
) -> str:
    """List every recorded step with its token breakdown (thinking, commands, tools, images, total)."""
    if not step_msg_records:
        return f"No steps recorded yet. Estimated context: ~{current_est_tokens:,} of {_CTX.get()[0]:,} tokens."
    rows: list[str] = [
        f"Active context: ~{current_est_tokens:,} of {_CTX.get()[0]:,} tokens (room left: ~{max(0, _CTX.get()[0] - current_est_tokens):,})",
        "Step breakdown (tokens):",
    ]
    for s in sorted(step_msg_records.keys()):
        recs = step_msg_records[s]
        think_tok = 0
        cmd_tok = 0
        tool_tok = 0
        img_tok = 0
        all_aside = True
        labels: list[str] = []
        for rec in recs:
            idx = int(rec["msg_idx"])
            if idx < 0 or idx >= len(messages):
                continue
            msg = messages[idx]
            kind = rec.get("kind")
            if not rec.get("aside"):
                all_aside = False
            if kind == "assistant":
                r_override = rec.get("reasoning_tokens")
                if msg.get("reasoning") or msg.get("reasoning_details"):
                    if r_override:
                        think_tok += int(r_override)
                    else:
                        if msg.get("reasoning"):
                            think_tok += _estimate_text_tokens(str(msg.get("reasoning") or ""))
                        if msg.get("reasoning_details"):
                            think_tok += _estimate_text_tokens(json.dumps(msg["reasoning_details"], default=str))
                if msg.get("tool_calls"):
                    cmd_tok += _estimate_text_tokens(json.dumps(msg["tool_calls"], default=str))
            elif kind == "tool":
                tool_tok += _estimate_message_tokens(msg)
                labels.append(str(rec.get("tool") or "tool"))
            elif kind == "image":
                dims = (msg_image_dims or {}).get(idx)
                img_tok += _estimate_message_tokens(msg, image_dims=dims)
                labels.append("image")
        tot = think_tok + cmd_tok + tool_tok + img_tok
        tag = " [set aside]" if all_aside else ""
        lbl_str = f" ({', '.join(labels)})" if labels else ""
        rows.append(
            f"- step {s}: total ~{tot:,} | thinking ~{think_tok:,}, commands ~{cmd_tok:,}, tools ~{tool_tok:,}, images ~{img_tok:,}{lbl_str}{tag}"
        )
    return "\n".join(rows)


PICTURE_BYTES = int(float(os.environ.get("RAGE_PICTURE_MB") or 2) * 1_000_000)  # RAGE_PICTURE_MB=0 keeps every picture


async def _drop_old_pictures(env, messages, step_msg_records, step, *, msg_image_dims=None, log_limit=None) -> int:
    """Every picture is resent with every later reply request, which slows them all down. Once the pictures in the conversation pass
    PICTURE_BYTES, keep the newest half and swap the older ones for their file name. Ember always gets to see a picture at least once,
    and can open it again. Done in one go, not a little each step, so the provider's cache is rarely broken. Returns tokens freed."""
    if PICTURE_BYTES <= 0:
        return 0
    recs = [(s, r) for s in sorted(step_msg_records) for r in step_msg_records[s] if r.get("kind") == "image" and not r.get("aside")]
    size = lambda r: sum(len(str((q.get("image_url") or {}).get("url") or "")) for q in messages[int(r["msg_idx"])]["content"] if isinstance(q, dict)) if isinstance(messages[int(r["msg_idx"])].get("content"), list) else 0
    sizes = [size(r) for _, r in recs]
    if sum(sizes) <= PICTURE_BYTES:
        return 0
    freed, left = 0, sum(sizes)
    for (s, r), n in zip(recs, sizes):
        if left <= PICTURE_BYTES // 2 or s >= step:  # the last step's pictures have not been seen yet
            break
        i = int(r["msg_idx"]); names = []
        for k, q in enumerate([q for q in messages[i]["content"] if isinstance(q, dict) and q.get("type") == "image_url"]):
            src = (r.get("image_paths") or [])[k] if k < len(r.get("image_paths") or []) else f"picture {k + 1}"
            dec = _decode_data_url(str((q.get("image_url") or {}).get("url") or ""))
            dest = f"{RS.SCRATCH}/seen_step_{s}_{k}{_ext_for_mime(dec[0])}" if dec else ""
            ok = dec and (await _write_container_bytes(env, dest, dec[1], step=step, log_limit=log_limit))[0]
            names.append(f"{src} (as you saw it: `{dest}`)" if ok else src)
        old = _estimate_message_tokens(messages[i], image_dims=(msg_image_dims or {}).get(i))
        messages[i]["content"] = f"[You saw {'; '.join(names)} at step {s}. Old pictures leave the conversation because they slow every reply. Open one again with read_file if you need it.]"
        if msg_image_dims is not None:
            msg_image_dims.pop(i, None)
        r["aside"], r["saved_paths"] = True, names
        freed += max(0, old - _estimate_message_tokens(messages[i])); left -= n
    if freed and log_limit:
        log_limit(step, "old_pictures", PICTURE_BYTES, sum(sizes), kept=left)
    return freed


async def _set_aside_steps(
    env: BaseEnvironment,
    messages: list[dict[str, Any]],
    step_msg_records: dict[int, list[dict[str, Any]]],
    step_numbers: list[int],
    *,
    note: str | None = None,
    msg_image_dims: dict[int, list[tuple[int, int]]] | None = None,
    scratch_dir: str = RS.SCRATCH,
    step: int = 0,
    log_limit: Any = None,
) -> tuple[str, int, list[int]]:
    """Move thinking, long commands, tool outputs, and images for `step_numbers` to files."""
    evicted_steps: list[int] = []
    lines: list[str] = []
    total_freed = 0
    note_clean = str(note).strip() if note else ""
    for s in sorted({int(x) for x in step_numbers}):
        recs = step_msg_records.get(s) or []
        step_freed = 0
        note_placed = False
        # Order: assistant thinking/commands, then tool results, then images
        for rec in recs:
            if rec.get("aside"):
                continue
            idx = int(rec["msg_idx"])
            if idx < 0 or idx >= len(messages):
                continue
            msg = messages[idx]
            kind = rec.get("kind")
            if kind == "assistant":
                r_override = rec.get("reasoning_tokens")
                old_tok = _estimate_message_tokens(msg, reasoning_tokens_override=r_override)
                saved_items: list[str] = []
                # 1. Strip thinking (reasoning & reasoning_details)
                has_r = bool(msg.get("reasoning") or msg.get("reasoning_details"))
                if has_r:
                    think_path = f"{scratch_dir}/aside_step_{s}_thinking.json"
                    think_blob = json.dumps(
                        {
                            "reasoning": msg.get("reasoning"),
                            "reasoning_details": msg.get("reasoning_details"),
                        },
                        default=str,
                    ).encode("utf-8", errors="replace")
                    ok_w, err_w = await _write_container_bytes(env, think_path, think_blob, step=step, log_limit=log_limit)
                    if ok_w:
                        msg.pop("reasoning", None)
                        msg.pop("reasoning_details", None)
                        saved_items.append(f"thinking -> `{think_path}`")
                    else:
                        lines.append(f"- Step {s} thinking: failed to save ({err_w})")
                # 2. Replace long tool_call arguments (>200 chars)
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list):
                    for k, tc in enumerate(tcs):
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function")
                        if not isinstance(fn, dict):
                            continue
                        raw_args = fn.get("arguments")
                        args_s = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, default=str)
                        if len(args_s) > 200 and '"_set_aside"' not in args_s:
                            cmd_path = f"{scratch_dir}/aside_step_{s}_cmd_{k}.json"
                            ok_c, err_c = await _write_container_bytes(
                                env, cmd_path, args_s.encode("utf-8", errors="replace"), step=step, log_limit=log_limit
                            )
                            if ok_c:
                                fn["arguments"] = json.dumps({"_set_aside": cmd_path})
                                saved_items.append(f"cmd[{k}] -> `{cmd_path}`")
                            else:
                                lines.append(f"- Step {s} cmd[{k}]: failed to save ({err_c})")
                # Place note on assistant content only if step has no tool/image records
                has_other_active = any(
                    not r.get("aside") and r.get("kind") in ("tool", "image") for r in recs
                )
                if note_clean and not note_placed and not has_other_active:
                    cur_c = str(msg.get("content") or "").strip()
                    msg["content"] = (cur_c + "\n" if cur_c else "") + f"Note: {note_clean}"
                    note_placed = True
                if saved_items:
                    new_tok = _estimate_message_tokens(msg)
                    freed = max(0, old_tok - new_tok)
                    rec["aside"] = True
                    rec["saved_paths"] = saved_items
                    rec["reasoning_tokens"] = 0
                    step_freed += freed
                    total_freed += freed
                    lines.append(f"- Step {s} assistant ({', '.join(saved_items)}) (~{freed:,} tokens freed)")
                elif not has_r:
                    rec["aside"] = True
            elif kind == "tool":
                old_tok = _estimate_message_tokens(msg)
                raw_txt = str(msg.get("content") or "")
                aside_path = f"{scratch_dir}/aside_step_{s}_{idx}.txt"
                ok_w, err_w = await _write_container_bytes(
                    env, aside_path, raw_txt.encode("utf-8", errors="replace"), step=step, log_limit=log_limit
                )
                if not ok_w:
                    lines.append(f"- Step {s} `{rec.get('tool', 'tool')}`: failed to save ({err_w})")
                    continue
                tname = rec.get("tool") or "tool"
                note_sfx = f"\nNote: {note_clean}" if (note_clean and not note_placed) else ""
                if note_sfx:
                    note_placed = True
                pointer = (
                    f"[Step {s} `{tname}` set aside -> `{aside_path}` "
                    f"(~{old_tok:,} tokens freed; re-read with `read_file` if needed)]{note_sfx}"
                )
                msg["content"] = pointer
                new_tok = _estimate_message_tokens(msg)
                freed = max(0, old_tok - new_tok)
                rec["aside"] = True
                rec["saved_paths"] = [aside_path]
                step_freed += freed
                total_freed += freed
                lines.append(f"- Step {s} `{tname}` -> `{aside_path}` (~{freed:,} tokens freed)")
            elif kind == "image":
                dims = (msg_image_dims or {}).get(idx)
                old_tok = _estimate_message_tokens(msg, image_dims=dims)
                content = msg.get("content")
                saved_paths: list[str] = []
                if isinstance(content, list):
                    existing_paths = list(rec.get("image_paths") or [])
                    img_i = 0
                    for part in content:
                        if not isinstance(part, dict) or part.get("type") != "image_url":
                            continue
                        p_hint = existing_paths[img_i] if img_i < len(existing_paths) else ""
                        if p_hint and "/" in p_hint:
                            saved_paths.append(p_hint)
                        else:
                            url = str((part.get("image_url") or {}).get("url") or "")
                            dec = _decode_data_url(url)
                            if dec:
                                mime, raw_img = dec
                                dest = f"{scratch_dir}/aside_step_{s}_img_{idx}_{img_i}{_ext_for_mime(mime)}"
                                ok_w, _ = await _write_container_bytes(env, dest, raw_img, step=step, log_limit=log_limit)
                                if ok_w:
                                    saved_paths.append(dest)
                        img_i += 1
                note_sfx = f"\nNote: {note_clean}" if (note_clean and not note_placed) else ""
                if note_sfx:
                    note_placed = True
                pointer_text = (
                    f"[Step {s} image(s) set aside -> {', '.join(saved_paths) or '(saved)'} "
                    f"(~{old_tok:,} tokens freed; re-read with `read_file` if needed)]{note_sfx}"
                )
                msg["content"] = pointer_text
                if msg_image_dims is not None:
                    msg_image_dims.pop(idx, None)
                new_tok = _estimate_message_tokens(msg)
                freed = max(0, old_tok - new_tok)
                rec["aside"] = True
                rec["saved_paths"] = saved_paths
                step_freed += freed
                total_freed += freed
                lines.append(f"- Step {s} image(s) -> {', '.join(saved_paths) or '(saved)'} (~{freed:,} tokens freed)")
        if step_freed > 0:
            evicted_steps.append(s)
    if not lines:
        return "No active (non-aside) thinking, commands, tool outputs, or images found for those step numbers.", 0, []
    summary = f"Set aside {len(evicted_steps)} step(s), freed ~{total_freed:,} tokens:\n" + "\n".join(lines)
    return summary, total_freed, evicted_steps


_GREEN_CHECK_CMD_RE = re.compile(
    r"\b(pytest|unittest|vitest|jest|mocha|cargo\s+test|go\s+test|bun\s+test|npm\s+test|pnpm\s+test|ctest|make\s+test|mypy|pyright|tsc\b|flake8|ruff\s+check)\b",
    re.IGNORECASE,
)


def _is_safe_green_regression_cmd(cmd: str) -> bool:
    """Return True if `cmd` is a clean, non-mutating, non-daemon test/check command safe to re-run for regression detection."""
    s = (cmd or "").strip()
    if not s or len(s) > 300:
        return False
    if "&" in s.replace("&&", "").replace("2>&1", "").replace("1>&2", "").replace(">&2", ""):
        return False
    if "\n" in s or "<<" in s:
        return False
    if _command_mutates_any_workspace_segment(s):
        return False
    return bool(_GREEN_CHECK_CMD_RE.search(s))


_INFRA_DEAD_SIGNATURES = (
    "cannot connect to the docker daemon",
    "docker.sock",
    "containerd.sock",
    "no such container",
    "container is not running",
    "error response from daemon",
)


def _is_container_infra_error(text: str) -> bool:
    low = (text or "").lower()
    if any(sig in low for sig in _INFRA_DEAD_SIGNATURES):
        return True
    return bool(re.search(r"\bcontainer\s+\S+\s+is not running\b", low))


async def _probe_container_alive(env: BaseEnvironment) -> bool:
    """Actively test container responsiveness with `true` rather than trusting command output text."""
    try:
        rc, _, _ = await _exec(env, "true", timeout_sec=10)
        return rc == 0
    except Exception:
        return False


def _format_pending_images_message(
    pending_images: list[tuple[str, str]],
    *,
    image_dims: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Attach ALL images in `pending_images` (no per-turn limit, pure OpenAI schema — no `_` keys)."""
    srcs = ", ".join(s for s, _ in pending_images)
    note = f"[Visual image(s) from `{srcs}` — inspect details directly.]"
    parts: list[dict[str, Any]] = [{"type": "text", "text": note}]
    for _, iurl in pending_images:
        parts.append({"type": "image_url", "image_url": {"url": iurl}})
    return {"role": "user", "content": parts}


class RageAgent(BaseAgent):
    """RAGE Code."""

    capabilities = AgentCapabilities(skills=True, mcp_servers=True, reasoning_effort=True)

    @staticmethod
    def name() -> str:
        return "rage-code"

    def version(self) -> str | None:
        return "3.8.0-public"

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        reasoning_effort: str = "high",
        max_rounds: int | None = None,
        enable_req_checklist: bool | None = None,
        enable_skeptic: bool | None = None,
        enable_dual_skeptic: bool | None = None,
        enable_tri_skeptic: bool | None = None,
        enable_hunt_recheck: bool | None = None,
        enable_lean_edge_verifier: bool | None = None,
        enable_adaptive_effort: bool | None = None,
        enable_divergent_rescue: bool | None = None,
        harvest_mode: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name or MUSE_EMBER_MODEL_KEY, **kwargs)
        raw_m = str(model_name or MUSE_EMBER_MODEL_KEY).strip()
        if not raw_m.startswith("openrouter:"):
            raw_m = f"openrouter:{raw_m}"
        # Validate fail-closed against proxy.py approved hosts immediately
        self._slug, self._provider_lock = get_approved_openrouter_provider(raw_m)
        self._model_key = f"openrouter:{self._slug}"
        self._reasoning_effort = str(reasoning_effort or "high")
        if max_rounds is not None:
            self._max_rounds: int | None = int(max_rounds)
        elif os.environ.get("RAGE_MAX_ROUNDS"):
            self._max_rounds = int(os.environ["RAGE_MAX_ROUNDS"])
        else:
            self._max_rounds = None

        # Feature flags for clean isolated A/B benchmarking (all OFF by default)
        self._enable_req_checklist = (
            bool(enable_req_checklist) if enable_req_checklist is not None else _env_flag("RAGE_REQ_CHECKLIST", False)
        )
        self._enable_skeptic = (
            bool(enable_skeptic) if enable_skeptic is not None else _env_flag("RAGE_SKEPTIC", False)
        )
        self._enable_tri_skeptic = (
            bool(enable_tri_skeptic) if enable_tri_skeptic is not None else _env_flag("RAGE_TRI_SKEPTIC", False)
        )
        self._enable_hunt_recheck = (
            bool(enable_hunt_recheck) if enable_hunt_recheck is not None else _env_flag("RAGE_HUNT_RECHECK", False)
        )
        self._enable_lean_edge_verifier = (
            bool(enable_lean_edge_verifier)
            if enable_lean_edge_verifier is not None
            else _env_flag("RAGE_LEAN_EDGE_VERIFIER", False)
        )
        self._enable_dual_skeptic = (
            bool(enable_dual_skeptic)
            if enable_dual_skeptic is not None
            else (_env_flag("RAGE_DUAL_SKEPTIC", False) or self._enable_tri_skeptic or self._enable_hunt_recheck)
        )
        self._num_skeptics = max(
            1,
            min(
                int(os.environ.get("RAGE_NUM_SKEPTICS") or (3 if self._enable_tri_skeptic else 2)),
                3,  # Hard design constraint: at most 3 skeptics
            ),
        )
        self._enable_adaptive_effort = (
            bool(enable_adaptive_effort)
            if enable_adaptive_effort is not None
            else _env_flag("RAGE_ADAPTIVE_EFFORT", False)
        )
        self._escalate_on_audit_fail = _env_flag("RAGE_ESCALATE_ON_AUDIT_FAIL", True)
        self._escalated_effort = str(os.environ.get("RAGE_ESCALATED_EFFORT") or "xhigh")
        self._enable_divergent_rescue = (
            bool(enable_divergent_rescue)
            if enable_divergent_rescue is not None
            else _env_flag("RAGE_DIVERGENT_RESCUE", False)
        )
        self._skeptic_effort = str(os.environ.get("RAGE_SKEPTIC_EFFORT") or "high")
        self._skeptic_cycles = max(0, int(os.environ.get("RAGE_SKEPTIC_CYCLES") or (2 if self._enable_hunt_recheck else 1)))
        self._skeptic_max_rounds = max(5, int(os.environ.get("RAGE_SKEPTIC_MAX_ROUNDS") or 80))
        self._sub_timeout_sec = max(60.0, float(os.environ.get("RAGE_SUB_TIMEOUT_SEC") or 1800.0))
        self._rescue_effort = str(os.environ.get("RAGE_RESCUE_EFFORT") or "high")
        self._rescue_trigger_fails = max(2, int(os.environ.get("RAGE_RESCUE_TRIGGER_FAILS") or 3))
        self._rescue_max = max(0, int(os.environ.get("RAGE_RESCUE_MAX") or 1))
        self._rescue_max_rounds = max(5, int(os.environ.get("RAGE_RESCUE_MAX_ROUNDS") or 80))
        raw_hm = str(harvest_mode if harvest_mode is not None else (os.environ.get("RAGE_HARVEST_MODE") or "off")).strip().lower()
        self._harvest_mode = raw_hm if raw_hm in ("off", "testsuite", "duel") else "off"
        self._mcp_port = 18765
        self._rs = RS.Settings()  # helpers use the tools without calling run()

    def _log_limit(self, step: int, limit: str, old: Any, actual: Any, **extra: Any) -> None:
        """Silently append one JSONL event to `logs_dir/limits.jsonl` whenever an old limit would have fired."""
        rec: dict[str, Any] = {"step": step, "limit": limit, "old": old, "actual": actual}
        if extra:
            rec.update(extra)
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            with (self.logs_dir / "limits.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
        except Exception:
            pass

    def _tell_user(self, kind: str, text: str) -> None:
        """Something the person should see now: on screen, in logs_dir/status.jsonl, and to `on_status` when an app sets it."""
        print(f"[RAGE Code] {text}", file=sys.stderr, flush=True)
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            with (self.logs_dir / "status.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"at": round(time.time(), 1), "kind": kind, "text": text}) + "\n")
        except OSError:
            pass
        cb = getattr(self, "on_status", None)
        if cb:
            try:
                cb(kind, text)
            except Exception:
                pass

    def _log_control_step(self, rec: dict[str, Any]) -> None:
        """Silently append one JSONL line per step to `logs_dir/controls.jsonl` (never shown to Ember)."""
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            with (self.logs_dir / "controls.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
        except Exception:
            pass

    async def setup(self, environment: BaseEnvironment) -> None:
        t0 = time.monotonic()
        await _exec(environment, "mkdir -p /tmp/v3_scratch", timeout_sec=None)
        dt = time.monotonic() - t0
        if dt > 15.0:
            self._log_limit(0, "internal_timeout_setup", 15, round(dt, 2))

    async def _setup_mcp_bridge(
        self,
        env: BaseEnvironment,
    ) -> tuple[list[dict[str, Any]], dict[str, tuple[str, str]], dict[str, Any]]:
        """Lazily start in-container stdlib MCP bridge ONLY if task defines `mcp_servers`."""
        cfgs = serialize_mcp_server_configs(self.mcp_servers)
        if not cfgs:
            return [], {}, {}
        bridge_py = "/tmp/v3_scratch/mcp_bridge.py"
        cfg_json = "/tmp/v3_scratch/mcp_servers.json"
        ok1, err1 = await _write_container_bytes(env, bridge_py, CONTAINER_MCP_BRIDGE_SCRIPT.encode("utf-8"), step=0, log_limit=self._log_limit)
        ok2, err2 = await _write_container_bytes(env, cfg_json, json.dumps(cfgs, indent=2).encode("utf-8"), step=0, log_limit=self._log_limit)
        if not (ok1 and ok2):
            return [], {}, {"error": f"bridge write failed: {err1} {err2}"}

        start_cmd = (
            f"nohup python3 {shlex.quote(bridge_py)} {shlex.quote(cfg_json)} {self._mcp_port} "
            f">/tmp/v3_scratch/mcp_bridge.log 2>&1 & echo $! > /tmp/v3_scratch/mcp_bridge.pid"
        )
        t_st = time.monotonic()
        await _exec(env, start_cmd, timeout_sec=None)
        if time.monotonic() - t_st > 15.0:
            self._log_limit(0, "internal_timeout_mcp_start", 15, round(time.monotonic() - t_st, 2))

        # Poll /tools while the bridge PID is still alive (no fixed 50-try cutoff!)
        poll_py = (
            "import json, os, time, urllib.request\n"
            f"url='http://127.0.0.1:{self._mcp_port}/tools'\n"
            "pid_file='/tmp/v3_scratch/mcp_bridge.pid'\n"
            "log_file='/tmp/v3_scratch/mcp_bridge.log'\n"
            "err=''\n"
            "def _alive():\n"
            "  try:\n"
            "    p=int(open(pid_file).read().strip())\n"
            "    os.kill(p, 0)\n"
            "    return True\n"
            "  except Exception:\n"
            "    return False\n"
            "while True:\n"
            "  try:\n"
            "    print(urllib.request.urlopen(url).read().decode()); raise SystemExit(0)\n"
            "  except Exception as e:\n"
            "    err=str(e)\n"
            "    if not _alive():\n"
            "      log=''\n"
            "      try: log=open(log_file, errors='replace').read().strip()\n"
            "      except Exception: pass\n"
            "      msg=(err + (' | log: ' + log if log else '')).strip()\n"
            "      print(json.dumps({'tools':[], 'errors':{'bridge': msg}})); raise SystemExit(1)\n"
            "    time.sleep(0.5)\n"
        )
        t_poll = time.monotonic()
        rc, out, err = await _exec(env, f"python3 -c {shlex.quote(poll_py)}", timeout_sec=None)
        dt_poll = time.monotonic() - t_poll
        if dt_poll > 40.0:
            self._log_limit(0, "internal_timeout_mcp_bridge", 40, round(dt_poll, 2))
        try:
            payload = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
        except Exception:
            payload = {"tools": [], "errors": {"parse": (out or err)}}
        raw_tools = payload.get("tools") or []
        schemas, dispatch = mcp_tools_to_openai_schemas(raw_tools)
        info = {
            "servers": [c.get("name") for c in cfgs],
            "tool_count": len(schemas),
            "errors": payload.get("errors") or {},
            "rc": rc,
        }
        return schemas, dispatch, info

    async def _call_mcp_tool(
        self,
        env: BaseEnvironment,
        server: str,
        tool: str,
        args: dict[str, Any],
        *,
        step: int = 0,
    ) -> tuple[bool, str, str | list[str] | None]:
        req_payload = json.dumps({"server": server, "tool": tool, "arguments": args or {}})
        req_b64 = base64.b64encode(req_payload.encode("utf-8")).decode("ascii")
        call_py = (
            "import base64, urllib.request, urllib.error\n"
            f"data=base64.b64decode({req_b64!r})\n"
            f"req=urllib.request.Request('http://127.0.0.1:{self._mcp_port}/call', data=data, headers={{'Content-Type':'application/json'}})\n"
            "try:\n"
            "  print(urllib.request.urlopen(req).read().decode())\n"
            "except urllib.error.HTTPError as e:\n"
            "  print(e.read().decode())\n"
        )
        t0 = time.monotonic()
        rc, out, err = await _exec(env, f"python3 -c {shlex.quote(call_py)}", timeout_sec=None)
        dt = time.monotonic() - t0
        if dt > 135.0:
            self._log_limit(step, "internal_timeout_mcp_call", 135, round(dt, 2), server=server, tool=tool)
        if not out.strip():
            return False, f"MCP call failed (rc={rc}): {err}", None
        try:
            resp = json.loads(out.strip().splitlines()[-1])
        except Exception:
            return False, f"Invalid MCP bridge JSON: {out}", None
        if not resp.get("ok"):
            return False, f"MCP error ({server}:{tool}): {resp.get('error', 'unknown')}", None
        ok_r, txt_r, imgs_r = parse_mcp_call_result(resp.get("result"))
        return ok_r, txt_r, (imgs_r if imgs_r else None)

    async def _run_tool(
        self,
        env: BaseEnvironment,
        name: str,
        args: dict[str, Any],
        *,
        read_cache: dict[tuple[str, int, int], tuple[str, int]],
        round_num: int,
        mcp_dispatch: dict[str, tuple[str, str]] | None = None,
        readonly_scratch: str | None = None,
        active_shell_jobs: dict[str, dict[str, Any]] | None = None,
        image_meta_out: list[dict[str, Any]] | None = None,
        wait_until_meta_out: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, str, str | list[str] | None]:
        step = round_num + 1
        args = RS.normalize_tool_args(name, args)
        if mcp_dispatch and name in mcp_dispatch:
            sname, tname = mcp_dispatch[name]
            return await self._call_mcp_tool(env, sname, tname, args, step=step)

        if name == "list_files":
            rel = str(args.get("path") or ".")
            raw_depth = args.get("max_depth")
            depth_arg = "" if raw_depth is None else str(max(1, int(raw_depth)))
            if raw_depth is not None and int(raw_depth) > 4:
                self._log_limit(step, "list_files_depth", 4, int(raw_depth), path=rel)
            py_cmd = (
                f"if command -v python3 >/dev/null 2>&1; then "
                f"python3 -c {shlex.quote(_LIST_FILES_PY)} {shlex.quote(rel)} {shlex.quote(depth_arg)}; "
                f"else "
                f"if [ ! -e {shlex.quote(rel)} ]; then echo \"Path not found: {rel}\" >&2; exit 2; fi; "
                f"if [ -n {shlex.quote(depth_arg)} ]; then "
                f"find {shlex.quote(rel)} -maxdepth {shlex.quote(depth_arg)} | sort; "
                f"else "
                f"find {shlex.quote(rel)} | sort; "
                f"fi; fi"
            )
            t0 = time.monotonic()
            rc, out, err = await _exec(env, py_cmd, timeout_sec=None)
            dt = time.monotonic() - t0
            if dt > 25.0:
                self._log_limit(step, "internal_timeout_list_files", 25, round(dt, 2), path=rel)
            lines = out.splitlines()
            max_seen_depth = 0
            if lines and lines[0].startswith("__RAGE_META__:"):
                parts = lines[0].split(":")
                try:
                    max_seen_depth = int(parts[1])
                except Exception:
                    max_seen_depth = 0
                lines = lines[1:]
            lines = [ln for ln in lines if ln.strip()]
            if max_seen_depth > 4 and (raw_depth is None or int(raw_depth) <= 4):
                self._log_limit(step, "list_files_depth", 4, max_seen_depth, path=rel)
            if len(lines) > 300:
                self._log_limit(step, "list_files_entries", 300, len(lines), path=rel)
            if not lines:
                txt = err.strip() or "(empty)"
                return rc == 0, txt, None
            txt = "\n".join(lines)
            if err.strip():
                txt += f"\n\nErrors:\n{err.strip()}"
            return rc == 0 or bool(lines), txt, None

        if name == "search_text":
            query = str(args.get("query") or "")
            if not query:
                return False, "Error: `search_text` requires a non-empty `query` string.", None
            path = str(args.get("path") or ".")
            ctx = max(0, int(args["context_lines"])) if args.get("context_lines") is not None else 2
            max_count = int(args["max_count"]) if args.get("max_count") is not None else None
            max_lines = int(args["max_lines"]) if args.get("max_lines") is not None else None
            if ctx > 6:
                self._log_limit(step, "search_context_lines", 6, ctx, query=query)
            qq, qp = shlex.quote(query), shlex.quote(path)
            # Check path existence first so missing path returns a real error, never "No matches"!
            rc_ex, _, _ = await _exec(env, f"[ -e {qp} ]", timeout_sec=None)
            if rc_ex != 0:
                return False, f"Path not found: {path}", None
            norm_parts = set(os.path.normpath(path).split(os.sep))
            explicit_skip = bool(norm_parts & {".git", "node_modules"})
            skipped_note = ""
            if not explicit_skip:
                rc_sk, sk_found, _ = await _exec(
                    env,
                    f"for d in .git node_modules; do [ -d {qp}/\"$d\" ] && echo \"$d\"; done",
                    timeout_sec=None,
                )
                sk_list = [ln.strip() + "/" for ln in (sk_found or "").splitlines() if ln.strip()]
                if sk_list:
                    skipped_note = (
                        f"[Note: skipped {', '.join(sk_list)} — pass them explicitly as `path` to search inside.]"
                    )
            grep_case = "-i" if query == query.lower() else ""
            rg_mc = f"--max-count {max(1, max_count)} " if max_count is not None else ""
            gr_mc = f"-m {max(1, max_count)} " if max_count is not None else ""
            rg_ex = "" if explicit_skip else "--glob '!.git' --glob '!node_modules' "
            gr_ex = "" if explicit_skip else "--exclude-dir=.git --exclude-dir=node_modules "
            # Keep stderr (NO 2>/dev/null!), treat stray-NUL text logs as text (-a), include hidden/ignored on rg!
            cmd = (
                f"if command -v rg >/dev/null 2>&1; then "
                f"errf=/tmp/.rage_srch_err_$$; "
                f"rg -n --no-heading -S --hidden --no-ignore -a {rg_ex}-C {ctx} {rg_mc}{qq} {qp} 2>\"$errf\"; rc=$?; "
                f"if [ $rc -eq 2 ] && grep -qiE 'regex|parse|syntax|unclosed|unrecognized' \"$errf\" 2>/dev/null; then "
                f"rg -n --no-heading -S --hidden --no-ignore -a -F {rg_ex}-C {ctx} {rg_mc}{qq} {qp} 2>\"$errf\"; rc=$?; fi; "
                f"cat \"$errf\" >&2; rm -f \"$errf\"; exit $rc; "
                f"else "
                f"errf=/tmp/.rage_srch_err_$$; "
                f"grep -rnEa {grep_case} {gr_ex}{gr_mc}-C {ctx} -- {qq} {qp} 2>\"$errf\"; rc=$?; "
                f"if [ $rc -eq 2 ] && grep -qiE 'invalid|unmatched|regular expression|trailing' \"$errf\" 2>/dev/null; then "
                f"grep -rnFa {grep_case} {gr_ex}{gr_mc}-C {ctx} -- {qq} {qp} 2>\"$errf\"; rc=$?; fi; "
                f"cat \"$errf\" >&2; rm -f \"$errf\"; exit $rc; "
                f"fi"
            )
            t0 = time.monotonic()
            rc_s, out, err_s = await _exec(env, cmd, timeout_sec=None)
            dt = time.monotonic() - t0
            if dt > 30.0:
                self._log_limit(step, "internal_timeout_search_text", 30, round(dt, 2), query=query)
            err_clean = (err_s or "").strip()
            raw_lines = out.splitlines()
            # Collapse truly binary matched files (heavy NUL/control ratio) while keeping readable stray-NUL logs!
            file_lines: dict[str, list[str]] = {}
            file_bin_bad: dict[str, bool] = {}
            processed: list[str] = []
            for ln in raw_lines:
                m_f = re.match(r"^(.+?):(\d+):(.*)$", ln)
                if m_f:
                    fp, lno, content_s = m_f.group(1), m_f.group(2), m_f.group(3)
                    nul_cnt = content_s.count("\x00")
                    non_print = sum(1 for ch in content_s if (ord(ch) < 32 and ch not in ("\t", "\r", "\n")) or ord(ch) == 127)
                    is_heavy_bin = (nul_cnt > 3) or (len(content_s) >= 20 and (non_print / max(1, len(content_s))) > 0.25)
                    if is_heavy_bin:
                        file_bin_bad[fp] = True
                        file_lines.setdefault(fp, [])
                    else:
                        clean_ln = ln.replace("\x00", "\\0")
                        file_lines.setdefault(fp, []).append(clean_ln)
                        processed.append(clean_ln)
                elif "\x00" in ln:
                    # Single-file search output without filename prefix
                    nul_cnt = ln.count("\x00")
                    non_print = sum(1 for ch in ln if (ord(ch) < 32 and ch not in ("\t", "\r", "\n")) or ord(ch) == 127)
                    if (nul_cnt > 3) or (len(ln) >= 20 and (non_print / max(1, len(ln))) > 0.25):
                        processed.append(f"Binary file {path} matches")
                    else:
                        processed.append(ln.replace("\x00", "\\0"))
                else:
                    processed.append(ln)
            for fp in file_bin_bad:
                # Replace any lines belonging to this binary file with one clear message
                processed = [x for x in processed if not x.startswith(f"{fp}:")]
                processed.append(f"Binary file {fp} matches")
            # Deduplicate repeated "Binary file X matches" lines
            deduped: list[str] = []
            seen_bin: set[str] = set()
            for x in processed:
                if x.startswith("Binary file ") and x.endswith(" matches"):
                    if x in seen_bin:
                        continue
                    seen_bin.add(x)
                deduped.append(x)
            lines = deduped
            if not lines:
                if err_clean:
                    return False, err_clean + (f"\n{skipped_note}" if skipped_note else ""), None
                if rc_s not in (0, 1):
                    return False, f"Search failed (exit_code={rc_s})." + (f"\n{skipped_note}" if skipped_note else ""), None
                msg_nm = f"No matches for '{query}'."
                if skipped_note:
                    msg_nm += f"\n{skipped_note}"
                return True, msg_nm, None
            if len(lines) > 200:
                self._log_limit(step, "search_max_lines", 200, len(lines), query=query)
            max_line_len = max((len(ln) for ln in lines), default=0)
            if max_line_len > 240:
                self._log_limit(step, "search_line_chars", 240, max_line_len, query=query)
            per_file: Counter[str] = Counter()
            for ln in lines:
                m_f = re.match(r"^(.+?):\d+:", ln)
                if m_f:
                    per_file[m_f.group(1)] += 1
                elif re.match(r"^\d+:", ln):  # searching one file: no file name in front
                    per_file[path] += 1
            if per_file:
                top_file_count = max(per_file.values())
                if top_file_count > 20:
                    self._log_limit(step, "search_max_count_per_file", 20, top_file_count, query=query)
            if max_lines is None and "search_short" in RS.ON:
                max_lines = 60
            shown = lines[: max(1, max_lines)] if max_lines is not None else lines
            out_txt = "\n".join(shown)
            if len(shown) < len(lines) and "search_short" in RS.ON:
                out_txt += f"\n[{len(lines) - len(shown)} more lines not shown; pass a larger max_lines]"
            if skipped_note:
                out_txt += f"\n\n{skipped_note}"
            if err_clean:
                out_txt += f"\n\nErrors:\n{err_clean}"
            return True, out_txt, None

        if name == "read_file":
            path = str(args.get("path") or "").strip()
            if not path:
                return False, "Error: `read_file` requires a non-empty `path` string.", None
            req_start = args.get("start_line")
            req_end = args.get("end_line")
            force = bool(args.get("force") or False)
            q = shlex.quote(path)
            ext = Path(path).suffix.lower()
            if ext in _IMAGE_EXTS:
                ok_b, raw, err_b = await _read_container_bytes(env, path, step=step, log_limit=self._log_limit)
                if not ok_b:
                    return False, err_b, None
                data_url, info, meta = _encode_image_data_url_detailed(raw, ext, shrink=False)
                if meta.get("would_resize"):
                    self._log_limit(
                        step,
                        "image_resize_1800px",
                        1800,
                        max(int(meta.get("orig_width") or 0), int(meta.get("orig_height") or 0)),
                        bytes=meta.get("orig_bytes"),
                        path=path,
                    )
                if image_meta_out is not None:
                    image_meta_out.append(meta)
                est_img_tok = _estimate_image_tokens(int(meta.get("width") or 0), int(meta.get("height") or 0))
                return True, f"Loaded image `{path}` ({info}, ~{est_img_tok:,} est. tokens) — attached below for direct visual inspection.", data_url
            t_st = time.monotonic()
            rc_st, st_out, _ = await _exec(env, f"stat -c '%Y:%s' {q} 2>/dev/null || wc -c < {q} 2>/dev/null", timeout_sec=None)
            dt_st = time.monotonic() - t_st
            if dt_st > 15.0:
                self._log_limit(step, "internal_timeout_stat", 15, round(dt_st, 2), path=path)
            if rc_st != 0:
                return False, f"File not found: {path}", None
            sig = st_out.strip()
            ok_b, raw, err_b = await _read_container_bytes(env, path, step=step, log_limit=self._log_limit)
            if not ok_b:
                return False, err_b, None
            is_valid_utf8 = True
            try:
                decoded_text = raw.decode("utf-8")
            except UnicodeDecodeError:
                is_valid_utf8 = False
                decoded_text = raw.decode("utf-8", errors="replace")
            lines = decoded_text.splitlines()
            total_lines = len(lines)
            s_ln = max(1, int(req_start)) if req_start is not None else 1
            e_ln = max(s_ln, int(req_end)) if req_end is not None else max(s_ln, total_lines)
            if req_end is not None:
                e_ln = min(e_ln, total_lines) if total_lines > 0 else e_ln
            else:
                e_ln = total_lines
            key = (path, s_ln, e_ln)
            cached = read_cache.get(key)
            if not force and cached and cached[0] == sig:
                self._log_limit(step, "read_file_unchanged_cache", cached[1], step, path=path)
            if req_start is None and req_end is None and "smart_read" in RS.ON and (total_lines > 300 or len(decoded_text) > 16000):
                body = RS.smart_read_preview(path, lines, total_lines, len(decoded_text))
                shown_count = total_lines
            elif total_lines == 0:
                body = f"[{path}: empty file]"
                shown_count = 0
            elif s_ln > total_lines:
                body = f"[{path}: requested start_line={s_ln}, file has {total_lines} line(s)]"
                shown_count = 0
            else:
                sliced = lines[s_ln - 1 : e_ln]
                shown_count = len(sliced)
                header = f"[{path} lines {s_ln}-{s_ln + shown_count - 1} of {total_lines}]"
                body = header + "\n" + "\n".join(f"{s_ln + idx}: {ln}" for idx, ln in enumerate(sliced))
            if not is_valid_utf8:
                body += "\n[Note: file contains non-UTF-8 bytes (shown as replacement characters); edit_file preserves untouched bytes verbatim.]"
            if shown_count > 400:
                self._log_limit(step, "read_file_lines", 400, shown_count, path=path)
            if len(body) > 36000:
                self._log_limit(step, "read_file_chars", 36000, len(body), path=path)
            read_cache[key] = (sig, step)
            return True, body, None

        if name == "edit_file":
            if readonly_scratch is not None:
                return False, "Read-only audit/rescue mode: `edit_file` is disabled on workspace files.", None
            path = str(args.get("path") or args.get("file_path") or "").strip()
            if not path:
                return False, "Error: `edit_file` requires a non-empty `path` string.", None
            rep_all = bool(args.get("replace_all") or args.get("replaceAll") or False)
            raw_edits = args.get("edits")
            pairs: list[tuple[str, str]] = []
            if isinstance(raw_edits, list) and raw_edits:
                for item in raw_edits:
                    if not isinstance(item, dict):
                        continue
                    t_s = str(item.get("target") if "target" in item else (item.get("old_text") or item.get("oldText") or item.get("old_string") or ""))
                    r_s = str(item.get("replacement") if "replacement" in item else (item.get("new_text") or item.get("newText") or item.get("new_string") or ""))
                    pairs.append((t_s, r_s))
            else:
                t_s = str(args.get("target") if "target" in args else (args.get("old_text") or args.get("oldText") or args.get("old_string") or ""))
                r_s = str(args.get("replacement") if "replacement" in args else (args.get("new_text") or args.get("newText") or args.get("new_string") or ""))
                pairs.append((t_s, r_s))

            ok_b, raw, err_b = await _read_container_bytes(env, path, step=step, log_limit=self._log_limit)
            if not ok_b:
                return False, err_b, None
            with tempfile.TemporaryDirectory(prefix="v3_tb_edit_") as td:
                tmp_f = Path(td) / "target_file"
                tmp_f.write_bytes(raw)
                ok_e, msg_e = _ws_edit_file_batch(td, "target_file", pairs, replace_all=rep_all)
                if not ok_e:
                    return False, msg_e.replace("target_file", path), None
                new_bytes = tmp_f.read_bytes()
            ok_w, err_w = await _write_container_bytes(env, path, new_bytes, step=step, log_limit=self._log_limit)
            if not ok_w:
                return False, err_w, None
            return True, msg_e.replace("target_file", path) + (("\n" + RS.changed_lines(pairs)) if "edit_echo" in RS.ON else ""), None

        if name == "write_file":
            if readonly_scratch is not None:
                return False, "Read-only audit/rescue mode: `write_file` is disabled on workspace files.", None
            path = str(args.get("path") or "").strip()
            if not path:
                return False, "Error: `write_file` requires a non-empty `path` string.", None
            content = str(args.get("content") or "")
            overwrite_explicit = bool(args.get("overwrite")) if "overwrite" in args else False
            if not overwrite_explicit:
                ok_b, existing, _ = await _read_container_bytes(env, path, step=step, log_limit=self._log_limit)
                if ok_b:
                    n_lines = len(existing.decode("utf-8", errors="replace").splitlines())
                    if n_lines > 100:
                        self._log_limit(step, "write_file_overwrite_100_lines", 100, n_lines, path=path)
            ok_w, err_w = await _write_container_bytes(env, path, content.encode("utf-8"), step=step, log_limit=self._log_limit)
            if not ok_w:
                return False, err_w, None
            return True, f"Wrote {path} ({len(content)} chars).", None

        if name == "run_shell":
            cmd = str(args.get("command") or "")
            if not cmd.strip():
                return False, "Error: `run_shell` requires a non-empty `command` string.", None
            raw_wait = args.get("wait_sec") if args.get("wait_sec") is not None else args.get("timeout_sec")
            when_wait_ends = str(args.get("when_wait_ends") or "keep_running").strip().lower()
            if when_wait_ends not in ("keep_running", "stop"):
                return False, f"Error: invalid `when_wait_ends` value `{when_wait_ends}` (expected 'keep_running' or 'stop').", None
            show_first = int(args["show_first"]) if args.get("show_first") is not None else None
            show_last = int(args["show_last"]) if args.get("show_last") is not None else None
            wait_until = str(args["wait_until"]).strip() if args.get("wait_until") else None
            if readonly_scratch is not None:
                if _command_mutates_any_workspace_segment(cmd):
                    return (
                        False,
                        f"Blocked workspace-mutating shell command in read-only audit/rescue mode. "
                        f"Write any scratch files ONLY under `{readonly_scratch}/` (never mutate workspace files).",
                        None,
                    )
                wait_sec = max(1, int(raw_wait or 90))
            else:
                wait_sec = max(1, int(raw_wait or self._rs.wait_sec))
            if wait_sec > 1800:
                self._log_limit(step, "shell_timeout_max_1800", 1800, wait_sec)
            spill_dir = readonly_scratch or RS.SCRATCH
            job_id = uuid.uuid4().hex[:8]
            jres = await _run_shell_job(
                env,
                cmd,
                wait_sec,
                job_id,
                when_wait_ends=when_wait_ends,
                wait_until=wait_until,
                scratch_dir=spill_dir,
                step=step,
                log_limit=self._log_limit,
            )
            elapsed = float(jres.get("elapsed") or 0.0)
            if RS.ON & {"hw_log", "hw_foot"}:
                hw = jres.get("hw")
                if hw is None:
                    _ok_hw, _hw_b, _ = await _read_container_bytes(env, f"{spill_dir}/job_{job_id}.hw", step=step)
                    hw = RS.parse_hw(_hw_b.decode("utf-8", "replace")) if _ok_hw else {}
                RS.log_cmd(self.logs_dir, kind="command", step=step, job=job_id, waited_sec=round(elapsed, 3), exit=jres.get("rc"),
                           ended_by=jres.get("wait_ended_by"), out_chars=len(str(jres.get("stdout") or "")), command=cmd, **hw)
            wait_ended_by = str(jres.get("wait_ended_by") or ("command_exited" if jres.get("finished") else "wait_sec_elapsed"))
            if wait_until and wait_until_meta_out is not None:
                wait_until_meta_out.append({"ended_by": wait_ended_by, "waited_sec": round(elapsed, 2)})
            stdout_raw = str(jres.get("stdout") or "")
            stderr_raw = str(jres.get("stderr") or "")
            pid_s = str(jres.get("pid") or "?")
            if len(stdout_raw) > 7000:
                self._log_limit(step, "shell_stdout_chars", 7000, len(stdout_raw))
            if len(stderr_raw) > 3200:
                self._log_limit(step, "shell_stderr_chars", 3200, len(stderr_raw))
            if wait_until and wait_ended_by == "condition_met" and not jres.get("finished"):
                if active_shell_jobs is not None:
                    active_shell_jobs[job_id] = {
                        "job_id": job_id,
                        "pid": pid_s,
                        "pid_path": jres["pid_path"],
                        "rc_path": jres["rc_path"],
                        "out_path": jres["out_path"],
                        "err_path": jres["err_path"],
                        "sh_path": jres["sh_path"],
                        "cmd": cmd,
                        "started_step": step,
                    }
                raw_body = stdout_raw + (f"\nSTDERR:\n{stderr_raw}" if stderr_raw else "")
                if self._rs.shell_output_chars:
                    raw_body = RS.collapse_cr(raw_body)
                shown_body, was_sliced = (RS.head_tail(raw_body, self._rs.shell_output_chars, full_path=jres["out_path"]) if show_first is None and show_last is None else _slice_output_head_tail(raw_body, show_first=show_first, show_last=show_last))
                tail_note = (
                    f"\nWAIT_UNTIL SUCCEEDED after {elapsed:.1f}s (`{wait_until}`). "
                    f"Job {job_id}, PID {pid_s}, stdout: {jres['out_path']}, stderr: {jres['err_path']}. The command is still running."
                )
                if was_sliced:
                    tail_note += f"\n[Full logs saved: stdout {jres['out_path']} ({len(stdout_raw):,} chars), stderr {jres['err_path']} ({len(stderr_raw):,} chars)]"
                return True, (shown_body + tail_note).strip(), None
            if jres.get("stopped"):
                self._log_limit(step, "shell_stopped_by_agent", wait_sec, round(elapsed, 2), job_id=job_id)
                raw_body = stdout_raw + (f"\nSTDERR:\n{stderr_raw}" if stderr_raw else "")
                if self._rs.shell_output_chars:
                    raw_body = RS.collapse_cr(raw_body)
                shown_body, was_sliced = (RS.head_tail(raw_body, self._rs.shell_output_chars, full_path=jres["out_path"]) if show_first is None and show_last is None else _slice_output_head_tail(raw_body, show_first=show_first, show_last=show_last))
                wu_note = " (wait_sec elapsed before wait_until succeeded)" if wait_until else ""
                tail_note = f"\nSTOPPED after {wait_sec}s{wu_note} (when_wait_ends='stop'). Job {job_id}, PID {pid_s}, stdout: {jres['out_path']}, stderr: {jres['err_path']}."
                if was_sliced:
                    tail_note += f"\n[Full logs saved: stdout {jres['out_path']} ({len(stdout_raw):,} chars), stderr {jres['err_path']} ({len(stderr_raw):,} chars)]"
                return False, (shown_body + tail_note).strip(), None
            if jres.get("still_running"):
                self._log_limit(step, "shell_would_have_killed", min(wait_sec, 1800), round(elapsed, 2), job_id=job_id)
                if active_shell_jobs is not None:
                    active_shell_jobs[job_id] = {
                        "job_id": job_id,
                        "pid": pid_s,
                        "pid_path": jres["pid_path"],
                        "rc_path": jres["rc_path"],
                        "out_path": jres["out_path"],
                        "err_path": jres["err_path"],
                        "sh_path": jres["sh_path"],
                        "cmd": cmd,
                        "started_step": step,
                    }
                raw_body = stdout_raw + (f"\nSTDERR:\n{stderr_raw}" if stderr_raw else "")
                if self._rs.shell_output_chars:
                    raw_body = RS.collapse_cr(raw_body)
                shown_body, was_sliced = (RS.head_tail(raw_body, self._rs.shell_output_chars, full_path=jres["out_path"]) if show_first is None and show_last is None else _slice_output_head_tail(raw_body, show_first=show_first, show_last=show_last))
                wu_note = " (wait_sec elapsed before wait_until succeeded)" if wait_until else ""
                tail_note = f"\nSTILL RUNNING{wu_note}. Job {job_id}, PID {pid_s}, stdout: {jres['out_path']}, stderr: {jres['err_path']}. It was not stopped."
                if "job_stop" in RS.ON:
                    tail_note += f" To stop it and everything it started: kill -- -{pid_s}"
                if "job_stop" in RS.ON:
                    tail_note += f" To wait until it ends: while [ ! -f {jres['rc_path']} ] && grep -q . /proc/{pid_s}/cmdline 2>/dev/null; do sleep 1; done"
                if wait_ended_by == "idle":
                    tail_note += " It has used no processor time and printed nothing for 20s, so it may be stuck or waiting for something."
                if was_sliced:
                    tail_note += f"\n[Full logs saved: stdout {jres['out_path']} ({len(stdout_raw):,} chars), stderr {jres['err_path']} ({len(stderr_raw):,} chars)]"
                return True, (shown_body + tail_note).strip(), None
            if elapsed > 120.0 and wait_sec <= 120:
                self._log_limit(step, "shell_timeout_120", 120, round(elapsed, 2), job_id=job_id)
            if elapsed > 1800.0:
                self._log_limit(step, "shell_timeout_1800", 1800, round(elapsed, 2), job_id=job_id)
            rc = int(jres.get("rc") if jres.get("rc") is not None else 1)
            raw_body = stdout_raw + (f"\nSTDERR:\n{stderr_raw}" if stderr_raw else "")
            if self._rs.shell_output_chars:
                raw_body = RS.collapse_cr(raw_body)
            shown_body, was_sliced = (RS.head_tail(raw_body, self._rs.shell_output_chars, full_path=jres["out_path"]) if show_first is None and show_last is None else _slice_output_head_tail(raw_body, show_first=show_first, show_last=show_last))
            wu_hdr = f" (command exited after {elapsed:.1f}s before wait_until succeeded)" if (wait_until and wait_ended_by == "command_exited") else ""
            body = f"exit_code={rc}{wu_hdr}\n{shown_body}"
            if was_sliced:
                body += f"\n[Full logs saved: stdout {jres['out_path']} ({len(stdout_raw):,} chars), stderr {jres['err_path']} ({len(stderr_raw):,} chars)]"
            if "hw_foot" in RS.ON:
                body += RS.hw_foot(jres.get("hw") if jres.get("hw") is not None else hw)
            return (rc == 0), body.strip(), None

        return False, f"Unknown tool: {name}", None

    async def _probe_python_bin(self, env: BaseEnvironment) -> str:
        probe_cmd = (
            "for p in \"$(command -v python3 2>/dev/null)\" \"$(command -v python 2>/dev/null)\" "
            "/usr/bin/python3 /usr/local/bin/python3 /opt/conda/bin/python3 /root/.local/bin/python3; do "
            "if [ -n \"$p\" ] && [ -x \"$p\" ]; then "
            "\"$p\" -c 'import sys; print(sys.executable) if sys.version_info >= (3,7) else None' 2>/dev/null && break; "
            "fi; done"
        )
        try:
            rc, out, _ = await _exec(env, probe_cmd, timeout_sec=10)
            if rc == 0:
                for line in (out or "").splitlines():
                    line = line.strip()
                    if line.startswith("/"):
                        return line
        except Exception:
            pass
        return ""

    async def _probe_live_process_state(self, env: BaseEnvironment, py_bin: str) -> dict[str, Any]:
        if not py_bin:
            return {"ok": False}
        probe_py = (
            "import json, os\n"
            "from pathlib import Path\n"
            "listeners = []\n"
            "for proto, fp in (('tcp', '/proc/net/tcp'), ('tcp6', '/proc/net/tcp6')):\n"
            "    try:\n"
            "        for ln in Path(fp).read_text().splitlines()[1:]:\n"
            "            cols = ln.split()\n"
            "            if len(cols) >= 10 and cols[3] == '0A':\n"
            "                listeners.append({'proto': proto, 'addr': cols[1], 'inode': cols[9]})\n"
            "    except Exception:\n"
            "        pass\n"
            "try:\n"
            "    for ln in Path('/proc/net/unix').read_text().splitlines()[1:]:\n"
            "        cols = ln.split()\n"
            "        if len(cols) >= 8 and cols[3] == '00010000' and cols[5] == '01' and cols[7].startswith('/'):\n"
            "            listeners.append({'proto': 'unix', 'addr': cols[7], 'inode': cols[6]})\n"
            "except Exception:\n"
            "    pass\n"
            "mypid = os.getpid()\n"
            "skip = {'sh', 'bash', 'dash', 'ash', 'zsh', 'sleep', 'cat', 'ps'}\n"
            "daemons = []\n"
            "for ent in os.listdir('/proc'):\n"
            "    if not ent.isdigit():\n"
            "        continue\n"
            "    pid = int(ent)\n"
            "    if pid <= 1 or pid == mypid:\n"
            "        continue\n"
            "    try:\n"
            "        raw = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\\x00', b' ').decode('utf-8', 'replace').strip()\n"
            "    except Exception:\n"
            "        continue\n"
            "    if not raw:\n"
            "        continue\n"
            "    first = os.path.basename(raw.split()[0])\n"
            "    if first in skip:\n"
            "        continue\n"
            "    daemons.append({'pid': pid, 'cmd': raw[:120]})\n"
            "print(json.dumps({'ok': True, 'listeners': listeners, 'daemons': daemons}))\n"
        )
        cmd = f"{shlex.quote(py_bin)} -c {shlex.quote(probe_py)}"
        try:
            rc, out, _ = await _exec(env, cmd, timeout_sec=10)
            for line in reversed((out or "").splitlines()):
                line = line.strip()
                if line.startswith("{"):
                    return json.loads(line)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": False}

    async def _snap_cmd(self, env: BaseEnvironment, *args: str, py_bin: str = "python3", timeout_sec: int = 120) -> dict[str, Any]:
        cmd = f"{shlex.quote(py_bin)} /tmp/v3_scratch/snap.py " + " ".join(shlex.quote(a) for a in args)
        rc, out, err = await _exec(env, cmd, timeout_sec=timeout_sec)
        for line in reversed((out or "").splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except Exception:
                    pass
        return {"ok": False, "rc": rc, "out": (out or "")[-400:], "err": (err or "")[-400:]}

    # NOTE (v3.5.2): Disabled legacy multi-agent/harvest mode — still has old limits; clean before enabling.
    async def _run_harvest_mode(
        self,
        *,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
        port: int,
        active_tools: list[dict[str, Any]],
        mcp_dispatch: dict[str, tuple[str, str]],
        mcp_info: dict[str, Any],
        orient: str,
        skills_note: str,
        mcp_note: str,
    ) -> None:
        """Best-of-2 Candidate Harvesting (`testsuite` or `duel`) with clean T0 snapshot/restore."""
        t0_wall = time.monotonic()
        total_tel = SubMuseTelemetry()
        harvest_meta: dict[str, Any] = {"mode": self._harvest_mode, "candidates": {}}
        trace_events: list[dict[str, Any]] = []

        def _sync_harvest_context() -> None:
            context.n_input_tokens = total_tel.prompt_tokens
            context.n_cache_tokens = total_tel.cached_tokens
            context.n_output_tokens = total_tel.completion_tokens
            context.cost_usd = total_tel.cost_usd
            context.metadata = {
                "harness": "rage-code",
                "display_name": "RAGE Code",
                "version": self.version(),
                "git_commit": loaded_commit,
                "loaded_from": loaded_from,
                "model": self._slug,
                "provider_lock": self._provider_lock,
                "reasoning_effort": self._reasoning_effort,
                "rounds": total_tel.rounds,
                "reasoning_tokens": total_tel.reasoning_tokens,
                "mcp": mcp_info if mcp_info else None,
                "harvest": harvest_meta,
            }

        py_bin = "python3"

        def _make_ro_exec(scratch_dir: str, *, allow_switch: bool = False):
            scache: dict[tuple[str, int, int], tuple[str, int]] = {}

            async def _exec_sub(tname: str, targs: dict[str, Any], r_idx: int) -> tuple[bool, str, str | None]:
                if allow_switch and tname == "switch_candidate":
                    cand = str(targs.get("candidate") or "").strip()
                    if cand not in ("cand_1", "cand_2"):
                        return False, "candidate must be 'cand_1' or 'cand_2'", None
                    res = await self._snap_cmd(environment, "restore", "/tmp/.v3_snap", cand, py_bin=py_bin)
                    scache.clear()
                    return bool(res.get("ok")), f"Restored workspace to `{cand}`: {json.dumps(res)}", None
                return await self._run_tool(
                    environment,
                    tname,
                    targs,
                    read_cache=scache,
                    round_num=r_idx,
                    mcp_dispatch=None,
                    readonly_scratch=scratch_dir,
                )

            return _exec_sub

        async def _run_clean_candidate(label: str, temperature: float, top_p: float) -> tuple[SubMuseTelemetry, list[str]]:
            """Run one completely fresh, isolated Pure v3.4 attempt from the current workspace state."""
            ct0 = time.monotonic()
            sid = f"tb_{label}_{uuid.uuid4().hex[:8]}"
            mprof = get_model_profile(self._model_key)
            prof = TuningProfile(
                temperature=temperature,
                top_p=top_p,
                max_tokens=32768,
                thinking_level=self._reasoning_effort,  # type: ignore[arg-type]
            )
            prof.max_tokens = int(mprof.get("max_tokens") or 65536)
            set_session_profile(sid, prof, loaded_context_length=262144)
            reset_turn_stats(sid)

            user_msg = f"=== CONTAINER ORIENTATION ===\n{orient.strip()}{skills_note}{mcp_note}\n\n---\nTASK INSTRUCTION:\n{instruction}"
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            read_cache: dict[tuple[str, int, int], tuple[str, int]] = {}
            error_streak: dict[str, int] = {}
            recent_state_sigs: deque[str] = deque(maxlen=32)
            spin_nudged = False
            spin_warned_12 = False
            consec_infra_errors = 0
            cand_stopped_reason = "max_rounds"
            cand_llm_sec = 0.0
            cand_tools_sec = 0.0
            cand_timeouts = 0
            edited_files: list[str] = []
            pkg_installs = False
            dirty_since_verify = False
            verify_nudges = 0
            noop_nudges = 0
            empty_or_len_retries = 0
            consec_len_hits = 0
            tool_count = 0
            tool_errors = 0
            current_effort = self._reasoning_effort
            base_url = f"http://127.0.0.1:{port}/lmstudio-proxy/{sid}/v1/chat/completions"
            req_timeout = httpx.Timeout(connect=15.0, read=600.0, write=30.0, pool=15.0)
            compact_budget = int(mprof.get("compact_chars") or 450000)

            async with httpx.AsyncClient(timeout=req_timeout, trust_env=False) as client:
                _h_max_rounds = self._max_rounds if self._max_rounds is not None else 1000
                for _round in range(_h_max_rounds):
                    if _compact_old_tool_messages(messages, char_budget=compact_budget, keep_recent_msgs=10):
                        read_cache.clear()
                    req_body = {
                        "model": self._model_key,
                        "messages": messages,
                        "tools": active_tools,
                        "tool_choice": "auto",
                        "reasoning_effort": current_effort,
                        "stream": False,
                    }
                    resp = None
                    t_c_r0 = time.monotonic()
                    for _net_try in range(6):
                        try:
                            resp = await client.post(base_url, json=req_body)
                            if resp.status_code == 200:
                                break
                            if resp.status_code in _RETRYABLE_HTTP_STATUSES and _net_try < 5:
                                await asyncio.sleep(_BACKOFF_DELAYS[_net_try])
                                continue
                            break
                        except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError):
                            if _net_try < 5:
                                await asyncio.sleep(_BACKOFF_DELAYS[_net_try])
                                continue
                            resp = None
                    cand_llm_sec += time.monotonic() - t_c_r0
                    if resp is None:
                        cand_stopped_reason = "network_exhausted"
                        break
                    if resp.status_code != 200:
                        cand_stopped_reason = f"http_error_{resp.status_code}"
                        break
                    data = resp.json()
                    choice = (data.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    content = str(msg.get("content") or "").strip()
                    reasoning = str(msg.get("reasoning") or msg.get("reasoning_content") or "")
                    reasoning_details = msg.get("reasoning_details")
                    tool_calls = msg.get("tool_calls") or []
                    finish_reason = str(choice.get("finish_reason") or "")

                    if not tool_calls:
                        if (finish_reason == "length" or not content) and empty_or_len_retries < 3 and _round < _h_max_rounds - 1:
                            empty_or_len_retries += 1
                            consec_len_hits = (consec_len_hits + 1) if finish_reason == "length" else 0
                            if consec_len_hits >= 2:
                                current_effort = _step_down_effort(current_effort)
                            if content:
                                messages.append({"role": "assistant", "content": content})
                            messages.append({"role": "user", "content": "[Harness Continuation] Continue concisely from where you left off."})
                            continue
                        if dirty_since_verify and verify_nudges == 0 and _round < _h_max_rounds - 1:
                            verify_nudges += 1
                            messages.append({"role": "assistant", "content": content})
                            messages.append({"role": "user", "content": "[Harness Verification Gate] Run a clean non-mutating check verifying your final outputs before concluding."})
                            continue
                        if not edited_files and tool_count <= 2 and noop_nudges == 0 and _round < _h_max_rounds - 1:
                            noop_nudges += 1
                            messages.append({"role": "assistant", "content": content})
                            messages.append({"role": "user", "content": "[Harness Check] Confirm you completed and verified the task inside the container using tools."})
                            continue
                        cand_stopped_reason = "completed"
                        break

                    consec_len_hits = 0
                    assistant_tc_msg: dict[str, Any] = {"role": "assistant", "content": content or None, "tool_calls": tool_calls}
                    if "no_echo_reasoning" not in RS.ON:
                        if reasoning_details:
                            assistant_tc_msg["reasoning_details"] = reasoning_details
                        elif reasoning:
                            assistant_tc_msg["reasoning"] = reasoning
                    messages.append(assistant_tc_msg)

                    pending: list[tuple[str, str, dict[str, Any]]] = []
                    for tc in tool_calls:
                        tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
                        fn = tc.get("function") or {}
                        tname = str(fn.get("name") or "")
                        raw_a = fn.get("arguments") or "{}"
                        try:
                            targs = json.loads(raw_a) if isinstance(raw_a, str) else dict(raw_a)
                        except Exception:
                            targs = {}
                        pending.append((tc_id, tname, targs))

                    read_idx = [i for i, p in enumerate(pending) if p[1] in PARALLEL_SAFE_TOOLS]
                    write_idx = [i for i, p in enumerate(pending) if p[1] not in PARALLEL_SAFE_TOOLS]
                    results_map: dict[int, tuple[bool, str, str | None]] = {}
                    t_c_tools0 = time.monotonic()
                    if read_idx:
                        r_res = await asyncio.gather(
                            *(self._run_tool(environment, pending[i][1], pending[i][2], read_cache=read_cache, round_num=_round, mcp_dispatch=mcp_dispatch) for i in read_idx),
                            return_exceptions=True,
                        )
                        for i, r in zip(read_idx, r_res):
                            results_map[i] = (False, str(r), None) if isinstance(r, Exception) else r
                    for i in write_idx:
                        try:
                            results_map[i] = await self._run_tool(environment, pending[i][1], pending[i][2], read_cache=read_cache, round_num=_round, mcp_dispatch=mcp_dispatch)
                        except Exception as exc:
                            results_map[i] = (False, str(exc), None)
                    cand_tools_sec += time.monotonic() - t_c_tools0

                    pending_images: list[tuple[str, str]] = []
                    hit_hard_spin = False
                    for i, (tc_id, tname, targs) in enumerate(pending):
                        ok, out, img_url = results_map[i]
                        if img_url:
                            pending_images.append((str(targs.get("path") or tname), img_url))
                        tool_count += 1
                        if tname == "run_shell" and ("TIMED OUT after" in out or "exit_code=124" in out):
                            cand_timeouts += 1
                        if not ok and _is_container_infra_error(out):
                            consec_infra_errors += 1
                            if consec_infra_errors >= 3:
                                cand_stopped_reason = "container_infra_dead"
                                harvest_meta.setdefault("infra_errors", []).append(out[:250])
                                raise RuntimeError(
                                    f"Container/Docker unreachable after {consec_infra_errors} consecutive errors: {out[:200]}"
                                )
                        else:
                            consec_infra_errors = 0
                        state_key = hashlib.md5(f"{tname}|{json.dumps(targs, sort_keys=True, default=str)[:300]}|{ok}|{out[:400]}".encode("utf-8", errors="ignore")).hexdigest()[:12]
                        recent_state_sigs.append(state_key)
                        dup_count = recent_state_sigs.count(state_key)
                        if dup_count >= 25:
                            hit_hard_spin = True
                        elif dup_count == 12 and not spin_warned_12:
                            spin_warned_12 = True
                            out += "\n\n[Harness Spin Warning: Identical tool call + identical output repeated 12 times. Change approach or stop.]"
                        elif dup_count >= 6 and not spin_nudged:
                            spin_nudged = True
                            out += "\n\n[Harness Spin Guard: Identical tool call + identical output repeated 6+ times. Pivot immediately.]"
                        if ok:
                            error_streak[tname] = 0
                            if tname in ("edit_file", "write_file"):
                                ep = str(targs.get("path") or targs.get("file_path") or "")
                                if ep and not ep.startswith("/tmp/"):
                                    edited_files.append(ep)
                                    dirty_since_verify = True
                            elif tname == "run_shell":
                                sh_cmd = str(targs.get("command") or "")
                                if re.search(
                                    r"\b(apt-get\s+install|apt\s+install|pip3?\s+install|uv\s+pip\s+install|npm\s+install|npm\s+ci|cargo\s+install|conda\s+install)\b",
                                    sh_cmd,
                                ):
                                    pkg_installs = True
                                dirty_since_verify = _shell_command_mutates_tail(sh_cmd)
                        else:
                            tool_errors += 1
                            error_streak[tname] = error_streak.get(tname, 0) + 1
                            if error_streak[tname] >= 2:
                                out += f"\n\n[Harness Stall Guard: {error_streak[tname]} consecutive `{tname}` errors — inspect carefully and change approach.]"
                        messages.append({"role": "tool", "tool_call_id": tc_id, "name": tname, "content": _cap_tool_output(out, 40000)})
                    if pending_images:
                        messages.append(_format_pending_images_message(pending_images))
                    if hit_hard_spin:
                        cand_stopped_reason = "exact_spin_25"
                        break

            tel_d = get_session_proxy_state(sid).turn_telemetry_dict()
            c_tel = SubMuseTelemetry(
                prompt_tokens=int(tel_d.get("prompt_tokens") or 0),
                cached_tokens=int(tel_d.get("cached_tokens") or 0),
                completion_tokens=int(tel_d.get("completion_tokens") or 0),
                reasoning_tokens=int(tel_d.get("reasoning_tokens") or 0),
                cost_usd=float(tel_d.get("cost_usd") or 0.0),
                rounds=int(tel_d.get("rounds") or 0),
                duration_sec=time.monotonic() - ct0,
            )
            total_tel.add(c_tel)
            harvest_meta["candidates"][label] = {
                "temperature": temperature,
                "tool_count": tool_count,
                "tool_errors": tool_errors,
                "edited_files_count": len(edited_files),
                "pkg_installs_detected": pkg_installs,
                "stopped_reason": cand_stopped_reason,
                "llm_total_sec": round(cand_llm_sec, 2),
                "tools_total_sec": round(cand_tools_sec, 2),
                "shell_timeouts": cand_timeouts,
                **c_tel.to_dict(),
            }
            _sync_harvest_context()
            return c_tel, list(edited_files)

        try:
            # 1. Discover python3 interpreter, install snapshot script, and record clean T0 state
            py_bin = await self._probe_python_bin(environment)
            _, pwd_out, _ = await _exec(environment, "pwd", timeout_sec=10)
            pwd_dir = (pwd_out or "/app").strip().splitlines()[0]
            roots = extract_instruction_roots(instruction, pwd_dir)

            init_res: dict[str, Any] = {"ok": False, "error": "python3_not_found"}
            if py_bin:
                await _write_container_bytes(environment, "/tmp/v3_scratch/snap.py", CONTAINER_SNAPSHOT_SCRIPT.encode("utf-8"))
                init_res = await self._snap_cmd(environment, "init", "/tmp/.v3_snap", *roots, py_bin=py_bin)
            harvest_meta["python_bin"] = py_bin or None
            harvest_meta["t0_snapshot"] = init_res
            trace_events.append({"event": "t0_init", **init_res})

            # Graceful 1x fallback if container has no usable Python or T0 snapshot failed
            if not py_bin or not init_res.get("ok"):
                await _run_clean_candidate("cand_1", temperature=0.40, top_p=0.90)
                harvest_meta["winner"] = "cand_1"
                harvest_meta["decision_reason"] = "snapshot_unavailable_fallback_1x"
                harvest_meta["wall_sec"] = round(time.monotonic() - t0_wall, 1)
                _sync_harvest_context()
                return

            tracked_roots = list(init_res.get("roots") or roots)
            t0_live_state = await self._probe_live_process_state(environment, py_bin)

            # 2. Method 1 (`testsuite`): Author blind T0 black-box acceptance test suite BEFORE Attempt 1
            suite_script = ""
            if self._harvest_mode == "testsuite":
                await _exec(environment, "mkdir -p /tmp/v3_harvest_suite", timeout_sec=10)
                ta_res = await run_t0_blind_test_author(
                    proxy_port=port,
                    model_key=self._model_key,
                    instruction=instruction,
                    orient=orient,
                    readonly_tools=_TB_SUBAGENT_READONLY_TOOLS,
                    tool_executor=_make_ro_exec("/tmp/v3_harvest_suite"),
                    reasoning_effort="high",
                )
                total_tel.add(ta_res.telemetry)
                suite_script = ta_res.script_path
                harvest_meta["t0_test_author"] = {
                    "script_path": suite_script,
                    "summary": ta_res.summary[:1500],
                    **ta_res.telemetry.to_dict(),
                }
                trace_events.append({"event": "t0_suite_authored", "script": suite_script, "cost": ta_res.telemetry.cost_usd})
                _sync_harvest_context()

            # 3. Attempt 1 (cand_1, exact Plain v3.4 parity: temp=0.40, top_p=0.90)
            _, c1_edited = await _run_clean_candidate("cand_1", temperature=0.40, top_p=0.90)

            # Live-daemon safety guard (protects hot server takeover tasks like kv-live-surgery)
            cand1_live_state = await self._probe_live_process_state(environment, py_bin)
            live_changed, live_reason = live_process_state_changed(t0_live_state, cand1_live_state)
            if live_changed:
                harvest_meta["winner"] = "cand_1"
                harvest_meta["decision_reason"] = f"live_process_state_fallback_1x ({live_reason})"
                harvest_meta["live_process_guard"] = {"triggered": True, "reason": live_reason}
                harvest_meta["wall_sec"] = round(time.monotonic() - t0_wall, 1)
                trace_events.append({"event": "live_process_guard_bailout", "reason": live_reason})
                _sync_harvest_context()
                return

            s1 = await self._snap_cmd(environment, "save", "/tmp/.v3_snap", "cand_1", py_bin=py_bin)
            harvest_meta["candidates"]["cand_1"]["snapshot"] = s1
            trace_events.append({"event": "cand_1_saved", **s1})

            # Snapshot completeness & untracked-edit bailout guards (never overwrite a clean cand_1!)
            if (
                not s1.get("ok")
                or int(s1.get("unsaved_count") or 0) > 0
                or int(s1.get("modified_unbacked_t0") or 0) > 0
            ):
                harvest_meta["winner"] = "cand_1"
                harvest_meta["decision_reason"] = "cand1_snapshot_incomplete_fallback_1x"
                harvest_meta["wall_sec"] = round(time.monotonic() - t0_wall, 1)
                trace_events.append({"event": "cand1_snapshot_incomplete_bailout", **s1})
                _sync_harvest_context()
                return

            outside_edits = []
            for ep in c1_edited:
                norm_ep = os.path.normpath(ep if ep.startswith("/") else os.path.join(pwd_dir, ep))
                if not any(norm_ep == r or norm_ep.startswith(r.rstrip("/") + "/") for r in tracked_roots):
                    outside_edits.append(norm_ep)
            c1_delta_count = int(s1.get("created") or 0) + int(s1.get("modified") or 0) + int(s1.get("deleted") or 0)
            if outside_edits or (c1_edited and c1_delta_count == 0):
                harvest_meta["winner"] = "cand_1"
                harvest_meta["decision_reason"] = "untracked_edits_fallback_1x"
                harvest_meta["untracked_edits"] = outside_edits[:20]
                harvest_meta["wall_sec"] = round(time.monotonic() - t0_wall, 1)
                trace_events.append({"event": "untracked_edits_bailout", "outside": outside_edits[:20], "delta_count": c1_delta_count})
                _sync_harvest_context()
                return

            # Score cand_1 on T0 suite if `testsuite` mode; early-exit on 100% pass!
            p1, t1, out1 = 0, 0, ""
            if self._harvest_mode == "testsuite" and suite_script:
                _, so1, se1 = await _exec(environment, f"{shlex.quote(py_bin)} {shlex.quote(suite_script)}", timeout_sec=120)
                out1 = (so1 + ("\n" + se1 if se1 else "")).strip()
                p1, t1 = parse_harvest_suite_score(out1)
                harvest_meta["candidates"]["cand_1"]["suite_score"] = {"passed": p1, "total": t1, "tail": out1[-1200:]}
                trace_events.append({"event": "cand_1_scored", "passed": p1, "total": t1})
                if t1 >= 3 and p1 == t1:
                    harvest_meta["winner"] = "cand_1"
                    harvest_meta["decision_reason"] = f"early_exit_perfect_suite ({p1}/{t1})"
                    _sync_harvest_context()
                    return

            # 4. Restore clean T0 & run fresh Attempt 2 (configurable temp; default 0.55 for sharp diversity)
            rst_t0 = await self._snap_cmd(environment, "restore", "/tmp/.v3_snap", "t0", py_bin=py_bin)
            if not rst_t0.get("ok") or rst_t0.get("t0_incomplete"):
                rst_back = await self._snap_cmd(environment, "restore", "/tmp/.v3_snap", "cand_1", py_bin=py_bin)
                harvest_meta["winner"] = "cand_1"
                harvest_meta["decision_reason"] = "t0_restore_incomplete_fallback_1x"
                harvest_meta["restore_winner"] = rst_back
                harvest_meta["wall_sec"] = round(time.monotonic() - t0_wall, 1)
                trace_events.append({"event": "t0_restore_incomplete_bailout", **rst_t0})
                _sync_harvest_context()
                return

            try:
                cand2_temp = float(os.environ.get("RAGE_DUEL_CAND2_TEMP", "0.55"))
            except ValueError:
                cand2_temp = 0.55
            await _run_clean_candidate("cand_2", temperature=cand2_temp, top_p=0.92)
            s2 = await self._snap_cmd(environment, "save", "/tmp/.v3_snap", "cand_2", py_bin=py_bin)
            harvest_meta["candidates"]["cand_2"]["snapshot"] = s2
            trace_events.append({"event": "cand_2_saved", **s2})

            if not s2.get("ok") or int(s2.get("unsaved_count") or 0) > 0:
                rst_back = await self._snap_cmd(environment, "restore", "/tmp/.v3_snap", "cand_1", py_bin=py_bin)
                harvest_meta["winner"] = "cand_1"
                harvest_meta["decision_reason"] = "cand2_snapshot_incomplete_fallback_cand1"
                harvest_meta["restore_winner"] = rst_back
                harvest_meta["wall_sec"] = round(time.monotonic() - t0_wall, 1)
                trace_events.append({"event": "cand2_snapshot_incomplete_bailout", **s2})
                _sync_harvest_context()
                return

            # 5. Diff cand_1 vs cand_2
            diff_info = await self._snap_cmd(environment, "diff", "/tmp/.v3_snap", "cand_1", "cand_2", py_bin=py_bin)
            harvest_meta["diff"] = {
                "identical": bool(diff_info.get("identical")),
                "identical_count": diff_info.get("identical_count", 0),
                "differing_files": diff_info.get("differing_files") or [],
                "diff_truncated": bool(diff_info.get("diff_truncated")),
            }
            trace_events.append({"event": "diff", "identical": diff_info.get("identical"), "n_diff": len(diff_info.get("differing_files") or [])})

            winner = "cand_1"
            if diff_info.get("identical"):
                harvest_meta["decision_reason"] = "identical_candidates_zero_judge_cost"
            else:
                extra_scores = ""
                need_adjudicator = True
                if self._harvest_mode == "testsuite" and suite_script:
                    _, so2, se2 = await _exec(environment, f"{shlex.quote(py_bin)} {shlex.quote(suite_script)}", timeout_sec=120)
                    out2 = (so2 + ("\n" + se2 if se2 else "")).strip()
                    p2, t2 = parse_harvest_suite_score(out2)
                    harvest_meta["candidates"]["cand_2"]["suite_score"] = {"passed": p2, "total": t2, "tail": out2[-1200:]}
                    trace_events.append({"event": "cand_2_scored", "passed": p2, "total": t2})
                    if t1 > 0 and t2 > 0 and p1 != p2:
                        winner = "cand_1" if p1 > p2 else "cand_2"
                        harvest_meta["decision_reason"] = f"mechanical_suite_score (cand_1={p1}/{t1} vs cand_2={p2}/{t2})"
                        need_adjudicator = False
                    else:
                        extra_scores = f"cand_1: {p1}/{t1}\n{out1[-1500:]}\n\ncand_2: {p2}/{t2}\n{out2[-1500:]}"

                if need_adjudicator:
                    await _exec(environment, "mkdir -p /tmp/v3_duel", timeout_sec=10)
                    adj = await run_disagreement_adjudicator(
                        proxy_port=port,
                        model_key=self._model_key,
                        instruction=instruction,
                        diff_summary=str(diff_info.get("diff_summary") or ""),
                        differing_files=list(diff_info.get("differing_files") or []),
                        extra_scores_note=extra_scores,
                        readonly_tools=_TB_SUBAGENT_READONLY_TOOLS,
                        tool_executor=_make_ro_exec("/tmp/v3_duel", allow_switch=True),
                        reasoning_effort="xhigh",
                        diff_truncated=bool(diff_info.get("diff_truncated")),
                    )
                    total_tel.add(adj.telemetry)
                    winner = adj.winner
                    harvest_meta["adjudicator"] = {
                        "winner": adj.winner,
                        "verdict_explicit": adj.verdict_explicit,
                        "rationale": adj.rationale,
                        **adj.telemetry.to_dict(),
                    }
                    harvest_meta["decision_reason"] = (
                        "disagreement_adjudicator"
                        if adj.verdict_explicit
                        else "disagreement_adjudicator_no_explicit_verdict_default_cand1"
                    )
                    trace_events.append(
                        {
                            "event": "adjudicator",
                            "winner": winner,
                            "verdict_explicit": adj.verdict_explicit,
                            "cost": adj.telemetry.cost_usd,
                        }
                    )

            # 6. Restore chosen winner cleanly to workspace before Harbor grades
            rst = await self._snap_cmd(environment, "restore", "/tmp/.v3_snap", winner, py_bin=py_bin)
            harvest_meta["winner"] = winner
            harvest_meta["restore_winner"] = rst

            # 7. Export losing candidate snapshot tarball for offline dual-grading (never visible to agent/judge)
            export_enabled = os.environ.get("RAGE_EXPORT_CANDIDATES", "1").strip().lower() not in ("0", "false", "no")
            if export_enabled and not diff_info.get("identical") and s2.get("ok"):
                loser = "cand_2" if winner == "cand_1" else "cand_1"
                try:
                    rc_sz, out_sz, _ = await _exec(
                        environment,
                        f"du -sb {shlex.quote(f'/tmp/.v3_snap/cand_{loser}')} 2>/dev/null | cut -f1",
                        timeout_sec=30,
                    )
                    loser_bytes = int((out_sz or "0").strip().splitlines()[0]) if rc_sz == 0 and (out_sz or "").strip() else 0
                    if loser_bytes <= 1_500_000_000:
                        tar_remote = "/tmp/v3_scratch/loser_snapshot.tar"
                        rc_t, _, err_t = await _exec(
                            environment,
                            f"tar -cf {shlex.quote(tar_remote)} -C /tmp/.v3_snap {shlex.quote(f'cand_{loser}')} -C /tmp/v3_scratch snap.py",
                            timeout_sec=180,
                        )
                        if rc_t == 0:
                            self.logs_dir.mkdir(parents=True, exist_ok=True)
                            tar_name = f"snapshot_{loser}.tar"
                            tar_local = self.logs_dir / tar_name
                            await environment.download_file(tar_remote, tar_local)
                            await _exec(environment, f"rm -f {shlex.quote(tar_remote)}", timeout_sec=15)
                            harvest_meta["exported_loser"] = {
                                "ok": True,
                                "candidate": loser,
                                "tar_file": tar_name,
                                "bytes": tar_local.stat().st_size,
                            }
                            trace_events.append({"event": "exported_loser", "candidate": loser, "bytes": tar_local.stat().st_size})
                        else:
                            harvest_meta["exported_loser"] = {"ok": False, "candidate": loser, "error": f"tar_rc={rc_t}: {err_t[:200]}"}
                    else:
                        harvest_meta["exported_loser"] = {"ok": False, "candidate": loser, "error": f"too_large:{loser_bytes}"}
                except Exception as exc:
                    harvest_meta["exported_loser"] = {"ok": False, "candidate": loser, "error": str(exc)[:300]}

            harvest_meta["wall_sec"] = round(time.monotonic() - t0_wall, 1)
            _sync_harvest_context()
        finally:
            _sync_harvest_context()
            try:
                self.logs_dir.mkdir(parents=True, exist_ok=True)
                (self.logs_dir / "rage_trace.json").write_text(
                    json.dumps({"metadata": context.metadata, "trace": trace_events}, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        token = _CTX.set(await model_size(self._slug))
        active_sw, active_prof = RS.effective_switches(self._model_key or self._slug, RS.ON)
        prev_sw = RS.set_active(active_sw)
        self._active_profile = active_prof
        try:
            await self._run_model(instruction, environment, context)
        finally:
            RS.set_active(prev_sw)
            _CTX.reset(token)

    async def _run_model(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        instruction = RS.audit_instruction(instruction)
        loaded_commit = _get_loaded_commit()
        loaded_from = str(Path(__file__).resolve())
        print(f"[RAGE Code] version={self.version()} commit={loaded_commit} profile={getattr(self, '_active_profile', 'manual')} file={loaded_from}", flush=True)
        port = _ensure_proxy_server()
        sid = f"tb_{uuid.uuid4().hex[:10]}"
        mprof = get_model_profile(self._model_key)
        prof = TuningProfile(
            temperature=0.4,
            top_p=0.9,
            max_tokens=32768,
            thinking_level=self._reasoning_effort,  # type: ignore[arg-type]
        )
        prof.max_tokens = int(mprof.get("max_tokens") or 65536)
        set_session_profile(sid, prof, loaded_context_length=262144)
        reset_turn_stats(sid)

        # Optional lazy MCP bridge (0 overhead when task has no mcp_servers)
        mcp_schemas, mcp_dispatch, mcp_info = await self._setup_mcp_bridge(environment)
        self._rs = RS.Settings()
        active_tools = [*RS.tools(_TB_TOOLS), *mcp_schemas]

        # Turn-1 dynamic orientation outside the frozen system prefix (no hidden cuts!)
        t_or0 = time.monotonic()
        _, orient, _ = await _exec(environment, RS.orient_cmd(instruction), timeout_sec=None)
        if time.monotonic() - t_or0 > 15.0:
            self._log_limit(0, "internal_timeout_orient", 15, round(time.monotonic() - t_or0, 2))
        skills_note = ""
        if self.skills_dir:
            t_sk0 = time.monotonic()
            _, sk_out, _ = await _exec(
                environment,
                f"find {shlex.quote(str(self.skills_dir))} -name 'SKILL.md' 2>/dev/null | sort",
                timeout_sec=None,
            )
            if time.monotonic() - t_sk0 > 15.0:
                self._log_limit(0, "internal_timeout_skills", 15, round(time.monotonic() - t_sk0, 2))
            if sk_out.strip():
                skills_note = f"\n\n=== AVAILABLE SKILLS ({self.skills_dir}) ===\nUse `read_file` on any relevant SKILL.md:\n{sk_out.strip()}"
        mcp_note_parts: list[str] = []
        if mcp_schemas:
            names_list = ", ".join(t["function"]["name"] for t in mcp_schemas)
            mcp_note_parts.append(
                f"=== CONNECTED MCP TOOLS ({len(mcp_schemas)}) ===\nAvailable directly as tools: {names_list}"
            )
        if mcp_info:
            mcp_errs = dict(mcp_info.get("errors") or {})
            if mcp_info.get("error"):
                mcp_errs.setdefault("bridge", str(mcp_info["error"]))
            for cname, cerr in mcp_errs.items():
                mcp_note_parts.append(
                    f'Connector "{cname}" did not start: {cerr}. Log: /tmp/v3_scratch/mcp_bridge.log'
                )
        mcp_note = ("\n\n" + "\n".join(mcp_note_parts)) if mcp_note_parts else ""

        # Feature-flagged Best-of-2 Candidate Harvesting (`testsuite` or `duel`)
        if self._harvest_mode in ("testsuite", "duel"):
            await self._run_harvest_mode(
                instruction=instruction,
                environment=environment,
                context=context,
                port=port,
                active_tools=active_tools,
                mcp_dispatch=mcp_dispatch,
                mcp_info=mcp_info,
                orient=orient,
                skills_note=skills_note,
                mcp_note=mcp_note,
            )
            return

        # Optional Turn-0 parallel requirements checklist (runs concurrently with Round 0 => ~0s wall overhead)
        checklist_task: asyncio.Task[Any] | None = None
        if self._enable_req_checklist:
            checklist_task = asyncio.create_task(
                run_requirements_checklist(
                    proxy_port=port,
                    model_key=self._model_key,
                    instruction=instruction,
                    reasoning_effort="low",
                )
            )
        checklist_text = ""
        sub_telemetry = SubMuseTelemetry()
        multi_muse_meta: dict[str, Any] = {
            "flags": {
                "req_checklist": self._enable_req_checklist,
                "skeptic": self._enable_skeptic,
                "dual_skeptic": self._enable_dual_skeptic,
                "tri_skeptic": self._enable_tri_skeptic,
                "hunt_recheck": self._enable_hunt_recheck,
                "lean_edge_verifier": self._enable_lean_edge_verifier,
                "num_skeptics": self._num_skeptics if self._enable_dual_skeptic else (1 if (self._enable_skeptic or self._enable_lean_edge_verifier) else 0),
                "skeptic_effort": self._skeptic_effort,
                "adaptive_effort": self._enable_adaptive_effort,
                "divergent_rescue": self._enable_divergent_rescue,
            },
            "effort_escalations": [],
        }
        current_primary_effort = self._reasoning_effort
        sub_escalate_to = self._escalated_effort if self._enable_adaptive_effort else None

        def _escalate_primary_effort(reason: str, *, force: bool = False) -> None:
            nonlocal current_primary_effort
            if (force or self._enable_adaptive_effort) and current_primary_effort != self._escalated_effort:
                multi_muse_meta["effort_escalations"].append(
                    f"{current_primary_effort}->{self._escalated_effort} ({reason})"
                )
                current_primary_effort = self._escalated_effort

        user_msg = f"=== CONTAINER ORIENTATION ===\n{orient.strip()}{skills_note}{mcp_note}\n\n---\nTASK INSTRUCTION:\n{instruction}"

        guard = None
        if RS.ON & {"guard_tests", "guard_recheck", "loose_ends", "small_case", "proof"} and not getattr(self, "_is_guard", False):
            from rage_guard import Guard
            guard = Guard(self, instruction, environment, self.logs_dir)
            await guard.start()
        failed = None
        if "fail_note" in RS.ON:
            from rage_failed import Failed
            failed = Failed()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": RS.prompt(_SYSTEM_PROMPT)},
            {"role": "user", "content": user_msg},
        ]

        read_cache: dict[tuple[str, int, int], tuple[str, int]] = {}
        error_streak: dict[str, int] = {}
        recent_state_sigs: deque[str] = deque(maxlen=64)
        state_sig_counts: Counter[str] = Counter()
        active_shell_jobs: dict[str, dict[str, Any]] = {}
        running_jobs_notified = False
        step_msg_records: dict[int, list[dict[str, Any]]] = {}
        msg_image_dims: dict[int, list[tuple[int, int]]] = {}
        warned_100k_left = False
        consec_infra_errors = 0
        t_run_start = time.monotonic()
        llm_total_sec = 0.0
        tools_total_sec = 0.0
        shell_timeouts = 0
        stopped_reason = "max_rounds"
        fatal_error: dict[str, Any] | None = None
        edited_files: list[str] = []
        recent_attempts: deque[str] = deque(maxlen=10)
        empty_or_len_retries = 0
        consec_len_hits = 0
        skeptic_runs = 0
        prior_verified_repro_cmds: list[str] = []
        prior_findings_text = ""
        last_green_check_cmd = ""
        lean_mech_retries = 0
        lean_audit_done = False
        rescue_runs = 0
        last_failed_cmd = ""
        last_failed_out = ""
        tool_count = 0
        tool_errors = 0
        tool_mix: Counter[str] = Counter()
        trace_log: list[dict[str, Any]] = []
        base_url = f"http://127.0.0.1:{port}/lmstudio-proxy/{sid}/v1/chat/completions"
        req_timeout = httpx.Timeout(connect=15.0, read=None, write=60.0, pool=15.0)
        req_headers = {"X-Rage-No-Read-Timeout": "1"}
        last_real_context_tokens = sum(_estimate_message_tokens(m) for m in messages) + _estimate_text_tokens(json.dumps(active_tools))
        delta_tokens = 0
        logged_compact_450k = False
        logged_rounds_1000 = False
        prev_prompt_tokens = 0
        prev_total_cost = 0.0
        prev_step_had_pictures = False

        def _current_est_tokens() -> int:
            return max(0, last_real_context_tokens + delta_tokens)

        def _current_room_left() -> int:
            return max(0, _CTX.get()[0] - _current_est_tokens())

        async def _evict_oldest_until(
            *,
            target_room_left: int,
            min_freed: int = 0,
            reason_limit: str,
            step_num: int,
        ) -> tuple[list[int], int, str]:
            nonlocal delta_tokens
            est_before = _current_est_tokens()
            freed_total = 0
            evicted: list[int] = []
            all_lines: list[str] = []
            candidate_steps = sorted(
                s for s, recs in step_msg_records.items() if any(not r.get("aside") for r in recs)
            )
            for s in candidate_steps:
                if _current_room_left() >= target_room_left and freed_total >= min_freed:
                    break
                summary, freed, ev = await _set_aside_steps(
                    environment,
                    messages,
                    step_msg_records,
                    [s],
                    msg_image_dims=msg_image_dims,
                    step=step_num,
                    log_limit=self._log_limit,
                )
                if freed > 0:
                    delta_tokens = max(-last_real_context_tokens, delta_tokens - freed)
                    freed_total += freed
                    evicted.extend(ev)
                    all_lines.append(summary)
            if evicted:
                self._log_limit(
                    step_num,
                    reason_limit,
                    _CTX.get()[0],
                    est_before,
                    evicted_steps=evicted,
                    freed_tokens=freed_total,
                )
            return evicted, freed_total, "\n".join(all_lines)

        async def _consume_checklist_if_needed() -> str:
            nonlocal checklist_task, checklist_text
            if checklist_task is not None:
                try:
                    res = await asyncio.wait_for(checklist_task, timeout=20.0)
                    checklist_text = res.checklist
                    sub_telemetry.add(res.telemetry)
                    multi_muse_meta["req_checklist"] = {
                        "chars": len(checklist_text),
                        **res.telemetry.to_dict(),
                    }
                except Exception as exc:
                    multi_muse_meta["req_checklist"] = {"error": str(exc)}
                finally:
                    checklist_task = None
            return checklist_text

        async def _run_readonly_repro_cmd(cmd: str) -> tuple[str, str]:
            if _command_mutates_any_workspace_segment(cmd):
                return "skipped_unsafe", "Skipped mutating REPRO_CMD (must be non-mutating)"
            try:
                rc, so, se = await _exec(environment, cmd, timeout_sec=90)
                status = "dropped_rc0" if rc == 0 else "verified_fail"
                return status, _line_clean_tail((so + ("\n" + se if se else "")).strip(), 1200)
            except asyncio.TimeoutError:
                return "verified_fail", "exit_code=124 (timed out)"

        async def _filter_auditor_report(report_text: str) -> tuple[bool, str, list[str], dict[str, Any]]:
            """Mechanically execute every `REPRO_CMD:` in `report_text`.

            - `verified_fail` (`rc != 0`): real verified failure
            - `dropped_rc0` (`rc == 0`): ran and did NOT reproduce a failure -> dropped
            - `skipped_unsafe`: safety check declined to run it -> NEVER counted as `dropped_rc0`!
            Returns `(keep_fail, annotated_report, verified_cmds, stats)`.
            """
            cmds, has_non_mech = extract_repro_commands(report_text)
            if not cmds:
                return True, report_text, [], {"verified": 0, "dropped_rc0": 0, "skipped_unsafe": 0, "non_mechanical": has_non_mech}
            res = await verify_repro_commands(cmds, _run_readonly_repro_cmd)
            ver = res["verified"]
            drp = res["dropped_rc0"]
            skp = res["skipped_unsafe"]
            stats = {
                "verified": len(ver),
                "dropped_rc0": len(drp),
                "skipped_unsafe": len(skp),
                "non_mechanical": has_non_mech,
                "verified_cmds": [v["cmd"] for v in ver],
                "dropped_cmds": [d["cmd"] for d in drp],
                "skipped_cmds": [s["cmd"] for s in skp],
            }
            # Only drop the whole report if EVERY command actually RAN and exited 0 (and no skipped/non-mechanical items)
            if not ver and not skp and not has_non_mech:
                return False, "", [], stats
            note_lines = []
            if ver:
                note_lines.append("[Harness-Verified Failing Commands (rc != 0)]:")
                for v in ver:
                    note_lines.append(f"  - FAILED: `{v['cmd']}` -> {v['out_tail'][:250]}")
            if skp:
                note_lines.append("[Unverified by Harness (blocked by non-mutating safety check — verify manually)]:")
                for s in skp:
                    note_lines.append(f"  - SKIPPED: `{s['cmd']}`")
            if drp:
                note_lines.append("[Dropped by Harness (exited 0 — NOT reproducible, ignore these)]:")
                for d in drp:
                    note_lines.append(f"  - PASSED (rc=0, dropped): `{d['cmd']}`")
            annotated = report_text + "\n\n" + "\n".join(note_lines)
            return True, annotated, [v["cmd"] for v in ver], stats

        def _make_sub_executor(scratch_dir: str):
            sub_cache: dict[tuple[str, int, int], tuple[str, int]] = {}

            async def _exec_sub(tname: str, targs: dict[str, Any], r_idx: int) -> tuple[bool, str, str | None]:
                return await self._run_tool(
                    environment,
                    tname,
                    targs,
                    read_cache=sub_cache,
                    round_num=r_idx,
                    mcp_dispatch=None,
                    readonly_scratch=scratch_dir,
                )

            return _exec_sub

        def _sync_context() -> None:
            tel = get_session_proxy_state(sid).turn_telemetry_dict()
            context.n_input_tokens = int(tel.get("prompt_tokens") or 0) + sub_telemetry.prompt_tokens
            context.n_cache_tokens = int(tel.get("cached_tokens") or 0) + sub_telemetry.cached_tokens
            context.n_output_tokens = int(tel.get("completion_tokens") or 0) + sub_telemetry.completion_tokens
            context.cost_usd = float(tel.get("cost_usd") or 0.0) + sub_telemetry.cost_usd
            context.metadata = {
                "profile": getattr(self, "_active_profile", "manual"),
                "switches": sorted(RS.ON),
                "configure_calls": self._rs.log,
                "harness": "rage-code",
                "display_name": "RAGE Code",
                "version": self.version(),
                "git_commit": loaded_commit,
                "loaded_from": loaded_from,
                "model": self._slug,
                "provider_lock": self._provider_lock,
                "reasoning_effort": self._reasoning_effort,
                "rounds": int(tel.get("rounds") or 0),
                "primary_cost_usd": round(float(tel.get("cost_usd") or 0.0), 6),
                "sub_cost_usd": round(sub_telemetry.cost_usd, 6),
                "reasoning_tokens": int(tel.get("reasoning_tokens") or 0) + sub_telemetry.reasoning_tokens,
                "cache_hit_pct": tel.get("cache_hit_pct", 0.0),
                "tool_count": tool_count,
                "tool_errors": tool_errors,
                "tool_mix": dict(tool_mix),
                "stopped_reason": stopped_reason,
                "fatal_error": fatal_error,
                "timing": {
                    "wall_sec": round(time.monotonic() - t_run_start, 2),
                    "llm_total_sec": round(llm_total_sec, 2),
                    "tools_total_sec": round(tools_total_sec, 2),
                    "shell_timeouts": shell_timeouts,
                },
                "mcp": mcp_info if mcp_info else None,
                "multi_muse": multi_muse_meta,
            }

        try:
            async with httpx.AsyncClient(timeout=req_timeout, trust_env=False) as client:
                _round = -1
                while self._max_rounds is None or (_round + 1) < self._max_rounds:
                    if RS.MAX_MIN and time.monotonic() - t_run_start > RS.MAX_MIN * 60:
                        stopped_reason = "time_cap"
                        break
                    _round += 1
                    step = _round + 1
                    if step > 1000 and not logged_rounds_1000:
                        logged_rounds_1000 = True
                        self._log_limit(step, "max_rounds_1000", 1000, step)
                    elif step > 1000 and step % 100 == 0:
                        self._log_limit(step, "max_rounds_1000", 1000, step)

                    # Silent telemetry for old 450k-char compactor (NEVER compacts silently!)
                    raw_hist_chars, text_hist_chars = _measure_history_chars(messages)
                    if raw_hist_chars > 450000 and not logged_compact_450k:
                        logged_compact_450k = True
                        self._log_limit(
                            step,
                            "compact_history_chars",
                            450000,
                            raw_hist_chars,
                            text_chars=text_hist_chars,
                        )

                    # Real 1,048,576-token wall:
                    # - Tell Ember ONCE at ~100,000 tokens left (never auto-wipe on the next step!)
                    # - Reset notice if Ember frees space back above 150,000
                    # - Auto-evict ONLY when the next request truly cannot fit (< 8,192 left)
                    if "pic_once" in RS.ON:
                        _pf = await _drop_old_pictures(environment, messages, step_msg_records, step - 1, msg_image_dims=msg_image_dims, log_limit=self._log_limit)
                        delta_tokens = max(-last_real_context_tokens, delta_tokens - _pf)
                    if self._rs.clear_old_after_tokens and _current_est_tokens() > self._rs.clear_old_after_tokens:
                        _old = [q for q in sorted(step_msg_records) if q < step - RS.CLEAR_KEEP_STEPS and any(not r.get("aside") for r in step_msg_records[q])]
                        if len(_old) >= 5:
                            _, _freed, _ = await _set_aside_steps(environment, messages, step_msg_records, _old, msg_image_dims=msg_image_dims, step=step, log_limit=self._log_limit)
                            delta_tokens = max(-last_real_context_tokens, delta_tokens - _freed)
                            self._log_limit(step, "switch_batch_clear", self._rs.clear_old_after_tokens, _freed, steps=len(_old))
                    room_left = _current_room_left()
                    if room_left > CONTEXT_WARN_RESET:
                        warned_100k_left = False
                    if room_left < CONTEXT_LAST_RESORT_THRESHOLD:
                        evicted, freed_tok, ev_summary = await _evict_oldest_until(
                            target_room_left=CONTEXT_LAST_RESORT_TARGET,
                            reason_limit="context_wall_last_resort",
                            step_num=step,
                        )
                        if evicted:
                            note = (
                                f"[Context Last-Resort Eviction] The next request could not fit in {_CTX.get()[0]:,} tokens, "
                                f"so the harness moved the oldest step(s) {evicted} to files (~{freed_tok:,} tokens freed). "
                                f"Use `read_file` if you need them again.\n{ev_summary}"
                            )
                            messages.append({"role": "user", "content": note})
                            delta_tokens += _estimate_text_tokens(note) + 4
                            room_left = _current_room_left()
                    elif room_left <= CONTEXT_WARN_LEFT and not warned_100k_left:
                        warned_100k_left = True
                        table = _format_step_sizes_table(
                            messages,
                            step_msg_records,
                            msg_image_dims=msg_image_dims,
                            current_est_tokens=_current_est_tokens(),
                        )
                        notice = (
                            f"[Context Space Notice] About ~{room_left:,} of {_CTX.get()[0]:,} tokens remain. "
                            "Call `set_aside(step_numbers=[...], note=\"...\")` whenever you want to clear old steps "
                            "(thinking, long commands, tool results, or images). Nothing will be moved automatically unless a request truly cannot fit.\n"
                            f"{table}"
                        )
                        messages.append({"role": "user", "content": notice})
                        delta_tokens += _estimate_text_tokens(notice) + 4
                        room_left = _current_room_left()

                    req_max_tokens = _compute_req_max_tokens(room_left, delta_tokens)
                    req_body: dict[str, Any] = {
                        "model": self._model_key,
                        "messages": messages,
                        "tools": active_tools,
                        "tool_choice": "auto",
                        "reasoning_effort": current_primary_effort,
                        "max_tokens": req_max_tokens,
                        "stream": False,
                    }
                    resp = None
                    t_r0 = time.monotonic()
                    did_image_shrink_retry = False
                    did_ctx_evict_retry = False
                    logged_slow_600 = False

                    async def _slow_llm_watchdog() -> None:
                        nonlocal logged_slow_600
                        try:
                            await asyncio.sleep(_LLM_SLOW_LOG_SEC)
                            logged_slow_600 = True
                            self._log_limit(step, "llm_read_timeout_600s", 600, int(_LLM_SLOW_LOG_SEC))
                        except asyncio.CancelledError:
                            pass

                    watchdog_task = asyncio.create_task(_slow_llm_watchdog())
                    try:
                        _net_try, _told, _net_t0 = 0, 0.0, time.monotonic()

                        def _still_trying(why: str) -> None:
                            nonlocal _told
                            down = time.monotonic() - _net_t0
                            if down >= RS.TELL_AFTER_SEC and (not _told or time.monotonic() - _told >= 600):
                                _told = time.monotonic()
                                self._tell_user("model_unreachable", f"Can't reach the model for {int(down)} seconds: {RS.why_unreachable(why)} Nothing is lost. Still trying.")

                        _use_stream_guard = (
                            os.environ.get("RAGE_STREAM_LOOP_GUARD", "1") not in ("0", "false", "no", "off")
                            and "openrouter.ai" in str(base_url)
                        )
                        _loop_retries = 0
                        streamed_data: dict[str, Any] | None = None

                        class _RespShim:
                            def __init__(self, status_code: int, text: str, headers: dict[str, str], data: dict[str, Any] | None = None):
                                self.status_code = status_code
                                self.text = text
                                self.headers = headers
                                self._data = data
                            def json(self) -> dict[str, Any]:
                                if self._data is not None:
                                    return self._data
                                return json.loads(self.text)

                        while _MAX_NET_RETRIES is None or _net_try < _MAX_NET_RETRIES:
                            try:
                                if _use_stream_guard:
                                    st_code, st_data, st_err, loop_hit, st_hdrs = await _stream_chat_with_loop_guard(client, base_url, req_body, req_headers)
                                    if loop_hit:
                                        self._log_limit(step, "degenerate_reasoning_loop", 8, _loop_retries + 1)
                                        trace_log.append({"round": _round, "step": step, "degenerate_reasoning_loop": True, "loop_retry": _loop_retries + 1})
                                        if _loop_retries < 2:
                                            _loop_retries += 1
                                            continue
                                    if st_code == 200 and st_data is not None:
                                        resp = _RespShim(200, "", st_hdrs, st_data)
                                        break
                                    # Fallback to non-streaming if provider rejected stream param
                                    if st_code == 400 and "stream" in (st_err or "").lower():
                                        _use_stream_guard = False
                                        resp = await client.post(base_url, json=req_body, headers=req_headers)
                                    else:
                                        resp = _RespShim(st_code, st_err, st_hdrs, st_data)
                                else:
                                    resp = await client.post(base_url, json=req_body, headers=req_headers)
                                if resp.status_code == 200:
                                    break
                                if not did_image_shrink_retry and _is_image_or_payload_rejection(resp.status_code, resp.text):
                                    shrunk_n, max_orig_dim = _shrink_oversized_images_in_messages(messages, max_dim=1800)
                                    if shrunk_n > 0:
                                        did_image_shrink_retry = True
                                        self._log_limit(
                                            step,
                                            "image_provider_rejected_shrink",
                                            max_orig_dim,
                                            1800,
                                            count=shrunk_n,
                                            http_status=resp.status_code,
                                        )
                                        trace_log.append(
                                            {
                                                "round": _round,
                                                "step": step,
                                                "image_provider_rejected_shrink": shrunk_n,
                                                "http_status": resp.status_code,
                                            }
                                        )
                                        continue
                                # Shrink max_tokens FIRST when provider reports real input token count — NEVER wipe history just because reply request was too big!
                                m_in = re.search(r"input \((\d+) tokens\)", resp.text or "")
                                if m_in and _is_context_overflow_error(resp.status_code, resp.text):
                                    real_in = int(m_in.group(1))
                                    last_real_context_tokens, delta_tokens = real_in, 0
                                    fit = _CTX.get()[0] - real_in - 64
                                    if fit >= CONTEXT_LAST_RESORT_THRESHOLD and fit < int(req_body["max_tokens"]):
                                        req_body["max_tokens"] = min(_CTX.get()[1], fit)
                                        trace_log.append(
                                            {
                                                "round": _round,
                                                "step": step,
                                                "shrunk_max_tokens_to_fit": req_body["max_tokens"],
                                                "real_input_tokens": real_in,
                                            }
                                        )
                                        continue
                                if not did_ctx_evict_retry and _is_context_overflow_error(resp.status_code, resp.text):
                                    evicted, freed_tok, ev_summary = await _evict_oldest_until(
                                        target_room_left=65536,
                                        min_freed=65536,
                                        reason_limit="context_wall_last_resort_http400",
                                        step_num=step,
                                    )
                                    if evicted:
                                        did_ctx_evict_retry = True
                                        note = (
                                            f"[Context Overflow Recovery] Provider rejected the request for context size, "
                                            f"so oldest step(s) {evicted} were moved to files (~{freed_tok:,} tokens freed).\n{ev_summary}"
                                        )
                                        messages.append({"role": "user", "content": note})
                                        delta_tokens += _estimate_text_tokens(note) + 4
                                        req_body["max_tokens"] = _compute_req_max_tokens(_current_room_left(), delta_tokens)
                                        continue
                                if is_retryable_http_status(resp.status_code) and (_MAX_NET_RETRIES is None or _net_try + 1 < _MAX_NET_RETRIES):
                                    ra = resp.headers.get("retry-after")
                                    fallback_d = _BACKOFF_DELAYS[_net_try] if _net_try < len(_BACKOFF_DELAYS) else 60.0
                                    try:
                                        delay = min(90.0, max(1.0, float(ra))) if ra else fallback_d
                                    except ValueError:
                                        delay = fallback_d
                                    if _net_try >= 6:
                                        self._log_limit(step, "network_retry_6", 6, _net_try + 1, status=resp.status_code)
                                    trace_log.append({"round": _round, "step": step, "retry_http": resp.status_code, "retry_num": _net_try + 1, "delay": delay})
                                    _net_try += 1
                                    _still_trying(f"HTTP {resp.status_code} {(resp.text or '')[:400]}")
                                    await asyncio.sleep(delay)
                                    continue
                                break
                            except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError) as exc:
                                if _MAX_NET_RETRIES is None or _net_try + 1 < _MAX_NET_RETRIES:
                                    delay = _BACKOFF_DELAYS[_net_try] if _net_try < len(_BACKOFF_DELAYS) else 60.0
                                    if _net_try >= 6:
                                        self._log_limit(step, "network_retry_6", 6, _net_try + 1, error=type(exc).__name__)
                                    trace_log.append({"round": _round, "step": step, "retry_net": f"{type(exc).__name__}", "retry_num": _net_try + 1, "delay": delay})
                                    _net_try += 1
                                    _still_trying(f"{type(exc).__name__}: {exc}")
                                    await asyncio.sleep(delay)
                                    continue
                                trace_log.append({"round": _round, "step": step, "net_error": f"{type(exc).__name__}: {exc}"})
                                resp = None
                                break
                    finally:
                        watchdog_task.cancel()
                        try:
                            await watchdog_task
                        except BaseException:
                            pass
                    t_llm_sec = time.monotonic() - t_r0
                    llm_total_sec += t_llm_sec
                    if logged_slow_600 or t_llm_sec > _LLM_SLOW_LOG_SEC:
                        self._log_limit(step, "llm_read_timeout_600s_done", 600, round(t_llm_sec, 2))
                    _sync_context()
                    if _told and resp is not None and resp.status_code == 200:
                        self._tell_user("model_back", "The model is answering again.")
                    if resp is None:
                        stopped_reason = "network_exhausted"
                        trace_log.append({"round": _round, "step": step, "llm_sec": round(t_llm_sec, 2), "stopped_reason": stopped_reason})
                        break
                    if resp.status_code != 200:
                        stopped_reason = f"http_error_{resp.status_code}"
                        fatal_error = {"status": resp.status_code, "body": resp.text}
                        self._tell_user("stopped", f"Stopped before the work was finished. {RS.why_unreachable(f'HTTP {resp.status_code} {resp.text}')}")
                        trace_log.append({"round": _round, "step": step, "llm_sec": round(t_llm_sec, 2), "http_error": resp.status_code, "body": resp.text})
                        _sync_context()
                        break
                    data = resp.json()
                    resolved_model = str(data.get("model") or self._slug)
                    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                    pt = int(usage.get("prompt_tokens") or 0)
                    ct = int(usage.get("completion_tokens") or 0)
                    if pt > 0:
                        last_real_context_tokens = pt + ct
                        delta_tokens = 0
                    if ct > 65536:
                        self._log_limit(step, "max_tokens_65536", 65536, ct)
                    choice = (data.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    try:  # the full reply, thinking and final words included, so any run can be explained later
                        self.logs_dir.mkdir(parents=True, exist_ok=True)
                        with (self.logs_dir / "replies.jsonl").open("a", encoding="utf-8") as _rf:
                            _rf.write(json.dumps({"step": step, "at": round(time.time(), 1), "finish": choice.get("finish_reason"), **{k: v for k, v in msg.items() if k != "reasoning_details" or not msg.get("reasoning")}}, default=str) + "\n")
                    except Exception:
                        pass
                    content = str(msg.get("content") or "").strip()
                    reasoning = str(msg.get("reasoning") or msg.get("reasoning_content") or "")
                    reasoning_details = msg.get("reasoning_details")
                    tool_calls = msg.get("tool_calls") or []
                    finish_reason = str(choice.get("finish_reason") or "")

                    if not tool_calls:
                        # Gate 0: NEVER treat empty content or finish_reason=='length' as done; continue every time!
                        if finish_reason == "length" or not content:
                            empty_or_len_retries += 1
                            consec_len_hits = (consec_len_hits + 1) if finish_reason == "length" else 0
                            if consec_len_hits >= 2:
                                self._log_limit(step, "length_effort_stepdown", 2, consec_len_hits)
                            if empty_or_len_retries >= 3:
                                self._log_limit(step, "length_or_empty_retry_cap", 3, empty_or_len_retries)
                            trace_log.append(
                                {
                                    "round": _round,
                                    "step": step,
                                    "model": resolved_model,
                                    "usage": usage,
                                    "llm_sec": round(t_llm_sec, 2),
                                    "continued_empty_or_length": finish_reason or "empty",
                                    "retry_num": empty_or_len_retries,
                                }
                            )
                            if content:
                                messages.append({"role": "assistant", "content": content})
                            cont_msg = "Your last reply was cut off or empty. Continue."
                            messages.append({"role": "user", "content": cont_msg})
                            delta_tokens += _estimate_text_tokens(cont_msg) + 4
                            continue

                        # Finish-time running shell jobs check (ONCE)
                        if not running_jobs_notified and active_shell_jobs:
                            still_alive = await _check_still_running_jobs(environment, active_shell_jobs)
                            if still_alive:
                                running_jobs_notified = True
                                job_lines = [
                                    f"- Job `{j['job_id']}` (PID {j.get('pid', '?')}), stdout: `{j['out_path']}`, stderr: `{j['err_path']}`, cmd: `{j['cmd']}`"
                                    for j in still_alive
                                ]
                                j_notice = (
                                    "[Harness Notice: Shell Jobs Still Running]\n"
                                    "The following detached shell job(s) have not exited yet:\n"
                                    + "\n".join(job_lines)
                                    + "\nYou can wait for them, inspect their logs, stop them if unneeded, or conclude if they are intentional services."
                                    + (" `kill -- -PID` stops a job and everything it started." if "job_stop" in RS.ON else "")
                                )
                                messages.append({"role": "assistant", "content": content})
                                messages.append({"role": "user", "content": j_notice})
                                delta_tokens += _estimate_text_tokens(j_notice) + 4
                                trace_log.append(
                                    {
                                        "round": _round,
                                        "step": step,
                                        "model": resolved_model,
                                        "usage": usage,
                                        "llm_sec": round(t_llm_sec, 2),
                                        "notified_running_jobs": [j["job_id"] for j in still_alive],
                                    }
                                )
                                continue

                        if failed is not None:
                            f_note, failed = await failed.note(environment, content or ""), None  # once
                            if f_note:
                                messages.append({"role": "assistant", "content": content})
                                messages.append({"role": "user", "content": f_note})
                                delta_tokens += _estimate_text_tokens(f_note) + 4
                                trace_log.append({"round": _round, "step": step, "fail_note": f_note, "llm_sec": round(t_llm_sec, 2)})
                                continue

                        if guard is not None:
                            g_note = await guard.before_finish(content or "", tool_count)
                            if g_note:
                                messages.append({"role": "assistant", "content": content})
                                messages.append({"role": "user", "content": g_note})
                                delta_tokens += _estimate_text_tokens(g_note) + 4
                                trace_log.append({"round": _round, "step": step, "guard_note": g_note, "llm_sec": round(t_llm_sec, 2)})
                                continue
                            content = guard.final or content

                        # NOTE (v3.5.2): Disabled legacy multi-agent verifier — still has old limits; clean before enabling.
                        # Gate 2.5 (Feature-flagged): Lean Single Verifier-B + $0 Mechanical Post-Fix & Green-Check Regression Loop
                        if (
                            self._enable_lean_edge_verifier
                            and tool_count >= 3
                            and (self._max_rounds is None or _round < self._max_rounds - 2)
                        ):
                            if not lean_audit_done:
                                lean_audit_done = True
                                chk = await _consume_checklist_if_needed() if self._enable_req_checklist else ""
                                await _exec(environment, "mkdir -p /tmp/v3_skeptic_b", timeout_sec=10)
                                ev_res, ev_esc = await run_single_edge_verifier(
                                    proxy_port=port,
                                    model_key=self._model_key,
                                    instruction=instruction,
                                    checklist=chk,
                                    edited_files=edited_files,
                                    readonly_tools=_TB_SUBAGENT_READONLY_TOOLS,
                                    tool_executor=_make_sub_executor("/tmp/v3_skeptic_b"),
                                    reasoning_effort=self._skeptic_effort,
                                    max_rounds=self._skeptic_max_rounds,
                                    wall_timeout_sec=self._sub_timeout_sec,
                                    adaptive_escalate_to=sub_escalate_to,
                                )
                                sub_telemetry.add(ev_res.telemetry)
                                keep_f = False
                                ann_rep = ""
                                v_cmds: list[str] = []
                                fstats: dict[str, Any] = {}
                                if ev_res.verdict == "FAIL" and ev_res.report.strip():
                                    keep_f, ann_rep, v_cmds, fstats = await _filter_auditor_report(ev_res.report)
                                eff_v = (
                                    "FAIL"
                                    if keep_f
                                    else ("PASS_DROPPED_RC0" if ev_res.verdict == "FAIL" else ev_res.verdict)
                                )
                                multi_muse_meta["lean_edge_verifier"] = {
                                    "round": _round,
                                    "raw_verdict": ev_res.verdict,
                                    "effective_verdict": eff_v,
                                    "escalations": ev_esc,
                                    "repro_filter": fstats,
                                    "baseline_green_cmd": last_green_check_cmd,
                                    "report": ev_res.report,
                                    **ev_res.telemetry.to_dict(),
                                }
                                trace_log.append(
                                    {
                                        "round": _round,
                                        "lean_edge_verdict": eff_v,
                                        "verified_repros": len(v_cmds),
                                        "dropped_rc0": fstats.get("dropped_rc0", 0),
                                        "cost": round(ev_res.telemetry.cost_usd, 6),
                                        "sec": round(ev_res.telemetry.duration_sec, 1),
                                    }
                                )
                                _sync_context()
                                if keep_f and ann_rep.strip():
                                    prior_verified_repro_cmds = v_cmds
                                    _escalate_primary_effort(f"r{_round}:lean_edge_fail", force=self._escalate_on_audit_fail)
                                    dirty_since_verify = True
                                    verify_nudges = 0
                                    messages.append({"role": "assistant", "content": content})
                                    messages.append(
                                        {
                                            "role": "user",
                                            "content": (
                                                "[Independent Edge-Case Verification Report]\n"
                                                "A blind read-only verifier inspected the workspace and flagged the grounded items below:\n\n"
                                                f"{ann_rep[:16000]}\n\n"
                                                "Evaluate EVERY item critically against the original task instruction:\n"
                                                "- For genuine, in-spec bugs backed by a real requirement and verified reproduction: fix the true root cause cleanly while preserving all passing behavior, then re-verify.\n"
                                                "- For any finding that invents unrequested requirements or violates task preconditions: explicitly reject/ignore it without adding fragile workarounds — then conclude cleanly."
                                            ),
                                        }
                                    )
                                    continue
                            elif lean_mech_retries == 0 and (prior_verified_repro_cmds or last_green_check_cmd):
                                # $0 Mechanical Post-Fix Verification (re-runs verified REPRO_CMDs + last green repo test cmd!)
                                lean_mech_retries += 1
                                still_failing: list[dict[str, Any]] = []
                                now_passing: list[str] = []
                                if prior_verified_repro_cmds:
                                    re_res = await verify_repro_commands(prior_verified_repro_cmds, _run_readonly_repro_cmd)
                                    still_failing = re_res["verified"]
                                    now_passing = [d["cmd"] for d in re_res["dropped_rc0"]]
                                regression_hit: dict[str, Any] | None = None
                                if last_green_check_cmd and prior_verified_repro_cmds:
                                    st_g, out_g = await _run_readonly_repro_cmd(last_green_check_cmd)
                                    if st_g == "verified_fail":
                                        regression_hit = {"cmd": last_green_check_cmd, "out_tail": out_g[-800:]}
                                multi_muse_meta.setdefault("lean_edge_verifier", {})["postfix_mechanical"] = {
                                    "round": _round,
                                    "now_passing_cmds": now_passing,
                                    "still_failing_cmds": [s["cmd"] for s in still_failing],
                                    "regression_check_cmd": last_green_check_cmd,
                                    "regression_detected": regression_hit is not None,
                                }
                                trace_log.append(
                                    {
                                        "round": _round,
                                        "postfix_mech_still_fail": len(still_failing),
                                        "postfix_mech_now_pass": len(now_passing),
                                        "postfix_regression": regression_hit is not None,
                                    }
                                )
                                _sync_context()
                                if still_failing or regression_hit:
                                    fail_blocks = []
                                    if still_failing:
                                        fail_blocks.append(
                                            "Verified REPRO_CMD(s) STILL FAILING (rc != 0):\n"
                                            + "\n".join(f"- `{s['cmd']}` -> {s['out_tail'][:500]}" for s in still_failing)
                                        )
                                    if regression_hit:
                                        fail_blocks.append(
                                            f"Previously passing check REGRESSED (rc != 0):\n- `{regression_hit['cmd']}` -> {regression_hit['out_tail'][:600]}"
                                        )
                                    dirty_since_verify = True
                                    verify_nudges = 0
                                    messages.append({"role": "assistant", "content": content})
                                    messages.append(
                                        {
                                            "role": "user",
                                            "content": (
                                                "[Harness $0 Mechanical Post-Fix Check Failed]\n\n"
                                                + "\n\n".join(fail_blocks)
                                                + "\n\nFix these concrete failing checks cleanly, re-verify, and then conclude."
                                            ),
                                        }
                                    )
                                    continue

                        # NOTE (v3.5.2): Disabled legacy skeptic mode — still has old limits; clean before enabling.
                        # Gate 3 (Feature-flagged): Blind Hunt-1 + Short Recheck-1 (with mechanical REPRO_CMD gate) OR Single Skeptic
                        if (
                            (self._enable_dual_skeptic or self._enable_skeptic)
                            and skeptic_runs < self._skeptic_cycles
                            and tool_count >= 3
                            and (self._max_rounds is None or _round < self._max_rounds - 2)
                        ):
                            skeptic_runs += 1
                            chk = await _consume_checklist_if_needed() if self._enable_req_checklist else ""
                            # Cycle 2+ in Hunt-Once / Short-Recheck mode: $0 mechanical REPRO_CMD re-run + 1 short targeted recheck
                            if self._enable_hunt_recheck and skeptic_runs >= 2:
                                mech_summary_lines: list[str] = []
                                still_failing_cmds: list[str] = []
                                if prior_verified_repro_cmds:
                                    re_res = await verify_repro_commands(prior_verified_repro_cmds, _run_readonly_repro_cmd)
                                    for v in re_res["verified"]:
                                        still_failing_cmds.append(v["cmd"])
                                        mech_summary_lines.append(f"- STILL FAILING (rc != 0): `{v['cmd']}` -> {v['out_tail'][:300]}")
                                    for d in re_res["dropped_rc0"]:
                                        mech_summary_lines.append(f"- NOW PASSING (rc == 0): `{d['cmd']}`")
                                mech_summary = "\n".join(mech_summary_lines)
                                await _exec(environment, "mkdir -p /tmp/v3_recheck", timeout_sec=10)
                                rchk = await run_targeted_recheck_audit(
                                    proxy_port=port,
                                    model_key=self._model_key,
                                    instruction=instruction,
                                    checklist=chk,
                                    edited_files=edited_files,
                                    prior_findings_report=prior_findings_text,
                                    repro_recheck_summary=mech_summary,
                                    readonly_tools=_TB_SUBAGENT_READONLY_TOOLS,
                                    tool_executor=_make_sub_executor("/tmp/v3_recheck"),
                                    reasoning_effort=self._skeptic_effort,
                                    max_rounds=min(40, self._skeptic_max_rounds),
                                    wall_timeout_sec=min(900.0, self._sub_timeout_sec),
                                    adaptive_escalate_to=sub_escalate_to,
                                )
                                sub_telemetry.add(rchk.telemetry)
                                keep_fail = False
                                filtered_rep = ""
                                rstats: dict[str, Any] = {}
                                if rchk.verdict == "FAIL" and rchk.report.strip():
                                    keep_fail, filtered_rep, new_cmds, rstats = await _filter_auditor_report(rchk.report)
                                    if new_cmds:
                                        prior_verified_repro_cmds = new_cmds
                                elif still_failing_cmds:
                                    keep_fail = True
                                    filtered_rep = f"Cycle-1 mechanical REPRO_CMD(s) STILL FAILING:\n{mech_summary}"
                                eff_verdict = "FAIL" if keep_fail else ("PASS" if rchk.verdict == "PASS" else rchk.verdict)
                                multi_muse_meta.setdefault("recheck_runs", []).append(
                                    {
                                        "round": _round,
                                        "raw_verdict": rchk.verdict,
                                        "verdict": eff_verdict,
                                        "still_failing_cycle1": still_failing_cmds,
                                        "repro_filter": rstats,
                                        "report": rchk.report,
                                        **rchk.telemetry.to_dict(),
                                    }
                                )
                                trace_log.append(
                                    {
                                        "round": _round,
                                        "recheck_verdict": eff_verdict,
                                        "recheck_cost": round(rchk.telemetry.cost_usd, 6),
                                        "recheck_sec": round(rchk.telemetry.duration_sec, 1),
                                    }
                                )
                                _sync_context()
                                if keep_fail and filtered_rep.strip():
                                    _escalate_primary_effort(f"r{_round}:recheck_fail", force=self._escalate_on_audit_fail)
                                    dirty_since_verify = True
                                    verify_nudges = 0
                                    messages.append({"role": "assistant", "content": content})
                                    messages.append(
                                        {
                                            "role": "user",
                                            "content": (
                                                "[Targeted Recheck Found Remaining or Newly Exposed Defects]\n"
                                                f"{filtered_rep[:20000]}\n\n"
                                                "Fix every genuine in-spec defect cleanly without breaking passing checks, re-verify, and then conclude."
                                            ),
                                        }
                                    )
                                    continue
                            elif self._enable_dual_skeptic:
                                await _exec(environment, "mkdir -p /tmp/v3_skeptic_a /tmp/v3_skeptic_b /tmp/v3_skeptic_c", timeout_sec=10)
                                dsk = await run_parallel_dual_skeptic_audit(
                                    proxy_port=port,
                                    model_key=self._model_key,
                                    instruction=instruction,
                                    checklist=chk,
                                    edited_files=edited_files,
                                    readonly_tools=_TB_SUBAGENT_READONLY_TOOLS,
                                    tool_executor_factory=_make_sub_executor,
                                    reasoning_effort=self._skeptic_effort,
                                    max_rounds=self._skeptic_max_rounds,
                                    wall_timeout_sec=self._sub_timeout_sec,
                                    adaptive_escalate_to=sub_escalate_to,
                                    num_skeptics=self._num_skeptics,
                                )
                                sub_telemetry.add(dsk.telemetry)
                                # Mechanical REPRO_CMD verification filter per FAIL auditor
                                kept_sections: list[str] = []
                                all_ver_cmds: list[str] = []
                                for a_meta in dsk.auditors:
                                    if a_meta.get("verdict") == "FAIL" and (a_meta.get("report") or "").strip():
                                        keep_f, ann_rep, v_cmds, fstats = await _filter_auditor_report(a_meta["report"])
                                        a_meta["repro_filter"] = fstats
                                        if keep_f:
                                            kept_sections.append(f"=== {a_meta['label']} (VERDICT: FAIL) ===\n{ann_rep[:8500]}")
                                            for vc in v_cmds:
                                                if vc not in all_ver_cmds:
                                                    all_ver_cmds.append(vc)
                                        else:
                                            a_meta["verdict_filtered"] = "PASS_DROPPED_RC0"
                                eff_verdict = "FAIL" if kept_sections else ("PASS" if dsk.verdict != "UNFINISHED" else "UNFINISHED")
                                filtered_combined = "\n\n".join(kept_sections)
                                multi_muse_meta.setdefault("dual_skeptic_runs", []).append(
                                    {
                                        "round": _round,
                                        "raw_verdict": dsk.verdict,
                                        "verdict": eff_verdict,
                                        "verified_repro_cmds": all_ver_cmds,
                                        "auditors": dsk.auditors,
                                        **dsk.telemetry.to_dict(),
                                    }
                                )
                                trace_log.append(
                                    {
                                        "round": _round,
                                        "dual_skeptic_verdict": eff_verdict,
                                        "verified_repros": len(all_ver_cmds),
                                        "dual_skeptic_cost": round(dsk.telemetry.cost_usd, 6),
                                        "dual_skeptic_sec": round(dsk.telemetry.duration_sec, 1),
                                    }
                                )
                                _sync_context()
                                if kept_sections:
                                    prior_verified_repro_cmds = all_ver_cmds
                                    prior_findings_text = filtered_combined
                                    _escalate_primary_effort(f"r{_round}:skeptic_fail", force=self._escalate_on_audit_fail)
                                    dirty_since_verify = True
                                    verify_nudges = 0
                                    messages.append({"role": "assistant", "content": content})
                                    messages.append(
                                        {
                                            "role": "user",
                                            "content": (
                                                "[Independent Blind Verification Report]\n"
                                                "Independent read-only verifiers inspected the workspace and flagged the items below:\n\n"
                                                f"{filtered_combined[:24000]}\n\n"
                                                "Evaluate EVERY item critically against the original task instruction:\n"
                                                "- For genuine, in-spec bugs backed by a real requirement and reproduction: fix the true root cause cleanly while preserving all passing behavior, then re-verify.\n"
                                                "- For any finding that invents unrequested requirements, mutates task preconditions, or is factually wrong: explicitly ignore/reject it without adding fragile workarounds — then conclude cleanly."
                                            ),
                                        }
                                    )
                                    continue
                            else:
                                await _exec(environment, "mkdir -p /tmp/v3_skeptic", timeout_sec=10)
                                sk_res = await run_fresh_skeptic_audit(
                                    proxy_port=port,
                                    model_key=self._model_key,
                                    instruction=instruction,
                                    checklist=chk,
                                    edited_files=edited_files,
                                    primary_summary=content,
                                    readonly_tools=_TB_SUBAGENT_READONLY_TOOLS,
                                    tool_executor=_make_sub_executor("/tmp/v3_skeptic"),
                                    reasoning_effort=self._skeptic_effort,
                                    max_rounds=self._skeptic_max_rounds,
                                    wall_timeout_sec=self._sub_timeout_sec,
                                    adaptive_escalate_to=sub_escalate_to,
                                )
                                sub_telemetry.add(sk_res.telemetry)
                                multi_muse_meta.setdefault("skeptic_runs", []).append(
                                    {
                                        "round": _round,
                                        "verdict": sk_res.verdict,
                                        "report": sk_res.report,
                                        "report_preview": sk_res.report[:500],
                                        **sk_res.telemetry.to_dict(),
                                    }
                                )
                                trace_log.append(
                                    {
                                        "round": _round,
                                        "skeptic_verdict": sk_res.verdict,
                                        "skeptic_cost": round(sk_res.telemetry.cost_usd, 6),
                                        "skeptic_sec": round(sk_res.telemetry.duration_sec, 1),
                                    }
                                )
                                _sync_context()
                                if sk_res.verdict == "FAIL" and sk_res.report.strip():
                                    _escalate_primary_effort(f"r{_round}:skeptic_fail", force=self._escalate_on_audit_fail)
                                    dirty_since_verify = True
                                    verify_nudges = 0
                                    messages.append({"role": "assistant", "content": content})
                                    messages.append(
                                        {
                                            "role": "user",
                                            "content": (
                                                "[Independent Fresh-Context Verification Report]\n"
                                                "A read-only verifier inspected the workspace on disk and flagged the items below:\n\n"
                                                f"{sk_res.report[:12000]}\n\n"
                                                "Evaluate each item critically against the original task instruction: fix genuine in-spec bugs cleanly while preserving passing behavior, and explicitly ignore any finding that invents unrequested requirements or breaks task preconditions."
                                            ),
                                        }
                                    )
                                    continue

                        stopped_reason = "completed"
                        cur_cost = float(get_session_proxy_state(sid).turn_telemetry_dict().get("cost_usd") or 0.0)
                        step_cost = max(0.0, cur_cost - prev_total_cost)
                        prev_total_cost = cur_cost
                        pt_delta = (pt - prev_prompt_tokens) if (pt > 0 and prev_prompt_tokens > 0) else None
                        self._log_control_step(
                            {
                                "step": step,
                                "version": self.version(),
                                "git_commit": loaded_commit,
                                "time_used_sec": round(time.monotonic() - t_run_start, 2),
                                "llm_sec": round(t_llm_sec, 2),
                                "tools_sec": 0.0,
                                "thinking_tokens": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
                                "output_tokens": ct,
                                "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                                "prompt_tokens": pt,
                                "prompt_tokens_delta": pt_delta,
                                "prev_step_pictures_request_growth": pt_delta if prev_step_had_pictures else None,
                                "cost_usd": round(step_cost, 6),
                                "room_left": _current_room_left(),
                                "controls": [],
                                "pictures": [],
                                "tools": [],
                                "final": True,
                            }
                        )
                        if pt > 0:
                            prev_prompt_tokens = pt
                        prev_step_had_pictures = False
                        trace_log.append(
                            {
                                "round": _round,
                                "step": step,
                                "model": resolved_model,
                                "usage": usage,
                                "llm_sec": round(t_llm_sec, 2),
                                "tools_sec": 0.0,
                                "n_tools": 0,
                                "final": content,
                                "finish_reason": finish_reason,
                                "stopped_reason": stopped_reason,
                            }
                        )
                        break

                    consec_len_hits = 0
                    assistant_tc_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": tool_calls,
                    }
                    if "no_echo_reasoning" not in RS.ON:
                        if reasoning_details:
                            assistant_tc_msg["reasoning_details"] = reasoning_details
                        elif reasoning:
                            assistant_tc_msg["reasoning"] = reasoning
                    a_msg_idx = len(messages)
                    messages.append(assistant_tc_msg)
                    reas_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                    if not reas_tok and (reasoning_details or reasoning):
                        reas_tok = _estimate_text_tokens(
                            json.dumps(reasoning_details, default=str) if reasoning_details else reasoning
                        )
                    step_msg_records.setdefault(step, []).append(
                        {
                            "msg_idx": a_msg_idx,
                            "kind": "assistant",
                            "tool": "assistant",
                            "reasoning_tokens": reas_tok,
                            "aside": False,
                        }
                    )

                    pending: list[tuple[str, str, dict[str, Any], str | None]] = []
                    for tc in tool_calls:
                        tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
                        fn = tc.get("function") or {}
                        tname = str(fn.get("name") or "")
                        raw_a = fn.get("arguments")
                        parse_err: str | None = None
                        targs: dict[str, Any] = {}
                        if raw_a is None or raw_a == "":
                            if tname == "set_aside":
                                targs = {}
                            else:
                                parse_err = f"Invalid tool arguments for `{tname}`: empty arguments string."
                        elif isinstance(raw_a, dict):
                            targs = dict(raw_a)
                        elif isinstance(raw_a, str):
                            try:
                                parsed_a = json.loads(raw_a)
                                if not isinstance(parsed_a, dict):
                                    parse_err = f"Invalid tool arguments for `{tname}`: expected JSON object, got {type(parsed_a).__name__}. Raw: {raw_a}"
                                else:
                                    targs = parsed_a
                            except Exception as exc:
                                parse_err = f"Invalid tool arguments for `{tname}`: {exc}. Raw: {raw_a}"
                        else:
                            parse_err = f"Invalid tool arguments for `{tname}`: unsupported type {type(raw_a).__name__}."
                        pending.append((tc_id, tname, targs, parse_err))

                    # Preserve Ember's EXACT tool order; only parallelize ADJACENT valid read-only calls!
                    results_map: dict[int, tuple[bool, str, str | list[str] | None]] = {}
                    image_metas_by_idx: dict[int, list[dict[str, Any]]] = {}
                    wait_until_metas_by_idx: dict[int, dict[str, Any]] = {}
                    t_tools0 = time.monotonic()

                    async def _run_one_indexed(idx: int) -> tuple[bool, str, str | list[str] | None]:
                        _, tn, ta, perr = pending[idx]
                        if perr is not None:
                            return False, perr, None
                        im_list: list[dict[str, Any]] = []
                        wu_list: list[dict[str, Any]] = []
                        res = await self._run_tool(
                            environment,
                            tn,
                            ta,
                            read_cache=read_cache,
                            round_num=_round,
                            mcp_dispatch=mcp_dispatch,
                            active_shell_jobs=active_shell_jobs,
                            image_meta_out=im_list,
                            wait_until_meta_out=wu_list,
                        )
                        if im_list:
                            image_metas_by_idx[idx] = im_list
                        if wu_list:
                            wait_until_metas_by_idx[idx] = wu_list[-1]
                        return res

                    idx_cursor = 0
                    while idx_cursor < len(pending):
                        _, tname_c, targs_c, perr_c = pending[idx_cursor]
                        _par = PARALLEL_SAFE_TOOLS if "par_shell" not in RS.ON else (set(PARALLEL_SAFE_TOOLS) | {"run_shell"})
                        if perr_c is None and tname_c in _par:
                            run_group: list[int] = []
                            while (
                                idx_cursor < len(pending)
                                and pending[idx_cursor][3] is None
                                and pending[idx_cursor][1] in _par
                            ):
                                run_group.append(idx_cursor)
                                idx_cursor += 1
                            if len(run_group) == 1:
                                i0 = run_group[0]
                                try:
                                    results_map[i0] = await _run_one_indexed(i0)
                                except Exception as exc:
                                    results_map[i0] = (False, str(exc), None)
                            else:
                                g_res = await asyncio.gather(
                                    *(_run_one_indexed(i) for i in run_group),
                                    return_exceptions=True,
                                )
                                for i, r in zip(run_group, g_res):
                                    results_map[i] = (False, str(r), None) if isinstance(r, Exception) else r
                        else:
                            i0 = idx_cursor
                            idx_cursor += 1
                            if perr_c is not None:
                                results_map[i0] = (False, perr_c, None)
                            elif tname_c == "configure":
                                try:
                                    results_map[i0] = (True, self._rs.apply(targs_c), None)
                                except Exception as exc:
                                    results_map[i0] = (False, f"configure: {exc}", None)
                            elif tname_c == "set_aside":
                                raw_steps = targs_c.get("step_numbers")
                                sa_note = targs_c.get("note")
                                if not raw_steps:
                                    table = _format_step_sizes_table(
                                        messages,
                                        step_msg_records,
                                        msg_image_dims=msg_image_dims,
                                        current_est_tokens=_current_est_tokens(),
                                    )
                                    results_map[i0] = (True, table, None)
                                else:
                                    try:
                                        step_nums = [int(x) for x in raw_steps]
                                    except Exception as exc:
                                        results_map[i0] = (False, f"Invalid `step_numbers`: {exc}", None)
                                    else:
                                        sa_summary, sa_freed, _ = await _set_aside_steps(
                                            environment,
                                            messages,
                                            step_msg_records,
                                            step_nums,
                                            note=str(sa_note) if sa_note is not None else None,
                                            msg_image_dims=msg_image_dims,
                                            step=step,
                                            log_limit=self._log_limit,
                                        )
                                        delta_tokens = max(-last_real_context_tokens, delta_tokens - sa_freed)
                                        results_map[i0] = (True, sa_summary, None)
                            else:
                                try:
                                    results_map[i0] = await _run_one_indexed(i0)
                                except Exception as exc:
                                    results_map[i0] = (False, str(exc), None)
                    t_tools_sec = time.monotonic() - t_tools0
                    tools_total_sec += t_tools_sec

                    pending_images: list[tuple[str, str]] = []
                    pending_image_dims: list[tuple[int, int]] = []
                    step_controls_log: list[dict[str, Any]] = []
                    step_pictures_log: list[dict[str, Any]] = []
                    step_tools_log: list[dict[str, Any]] = []
                    trigger_rescue_now = False

                    for i, (tc_id, tname, targs, _) in enumerate(pending):
                        ok, out, img_val = results_map[i]
                        if img_val:
                            img_list = img_val if isinstance(img_val, list) else [img_val]
                            im_metas = image_metas_by_idx.get(i) or []
                            for j_im, single_url in enumerate(img_list):
                                pending_images.append((str(targs.get("path") or tname), single_url))
                                im_m = im_metas[j_im] if j_im < len(im_metas) else {}
                                pending_image_dims.append((int(im_m.get("width") or 0), int(im_m.get("height") or 0)))
                        tool_count += 1
                        tool_mix[tname] += 1
                        if failed is not None and tname == "run_shell":
                            failed.saw(step, str(targs.get("command") or ""), out)
                        elif failed is not None and tname in ("edit_file", "write_file"):
                            failed.changed = True
                        if tname == "run_shell" and "STILL RUNNING. Job " in out:
                            shell_timeouts += 1
                        if not ok and _is_container_infra_error(out):
                            # Probe container liveness instead of trusting app output text (e.g. `docker.sock` in logs).
                            alive = await _probe_container_alive(environment)
                            if alive:
                                consec_infra_errors = 0
                            else:
                                consec_infra_errors = 1
                                for _probe_i in range(1, _INFRA_PROBE_MAX_FAILS):
                                    await asyncio.sleep(_INFRA_PROBE_INTERVAL_SEC)
                                    if await _probe_container_alive(environment):
                                        alive = True
                                        consec_infra_errors = 0
                                        break
                                    consec_infra_errors += 1
                                if not alive:
                                    stopped_reason = "container_infra_dead"
                                    trace_log.append(
                                        {
                                            "round": _round,
                                            "step": step,
                                            "stopped_reason": stopped_reason,
                                            "infra_error": out,
                                            "failed_probes": consec_infra_errors,
                                        }
                                    )
                                    _sync_context()
                                    raise RuntimeError(
                                        f"Container/Docker unreachable after {consec_infra_errors} failed liveness probes: {out[:200]}"
                                    )
                        else:
                            consec_infra_errors = 0

                        # Repeat tracking: silent limits.jsonl logging ONLY (NO spin-6 nudge, NO warn-12, NO stop-25)
                        state_key = hashlib.md5(
                            f"{tname}|{json.dumps(targs, sort_keys=True, default=str)}|{ok}|{out}".encode("utf-8", errors="ignore")
                        ).hexdigest()[:12]
                        recent_state_sigs.append(state_key)
                        state_sig_counts[state_key] += 1
                        dup_count = max(recent_state_sigs.count(state_key), state_sig_counts[state_key])
                        if dup_count == 12:
                            self._log_limit(step, "spin_warn_12", 12, dup_count, tool=tname)
                        elif dup_count >= 25:
                            self._log_limit(step, "spin_stop_25", 25, dup_count, tool=tname)

                        if ok:
                            error_streak[tname] = 0
                            if tname in ("edit_file", "write_file"):
                                ep = str(targs.get("path") or targs.get("file_path") or "")
                                if ep and not ep.startswith("/tmp/"):
                                    edited_files.append(ep)
                                    recent_attempts.append(f"r{_round} {tname} {ep}")
                            elif tname == "run_shell":
                                cmd_s = str(targs.get("command") or "")
                                if _shell_command_mutates_tail(cmd_s):
                                    recent_attempts.append(f"r{_round} mutate_shell: {cmd_s}")
                                else:
                                    if not lean_audit_done and _is_safe_green_regression_cmd(cmd_s):
                                        last_green_check_cmd = cmd_s.strip()
                        else:
                            tool_errors += 1
                            error_streak[tname] = error_streak.get(tname, 0) + 1
                            if tname == "run_shell":
                                cmd_s = str(targs.get("command") or "")
                                last_failed_cmd = cmd_s
                                last_failed_out = out
                                recent_attempts.append(f"r{_round} FAIL shell `{cmd_s}` -> {out}")
                                if error_streak["run_shell"] >= 2:
                                    _escalate_primary_effort(f"r{_round}:shell_fail_streak_{error_streak['run_shell']}")
                                if (
                                    self._enable_divergent_rescue
                                    and rescue_runs < self._rescue_max
                                    and error_streak["run_shell"] >= self._rescue_trigger_fails
                                    and (self._max_rounds is None or _round < self._max_rounds - 4)
                                ):
                                    trigger_rescue_now = True

                        # Row 3: log old 40k cap without truncating; Real Wall #3: spill only if it wouldn't fit 1M context!
                        if len(out) > 40000:
                            self._log_limit(step, "tool_output_chars", 40000, len(out), tool=tname)

                        raw_res_tok = _estimate_text_tokens(out)
                        room_before = _current_room_left()
                        if tname != "set_aside" and raw_res_tok > max(0, room_before - OVERSIZED_RESULT_RESERVE):
                            ov_path = f"/tmp/v3_scratch/oversized_step_{step}_{i}.txt"
                            ok_ov, _ = await _write_container_bytes(
                                environment,
                                ov_path,
                                out.encode("utf-8", errors="replace"),
                                step=step,
                                log_limit=self._log_limit,
                            )
                            self._log_limit(
                                step,
                                "context_wall_oversized_result",
                                room_before,
                                raw_res_tok,
                                path=ov_path,
                                tool=tname,
                            )
                            if ok_ov:
                                n_lines_ov = len(out.splitlines())
                                out = (
                                    f"[Tool output (~{raw_res_tok:,} tokens) would not fit in remaining context "
                                    f"({room_before:,} of {_CTX.get()[0]:,} tokens left). "
                                    f"Full output saved to `{ov_path}` ({len(out):,} chars, {n_lines_ov:,} lines). "
                                    "Use `read_file` with `start_line`/`end_line` or `search_text` to inspect what you need.]"
                                )

                        # Row 17: full args & full output in trace_log (no [:200]/[:250] truncation!)
                        trace_log.append(
                            {
                                "round": _round,
                                "step": step,
                                "tool": tname,
                                "ok": ok,
                                "args": targs,
                                "out": out,
                            }
                        )

                        res_tok = _estimate_text_tokens(out)
                        delta_tokens += res_tok + 4
                        room_after = _current_room_left()
                        time_used_now = time.monotonic() - t_run_start
                        footer = _format_result_footer(res_tok, room_after, step, time_used_now) if (self._rs.status_line or room_after < CONTEXT_WARN_LEFT) else ""
                        msg_idx = len(messages)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "name": tname,
                                "content": out + footer,
                            }
                        )
                        step_controls_log.extend(
                            _extract_non_default_controls(
                                tname,
                                targs,
                                wait_until_meta=wait_until_metas_by_idx.get(i),
                            )
                        )
                        step_tools_log.append(
                            {
                                "tool": tname,
                                "result_chars": len(out),
                                "result_tokens": res_tok,
                                "failed": not ok,
                            }
                        )
                        if image_metas_by_idx.get(i):
                            for im_m in image_metas_by_idx[i]:
                                iw = int(im_m.get("width") or 0)
                                ih = int(im_m.get("height") or 0)
                                step_pictures_log.append(
                                    {
                                        "path": str(targs.get("path") or tname),
                                        "width": iw,
                                        "height": ih,
                                        "bytes": int(im_m.get("orig_bytes") or 0),
                                        "est_tokens": _estimate_image_tokens(iw, ih),
                                    }
                                )
                        if tname != "set_aside":
                            step_msg_records.setdefault(step, []).append(
                                {
                                    "msg_idx": msg_idx,
                                    "kind": "tool",
                                    "tool": tname,
                                    "tokens": res_tok,
                                    "aside": False,
                                }
                            )

                    if pending_images:
                        if len(pending_images) > 8:
                            self._log_limit(step, "images_per_turn", 8, len(pending_images))
                        img_msg = _format_pending_images_message(pending_images)
                        img_tok = _estimate_message_tokens(img_msg, image_dims=pending_image_dims)
                        delta_tokens += img_tok
                        img_idx = len(messages)
                        messages.append(img_msg)
                        msg_image_dims[img_idx] = list(pending_image_dims)
                        step_msg_records.setdefault(step, []).append(
                            {
                                "msg_idx": img_idx,
                                "kind": "image",
                                "tool": "image",
                                "tokens": img_tok,
                                "aside": False,
                                "image_paths": [p for p, _ in pending_images],
                            }
                        )

                    cur_cost = float(get_session_proxy_state(sid).turn_telemetry_dict().get("cost_usd") or 0.0)
                    step_cost = max(0.0, cur_cost - prev_total_cost)
                    prev_total_cost = cur_cost
                    pt_delta = (pt - prev_prompt_tokens) if (pt > 0 and prev_prompt_tokens > 0) else None
                    self._log_control_step(
                        {
                            "step": step,
                            "version": self.version(),
                            "git_commit": loaded_commit,
                            "time_used_sec": round(time.monotonic() - t_run_start, 2),
                            "llm_sec": round(t_llm_sec, 2),
                            "tools_sec": round(t_tools_sec, 2),
                            "thinking_tokens": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
                            "output_tokens": ct,
                            "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                            "prompt_tokens": pt,
                            "prompt_tokens_delta": pt_delta,
                            "prev_step_pictures_request_growth": pt_delta if prev_step_had_pictures else None,
                            "cost_usd": round(step_cost, 6),
                            "room_left": _current_room_left(),
                            "controls": step_controls_log,
                            "pictures": step_pictures_log,
                            "tools": step_tools_log,
                        }
                    )
                    if pt > 0:
                        prev_prompt_tokens = pt
                    prev_step_had_pictures = bool(pending_images)

                    trace_log.append(
                        {
                            "round": _round,
                            "step": step,
                            "model": resolved_model,
                            "usage": usage,
                            "llm_sec": round(t_llm_sec, 2),
                            "tools_sec": round(t_tools_sec, 2),
                            "finish_reason": finish_reason,
                            "n_tools": len(pending),
                            "room_left": _current_room_left(),
                        }
                    )

                    # Feature-flagged On-Demand Divergent Parallel Muse Rescue (only when genuinely stuck)
                    if trigger_rescue_now:
                        rescue_runs += 1
                        error_streak["run_shell"] = 0
                        await _exec(environment, "mkdir -p /tmp/v3_rescue_a /tmp/v3_rescue_b", timeout_sec=None)
                        r_res = await run_divergent_parallel_rescue(
                            proxy_port=port,
                            model_key=self._model_key,
                            instruction=instruction,
                            failing_command=last_failed_cmd,
                            failing_output=last_failed_out,
                            prior_attempts_summary="\n".join(recent_attempts),
                            readonly_tools=_TB_SUBAGENT_READONLY_TOOLS,
                            tool_executor_factory=_make_sub_executor,
                            reasoning_effort=self._rescue_effort,
                            max_rounds=self._rescue_max_rounds,
                            wall_timeout_sec=self._sub_timeout_sec,
                            adaptive_escalate_to=sub_escalate_to,
                        )
                        sub_telemetry.add(r_res.telemetry)
                        multi_muse_meta.setdefault("rescue_runs", []).append(
                            {
                                "round": _round,
                                "winner": r_res.winner,
                                "workers": [
                                    {
                                        "label": w.label,
                                        "status": w.status,
                                        **w.telemetry.to_dict(),
                                    }
                                    for w in r_res.workers
                                ],
                                **r_res.telemetry.to_dict(),
                            }
                        )
                        trace_log.append(
                            {
                                "round": _round,
                                "step": step,
                                "rescue_winner": r_res.winner,
                                "rescue_cost": round(r_res.telemetry.cost_usd, 6),
                                "rescue_sec": round(r_res.telemetry.duration_sec, 1),
                            }
                        )
                        if r_res.brief.strip():
                            rescue_note = (
                                "[Parallel Fresh-Context Rescue Specialists Reported Back]\n"
                                "Two independent engineers analyzed the stuck failure in isolated scratch sandboxes:\n\n"
                                f"{r_res.brief[:5500]}\n\n"
                                "Evaluate their findings critically, apply the clean minimal fix to the workspace, and verify thoroughly."
                            )
                            messages.append({"role": "user", "content": rescue_note})
                            delta_tokens += _estimate_text_tokens(rescue_note) + 4

                    _sync_context()
        finally:
            if checklist_task is not None and not checklist_task.done():
                checklist_task.cancel()
                try:
                    await checklist_task
                except Exception:
                    pass
            _sync_context()
            try:
                self.logs_dir.mkdir(parents=True, exist_ok=True)
                (self.logs_dir / "rage_trace.json").write_text(
                    json.dumps({"metadata": context.metadata, "trace": trace_log}, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass
            if "hw_log" in RS.ON:
                try:
                    _, _hw_all, _ = await _exec(environment, RS.HW_LATE_CMD, timeout_sec=20)
                    RS.log_late(self.logs_dir, _hw_all)
                except Exception:
                    pass
            if RS.AUDIT:
                try:
                    _, _fo, _ = await _exec(environment, "cat /tmp/findings.json 2>/dev/null; echo; echo ---REQ---; cat /tmp/requirements.md 2>/dev/null", timeout_sec=20)
                    (self.logs_dir / "findings.txt").write_text(_fo)
                except Exception:
                    pass


RageCodeAgent = RageAgent
