"""Lean V3 Fast Tool Runner (Local Qwen + OpenRouter Cloud Workers).

Core features:
- Static frozen system prefix (`messages[0]`) + hysteresis chunk compaction for high
  prompt-cache hit rates (cloud & local KV cache).
- Parallel read-only / compute tool execution + serialized mutations (`edit_file`,
  `write_file`, `run_shell`, interactive browser actions).
- Persistent Playwright browser tools (`browser_goto`, `browser_act`, `browser_snapshot`)
  with ref-numbered interactive DOM elements + compressed vision screenshots for
  multimodal models (Muse Ember 1.1, DeepSeek V4.1 Flash 1214).
- Professional document reader (`read_document`) for PDF (text + page rendering),
  DOCX, and XLSX.
- Explicit permission modes (`readonly`, `qa_readonly`, `workspace_write`, `autonomous`),
  scrubbed shell env + exact-value secret redaction, and large-file overwrite guard.
- Context-rich `search_text`, `mtime_ns` session read-dedup, duplicate-call guard,
  1-nudge end-of-batch verification gate, and machine-built Verification Receipt
  with flag-only test-gaming diff scan.
"""

from __future__ import annotations

import ast
import asyncio
import base64
from collections import Counter
from contextlib import AsyncExitStack
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx

from .rescue import PATCH_NAME, RESCUE_MAX_ROUNDS, check_failed, check_names, current_tree, judge_command, run_rescue, save_snapshot
from .shell_sandbox import sandbox_argv, sandbox_status
from .autotuner import (
    get_brave_api_key,
    get_fred_api_key,
    get_gemini_api_key,
    get_openrouter_api_key,
    get_wolfram_app_id,
)
from .browser_session import PersistentBrowserSession, read_document_file
from .lmstudio import LMSTUDIO_BASE_URL
from .local_tools import (
    format_search_compact,
    run_academic_search,
    run_browser_action,
    run_fred_lookup,
    run_python_solver,
    run_sec_edgar,
    run_stock_lookup,
    run_web_fetch,
    run_web_search,
    run_wolfram_alpha,
)
from .mcp_bridge import LazyMcpManager
from .packets import (
    browse_packet_tree,
    hydrate_packets,
    load_repo_card,
    resolve_repo_card_from_prompt,
    search_packets,
)
from .proxy import (
    _CODING_EDIT_CUE_RE,
    DEEPSEEK_V41_FLASH_MODEL_KEY,
    MUSE_EMBER_MODEL_KEY,
    get_model_profile,
    get_session_proxy_state,
    is_openrouter_model,
)

# Per-workspace write lock: serializes concurrent mutating sessions on the SAME repo so
# parallel runs never collide on disk, while `qa_readonly` / `readonly` run freely in parallel.
_WORKSPACE_WRITE_LOCKS: dict[str, asyncio.Lock] = {}


def _get_workspace_write_lock(workspace: str) -> asyncio.Lock:
    key = str(Path(workspace).expanduser().resolve())
    lock = _WORKSPACE_WRITE_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _WORKSPACE_WRITE_LOCKS[key] = lock
    return lock


_POLICY_RANK = {"readonly": 0, "qa_readonly": 1, "workspace_write": 2, "autonomous": 3}
DOMAIN_MODES: tuple[str, ...] = ("software", "engineering", "economics", "qa")


def normalize_domain_mode(mode: str | None) -> str:
    """Normalize explicit harness domain mode: software (default), engineering, economics, or qa."""
    raw = str(mode or "software").strip().lower()
    if raw in ("engineering", "eng", "math", "physics", "science"):
        return "engineering"
    if raw in ("economics", "econ", "finance", "financial", "macro"):
        return "economics"
    if raw in ("qa", "browser", "docs", "docs_qa", "review", "audit"):
        return "qa"
    return "software"

WORKSPACE_CUE_RE = re.compile(
    r"(\.(ts|tsx|js|jsx|mjs|cjs|py|go|rs|java|sql|json|yaml|yml|css|html|md)\b|"
    r"\b(src/|tests/|repo|repository|codebase|workspace|git diff|git status|commit|branch|"
    r"playwright|vitest|pytest|eslint|tsc|refactor|bug in|edit the file|fix the file|local file|"
    r"local hosted|locally hosted|dev server|localhost|preview server|spin up|start the app|run the app|pull up)\b)",
    re.IGNORECASE,
)

BROWSER_SAAS_CUE_RE = re.compile(
    r"(\b(playwright|browser|e2e|ui\s*qa|qa\s*audit|visual\s*(check|audit|qa|verify)|screenshot|"
    r"saas|click\s+through|portal\s+ui|live\s+browser|dom\s+audit|interactive\s+ui|login\s+flow)\b|"
    r"https?://(127\.0\.0\.1|localhost):\d+)",
    re.IGNORECASE,
)

DOC_BRIEFCASE_CUE_RE = re.compile(
    r"(\.(pdf|docx|xlsx|xlsm)\b|\b(pdf|docx|xlsx|spreadsheet|contract|compliance|briefcase|10-k|10-q|annual report)\b)",
    re.IGNORECASE,
)

_FINANCE_CUE_RE = re.compile(
    r"\b(stock|ticker|dcf|wacc|valuation|10-k|10-q|edgar|sec|earnings|revenue|eps|p/e|treasury|fred|cpi|inflation|fed funds|gdp|mortgage rate|yield|macro|bond|dividend)\b",
    re.IGNORECASE,
)

_ACADEMIC_CUE_RE = re.compile(
    r"\b(paper|papers|journal|citation|doi|scholar|academic|study|studies|theology|philosophy|literature review|peer-reviewed)\b",
    re.IGNORECASE,
)

# Shell guardrails
_GIT = r"\bgit(?:\s+(?:-[Cc]\s+\S+|--?[\w-]+(?:=\S+)?))*\s+"
_CATASTROPHIC_SHELL_RE = re.compile(
    r"\b(firebase(?:-tools)?\s+deploy|supabase\s+(db\s+(push|reset)|functions\s+deploy|secrets\s+set)|gh\s+pr\s+(create|merge))\b"
    rf"|{_GIT}push\b"
    r"|\brm\s+(?=(?:-\S+\s+)*-\w*[rR])(?:-\S+\s+)+[\"']?(/\*?|~(?:/\S*)?|\$\{?HOME\}?(?:/\S*)?|/Users/[^/\s]+(?:/[^/\s]*)?/?)[\"']?(\s|;|&|\||$)",
    re.IGNORECASE,
)
_WORKSPACE_WRITE_BLOCK_RE = re.compile(
    rf"{_GIT}(reset\s+--hard|checkout\s+(?:\S+\s+)?--(?:\s|$)|checkout\s+\.(?:\s|$)|restore\s+(?!--staged\s)|clean\s+(?:-\S+\s+)*-\w*f)"
    r"|\bsudo\s",
    re.IGNORECASE,
)
_QA_READONLY_BLOCK_RE = re.compile(
    r"(^|\s|&&|\|\||;)(rm\s|mv\s|cp\s|touch\s|mkdir\s|chmod\s|chown\s|tee\s|sed\s+-i|perl\s+-i|npm\s+(install|i|ci)\b|pnpm\s+(add|install)|pip\s+install|uv\s+pip|sudo\s)"
    rf"|{_GIT}(commit|add|reset|checkout|restore|clean|merge(?!-base)|rebase|stash|apply)\b"
    r"|\bfind\b[^|;]*\s-delete\b|\s--(write|fix)\b"
    r"|(^|[^2&=<-])>(?!&)",
    re.IGNORECASE,
)

_SENSITIVE_ENV_KEY_RE = re.compile(
    r"(API_KEY|ACCESS_KEY|SECRET|TOKEN|PASSWORD|PASSWD|WOLFRAM_APP_ID|PRIVATE_KEY)$",
    re.IGNORECASE,
)

_TEST_GAMING_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("skipped_test", re.compile(r"^\+.*\b(it|test|describe)\.(skip|only)\s*\(")),
    ("ts_suppression", re.compile(r"^\+.*(@ts-ignore|@ts-expect-error|@ts-nocheck)")),
    ("lint_suppression", re.compile(r"^\+.*(eslint-disable|#\s*noqa\b|#\s*type:\s*ignore)")),
    ("bare_except", re.compile(r"^\+\s*except\s*:\s*(pass|\.\.\.)?\s*$")),
]


def normalize_policy_mode(raw: str | None) -> str:
    """Normalize policy mode cleanly (no silent promotion of sandboxed -> autonomous)."""
    val = str(raw or "workspace_write").strip().lower()
    if val in ("readonly", "read_only"):
        return "readonly"
    if val in ("qa_readonly", "qa", "review"):
        return "qa_readonly"
    if val in ("workspace_write", "sandboxed", "write"):
        return "workspace_write"
    if val == "autonomous":
        return "autonomous"
    return "workspace_write"


def _active_secret_values() -> list[str]:
    """Collect configured API key values (>=12 chars) for exact-match redaction."""
    vals: list[str] = []
    for fn in (get_gemini_api_key, get_openrouter_api_key, get_brave_api_key, get_wolfram_app_id, get_fred_api_key):
        try:
            v = fn()
            if v and len(v) >= 12:
                vals.append(v)
        except Exception:
            pass
    return vals


def _redact_secrets(text: str, secrets: list[str]) -> str:
    if not text or not secrets:
        return text
    out = text
    for s in secrets:
        if s in out:
            out = out.replace(s, "[REDACTED_SECRET]")
    return out


_VENV_BIN_DIR = str(Path(__file__).resolve().parent.parent / ".venv" / "bin")


def _scrubbed_shell_env() -> dict[str, str]:
    """Return a copy of os.environ with API keys/tokens/secrets stripped and .venv/bin on PATH."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not _SENSITIVE_ENV_KEY_RE.search(k)
    }
    cur_path = env.get("PATH", "/usr/bin:/bin")
    env["PATH"] = ":".join(p for p in cur_path.split(":") if p != _VENV_BIN_DIR)
    return env


# ---------------------------------------------------------------------------
# Tool JSON Schemas
# ---------------------------------------------------------------------------

V2_FAST_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "load_packet",
            "description": "Load 1 or more archetype packets (mental models, formulas, verification checklists).",
            "parameters": {
                "type": "object",
                "properties": {
                    "packet_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Exact packet IDs, e.g. ['engineering/mechanical/rotational-dynamics-and-torsion'].",
                    }
                },
                "required": ["packet_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browse_packets",
            "description": "Browse the hierarchical packet tree (optional prefix) or search all packets by keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prefix": {"type": "string"},
                    "query": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Fast live web search (4-6 concise keywords) for specs, codes, dates, prices, or <90% certain facts. Set fetch_top=true to also extract the top result page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 4},
                    "fetch_top": {"type": "boolean", "default": False},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch a URL and extract clean readable text (with PDF/JS fallback via Jina Reader).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 5000},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Compute & constraint oracle with pint (ureg, Q_), sympy (sp), scipy, numpy (np), pandas (pd), duckdb, networkx (nx), anastruct (SystemElements), and verify(cond, label) pre-imported.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Short Python script with verify()/assert checks; print every number you will report."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stock_lookup",
            "description": "Pull live market quote, valuation ratios, and financial statements via yfinance.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "detail": {"type": "string", "enum": ["summary", "full", "financials"], "default": "summary"},
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_open",
            "description": "One-shot headless Chromium open + optional JS eval (use browser_goto/browser_act/browser_snapshot for multi-step interactive SaaS/UI testing).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "js": {"type": "string"},
                    "screenshot": {"type": "string"},
                },
                "required": ["url"],
            },
        },
    },
]

V2_INTERACTIVE_BROWSER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "browser_goto",
            "description": "Navigate the persistent headless Chromium tab to a URL. Returns title, headings, visible text, ref-numbered interactive elements ([1]..[50] for clicking/filling), and console/page errors. Set include_screenshot=true to visually inspect the page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "wait_until": {"type": "string", "enum": ["domcontentloaded", "load", "networkidle"], "default": "domcontentloaded"},
                    "include_screenshot": {"type": "boolean", "default": False},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_act",
            "description": "Interact with the persistent browser page (preserves cookies/localStorage/IndexedDB/SPA state). Pass a single `action` OR batch a multi-step sequence in `actions` (e.g. fill multiple fields + click submit in ONE turn).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["click", "fill", "type", "press", "select", "check", "hover", "scroll", "wait", "back", "reload", "eval"],
                    },
                    "ref": {"type": "integer", "description": "Interactive element ref number returned by browser_goto/browser_act/browser_snapshot."},
                    "selector": {"type": "string", "description": "Optional CSS or Playwright selector if not using `ref`."},
                    "value": {"type": "string", "description": "Text to fill/type, key to press, option to select, or scroll deltaY pixels."},
                    "js": {"type": "string", "description": "JS expression to evaluate when action='eval'."},
                    "wait_ms": {"type": "integer", "default": 400},
                    "include_screenshot": {"type": "boolean", "default": False},
                    "actions": {
                        "type": "array",
                        "description": "Batch up to 12 sequential actions in one call (each object takes action, ref/selector, value/js, optional wait_ms).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "action": {"type": "string"},
                                "ref": {"type": "integer"},
                                "selector": {"type": "string"},
                                "value": {"type": "string"},
                                "js": {"type": "string"},
                                "wait_ms": {"type": "integer"},
                            },
                            "required": ["action"],
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_snapshot",
            "description": "Capture current interactive DOM elements, console/page errors, localStorage/IndexedDB summary, and optionally attach a visual screenshot for layout/UI verification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_screenshot": {"type": "boolean", "default": True},
                    "full_page": {"type": "boolean", "default": False},
                },
            },
        },
    },
]

V2_DOCUMENT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_document",
        "description": "Read professional documents (.pdf, .docx, .xlsx). For PDFs, pass page ranges ('1-5') and optionally `render_page` or `render_pages` (up to 3 pages) to visually inspect charts/tables/stamps in one turn.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path or path relative to workspace root."},
                "pages": {"type": "string", "description": "Optional PDF page range, e.g. '1-5' or '2,7'."},
                "render_page": {"type": "integer", "description": "Optional 1-based PDF page number to attach as a visual image."},
                "render_pages": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional list of up to 3 1-based PDF page numbers to render visually in one turn.",
                },
            },
            "required": ["path"],
        },
    },
}

V2_WORKSPACE_READ_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and folders inside the workspace (relative path, default '.').",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "max_depth": {"type": "integer", "default": 2},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file with line numbers. Batch multiple read_file calls in parallel! Unchanged ranges already in context return a short pointer unless force=true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to workspace root."},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 400},
                    "force": {"type": "boolean", "default": False},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search text/regex across workspace files with surrounding context lines; returns file:line snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "context_lines": {"type": "integer", "default": 2},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_outline",
            "description": "Fast AST/symbol map of a file (classes, functions, exported components/hooks + exact line numbers). Use on large files (>300 lines) before read_file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to workspace root."},
                },
                "required": ["path"],
            },
        },
    },
]

V2_WORKSPACE_WRITE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Surgically replace text in a workspace file. Pass a single `target`+`replacement`, OR batch multiple hunks in one atomic call via `edits: [{target, replacement}, ...]`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string", "description": "Exact existing text to replace (include surrounding lines so it is unique)."},
                    "replacement": {"type": "string"},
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
                    "replace_all": {
                        "type": "boolean",
                        "default": False,
                        "description": "Replace all occurrences of target (default false).",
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
            "description": "Create a new file inside the workspace (or overwrite small files; existing files >100 lines require edit_file or overwrite=true).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean", "default": False},
                },
                "required": ["path", "content"],
            },
        },
    },
]

V2_ASK_PEER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ask_peer",
        "description": (
            "Hand off a subtask or request a second-opinion review from your peer specialist model "
            "(depth-capped at 1, collision-safe, never escalates permissions). "
            "Use `peer='deepseek'` for live browser/SaaS UI QA (Playwright + vision) or a second-opinion adversarial "
            "code review; use `peer='ember'` for fast multi-file coding, refactoring, terminal/Vitest implementation, "
            "or PDF/DOCX/XLSX documents."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "peer": {
                    "type": "string",
                    "enum": ["deepseek", "ember"],
                    "description": "'deepseek' (DeepSeek V4.1 Flash 1214) or 'ember' (Muse Ember 1.1).",
                },
                "task": {
                    "type": "string",
                    "description": "Self-contained brief naming exact files, URLs, goals, and what to return.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["qa_readonly", "workspace_write", "readonly"],
                    "default": "qa_readonly",
                    "description": "Peer permission mode (capped at your own current permission ceiling).",
                },
            },
            "required": ["peer", "task"],
        },
    },
}

V2_SHELL_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": (
            "Run a verification or read/test shell command inside the workspace (e.g. `git diff`, `npx tsc --noEmit`, `npx vitest run <file>`). "
            "If starting a temporary background server in shell, ALWAYS redirect stdio so the command returns immediately (e.g. `PORT=18202 node server.mjs >/tmp/srv.log 2>&1 &`) and kill it when done."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_sec": {"type": "integer", "default": 60},
            },
            "required": ["command"],
        },
    },
}

V2_EXTRA_LAZY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "sec_edgar",
            "description": "Zero-key SEC EDGAR lookup: recent 10-K/10-Q/8-K filing URLs and 4-year audited XBRL financials.",
            "parameters": {
                "type": "object",
                "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "academic_search",
            "description": "Zero-key OpenAlex peer-reviewed academic search: papers, authors, years, citations, DOIs, and abstracts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wolfram_alpha",
            "description": "Query Wolfram Alpha LLM API for exact math, integrals/ODEs, material/fuel properties, steam tables, and constants.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fred_lookup",
            "description": "Query Federal Reserve Economic Data (FRED) by series ID (e.g. 'DGS10', 'FEDFUNDS', 'CPIAUCSL') or keyword search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "series_or_query": {"type": "string"},
                    "limit": {"type": "integer", "default": 8},
                },
                "required": ["series_or_query"],
            },
        },
    },
    V2_DOCUMENT_TOOL,
    *V2_INTERACTIVE_BROWSER_TOOLS,
]

V2_LAZY_META_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "enable_tools",
        "description": "Lazy-load extra tools or MCP servers on demand (0 token bloat until requested). Built-in: ['browser', 'read_document', 'web_search', 'web_fetch', 'browser_open', 'stock_lookup', 'sec_edgar', 'academic_search', 'wolfram_alpha', 'fred_lookup'], or MCP servers like 'mcp:context7' and 'mcp:chrome-devtools'. Pass ['list'] to see all.",
        "parameters": {
            "type": "object",
            "properties": {
                "tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tool names, 'browser' (mounts browser_goto/act/snapshot), or 'mcp:<server>'.",
                }
            },
            "required": ["tools"],
        },
    },
}

PARALLEL_SAFE_TOOLS: set[str] = {
    "list_files",
    "read_file",
    "read_outline",
    "search_text",
    "read_document",
    "web_search",
    "web_fetch",
    "run_python",
    "load_packet",
    "browse_packets",
    "stock_lookup",
    "sec_edgar",
    "academic_search",
    "wolfram_alpha",
    "fred_lookup",
    "enable_tools",
}

TOOL_POLICY_GROUPS: dict[str, tuple[str, ...]] = {
    "web": ("web_search", "web_fetch", "browser_open", "browser_goto", "browser_act", "browser_snapshot"),
    "math": ("run_python", "wolfram_alpha"),
    "finance": ("stock_lookup", "sec_edgar", "fred_lookup"),
    "docs": ("academic_search", "read_document"),
}


# ---------------------------------------------------------------------------
# Workspace Primitives
# ---------------------------------------------------------------------------

_SAFE_TMP_BASENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _is_scratch_path(raw_path: str, scratch_dir: Path | None) -> bool:
    if not scratch_dir or not raw_path:
        return False
    p_str = raw_path.strip()
    if p_str.startswith("/tmp/") or p_str.startswith("/private/tmp/"):
        rest = p_str.split("/tmp/", 1)[1]
        if "/" not in rest and _SAFE_TMP_BASENAME_RE.fullmatch(rest):
            return True
    try:
        resolved = Path(p_str).expanduser().resolve()
        s_root = scratch_dir.resolve()
        return resolved == s_root or s_root in resolved.parents
    except Exception:
        return False


def _resolve_ws_path(
    workspace: str,
    raw_path: str,
    *,
    scratch_dir: Path | None = None,
    allow_tmp_write: bool = False,
) -> Path:
    root = Path(workspace).expanduser().resolve()
    p_str = (raw_path or ".").strip()
    if scratch_dir is not None:
        s_root = scratch_dir.resolve()
        cand_tmp = Path(p_str)
        if cand_tmp.is_absolute():
            res_tmp = cand_tmp.resolve()
            if res_tmp == s_root or s_root in res_tmp.parents:
                return res_tmp
            # Map flat `/tmp/<basename>` repro scripts cleanly into the isolated session scratch dir
            if allow_tmp_write and (p_str.startswith("/tmp/") or p_str.startswith("/private/tmp/")):
                rest = p_str.split("/tmp/", 1)[1]
                if "/" not in rest and _SAFE_TMP_BASENAME_RE.fullmatch(rest):
                    s_root.mkdir(parents=True, exist_ok=True)
                    return (s_root / rest).resolve()
    cand = Path(p_str)
    resolved = cand.resolve() if cand.is_absolute() else (root / cand).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"Path escapes workspace: {raw_path}")
    return resolved


def _cap_tool_output(text: str, limit: int = 40000) -> str:
    """Cap tool output with an explicit visible banner — never silently drop content."""
    if len(text) <= limit:
        return text
    return (
        text[:limit]
        + f"\n\n[TRUNCATED: showed first {limit:,} of {len(text):,} chars — narrow your query or read specific line ranges.]"
    )


def _format_numbered_lines_bounded(
    path_label: str,
    lines: list[str],
    start_line: int,
    end_line: int,
    max_chars: int = 36000,
) -> tuple[str, int, int, bool]:
    """Format numbered lines within a line-aligned char budget.

    Returns `(formatted_text, actual_start, actual_end, was_truncated)` so callers
    can cache ONLY the exact lines that were actually delivered to the model.
    """
    total = len(lines)
    if total == 0:
        return f"=== {path_label} (0 lines — empty file) ===", 1, 0, False
    s = min(max(1, int(start_line or 1)), total)
    e = min(total, max(s, int(end_line or (s + 399))))
    if e - s > 600:
        e = s + 600

    out_lines: list[str] = []
    used = 0
    actual_end = s - 1
    truncated = False
    for ln_no in range(s, e + 1):
        raw_ln = lines[ln_no - 1]
        entry = f"{ln_no}: {raw_ln}"
        if out_lines and (used + len(entry) + 1 > max_chars):
            truncated = True
            break
        if not out_lines and len(entry) > max_chars:
            entry = entry[:max_chars] + f" ... [line {ln_no} truncated at {max_chars:,} of {len(raw_ln):,} chars]"
            out_lines.append(entry)
            actual_end = ln_no
            truncated = True
            break
        out_lines.append(entry)
        used += len(entry) + 1
        actual_end = ln_no

    header = f"=== {path_label} (lines {s}-{actual_end} of {total}) ==="
    body = header + "\n" + "\n".join(out_lines)
    if truncated:
        next_ln = actual_end + 1
        if next_ln <= total:
            body += (
                f"\n[Truncated at line {actual_end} of {total} due to {max_chars:,}-char limit — "
                f"call read_file(path=\"{path_label}\", start_line={next_ln}) to read the rest.]"
            )
        else:
            body += f"\n[Line {actual_end} exceeded {max_chars:,}-char limit.]"
    return body, s, actual_end, truncated


def _ws_list_files(workspace: str, rel: str = ".", max_depth: int = 2) -> str:
    root = Path(workspace).expanduser().resolve()
    target = _resolve_ws_path(workspace, rel)
    if not target.exists():
        return f"Not found: {rel}"
    ignore = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".next", ".firebase"}
    out: list[str] = []
    base_depth = len(target.parts)
    for dp, dns, fns in os.walk(target):
        depth = len(Path(dp).parts) - base_depth
        dns[:] = sorted(d for d in dns if d not in ignore)
        if depth >= max_depth:
            dns[:] = []
        rel_dp = Path(dp).relative_to(root)
        prefix = "" if str(rel_dp) == "." else f"{rel_dp}/"
        for d in dns:
            out.append(f"{prefix}{d}/")
        for f in sorted(fns):
            if f == ".DS_Store":
                continue
            out.append(f"{prefix}{f}")
    if not out:
        return "(empty directory)"
    if len(out) > 300:
        return "\n".join(out[:300]) + f"\n... [Showing first 300 of {len(out)} entries — specify a subdirectory or smaller max_depth]"
    return "\n".join(out)


_SYMBOL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z0-9_$]+)\s*\("),
    re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z0-9_$]+)"),
    re.compile(r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z0-9_$]+)"),
    re.compile(r"^\s*(?:export\s+)?const\s+([A-Za-z0-9_$]+)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z0-9_$]+)\s*=>"),
    re.compile(r"^\s*(?:export\s+)?const\s+([A-Za-z0-9_$]+)\s*=\s*(?:React\.)?(?:memo|forwardRef|useCallback)\("),
    re.compile(r"^\s*func\s+(?:\([^)]+\)\s+)?([A-Za-z0-9_]+)\s*\("),
    re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl)\s+([A-Za-z0-9_]+)"),
]


def _ws_read_outline(workspace: str, path: str) -> str:
    p = _resolve_ws_path(workspace, path)
    if not p.is_file():
        return f"File not found: {path}"
    raw = p.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    total = len(lines)
    ext = p.suffix.lower()
    out: list[str] = [f"=== OUTLINE: {path} ({total} lines) ==="]

    if ext == ".py":
        try:
            tree = ast.parse(raw)
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    kind = "class" if isinstance(node, ast.ClassDef) else ("async def" if isinstance(node, ast.AsyncFunctionDef) else "def")
                    out.append(f"L{node.lineno}: {kind} {node.name}")
            if len(out) > 1:
                body = sorted(out[1:], key=lambda s: int(s.split(":", 1)[0][1:]))[:150]
                return "\n".join([out[0], *body])
        except SyntaxError:
            pass

    if ext in (".md", ".markdown"):
        for i, ln in enumerate(lines, 1):
            if ln.startswith("#"):
                out.append(f"L{i}: {ln[:110]}")
                if len(out) >= 120:
                    break
        return "\n".join(out) if len(out) > 1 else f"{out[0]}\n(no headings found)"

    for i, ln in enumerate(lines, 1):
        for pat in _SYMBOL_PATTERNS:
            if pat.match(ln):
                out.append(f"L{i}: {ln.strip()[:110]}")
                break
        if len(out) >= 150:
            out.append("... (truncated at 150 symbols)")
            break
    return "\n".join(out) if len(out) > 1 else f"{out[0]}\n(no top-level symbols detected; use search_text or read_file)"


def _ws_read_file(workspace: str, path: str, start_line: int = 1, end_line: int = 400) -> str:
    p = _resolve_ws_path(workspace, path)
    if not p.is_file():
        return f"File not found: {path}"
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    body, _, _, _ = _format_numbered_lines_bounded(path, lines, start_line, end_line, max_chars=36000)
    return body


def _ws_search_text(workspace: str, query: str, rel: str = ".", context_lines: int = 2) -> str:
    root = Path(workspace).expanduser().resolve()
    target = _resolve_ws_path(workspace, rel)
    if not query.strip():
        return "Empty search query."
    ctx = min(max(0, int(context_lines if context_lines is not None else 2)), 6)
    rg = shutil.which("rg")
    if rg:
        cmd = [
            rg,
            "-n",
            "--no-heading",
            "-S",
            "--max-count",
            "20",
            "--max-columns",
            "220",
            "--glob", "!node_modules/**",
            "--glob", "!.git/**",
            "--glob", "!dist/**",
            "--glob", "!.venv/**",
        ]
        if ctx > 0:
            cmd.extend(["-C", str(ctx)])
        cmd.extend([query, str(target)])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if proc.returncode == 2:
            # Invalid regex syntax -> retry as fixed literal string
            cmd_f = [rg, "-n", "--no-heading", "-S", "-F", "--max-count", "20", "--max-columns", "220", "--glob", "!node_modules/**", "--glob", "!.git/**", "--glob", "!dist/**", "--glob", "!.venv/**"]
            if ctx > 0:
                cmd_f.extend(["-C", str(ctx)])
            cmd_f.extend([query, str(target)])
            proc = subprocess.run(cmd_f, capture_output=True, text=True, timeout=20)
        raw = (proc.stdout or "").strip()
        if not raw:
            return f"No matches for '{query}'."
        all_lines = raw.splitlines()
        cleaned = [ln.replace(str(root) + "/", "") for ln in all_lines[:200]]
        if len(all_lines) > 200:
            cleaned.append(f"... [Showing first 200 of {len(all_lines)} lines — narrow path or query for more]")
        return "\n".join(cleaned)

    # Pure Python fallback with regex support + surrounding context lines
    hits: list[str] = []
    ignore = {".git", "node_modules", ".venv", "dist", "build"}
    flags = re.IGNORECASE if query == query.lower() else 0
    try:
        pat = re.compile(query, flags)
    except re.error:
        pat = re.compile(re.escape(query), flags)

    files_to_scan = [target] if target.is_file() else []
    if not files_to_scan:
        for dp, dns, fns in os.walk(target):
            dns[:] = [d for d in dns if d not in ignore]
            for fn in fns:
                files_to_scan.append(Path(dp) / fn)

    for fp in files_to_scan:
        try:
            file_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        rel_fp = str(fp.relative_to(root))
        file_match_count = 0
        last_emitted = -1
        for idx, ln in enumerate(file_lines):
            if pat.search(ln):
                file_match_count += 1
                lo = max(0, idx - ctx)
                hi = min(len(file_lines) - 1, idx + ctx)
                if last_emitted >= 0 and lo > last_emitted + 1:
                    hits.append("--")
                for j in range(max(lo, last_emitted + 1), hi + 1):
                    sep = ":" if j == idx else "-"
                    hits.append(f"{rel_fp}{sep}{j + 1}{sep} {file_lines[j][:220]}")
                last_emitted = hi
                if file_match_count >= 20:
                    break
    if not hits:
        return f"No matches for '{query}'."
    if len(hits) > 200:
        return "\n".join(hits[:200]) + f"\n... [Showing first 200 of {len(hits)} lines — narrow path or query for more]"
    return "\n".join(hits)


def _closest_line_hint(text: str, target: str) -> str:
    """Self-healing mismatch hint: return the nearest matching lines in `text` so the model doesn't need a re-read turn."""
    lines = text.splitlines()
    if not lines:
        return "(file is empty)"
    t_lines = [ln.strip() for ln in target.splitlines() if ln.strip()]
    if not t_lines:
        return "(empty target)"
    anchor = t_lines[0]
    best_idx = -1
    best_score = 0.0
    anchor_toks = set(re.findall(r"[A-Za-z0-9_]+", anchor))
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        if anchor in s or s in anchor:
            score = 10.0 + min(len(anchor), len(s)) / max(len(anchor), len(s), 1)
        elif anchor_toks:
            lt = set(re.findall(r"[A-Za-z0-9_]+", s))
            if not lt:
                continue
            score = len(anchor_toks & lt) / max(len(anchor_toks | lt), 1)
        else:
            continue
        if score > best_score:
            best_score = score
            best_idx = i
    if best_idx < 0 or best_score < 0.25:
        return ""
    lo = max(0, best_idx - 3)
    hi = min(len(lines), best_idx + max(len(t_lines) + 3, 6))
    snippet = "\n".join(f"{j + 1}: {lines[j]}" for j in range(lo, hi))
    return f"\nClosest match near line {best_idx + 1}:\n{snippet}"


_SMART_SINGLE_RE = re.compile(r"[\u2018\u2019\u201A\u201B]")
_SMART_DOUBLE_RE = re.compile(r"[\u201C\u201D\u201E\u201F]")
_UNICODE_DASH_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_UNICODE_SPACE_RE = re.compile(r"[\u00A0\u2002-\u200A\u202F\u205F\u3000]")


def _normalize_fuzzy_edit(text: str) -> str:
    """Pi-style progressive normalization: NFKC, strip trailing whitespace per line, normalize smart quotes/dashes/spaces."""
    s = unicodedata.normalize("NFKC", text)
    s = "\n".join(ln.rstrip(" \t") for ln in s.split("\n"))
    s = _SMART_SINGLE_RE.sub("'", s)
    s = _SMART_DOUBLE_RE.sub('"', s)
    s = _UNICODE_DASH_RE.sub("-", s)
    return _UNICODE_SPACE_RE.sub(" ", s)


def _find_line_normalized_spans(text: str, target: str, *, trim_leading: bool = False) -> list[tuple[int, int, str]]:
    """Return all (start_char, end_char, matched_text) spans where target matches line-by-line after fuzzy normalization."""
    t_lines = target.splitlines()
    if not t_lines or not any(ln.strip() for ln in t_lines):
        return []
    norm_fn = (lambda s: _normalize_fuzzy_edit(s).strip()) if trim_leading else (lambda s: _normalize_fuzzy_edit(s))
    t_norm = [norm_fn(ln) for ln in t_lines]
    f_lines = text.splitlines(keepends=True)
    n = len(t_norm)
    if n > len(f_lines):
        return []
    offsets: list[int] = []
    pos = 0
    for ln in f_lines:
        offsets.append(pos)
        pos += len(ln)
    spans: list[tuple[int, int, str]] = []
    for i in range(len(f_lines) - n + 1):
        if all(norm_fn(f_lines[i + j].rstrip("\r\n")) == t_norm[j] for j in range(n)):
            start = offsets[i]
            end = offsets[i + n - 1] + len(f_lines[i + n - 1])
            if not target.endswith(("\n", "\r")) and end > start and text[end - 1] == "\n":
                end -= 1
                if end > start and text[end - 1] == "\r":
                    end -= 1
            spans.append((start, end, text[start:end]))
    return spans


def _find_line_trimmed_spans(text: str, target: str) -> list[tuple[int, int, str]]:
    """Return all (start_char, end_char, matched_text) spans where target matches line-by-line after .strip()."""
    return _find_line_normalized_spans(text, target, trim_leading=True)


def _reindent_replacement(target: str, matched: str, replacement: str) -> str:
    """If target and matched differ only by a uniform leading indent prefix, preserve the file's indentation."""
    t_nonempty = [ln for ln in target.splitlines() if ln.strip()]
    m_nonempty = [ln for ln in matched.splitlines() if ln.strip()]
    if not t_nonempty or not m_nonempty:
        return replacement
    t_lead = t_nonempty[0][: len(t_nonempty[0]) - len(t_nonempty[0].lstrip(" \t"))]
    m_lead = m_nonempty[0][: len(m_nonempty[0]) - len(m_nonempty[0].lstrip(" \t"))]
    if t_lead == m_lead:
        return replacement
    r_lines = replacement.splitlines(keepends=True)
    r_nonempty = [ln for ln in r_lines if ln.strip()]
    if t_lead and not all(ln.startswith(t_lead) for ln in r_nonempty):
        return replacement
    out: list[str] = []
    for ln in r_lines:
        if ln.strip():
            out.append(m_lead + ln[len(t_lead) :])
        else:
            out.append(ln)
    return "".join(out)


def _ws_edit_file_batch(
    workspace: str,
    path: str,
    edits: list[tuple[str, str]],
    *,
    replace_all: bool = False,
    scratch_dir: Path | None = None,
) -> tuple[bool, str]:
    """Apply 1 or more (target, replacement) edits atomically against the pre-edit file with Pi-style fuzzy fallback.

    Every edit is located against the original file text (preventing Edit 1 from breaking Edit 2+), overlapping
    edits are explicitly flagged, and if multiple edits fail, ALL failures are reported in a single response.
    """
    p = _resolve_ws_path(workspace, path, scratch_dir=scratch_dir)
    if not p.is_file():
        return False, f"File not found: {path}"
    if not edits:
        return False, f"No edits provided for {path}."
    raw_bytes = p.read_bytes().decode("utf-8", errors="surrogateescape")
    uses_crlf = "\r\n" in raw_bytes
    original = raw_bytes.replace("\r\n", "\n")

    # (start_char, end_char, replacement_text, edit_idx)
    planned: list[tuple[int, int, str, int]] = []
    errors: list[str] = []
    fuzzy_used = 0
    total = len(edits)

    for idx, (raw_target, raw_replacement) in enumerate(edits, 1):
        target = raw_target.replace("\r\n", "\n")
        replacement = raw_replacement.replace("\r\n", "\n")
        if not target:
            errors.append(f"Edit {idx}/{total} in {path} has empty `target`.")
            continue
        count = original.count(target)
        if count == 1:
            pos = original.find(target)
            planned.append((pos, pos + len(target), replacement, idx))
            continue
        if count > 1:
            if replace_all:
                pos = 0
                while True:
                    f_idx = original.find(target, pos)
                    if f_idx < 0:
                        break
                    planned.append((f_idx, f_idx + len(target), replacement, idx))
                    pos = f_idx + len(target)
                continue
            match_lines: list[int] = []
            pos = 0
            while len(match_lines) < 6:
                f_idx = original.find(target, pos)
                if f_idx < 0:
                    break
                match_lines.append(original.count("\n", 0, f_idx) + 1)
                pos = f_idx + max(1, len(target))
            errors.append(
                f"Edit {idx}/{total} failed — target matched {count} times in {path} (lines {match_lines}). Include 1-2 surrounding lines, or pass replace_all=true to replace all occurrences."
            )
            continue

        # Fallback 1: exact-indent normalized match (trailing whitespace + Unicode quotes/dashes/spaces)
        spans = _find_line_normalized_spans(original, target, trim_leading=False)
        if not spans:
            # Fallback 2: unique line-trimmed normalized match (tolerates leading indent drift cleanly)
            spans = _find_line_normalized_spans(original, target, trim_leading=True)
        if len(spans) == 1:
            s_char, e_char, matched = spans[0]
            planned.append((s_char, e_char, _reindent_replacement(target, matched, replacement), idx))
            fuzzy_used += 1
            continue
        if len(spans) > 1:
            if replace_all:
                for s_char, e_char, matched in spans:
                    planned.append((s_char, e_char, _reindent_replacement(target, matched, replacement), idx))
                fuzzy_used += 1
                continue
            match_lines = [original.count("\n", 0, s) + 1 for s, _, _ in spans[:6]]
            errors.append(
                f"Edit {idx}/{total} failed — whitespace-trimmed target matched {len(spans)} times in {path} (lines {match_lines}). Include 1-2 surrounding lines, or pass replace_all=true to replace all occurrences."
            )
            continue
        hint = _closest_line_hint(original, target)
        errors.append(f"Edit {idx}/{total} failed — target text not found in {path}.{hint}")

    if errors:
        return False, "\n\n".join(errors)

    # Check for overlapping spans across edits before applying bottom-to-top
    planned.sort(key=lambda item: (item[0], item[1]))
    for (s1, e1, _, idx1), (s2, e2, _, idx2) in zip(planned, planned[1:]):
        if s2 < e1:
            ln = original.count("\n", 0, s2) + 1
            return (
                False,
                f"Edit {idx1}/{total} and Edit {idx2}/{total} overlap near line {ln} in {path}. "
                "Combine overlapping or neighboring changes into a single edit.",
            )

    updated = original
    for s_char, e_char, rep_text, _ in reversed(planned):
        updated = updated[:s_char] + rep_text + updated[e_char:]

    final_text = updated.replace("\n", "\r\n") if uses_crlf else updated
    p.write_bytes(final_text.encode("utf-8", errors="surrogateescape"))
    label = "1 replacement" if total == 1 else f"{total} atomic replacements"
    if fuzzy_used:
        label += f", {fuzzy_used} whitespace-matched"
    return True, f"Updated {path} cleanly ({label})."


def _ws_edit_file(
    workspace: str,
    path: str,
    target: str,
    replacement: str,
    *,
    replace_all: bool = False,
    scratch_dir: Path | None = None,
) -> tuple[bool, str]:
    return _ws_edit_file_batch(workspace, path, [(target, replacement)], replace_all=replace_all, scratch_dir=scratch_dir)


def _ws_write_file(
    workspace: str,
    path: str,
    content: str,
    overwrite: bool = False,
    *,
    scratch_dir: Path | None = None,
) -> tuple[bool, str]:
    p = _resolve_ws_path(workspace, path, scratch_dir=scratch_dir, allow_tmp_write=True)
    if p.is_file() and not overwrite:
        try:
            existing_lines = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
            if existing_lines > 100:
                return (
                    False,
                    f"Blocked overwrite of existing {existing_lines}-line file `{path}`. "
                    "Use `edit_file` for surgical edits, or pass `overwrite: true` only if a full rewrite is intended.",
                )
        except OSError:
            pass
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    if scratch_dir is not None and _is_scratch_path(str(p), scratch_dir) and str(p) != path.strip():
        return True, f"Wrote scratch file `{p}` ({len(content)} chars). Use this exact path when running it."
    return True, f"Wrote {path} ({len(content)} chars)."


def _missing_module_hint(workspace: str, output: str) -> str:
    """Self-healing shell hint: on ERR_MODULE_NOT_FOUND / ModuleNotFoundError, list real files in that folder."""
    if not any(k in output for k in ("ERR_MODULE_NOT_FOUND", "Cannot find module", "ModuleNotFoundError")):
        return ""
    m = re.search(r"['\"]((?:\./|\.\./|src/|tests/)[^'\"]+)['\"]", output)
    if not m:
        return ""
    raw_ref = m.group(1)
    root = Path(workspace).expanduser().resolve()
    cand_dir = (root / Path(raw_ref).parent).resolve()
    if not cand_dir.is_dir() or not cand_dir.is_relative_to(root):
        cand_dir = (root / "src").resolve() if (root / "src").is_dir() else root
    try:
        items = sorted(p.name for p in cand_dir.iterdir() if not p.name.startswith("."))[:14]
        if items:
            rel_d = str(cand_dir.relative_to(root)) if cand_dir != root else "."
            return f"\n[Import Hint: files in `{rel_d}/`: {', '.join(items)}]"
    except OSError:
        pass
    return ""


def _run_end_of_batch_static_check(
    workspace: str,
    edited_files: list[str],
    shell_checks: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Fast zero-config syntax check on edited Python files only (runs silently once before concluding)."""
    ws = Path(workspace).expanduser().resolve()
    uniq = list(dict.fromkeys(edited_files))
    py_files = [str(_resolve_ws_path(workspace, f)) for f in uniq if f.endswith(".py") and _resolve_ws_path(workspace, f).is_file()]

    errors: list[str] = []
    if py_files:
        proc = subprocess.run(
            [sys.executable, "-m", "py_compile", *py_files[:20]],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            errors.append(f"py_compile failed:\n{(proc.stderr or proc.stdout or '')[:1200]}")

    if not errors:
        return True, ""
    diff_stat = ""
    if (ws / ".git").exists():
        try:
            diff_stat = subprocess.check_output(
                ["git", "-C", str(ws), "diff", "--stat"], text=True, stderr=subprocess.DEVNULL, timeout=2
            ).strip()[:600]
        except Exception:
            pass
    body = "\n\n".join(errors) + (f"\n\nCurrent diff:\n{diff_stat}" if diff_stat else "")
    return False, body


_EXPLICIT_FILE_RE = re.compile(r"(?<![A-Za-z0-9_/-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.(?:py|ts|tsx|js|jsx|mjs|cjs|sql|json|go|rs))\b")


def _prefetch_named_files(
    workspace: str,
    prompt: str,
    read_cache: dict[tuple[str, int, int], tuple[int, int]] | None = None,
) -> str:
    """Turn-1 dynamic-tail prefetch: attach short files (<=140 lines) or outlines of files named in the prompt."""
    matches = list(dict.fromkeys(m.group(1) for m in _EXPLICIT_FILE_RE.finditer(prompt or "")))
    if not matches:
        return ""
    blocks: list[str] = []
    total_chars = 0
    for rel in matches[:3]:
        try:
            p = _resolve_ws_path(workspace, rel)
            if not p.is_file():
                continue
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            if len(lines) <= 140:
                full = _ws_read_file(workspace, rel, 1, len(lines))
                chunk = full[:1400]
                if read_cache is not None and len(chunk) == len(full):  # a cut-off file has not been read
                    read_cache[(str(p), 1, len(lines))] = (p.stat().st_mtime_ns, 0)
            else:
                chunk = _ws_read_outline(workspace, rel)[:1100]
            if total_chars + len(chunk) > 3600:
                break
            blocks.append(chunk)
            total_chars += len(chunk)
        except Exception:
            continue
    return ("\n=== PREFETCHED MENTIONED FILES ===\n" + "\n\n".join(blocks)) if blocks else ""


def _line_clean_tail(text: str, limit: int) -> str:
    """Return the last `limit` chars starting on a clean newline boundary when possible."""
    if len(text) <= limit:
        return text
    tail = text[-limit:]
    nl = tail.find("\n")
    return tail[nl + 1 :] if 0 <= nl < 200 else tail


def _line_clean_head_tail(text: str, head_limit: int, tail_limit: int) -> str:
    """Keep both the start (first errors/tracebacks) and end (summary/exit) of long output."""
    if len(text) <= head_limit + tail_limit + 80:
        return text
    head = text[:head_limit]
    nl_h = head.rfind("\n")
    if nl_h > head_limit - 200 and nl_h > 0:
        head = head[:nl_h]
    tail = text[-tail_limit:]
    nl_t = tail.find("\n")
    if 0 <= nl_t < 200:
        tail = tail[nl_t + 1 :]
    omitted = max(0, len(text) - len(head) - len(tail))
    return f"{head}\n... [omitted {omitted:,} chars] ...\n{tail}"


_SHELL_MUTATE_CMD_RE = re.compile(
    r"(?:^|\s)(?:"
    r"sed\s+(?:-\S+\s+)*-i\b"
    r"|perl\s+(?:-\S+\s+)*-\w*i\b"
    r"|tee\s+(?:-\S+\s+)*"
    r"|mv\s+"
    r"|cp\s+"
    r"|rm\s+"
    r"|patch\s+"
    r"|chmod\s+"
    r"|chown\s+"
    r"|ln\s+"
    r"|touch\s+"
    r"|dd\s+[^|;]*\bof="
    r"|tar\s+(?:-\S+\s+)*-?\w*x"
    r"|unzip\s+"
    r"|git\s+(?:apply|checkout|restore|reset|clean)\b"
    r")"
    r"|\bopen\s*\([^)]*['\"][wax+][^'\"]*['\"]",
    re.IGNORECASE,
)
_SHELL_REDIRECT_RE = re.compile(r"(?:^|[^0-9&<=-])(>>?)\s*([^\s;&|]+)")


def _strip_heredoc_bodies(command: str) -> str:
    """Remove heredoc body lines so shell segment parsing sees only actual shell statements."""
    lines = command.splitlines()
    out: list[str] = []
    delim: str | None = None
    for line in lines:
        if delim is not None:
            if line.strip() == delim:
                delim = None
            continue
        out.append(line)
        m = re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?", line)
        if m:
            delim = m.group(1)
    return "\n".join(out)


def _is_non_workspace_target(target: str) -> bool:
    t = target.strip().strip("'\"")
    if not t:
        return True
    if t.startswith("&"):
        return True
    if t in ("/dev/null", "/dev/stderr", "/dev/stdout"):
        return True
    if t.startswith("/tmp/") or t.startswith("/var/tmp/"):
        return True
    return False


_PYTHON_OPEN_WRITE_RE = re.compile(r"\bopen\s*\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"][wax+][^'\"]*['\"]", re.IGNORECASE)


def _strip_quoted_strings(s: str) -> str:
    """Replace single/double-quoted string literals with placeholders so HTML `>` inside `python3 -c '...'` isn't mistaken for shell redirection."""
    return re.sub(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"", '""', s)


def _segment_mutates_workspace(seg: str) -> bool:
    s = seg.strip()
    if not s:
        return False
    # Check python open('path', 'w') explicitly so /tmp/ writes are allowed while workspace writes are flagged
    for m_op in _PYTHON_OPEN_WRITE_RE.finditer(s):
        if not _is_non_workspace_target(m_op.group(1)):
            return True
    # Strip quoted strings before scanning for shell `>` redirections (so `python3 -c "print('<svg>')"` isn't a redirect!)
    unquoted = _strip_quoted_strings(s)
    for m in _SHELL_REDIRECT_RE.finditer(unquoted):
        target = m.group(2)
        if not _is_non_workspace_target(target):
            return True
    # Check explicit mutating shell commands (excluding python open(...) already checked above)
    if _SHELL_MUTATE_CMD_RE.search(unquoted):
        tokens = s.split()
        cmd0 = tokens[0] if tokens else ""
        if cmd0 in ("rm", "touch", "mkdir", "chmod", "chown"):
            paths = [tok for tok in tokens[1:] if not tok.startswith("-")]
            if paths and all(_is_non_workspace_target(p) for p in paths):
                return False
        elif cmd0 in ("cp", "mv", "ln", "tee"):
            paths = [tok for tok in tokens[1:] if not tok.startswith("-")]
            if paths and _is_non_workspace_target(paths[-1]):
                return False
        elif cmd0 in ("sed", "perl"):
            paths = [
                tok.strip("'\"")
                for tok in tokens[1:]
                if not tok.startswith("-")
                and (tok.strip("'\"").startswith("/") or tok.strip("'\"").startswith("./") or tok.strip("'\"").startswith("../"))
            ]
            if paths and all(_is_non_workspace_target(p) for p in paths):
                return False
        return True
    return False


def _shell_command_mutates_tail(command: str) -> bool:
    """Return True if the final meaningful statement of `command` mutates workspace files.

    Used to arm `dirty_since_shell` when the agent edits files via shell (e.g. `sed -i`,
    redirection `>`, `mv`, `patch`) without running a subsequent verification command.
    Chained `sed -i ... && pytest` returns False because the tail segment verifies.
    """
    cleaned = _strip_heredoc_bodies(command or "")
    segments = [seg.strip() for seg in re.split(r"(?:&&|\|\||;|\n)", cleaned) if seg.strip()]
    if not segments:
        return False
    return _segment_mutates_workspace(segments[-1])


def _ws_run_shell(
    workspace: str,
    command: str,
    timeout_sec: int = 60,
    *,
    policy_mode: str = "workspace_write",
    secrets: list[str] | None = None,
    scratch_dir: Path | None = None,
) -> tuple[bool, str]:
    if _CATASTROPHIC_SHELL_RE.search(command):
        return False, f"Blocked dangerous/live command: {command}"
    if policy_mode == "qa_readonly" and _QA_READONLY_BLOCK_RE.search(command):
        return (
            False,
            f"Blocked mutating shell command in `qa_readonly` mode: {command}. "
            "Only read/diff/test commands (git diff, vitest, playwright, tsc, etc.) are allowed.",
        )
    if policy_mode == "workspace_write" and _WORKSPACE_WRITE_BLOCK_RE.search(command):
        return False, f"Blocked destructive command in `workspace_write` mode: {command}"

    t_lim = min(max(5, int(timeout_sec or 60)), 600)
    boxed = sandbox_argv(workspace, command, policy_mode)
    proc = subprocess.Popen(
        boxed or command,
        shell=boxed is None,
        cwd=workspace,
        env=_scrubbed_shell_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout_raw, stderr_raw = proc.communicate(timeout=t_lim)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        stdout_raw, stderr_raw = proc.communicate()
        out = _redact_secrets(_line_clean_head_tail(stdout_raw or "", 1200, 1800), secrets or [])
        err = _redact_secrets(_line_clean_head_tail(stderr_raw or "", 600, 900), secrets or [])
        return (
            False,
            f"exit_code=124 (timed out after {t_lim}s — if starting a background server, redirect `>/tmp/srv.log 2>&1 &`)\n{out}"
            + (f"\nSTDERR:\n{err}" if err else ""),
        )
    stdout_full = _redact_secrets(stdout_raw or "", secrets or [])
    stderr_full = _redact_secrets(stderr_raw or "", secrets or [])
    truncated = len(stdout_full) > 7080 or len(stderr_full) > 3280
    out = _line_clean_head_tail(stdout_full, 2500, 4500)
    err = _line_clean_head_tail(stderr_full, 1200, 2000)
    body = f"exit_code={proc.returncode}\n{out}" + (f"\nSTDERR:\n{err}" if err else "")
    if truncated and scratch_dir is not None:
        try:
            scratch_dir.mkdir(parents=True, exist_ok=True)
            spill = scratch_dir / f"shell_{uuid.uuid4().hex[:6]}.log"
            spill.write_text(
                stdout_full + (f"\n=== STDERR ===\n{stderr_full}" if stderr_full else ""),
                encoding="utf-8",
            )
            total_len = len(stdout_full) + len(stderr_full)
            body += f"\n[Output truncated ({total_len} chars total) — full log saved to `{spill}`; use `read_file` to inspect.]"
        except OSError:
            pass
    if proc.returncode != 0:
        hint = _missing_module_hint(workspace, body)
        if hint:
            body += hint
    return proc.returncode == 0, body.strip()


def _build_verification_receipt(
    workspace: str | None,
    edited_files: list[str],
    shell_checks: list[dict[str, Any]],
    verify_checks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a compact machine-generated verification receipt + flag-only test-gaming scan."""
    diff_stat = ""
    warnings: list[str] = []
    if workspace and edited_files and (Path(workspace) / ".git").exists():
        try:
            diff_stat = subprocess.check_output(
                ["git", "-C", workspace, "diff", "--stat", "--", *edited_files[:20]],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()[:1200]
            raw_diff = subprocess.check_output(
                ["git", "-C", workspace, "diff", "--unified=0", "--", *edited_files[:20]],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )[:40000]
            seen_w: set[str] = set()
            added_lines = 0
            for ln in raw_diff.splitlines():
                if not ln.startswith("+") or ln.startswith("+++"):
                    continue
                added_lines += 1
                for label, pat in _TEST_GAMING_PATTERNS:
                    if pat.search(ln):
                        key = f"{label}:{ln[:80]}"
                        if key not in seen_w:
                            seen_w.add(key)
                            warnings.append(f"[{label}] {ln[:110]}")
                            if len(warnings) >= 8:
                                break
            if added_lines > 120:
                warnings.append(f"[large_diff] +{added_lines} lines added across {len(set(edited_files))} file(s) — verify scope stays surgical")
        except Exception:
            pass
    return {
        "edited_files": list(dict.fromkeys(edited_files)),
        "shell_checks": shell_checks[-10:],
        "verify_checks": verify_checks[-20:],
        "diff_stat": diff_stat,
        "warnings": warnings,
    }


def _compact_old_tool_messages(
    messages: list[dict[str, Any]],
    *,
    char_budget: int = 48000,
    keep_recent_msgs: int = 10,
    max_keep_chars: int = 900,
) -> bool:
    """Hysteresis chunk compaction: wait until `char_budget`, then compact down to 55% in ONE step.

    Avoids per-round prefix mutation so cloud & local KV caches stay hot across tool loops.
    Returns True if any messages were compacted (signaling read-dedup cache invalidation).
    """
    total_chars = sum(len(str(m.get("content") or "")) for m in messages)
    if total_chars <= char_budget:
        return False
    target_chars = int(char_budget * 0.55)
    cutoff = len(messages) - keep_recent_msgs
    if cutoff <= 2:
        return False
    compacted_any = False
    for i in range(2, cutoff):
        m = messages[i]
        # Evict old base64 vision screenshots from user messages so they never snowball across 20+ rounds
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            has_img = any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
            if has_img:
                old_len = len(str(m["content"]))
                m["content"] = "[compacted earlier visual screenshot — call browser_snapshot / read_document again if needed]"
                compacted_any = True
                total_chars -= old_len - len(m["content"])
                if total_chars <= target_chars:
                    break
            continue
        if m.get("role") != "tool":
            continue
        content = str(m.get("content") or "")
        if len(content) <= max_keep_chars or "[compacted " in content:
            continue
        first_line = content.splitlines()[0][:140] if content else ""
        tail_preview = content[-160:].replace("\n", " ")
        m["content"] = (
            f"{first_line}\n"
            f"[compacted {len(content)} chars from earlier tool output — call with force=true if needed]\n"
            f"…{tail_preview}"
        )
        compacted_any = True
        total_chars -= len(content) - len(m["content"])
        if total_chars <= target_chars:
            break
    return compacted_any


def should_use_v2_fast_path(
    prompt: str,
    packet_route: dict[str, Any],
    workspace: str | None = None,
) -> bool:
    """Kept for backwards compatibility; V3 always executes on the lean fast runner."""
    return True


def _build_static_system_prompt(
    *,
    workspace: str | None = None,
    use_workspace_tools: bool = False,
    policy_mode: str = "workspace_write",
    model_key: str = "",
    peer_enabled: bool = False,
    enabled_names: set[str] | None = None,
) -> str:
    """Build a strictly static, modality-scoped system prefix (`messages[0]`) for maximal prompt-cache reuse."""
    en = enabled_names or set()
    lean_coding = use_workspace_tools and not ({"run_python", "web_search", "browser_goto", "read_document"} & en)
    lines = [
        (
            "You are a fast, surgical coding agent."
            if lean_coding
            else "You are Local Studio V3 Harness — a fast, surgical, oracle-verified engineering, QA, browser & document agent."
        ),
        "Core Rules:",
    ]
    rule_n = 1
    if "run_python" in en:
        lines.append(
            f"{rule_n}. COMPUTE ORACLE: For math, physics, geometry, FEA, finance, or sizing, run `run_python` "
            "(`ureg`, `Q_`, `sp`, `scipy`, `np`, `pd`, `duckdb`, `nx`, `SystemElements`, `verify(cond, label)` pre-imported) with explicit `verify(...)` checks."
        )
        rule_n += 1
    if "web_search" in en:
        lines.append(
            f"{rule_n}. FACT ORACLE: Batch 1–3 concise, NEUTRAL `web_search` queries (4–6 keywords; `fetch_top=true` for spec tables) "
            "for real-world specs, codes, prices, or <90% certain facts. Never invent specs from memory."
        )
        rule_n += 1
    lines.append(
        f"{rule_n}. BATCHED EXECUTION & MINIMUM FOOTPRINT: Batch independent reads/searches in parallel, batch multiple hunks in one `edit_file(edits=[...])` call, "
        "and chain related shell checks in one `run_shell` call (e.g. `cmd1 && cmd2`). Use `search_text` or `read_outline` before reading large files (>400 lines), "
        "and never re-read unchanged ranges already in context. Make the smallest targeted change that solves the task — do NOT create unsolicited files or unrelated refactors. "
        "Verify once after completing your edit batch, then conclude concisely (files changed + exact verification command & result; or `BLOCKED: <reason>` if verification is impossible)."
    )
    rule_n += 1
    if "browser_goto" in en or "read_document" in en:
        lines.append(
            f"{rule_n}. LIVE BROWSER & DOCS: For web/SaaS apps, use persistent `browser_goto` -> `browser_act` (batch multi-step form/click flows via `actions=[...]`) -> "
            "`browser_snapshot(include_screenshot=true)`. For PDFs/DOCX/XLSX, use `read_document` (batch up to 3 visual pages via `render_pages=[...]`)."
        )
        rule_n += 1
    if policy_mode == "qa_readonly":
        lines.append("PERMISSION MODE (`qa_readonly`): You are a read-only QA / Reviewer agent. You can read files, run browser QA, and execute read/test shell commands (`git diff`, `vitest`, `playwright`, `tsc`), but you CANNOT edit or write source files.")
    elif policy_mode == "readonly":
        lines.append("PERMISSION MODE (`readonly`): Strictly read-only inspection (no file writes, no shell commands).")

    if use_workspace_tools and workspace:
        repo_card = load_repo_card(workspace)
        if repo_card:
            lines.append(f"\n=== REPO MEMORY CARD ({Path(workspace).name}) ===")
            lines.append(repo_card)
    return "\n".join(lines)


def _build_dynamic_task_context(
    packet_route: dict[str, Any],
    *,
    workspace: str | None = None,
    use_workspace_tools: bool = False,
    domain_mode: str = "software",
    prompt: str = "",
    read_cache: dict[tuple[str, int, int], tuple[int, int]] | None = None,
) -> str:
    """Per-turn dynamic context placed in the user turn (outside the frozen system prefix)."""
    matches = packet_route.get("top_matches") or []
    hierarchy = packet_route.get("hierarchy") or {}
    lines: list[str] = []

    if use_workspace_tools and workspace:
        ws_files = _ws_list_files(workspace, ".", max_depth=2)
        lines.append(f"=== WORKSPACE ({workspace}) ===")
        lines.append(ws_files[:900])
        prefetched = _prefetch_named_files(workspace, prompt, read_cache=read_cache)
        if prefetched:
            lines.append(prefetched)

    # Packets are curated reference playbooks for Engineering & Economics modes (0 bloat on Software/QA turns).
    if domain_mode not in ("engineering", "economics"):
        return "\n".join(lines).strip()

    auto_loaded_id: str | None = None
    auto_thresh = 12.0
    if matches and matches[0].get("confidence") == "high" and float(matches[0].get("score") or 0) >= auto_thresh:
        top_id = str(matches[0]["id"])
        res = hydrate_packets([top_id])
        if res.get("loaded"):
            pkt = res["loaded"][0]
            auto_loaded_id = top_id
            lines.append(f"\n=== AUTO-LOADED PACKET: {pkt['id']} (v{pkt['version']}) ===")
            lines.append(pkt["body"][:2600])

    other_matches = [m for m in matches if m["id"] != auto_loaded_id]
    if other_matches:
        lines.append("\nMatched packets (`load_packet` if helpful, or `browse_packets`):")
        for i, m in enumerate(other_matches, 1):
            lines.append(f"  {i}. `{m['id']}` ({m['confidence']}, score {m['score']}) — {m['title']}")
    elif not auto_loaded_id:
        domains = ", ".join(f"{d} ({'/'.join(sorted(c.keys()))})" for d, c in sorted(hierarchy.items()))
        lines.append(f"Packet domains (`browse_packets` if needed): {domains}")

    return "\n".join(lines).strip()


_VISION_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def _encode_image_for_vision(path: Path) -> tuple[str, str]:
    """Encode an image file as a compact data URL (downscaling only if >1.2 MB or >2048px) and return (data_url, summary)."""
    ext_l = path.suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
    }.get(ext_l, "image/png")
    raw = path.read_bytes()
    payload = raw
    dim_str = ""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            dim_str = f"{w}x{h}"
            if len(raw) > 1_200_000 or max(w, h) > 2048:
                im = im.convert("RGB") if ext_l in (".jpg", ".jpeg", ".bmp") else im
                im.thumbnail((1800, 1800))
                buf = io.BytesIO()
                fmt = "JPEG" if ext_l in (".jpg", ".jpeg") else "PNG"
                im.save(buf, format=fmt, optimize=True)
                payload = buf.getvalue()
                mime = "image/jpeg" if fmt == "JPEG" else "image/png"
                dim_str = f"{im.size[0]}x{im.size[1]} (resized from {w}x{h})"
    except Exception:
        pass
    kb = max(1, len(payload) // 1024)
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}", f"{dim_str + ', ' if dim_str else ''}{kb} KB"


async def _execute_fast_tool(
    name: str,
    args: dict[str, Any],
    *,
    workspace: str | None = None,
    policy_mode: str = "workspace_write",
    browser_sess: PersistentBrowserSession,
    secrets: list[str],
    read_cache: dict[tuple[str, int, int], tuple[int, int]],
    round_num: int,
    scratch_dir: Path | None = None,
) -> tuple[bool, str, str | None]:
    """Execute one tool call, returning `(ok, text_output, optional_image_data_url)`."""
    can_write = policy_mode in ("workspace_write", "autonomous")
    can_shell = policy_mode in ("qa_readonly", "workspace_write", "autonomous")

    # Persistent Interactive Browser Tools
    if name == "browser_goto":
        url = str(args.get("url") or "").strip()
        wu = str(args.get("wait_until") or "domcontentloaded")
        shot = bool(args.get("include_screenshot") or False)
        return await browser_sess.goto(url, wait_until=wu, include_screenshot=shot)

    if name == "browser_act":
        ref_raw = args.get("ref")
        ref_val = int(ref_raw) if ref_raw is not None and str(ref_raw).isdigit() else None
        raw_actions = args.get("actions") if isinstance(args.get("actions"), list) else None
        return await browser_sess.act(
            str(args.get("action") or ""),
            ref=ref_val,
            selector=str(args.get("selector") or "") or None,
            value=str(args.get("value")) if args.get("value") is not None else None,
            js=str(args.get("js") or "") or None,
            wait_ms=int(args.get("wait_ms") or 400),
            include_screenshot=bool(args.get("include_screenshot") or False),
            actions=raw_actions,
        )

    if name == "browser_snapshot":
        shot = bool(args.get("include_screenshot", True))
        full_p = bool(args.get("full_page") or False)
        return await browser_sess.snapshot(include_screenshot=shot, full_page=full_p)

    # Professional Document Reader (PDF / DOCX / XLSX)
    if name == "read_document":
        p_str = str(args.get("path") or "").strip()
        pages = str(args.get("pages") or "").strip() or None
        rp_raw = args.get("render_page")
        rp = int(rp_raw) if rp_raw is not None and str(rp_raw).isdigit() else None
        rps_raw = args.get("render_pages")
        rps = [int(x) for x in rps_raw if str(x).isdigit()] if isinstance(rps_raw, list) else None
        return await asyncio.to_thread(
            read_document_file, p_str, workspace=workspace, pages=pages, render_page=rp, render_pages=rps
        )

    # Workspace Read Tools
    if workspace and name == "list_files":
        try:
            out = await asyncio.to_thread(
                _ws_list_files, workspace, str(args.get("path") or "."), int(args.get("max_depth") or 2)
            )
            return True, out, None
        except Exception as exc:
            return False, str(exc), None

    if workspace and name == "read_outline":
        try:
            out = await asyncio.to_thread(_ws_read_outline, workspace, str(args.get("path") or ""))
            return not out.startswith("File not found:"), out, None
        except Exception as exc:
            return False, str(exc), None

    if workspace and name == "read_file":
        try:
            rel_p = str(args.get("path") or "").strip()
            s_ln = max(1, int(args.get("start_line") or 1))
            e_ln = int(args.get("end_line") or (s_ln + 399))
            force = bool(args.get("force") or False)
            resolved = _resolve_ws_path(workspace, rel_p, scratch_dir=scratch_dir)
            if resolved.is_file():
                if resolved.suffix.lower() in _VISION_IMAGE_EXTS:
                    data_url, info = await asyncio.to_thread(_encode_image_for_vision, resolved)
                    return (
                        True,
                        f"Loaded image `{rel_p}` ({info}) — attached below for direct visual inspection.",
                        data_url,
                    )
                mtime = resolved.stat().st_mtime_ns
                key = (str(resolved), s_ln, e_ln)
                cached = read_cache.get(key)
                if not force and cached and cached[0] == mtime:
                    return (
                        True,
                        f"[{rel_p} lines {s_ln}-{e_ln} unchanged since Round {cached[1]} — already in context. Pass force=true to re-read.]",
                        None,
                    )
                label = str(resolved) if (scratch_dir is not None and _is_scratch_path(str(resolved), scratch_dir)) else rel_p
                lines_all = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
                out, act_s, act_e, was_trunc = _format_numbered_lines_bounded(label, lines_all, s_ln, e_ln, max_chars=36000)
                # Cache ONLY the exact delivered line range (never lie about truncated lines!)
                read_cache[(str(resolved), act_s, act_e)] = (mtime, round_num)
                if not was_trunc:
                    read_cache[key] = (mtime, round_num)
                return True, out, None
            return False, f"File not found: {rel_p}", None
        except Exception as exc:
            return False, str(exc), None

    if workspace and name == "search_text":
        try:
            out = await asyncio.to_thread(
                _ws_search_text,
                workspace,
                str(args.get("query") or ""),
                str(args.get("path") or "."),
                int(args.get("context_lines") if args.get("context_lines") is not None else 2),
            )
            return True, out, None
        except Exception as exc:
            return False, str(exc), None

    # Workspace Write Tools
    if workspace and can_write and name == "edit_file":
        try:
            fpath = str(args.get("path") or args.get("file_path") or "")
            rep_all = bool(args.get("replace_all") or args.get("replaceAll") or False)
            raw_edits = args.get("edits")
            if isinstance(raw_edits, list) and raw_edits:
                pairs: list[tuple[str, str]] = []
                for item in raw_edits:
                    if not isinstance(item, dict):
                        continue
                    t_str = str(
                        item.get("target")
                        if "target" in item
                        else (item.get("old_text") or item.get("oldText") or item.get("old_string") or "")
                    )
                    r_str = str(
                        item.get("replacement")
                        if "replacement" in item
                        else (item.get("new_text") or item.get("newText") or item.get("new_string") or "")
                    )
                    pairs.append((t_str, r_str))
                ok, msg = await asyncio.to_thread(
                    _ws_edit_file_batch, workspace, fpath, pairs, replace_all=rep_all, scratch_dir=scratch_dir
                )
            else:
                tgt = str(
                    args.get("target")
                    if "target" in args
                    else (args.get("old_text") or args.get("oldText") or args.get("old_string") or "")
                )
                rep = str(
                    args.get("replacement")
                    if "replacement" in args
                    else (args.get("new_text") or args.get("newText") or args.get("new_string") or "")
                )
                ok, msg = await asyncio.to_thread(
                    _ws_edit_file, workspace, fpath, tgt, rep, replace_all=rep_all, scratch_dir=scratch_dir
                )
            return ok, msg, None
        except Exception as exc:
            return False, str(exc), None

    if workspace and can_write and name == "write_file":
        try:
            ok, msg = await asyncio.to_thread(
                _ws_write_file,
                workspace,
                str(args.get("path") or ""),
                str(args.get("content") or ""),
                bool(args.get("overwrite") or False),
                scratch_dir=scratch_dir,
            )
            return ok, msg, None
        except Exception as exc:
            return False, str(exc), None

    if workspace and can_shell and name == "run_shell":
        try:
            ok, msg = await asyncio.to_thread(
                _ws_run_shell,
                workspace,
                str(args.get("command") or ""),
                int(args.get("timeout_sec") or 60),
                policy_mode=policy_mode,
                secrets=secrets,
                scratch_dir=scratch_dir,
            )
            return ok, msg, None
        except Exception as exc:
            return False, str(exc), None

    # Packets & Oracles
    if name == "load_packet":
        ids = args.get("packet_ids") or []
        if isinstance(ids, str):
            ids = [ids]
        res = hydrate_packets([str(x) for x in ids])
        parts = [f"=== PACKET: {pkt['id']} (v{pkt['version']}) ===\n{pkt['body']}" for pkt in res["loaded"]]
        if res["missing"]:
            parts.append(f"Missing packets: {', '.join(res['missing'])}")
        return bool(res["loaded"]), "\n\n".join(parts) or "No packets loaded.", None

    if name == "browse_packets":
        q = str(args.get("query") or "").strip()
        prefix = str(args.get("prefix") or "").strip()
        if q:
            return True, json.dumps(search_packets(q), indent=2, ensure_ascii=False), None
        return True, browse_packet_tree(prefix), None

    if name == "web_search":
        q = str(args.get("query") or "").strip()
        mx = int(args.get("max_results") or 4)
        fetch_top = bool(args.get("fetch_top") or False)
        res = await asyncio.to_thread(run_web_search, q, mx, fetch_top=fetch_top)
        return bool(res.get("ok")), format_search_compact(res), None

    if name == "web_fetch":
        url = str(args.get("url") or "").strip()
        mc = int(args.get("max_chars") or 5000)
        res = await asyncio.to_thread(run_web_fetch, url, mc)
        if not res.get("ok"):
            return False, f"Fetch failed ({url}): {res.get('error', 'unknown error')}", None
        title = str(res.get("title") or "").strip()
        body = str(res.get("content") or "").strip()
        return True, f"{title} [{res.get('url', url)}]\n\n{body}", None

    if name == "run_python":
        code = str(args.get("code") or "")
        res = await asyncio.to_thread(
            run_python_solver,
            code,
            30,
            env=_scrubbed_shell_env(),
            cwd=workspace,
            policy_mode=policy_mode,
        )
        out = _redact_secrets(res.get("stdout") or "", secrets)
        err = _redact_secrets(res.get("stderr") or "", secrets)
        text = out + (f"\nSTDERR:\n{err}" if err else "")
        return bool(res.get("ok")), text.strip() or "(no output)", None

    if name == "stock_lookup":
        ticker = str(args.get("ticker") or "").strip()
        detail = str(args.get("detail") or "summary")
        res = await asyncio.to_thread(run_stock_lookup, ticker, detail)
        return bool(res.get("ok")), json.dumps(res, indent=2, ensure_ascii=False)[:10000], None

    if name == "sec_edgar":
        ticker = str(args.get("ticker") or "").strip()
        res = await asyncio.to_thread(run_sec_edgar, ticker)
        return bool(res.get("ok")), json.dumps(res, indent=2, ensure_ascii=False)[:9000], None

    if name == "academic_search":
        q = str(args.get("query") or "").strip()
        mx = int(args.get("max_results") or 5)
        res = await asyncio.to_thread(run_academic_search, q, mx)
        if not res.get("ok"):
            return False, f"OpenAlex search failed: {res.get('error', 'no results')}", None
        lines = [f"OpenAlex results for '{q}':"]
        for i, p in enumerate(res.get("papers") or [], 1):
            auth = ", ".join(p.get("authors") or [])
            lines.append(f"{i}. {p['title']} ({p.get('year')}, cited {p.get('cited_by')}) — {auth} [{p.get('doi') or p.get('venue')}]\n   {p.get('abstract','')}")
        return True, "\n".join(lines)[:8000], None

    if name == "wolfram_alpha":
        q = str(args.get("query") or "").strip()
        res = await asyncio.to_thread(run_wolfram_alpha, q)
        if not res.get("ok"):
            return False, str(res.get("error") or "Wolfram Alpha query failed"), None
        return True, f"[Wolfram Alpha ({res.get('provider')})]\n{res.get('result', '')}", None

    if name == "fred_lookup":
        sq = str(args.get("series_or_query") or "").strip()
        lim = int(args.get("limit") or 8)
        res = await asyncio.to_thread(run_fred_lookup, sq, lim)
        if not res.get("ok"):
            return False, str(res.get("error") or "FRED lookup failed"), None
        obs_str = ", ".join(f"{o['date']}: {o['value']}" for o in (res.get("latest_observations") or []))
        return True, f"FRED {res.get('series_id')} ({res.get('title')}): {obs_str}", None

    if name == "browser_open":
        url = str(args.get("url") or "").strip()
        js = str(args.get("js") or "").strip() or None
        shot = str(args.get("screenshot") or "").strip() or None
        res = await asyncio.to_thread(run_browser_action, url, js=js, screenshot=shot)
        return bool(res.get("ok")), json.dumps(res, indent=2, ensure_ascii=False)[:8000], None

    if name in ("edit_file", "write_file") and not can_write:
        return False, f"Tool `{name}` is disabled in `{policy_mode}` mode.", None
    if name == "run_shell" and not can_shell:
        return False, f"Tool `run_shell` is disabled in `{policy_mode}` mode.", None

    return False, f"Unknown tool: {name}", None


def _normalize_tool_policies(raw: dict[str, str] | None) -> dict[str, str]:
    base = {"web": "can", "math": "can", "finance": "can", "docs": "can"}
    if isinstance(raw, dict):
        for k in base:
            v = str(raw.get(k) or "can").strip().lower()
            if v in ("can", "must", "off"):
                base[k] = v
    return base


def resolve_mode_tools(
    domain_mode: str,
    *,
    use_ws: bool,
    eff_policy: str,
    policies: dict[str, str],
    prompt: str,
    top_id: str = "",
) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    """Build the modality-scoped active tool list for the explicit domain mode (`software`|`engineering`|`economics`|`qa`)."""
    mode = normalize_domain_mode(domain_mode)
    all_tool_by_name = {t["function"]["name"]: t for t in (V2_FAST_TOOLS + V2_EXTRA_LAZY_TOOLS)}
    blocked_tools: set[str] = set()
    for grp, tnames in TOOL_POLICY_GROUPS.items():
        if policies[grp] == "off":
            blocked_tools.update(tnames)

    active_tools: list[dict[str, Any]] = []
    enabled_names: set[str] = set()

    def _add(name: str) -> None:
        if name in blocked_tools or name in enabled_names or name not in all_tool_by_name:
            return
        active_tools.append(all_tool_by_name[name])
        enabled_names.add(name)

    if use_ws:
        for t in V2_WORKSPACE_READ_TOOLS:
            active_tools.append(t)
            enabled_names.add(t["function"]["name"])
        if eff_policy in ("workspace_write", "autonomous") and mode != "qa":
            for t in V2_WORKSPACE_WRITE_TOOLS:
                active_tools.append(t)
                enabled_names.add(t["function"]["name"])
        if eff_policy in ("qa_readonly", "workspace_write", "autonomous"):
            active_tools.append(V2_SHELL_TOOL)
            enabled_names.add("run_shell")

    is_browser = bool(BROWSER_SAAS_CUE_RE.search(prompt)) or top_id == "engineering/software/browser-e2e-and-ui-verification"
    is_doc = bool(DOC_BRIEFCASE_CUE_RE.search(prompt))
    is_academic = top_id.startswith("research-and-humanities/") or bool(_ACADEMIC_CUE_RE.search(prompt))

    if mode == "engineering":
        for nm in ("run_python", "web_search", "web_fetch", "load_packet", "browse_packets"):
            _add(nm)
        if get_wolfram_app_id():
            _add("wolfram_alpha")
    elif mode == "economics":
        for nm in ("stock_lookup", "sec_edgar", "run_python", "web_search", "web_fetch", "load_packet", "browse_packets"):
            _add(nm)
        if get_fred_api_key():
            _add("fred_lookup")
    elif mode == "qa":
        for nm in ("browser_goto", "browser_act", "browser_snapshot", "read_document", "web_fetch"):
            _add(nm)
    else:
        # `software` (default): lean coding surface; still auto-mount browser/PDF when explicitly referenced in prompt
        if not use_ws:
            for nm in ("web_search", "web_fetch", "run_python"):
                _add(nm)

    # Explicit user tool-policy overrides (`must`) and seamless browser/doc cues
    if policies["web"] == "must":
        for nm in ("web_search", "web_fetch", "browser_goto", "browser_act", "browser_snapshot"):
            _add(nm)
    elif policies["web"] == "can" and is_browser:
        for nm in ("browser_goto", "browser_act", "browser_snapshot"):
            _add(nm)
    if policies["math"] == "must":
        _add("run_python")
        if get_wolfram_app_id():
            _add("wolfram_alpha")
    if policies["finance"] == "must":
        _add("stock_lookup")
        _add("sec_edgar")
        if get_fred_api_key():
            _add("fred_lookup")
    if policies["docs"] == "must":
        _add("read_document")
        _add("academic_search")
    elif policies["docs"] == "can":
        if is_doc:
            _add("read_document")
        if is_academic and mode != "software":
            _add("academic_search")

    active_tools.append(V2_LAZY_META_TOOL)
    enabled_names.add("enable_tools")
    return active_tools, enabled_names, blocked_tools


async def run_v2_fast_turn(
    *,
    session_id: str,
    model_key: str,
    prompt: str,
    prior_messages: list[dict[str, Any]],
    packet_route: dict[str, Any],
    server_port: int | None,
    emit: Callable[[str, dict[str, Any]], None],
    live_state: dict[str, Any] | None,
    assistant_id: str,
    workspace: str | None = None,
    readonly: bool = False,
    policy_mode: str | None = None,
    domain_mode: str = "software",
    tool_policies: dict[str, str] | None = None,
    reasoning_effort: str | None = None,
    max_rounds: int | None = None,
    peer_depth: int = 0,
    locked_workspace: str | None = None,
) -> dict[str, Any]:
    """Execute one fast multi-step tool turn through the local Tuning Proxy."""
    eff_mode = normalize_domain_mode(domain_mode)
    eff_policy = "readonly" if (readonly and not policy_mode) else normalize_policy_mode(policy_mode or ("qa_readonly" if eff_mode == "qa" else ("readonly" if readonly else "workspace_write")))
    is_or = is_openrouter_model(model_key)
    mprof = get_model_profile(model_key) if is_or else {}
    supports_vision = bool(mprof.get("supports_vision", False)) if is_or else False

    base_url = (
        f"http://127.0.0.1:{server_port}/lmstudio-proxy/{session_id}/v1/chat/completions"
        if server_port
        else f"{LMSTUDIO_BASE_URL}/v1/chat/completions"
    )

    policies = _normalize_tool_policies(tool_policies)
    top_id = str(((packet_route.get("top_matches") or [{}])[0]).get("id") or "")
    resolved_repo = resolve_repo_card_from_prompt(prompt) if peer_depth == 0 else None
    if not resolved_repo and prior_messages:
        for pm in reversed(prior_messages[-4:]):
            if pm.get("role") == "user":
                resolved_repo = resolve_repo_card_from_prompt(str(pm.get("content") or ""))
                if resolved_repo:
                    break
    if resolved_repo:
        ws_is_code_repo = False
        if workspace:
            ws_p = Path(workspace).expanduser().resolve()
            if ws_p.is_dir() and ws_p not in (Path.home().resolve(), Path("/")):
                ws_is_code_repo = any(
                    (ws_p / m).exists() for m in ("package.json", "pyproject.toml", "Cargo.toml", "go.mod", ".git")
                )
        if not ws_is_code_repo:
            workspace = resolved_repo[0]

    use_ws = bool(
        workspace
        and Path(workspace).expanduser().is_dir()
        and (
            bool(resolved_repo)
            or WORKSPACE_CUE_RE.search(prompt)
            or top_id.startswith("engineering/software/")
            or packet_route.get("needs_workspace")
            or eff_policy == "qa_readonly"
            or eff_mode == "qa"
        )
    )

    all_tool_by_name = {t["function"]["name"]: t for t in (V2_FAST_TOOLS + V2_EXTRA_LAZY_TOOLS)}
    active_tools, enabled_names, blocked_tools = resolve_mode_tools(
        eff_mode,
        use_ws=use_ws,
        eff_policy=eff_policy,
        policies=policies,
        prompt=prompt,
        top_id=top_id,
    )
    rounds_limit = max_rounds or ((120 if is_or else 48) if use_ws else 16)

    mk_low_peer = str(model_key or "").lower()
    # Automatic oracle rescue (`rescue.py`) stays active; manual `ask_peer` is no longer mounted by default.
    peer_enabled = bool(is_or and peer_depth == 0 and ("muse-ember" in mk_low_peer or "deepseek" in mk_low_peer))

    lazy_tool_catalog = {nm: sch for nm, sch in all_tool_by_name.items() if nm not in blocked_tools}

    # Static system prefix (frozen & modality-scoped for maximal prompt-cache hits!)
    sys_prompt = _build_static_system_prompt(
        workspace=workspace if use_ws else None,
        use_workspace_tools=use_ws,
        policy_mode=eff_policy,
        model_key=model_key,
        peer_enabled=False,
        enabled_names=enabled_names,
    )
    must_directives: list[str] = []
    if policies["web"] == "must":
        must_directives.append("Web Search (`web_search` / `web_fetch`)")
    if policies["math"] == "must":
        m_list = "`wolfram_alpha` and/or `run_python`" if get_wolfram_app_id() else "`run_python`"
        must_directives.append(f"Math & Physics ({m_list})")
    if policies["finance"] == "must":
        f_list = "`stock_lookup`, `sec_edgar`, and/or `fred_lookup`" if get_fred_api_key() else "`stock_lookup` and/or `sec_edgar`"
        must_directives.append(f"Finance & Macro ({f_list})")
    if policies["docs"] == "must":
        must_directives.append("Browser/Docs (`browser_goto`/`browser_act`/`browser_snapshot`, `read_document`, or `academic_search`)")
    if must_directives:
        sys_prompt += "\n\nUSER TOOL REQUIREMENT (MUST): Before answering, invoke and verify with: " + "; ".join(must_directives) + "."
    off_groups = [g for g, v in policies.items() if v == "off"]
    if off_groups:
        sys_prompt += f"\nDISABLED TOOL GROUPS (OFF): {', '.join(off_groups)}."

    read_cache: dict[tuple[str, int, int], tuple[int, int]] = {}
    dyn_ctx = _build_dynamic_task_context(
        packet_route,
        workspace=workspace if use_ws else None,
        use_workspace_tools=use_ws,
        domain_mode=eff_mode,
        prompt=prompt,
        read_cache=read_cache,
    )

    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    for m in prior_messages[-6:]:
        role = m.get("role")
        content = str(m.get("content") or "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:3000]})

    user_turn_text = f"{dyn_ctx}\n\n---\nUSER REQUEST:\n{prompt}" if dyn_ctx else prompt
    messages.append({"role": "user", "content": user_turn_text})

    thoughts_parts: list[str] = []
    final_content = ""
    tool_events: list[dict[str, Any]] = []
    was_truncated = False
    outcome = "ok"
    last_batch_was_pure_explore = False
    oracle_succeeded = False
    error_streak: dict[str, int] = {}
    seen_calls: Counter[str] = Counter()
    edited_files: list[str] = []
    dirty_since_shell = False
    verify_nudges = 0
    noop_nudges = 0
    static_check_nudged = False
    scratch_dir = Path(tempfile.gettempdir()) / "v3_scratch" / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', session_id)[:32]}_{uuid.uuid4().hex[:6]}"
    snapshot_ref: str | None = None
    oracle_rescue_info: dict[str, Any] = {"triggered": False, "peer": "", "passed": False}
    shell_checks: list[dict[str, Any]] = []
    verify_checks: list[dict[str, Any]] = []
    stall_nudged = False
    check_fails: Counter[str] = Counter()  # consecutive failures per check tool, each after a new edit
    last_failed_tree: dict[str, str] = {}
    secrets = _active_secret_values()

    mcp_mgr = LazyMcpManager()
    browser_sess = PersistentBrowserSession()

    req_timeout = (
        httpx.Timeout(connect=12.0, read=180.0, write=30.0, pool=15.0)
        if is_or
        else httpx.Timeout(connect=12.0, read=300.0, write=30.0, pool=15.0)
    )
    compact_budget = int(mprof.get("compact_chars") or 450000) if is_or else 48000

    # Acquire per-workspace write lock for mutating sessions unless caller already holds THIS exact workspace lock
    lock_stack = AsyncExitStack()
    resolved_ws_key = str(Path(workspace).expanduser().resolve()) if workspace else None
    if (
        use_ws
        and resolved_ws_key
        and eff_policy in ("workspace_write", "autonomous")
        and resolved_ws_key != locked_workspace
    ):
        ws_lock = _get_workspace_write_lock(resolved_ws_key)
        if live_state is not None and ws_lock.locked():
            live_state["stageText"] = "Waiting safely for workspace write lock…"
        await lock_stack.enter_async_context(ws_lock)
        held_workspace_lock: str | None = resolved_ws_key
    else:
        held_workspace_lock = locked_workspace

    try:
      async with httpx.AsyncClient(timeout=req_timeout, trust_env=False) as client:
        wrapup_nudged = False
        reasoning_strip_retries = 0
        for _round in range(rounds_limit):
            if _compact_old_tool_messages(messages, char_budget=compact_budget, keep_recent_msgs=10):
                # Invalidate read-dedup cache whenever older tool outputs were compacted away
                read_cache.clear()

            if (
                use_ws
                and not wrapup_nudged
                and rounds_limit >= 8
                and _round == rounds_limit - 4
                and messages
                and messages[-1].get("role") == "tool"
            ):
                wrapup_nudged = True
                messages[-1]["content"] = (
                    str(messages[-1].get("content") or "")
                    + "\n\n[Harness Note: 4 tool rounds remaining — finish any remaining edits and run your verification check now.]"
                )
            if live_state is not None:
                live_state["content"] = ""
                live_state["stageText"] = (
                    f"Thinking ({model_key})…" if _round == 0 else "Synthesizing tool results…"
                )

            round_thoughts = ""
            round_content = ""
            round_reasoning_details: list[dict[str, Any]] = []
            streamed_content_len = 0
            finish_reason = ""
            stream_error: str | None = None
            tool_calls_by_idx: dict[int, dict[str, Any]] = {}

            req_body: dict[str, Any] = {
                "model": model_key,
                "messages": messages,
                "tools": active_tools,
                "tool_choice": "auto",
                "stream": True,
            }
            if is_or:
                req_body["reasoning_effort"] = reasoning_effort or str(mprof.get("default_effort") or "high")
            else:
                if _round == 0:
                    req_body["reasoning_effort"] = "low"
                elif use_ws and _round == 1 and last_batch_was_pure_explore:
                    req_body["reasoning_effort"] = "medium"
                elif not use_ws and oracle_succeeded:
                    req_body["reasoning_effort"] = "medium"

            # 1-time retry ONLY on transient drop before any tokens streamed (avoids double-billing)
            for _net_try in range(2):
                round_thoughts = ""
                round_content = ""
                round_reasoning_details = []
                streamed_content_len = 0
                finish_reason = ""
                stream_error = None
                tool_calls_by_idx = {}
                try:
                    async with client.stream("POST", base_url, json=req_body) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            payload_str = line[5:].strip()
                            if payload_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(payload_str)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(chunk, dict) and chunk.get("error"):
                                err_obj = chunk["error"]
                                stream_error = (
                                    err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                                )
                                break
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            choice = choices[0]
                            if choice.get("finish_reason"):
                                finish_reason = str(choice["finish_reason"])
                            delta = choice.get("delta") or {}

                            rd_list = delta.get("reasoning_details")
                            if isinstance(rd_list, list):
                                for rd in rd_list:
                                    if not isinstance(rd, dict):
                                        continue
                                    rd_idx = rd.get("index")
                                    rd_type = rd.get("type")
                                    if rd_idx is not None and round_reasoning_details and round_reasoning_details[-1].get("index") == rd_idx and round_reasoning_details[-1].get("type") == rd_type:
                                        prev = round_reasoning_details[-1]
                                        for tf in ("text", "summary", "data"):
                                            if isinstance(rd.get(tf), str):
                                                prev[tf] = str(prev.get(tf) or "") + rd[tf]
                                        for kf in ("id", "format", "signature"):
                                            if rd.get(kf):
                                                prev[kf] = rd[kf]
                                    else:
                                        round_reasoning_details.append(dict(rd))

                            r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                            if not r_piece and isinstance(rd_list, list):
                                r_piece = "".join(
                                    str(x.get("text") or x.get("summary") or "")
                                    for x in rd_list
                                    if isinstance(x, dict) and x.get("type") in ("reasoning.text", "reasoning.summary")
                                )
                            if r_piece:
                                round_thoughts += r_piece
                                if live_state is not None:
                                    prefix = "\n\n".join(thoughts_parts)
                                    live_state["thoughts"] = f"{prefix}\n\n{round_thoughts}" if prefix else round_thoughts
                                    live_state["stageText"] = "Thinking…"
                                emit("thought_delta", {"session_id": session_id, "message_id": assistant_id, "delta": r_piece})

                            for tc_d in delta.get("tool_calls") or []:
                                idx = int(tc_d.get("index", 0))
                                slot = tool_calls_by_idx.setdefault(
                                    idx,
                                    {
                                        "id": f"call_{uuid.uuid4().hex[:8]}",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if tc_d.get("id"):
                                    slot["id"] = tc_d["id"]
                                fn_d = tc_d.get("function") or {}
                                if fn_d.get("name"):
                                    slot["function"]["name"] += fn_d["name"]
                                if fn_d.get("arguments"):
                                    slot["function"]["arguments"] += fn_d["arguments"]

                            c_piece = delta.get("content") or ""
                            if c_piece:
                                round_content += c_piece
                                stripped = round_content.lstrip()
                                if (
                                    not tool_calls_by_idx
                                    and stripped
                                    and not stripped.startswith("<tool_call")
                                    and not stripped.startswith("<function=")
                                ):
                                    to_emit = round_content[streamed_content_len:]
                                    if to_emit:
                                        streamed_content_len = len(round_content)
                                        if live_state is not None:
                                            live_state["content"] = stripped
                                            live_state["stageText"] = "Writing answer…"
                                        emit("text_delta", {"session_id": session_id, "message_id": assistant_id, "delta": to_emit})
                    break
                except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError) as net_exc:
                    if _net_try == 0 and not round_content and not round_thoughts and not tool_calls_by_idx:
                        if live_state is not None:
                            live_state["stageText"] = "Transient stream drop — retrying…"
                        await asyncio.sleep(1.0)
                        continue
                    stream_error = f"{type(net_exc).__name__}: {net_exc}"
                    outcome = "timeout" if isinstance(net_exc, httpx.TimeoutException) else "error"
                    break

            if stream_error:
                err_low = stream_error.lower()
                if (
                    _round < rounds_limit - 1
                    and reasoning_strip_retries < 2
                    and ("invalid_reasoning_replay" in err_low or "encrypted reasoning" in err_low)
                ):
                    reasoning_strip_retries += 1
                    for m in messages:
                        if isinstance(m, dict):
                            m.pop("reasoning_details", None)
                    continue
                if _round < rounds_limit - 1 and any(k in err_low for k in ("context", "token", "length", "n_ctx")):
                    _compact_old_tool_messages(messages, char_budget=16000, keep_recent_msgs=4, max_keep_chars=300)
                    read_cache.clear()
                    continue
                outcome = "timeout" if "timeout" in err_low else "error"
                final_content = f"**Model error:**\n```\n{stream_error[:800]}\n```"
                if live_state is not None:
                    live_state["content"] = final_content
                emit("text_delta", {"session_id": session_id, "message_id": assistant_id, "delta": final_content})
                break

            reasoning = round_thoughts.strip()
            if reasoning:
                thoughts_parts.append(reasoning)
                if live_state is not None:
                    live_state["thoughts"] = "\n\n".join(thoughts_parts)

            content = round_content.strip()
            tool_calls = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
            if not tool_calls and ("<tool_call" in content or "<function=" in content):
                from .proxy import extract_qwen_tool_calls

                content, tool_calls = extract_qwen_tool_calls(content)

            if not tool_calls:
                # Empty / length-truncated turn guard: never treat a 65k thinking-limit cutoff as "done"
                if (
                    (finish_reason == "length" or not content.strip())
                    and _round < rounds_limit - 1
                    and seen_calls["__empty_or_length__"] < 3
                ):
                    seen_calls["__empty_or_length__"] += 1
                    if content:
                        messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[Harness Continuation] Your previous turn hit the token limit or returned empty content "
                                "before emitting a tool call or final answer. Continue directly from where you left off "
                                "with a concise tool call (or your complete final answer if verified)."
                            ),
                        }
                    )
                    continue

                # No-op completion guard: catch coding turns that claim edits (or burn runaway reasoning) with 0 edits applied
                if (
                    use_ws
                    and workspace
                    and not edited_files
                    and noop_nudges == 0
                    and _round < rounds_limit - 1
                    and eff_policy in ("workspace_write", "autonomous")
                    and "BLOCKED:" not in content
                    and _CODING_EDIT_CUE_RE.search(prompt)
                    and (
                        finish_reason == "length"
                        or len(reasoning) > 12000
                        or re.search(
                            r"\b(updated|modified|edited|patched|fixed|applied|implemented|changed)\b.{0,80}\b(file|code|function|line|regex|method|class|test|bug|fix|module|script)\b",
                            content,
                            re.IGNORECASE | re.DOTALL,
                        )
                    )
                ):
                    noop_nudges += 1
                    messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[Harness No-Op Guard] You have not modified any workspace files yet (0 edits applied). "
                                "Apply the fix with `edit_file`/`write_file` and verify it now, or reply starting with "
                                "`BLOCKED: <reason>` if no code change can be applied."
                            ),
                        }
                    )
                    continue

                # End-of-batch 1-nudge verification gate (#5): if files were edited with no shell check after
                if (
                    dirty_since_shell
                    and verify_nudges == 0
                    and _round < rounds_limit - 1
                    and eff_policy in ("workspace_write", "autonomous")
                    and "BLOCKED:" not in content
                ):
                    verify_nudges += 1
                    messages.append({"role": "assistant", "content": content})
                    files_str = ", ".join(dict.fromkeys(edited_files))
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[Harness Verification Gate] You edited {files_str} without running a verification check afterward. "
                                "Run your targeted check (e.g. `npx tsc --noEmit` / targeted test) once now, or reply starting with "
                                "`BLOCKED: <reason>` if verification cannot run in this environment."
                            ),
                        }
                    )
                    continue

                # End-of-batch silent static sanity check (py_compile / tsc on edited files) — 0 extra rounds if clean!
                if (
                    use_ws
                    and workspace
                    and edited_files
                    and not static_check_nudged
                    and _round < rounds_limit - 1
                    and eff_policy in ("workspace_write", "autonomous")
                    and "BLOCKED:" not in content
                ):
                    ok_st, st_err = await asyncio.to_thread(
                        _run_end_of_batch_static_check, workspace, edited_files, shell_checks
                    )
                    if not ok_st:
                        static_check_nudged = True
                        messages.append({"role": "assistant", "content": content})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "[Harness Static Sanity Check FAILED — fix before concluding]\n"
                                    f"{st_err}\n\nFix the syntax/import/type error cleanly and re-verify."
                                ),
                            }
                        )
                        continue

                final_content = content
                if "BLOCKED:" in final_content:
                    outcome = "blocked"
                if finish_reason == "length":
                    was_truncated = True
                if not final_content and reasoning:
                    if live_state is not None:
                        live_state["stageText"] = "Finalizing answer…"
                    finalize_msgs = [
                        {"role": "system", "content": "Write a clear, complete final answer based directly on your completed reasoning notes below."},
                        {"role": "user", "content": f"Original question:\n{prompt}\n\nYour completed reasoning:\n{reasoning[-6000:]}"},
                    ]
                    fresp = await client.post(
                        base_url,
                        json={
                            "model": model_key,
                            "messages": finalize_msgs,
                            "reasoning_effort": "none",
                            "stream": False,
                        },
                    )
                    if fresp.status_code == 200:
                        fchoice = (fresp.json().get("choices") or [{}])[0]
                        final_content = str((fchoice.get("message") or {}).get("content") or "").strip()
                        if final_content:
                            emit("text_delta", {"session_id": session_id, "message_id": assistant_id, "delta": final_content})
                elif final_content and streamed_content_len == 0:
                    emit("text_delta", {"session_id": session_id, "message_id": assistant_id, "delta": final_content})
                if live_state is not None:
                    live_state["content"] = final_content
                break

            assistant_tc_msg: dict[str, Any] = {
                "role": "assistant",
                "content": content or None,
                "tool_calls": tool_calls,
            }
            if round_reasoning_details:
                assistant_tc_msg["reasoning_details"] = round_reasoning_details
            elif is_or and reasoning:
                assistant_tc_msg["reasoning"] = reasoning
            messages.append(assistant_tc_msg)

            pending: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
            for tc in tool_calls:
                tc_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "tool")
                raw_args = fn.get("arguments") or "{}"
                try:
                    targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    targs = {"raw": str(raw_args)}

                entry = {
                    "id": tc_id,
                    "name": tname,
                    "args": targs,
                    "status": "running",
                    "result": "",
                }
                tool_events.append(entry)
                pending.append((tc_id, tname, targs, entry))
                emit("tool_call", {"session_id": session_id, "message_id": assistant_id, "tool": entry})

            if live_state is not None:
                live_state["tool_calls"] = tool_events
                names_str = ", ".join(p[1] for p in pending)
                live_state["stageText"] = (
                    f"Running tools in parallel: {names_str}…"
                    if len(pending) > 1
                    else f"Running tool: {names_str}…"
                )

            async def _run_one(tname: str, targs: dict[str, Any]) -> tuple[bool, str, str | None]:
                nonlocal dirty_since_shell
                if tname in blocked_tools:
                    return False, f"Tool `{tname}` is disabled by user tool policy.", None
                if tname == "ask_peer":
                    if peer_depth >= 1:
                        return False, "Peer recursion blocked (max peer depth = 1).", None
                    peer_choice = str(targs.get("peer") or "").strip().lower()
                    peer_task = str(targs.get("task") or "").strip()
                    req_mode = normalize_policy_mode(str(targs.get("mode") or "qa_readonly"))
                    if not peer_task:
                        return False, "ask_peer requires a non-empty `task`.", None
                    # Enforce strict permission ceiling: a read-only/QA caller can NEVER escalate to write!
                    if _POLICY_RANK.get(req_mode, 1) > _POLICY_RANK.get(eff_policy, 1):
                        return (
                            False,
                            f"Permission ceiling blocked: cannot invoke peer in `{req_mode}` mode from `{eff_policy}` mode.",
                            None,
                        )
                    peer_model_key = (
                        DEEPSEEK_V41_FLASH_MODEL_KEY
                        if peer_choice == "deepseek"
                        else MUSE_EMBER_MODEL_KEY
                        if peer_choice == "ember"
                        else ""
                    )
                    if not peer_model_key:
                        return False, f"Unknown peer '{peer_choice}'. Choose 'deepseek' or 'ember'.", None
                    if live_state is not None:
                        live_state["stageText"] = f"Peer handoff -> {peer_choice} ({req_mode})…"
                    from .packets import route_packets as _route_packets

                    peer_route = _route_packets(peer_task, workspace=workspace, top_k=2)
                    peer_res = await run_v2_fast_turn(
                        session_id=session_id,
                        model_key=peer_model_key,
                        prompt=peer_task,
                        prior_messages=[],
                        packet_route=peer_route,
                        server_port=server_port,
                        emit=emit,
                        live_state=None,
                        assistant_id=f"{assistant_id}_peer",
                        workspace=workspace,
                        policy_mode=req_mode,
                        tool_policies=tool_policies,
                        reasoning_effort="high",
                        max_rounds=40,
                        peer_depth=peer_depth + 1,
                        locked_workspace=held_workspace_lock,
                    )
                    # Propagate any edits/checks made by the peer into the parent's receipt
                    p_rcpt = peer_res.get("verification_receipt") or {}
                    for ef in p_rcpt.get("edited_files") or []:
                        edited_files.append(ef)
                    for sc in p_rcpt.get("shell_checks") or []:
                        shell_checks.append(sc)
                    if p_rcpt.get("edited_files") and not p_rcpt.get("shell_checks"):
                        dirty_since_shell = True
                    p_txt = str(peer_res.get("content") or "").strip()
                    p_tools = len(peer_res.get("tool_calls") or [])
                    return (
                        bool(p_txt),
                        f"[Peer `{peer_choice}` ({req_mode}, {p_tools} tools) response]\n\n{p_txt[:10000]}",
                        None,
                    )
                if tname == "enable_tools":
                    req_names = targs.get("tools") or []
                    if isinstance(req_names, str):
                        req_names = [req_names]
                    notes: list[str] = []
                    for nm in req_names:
                        nm_s = str(nm).strip()
                        if nm_s == "list":
                            notes.append(
                                f"Built-in lazy tools: browser (browser_goto/act/snapshot), {', '.join(sorted(lazy_tool_catalog))}. "
                                f"Installed stdio MCP servers: {', '.join('mcp:' + s for s in mcp_mgr.available_servers) or 'none'}."
                            )
                        elif nm_s == "browser":
                            added_b = []
                            for bnm in ("browser_goto", "browser_act", "browser_snapshot"):
                                if bnm in lazy_tool_catalog and bnm not in enabled_names:
                                    active_tools.append(lazy_tool_catalog[bnm])
                                    enabled_names.add(bnm)
                                    added_b.append(bnm)
                            notes.append(f"Enabled interactive browser tools: {', '.join(added_b) or 'already enabled'}.")
                        elif nm_s.startswith("mcp:"):
                            srv = nm_s[4:].strip()
                            if srv == "context7" and policies["docs"] == "off":
                                notes.append("Blocked `mcp:context7` (Docs & Research group is OFF).")
                                continue
                            ok_m, new_schemas, msg_m = await mcp_mgr.mount_server(srv)
                            for sch in new_schemas:
                                fn_nm = sch["function"]["name"]
                                if fn_nm not in enabled_names:
                                    active_tools.append(sch)
                                    enabled_names.add(fn_nm)
                            notes.append(msg_m)
                        elif nm_s in lazy_tool_catalog and nm_s not in enabled_names:
                            active_tools.append(lazy_tool_catalog[nm_s])
                            enabled_names.add(nm_s)
                            notes.append(f"Enabled `{nm_s}`.")
                        else:
                            notes.append(f"Already enabled or unknown: `{nm_s}`.")
                    return True, "\n".join(notes) or "No changes.", None
                if mcp_mgr.owns_tool(tname):
                    ok_m, txt_m = await mcp_mgr.call_tool(tname, targs)
                    return ok_m, txt_m, None
                return await _execute_fast_tool(
                    tname,
                    targs,
                    workspace=workspace if use_ws else None,
                    policy_mode=eff_policy,
                    browser_sess=browser_sess,
                    secrets=secrets,
                    read_cache=read_cache,
                    round_num=_round,
                    scratch_dir=scratch_dir,
                )

            read_indices = [idx for idx, p in enumerate(pending) if p[1] in PARALLEL_SAFE_TOOLS]
            write_indices = [idx for idx, p in enumerate(pending) if p[1] not in PARALLEL_SAFE_TOOLS]
            results_map: dict[int, tuple[bool, str, str | None]] = {}

            if (
                use_ws
                and workspace
                and snapshot_ref is None
                and eff_policy in ("workspace_write", "autonomous")
                and any(
                    p[1] in ("edit_file", "write_file", "run_shell", "ask_peer", "run_python") or mcp_mgr.owns_tool(p[1])
                    for p in pending
                )
            ):
                snapshot_ref = await asyncio.to_thread(save_snapshot, workspace, session_id)

            if read_indices:
                r_out = await asyncio.gather(
                    *(_run_one(pending[i][1], pending[i][2]) for i in read_indices),
                    return_exceptions=True,
                )
                for i, item in zip(read_indices, r_out):
                    results_map[i] = (False, f"Tool error: {item}", None) if isinstance(item, Exception) else item

            for i in write_indices:
                try:
                    results_map[i] = await _run_one(pending[i][1], pending[i][2])
                except Exception as exc:
                    results_map[i] = (False, f"Tool error: {exc}", None)

            last_batch_was_pure_explore = bool(pending) and all(
                p[1] in ("list_files", "search_text", "read_file", "read_outline", "load_packet", "browse_packets", "enable_tools")
                for p in pending
            )

            pending_vision_images: list[tuple[str, str]] = []
            for idx, (tc_id, tname, targs, entry) in enumerate(pending):
                ok, output, img_url = results_map[idx]
                call_sig = f"{tname}:{json.dumps(targs, sort_keys=True, default=str)[:400]}"
                seen_calls[call_sig] += 1

                if ok:
                    error_streak[tname] = 0
                    if tname in ("run_python", "web_search", "web_fetch", "stock_lookup"):
                        oracle_succeeded = True
                    if tname in ("edit_file", "write_file"):
                        ep = str(targs.get("path") or targs.get("file_path") or "")
                        if not _is_scratch_path(ep, scratch_dir):
                            if ep:
                                edited_files.append(ep)
                            dirty_since_shell = True
                    elif tname == "run_shell":
                        shell_cmd = str(targs.get("command") or "")
                        # `npx vitest | tail` exits 0 even when tests fail, so read the result, not just the exit code.
                        shell_ok = check_failed(shell_cmd, True, output) is not True
                        shell_checks.append({"command": shell_cmd[:140], "ok": shell_ok})
                        if PATCH_NAME in shell_cmd and "apply" in shell_cmd:
                            edited_files.extend(oracle_rescue_info.get("files") or [])
                            dirty_since_shell = judge_command(shell_cmd) is None
                        elif _shell_command_mutates_tail(shell_cmd):
                            dirty_since_shell = True
                        elif shell_ok:
                            dirty_since_shell = False
                    elif tname == "run_python":
                        for ln in output.splitlines():
                            if ln.startswith("[PASS]") or ln.startswith("[FAIL]"):
                                verify_checks.append({"passed": ln.startswith("[PASS]"), "line": ln[:140]})
                else:
                    error_streak[tname] = error_streak.get(tname, 0) + 1
                    if tname == "run_shell":
                        dirty_since_shell = False
                        shell_checks.append({"command": str(targs.get("command") or "")[:140], "ok": False})
                    if error_streak[tname] >= 2:
                        if tname == "run_shell" and not stall_nudged:
                            stall_nudged = True
                            output = (
                                f"{output}\n\n[Harness Stall Guard: {error_streak[tname]} consecutive `{tname}` failures. "
                                "Stop expanding changes — step back, re-read the exact failing assertion/error, and make a minimal targeted fix.]"
                            )
                        else:
                            output = (
                                f"{output}\n\n[Harness Guardrail: {error_streak[tname]} consecutive errors on `{tname}`. "
                                "Do NOT retry the exact same pattern — inspect signatures or switch strategy.]"
                            )

                # Oracle rescue: the same check failed twice, with an edit in between
                rescue_note = ""
                if tname == "run_shell" and peer_enabled and snapshot_ref and not oracle_rescue_info["triggered"]:
                    shell_cmd = str(targs.get("command") or "")
                    failed = check_failed(shell_cmd, ok, results_map[idx][1])
                    names = check_names(judge_command(shell_cmd) or "") if failed is not None else set()
                    if failed is False:
                        for nm in names:
                            check_fails.pop(nm, None)
                            last_failed_tree.pop(nm, None)
                    elif failed:
                        try:
                            tree = await asyncio.to_thread(current_tree, Path(workspace).expanduser().resolve())
                            start_tree = subprocess.check_output(
                                ["git", "-C", workspace, "rev-parse", f"{snapshot_ref}^{{tree}}"], text=True, timeout=5
                            ).strip()
                        except Exception:
                            tree = start_tree = ""
                        if tree and tree != start_tree:
                            for nm in names:
                                if last_failed_tree.get(nm) != tree:
                                    last_failed_tree[nm] = tree
                                    check_fails[nm] += 1
                        if any(check_fails[nm] >= 2 for nm in names) and _round < rounds_limit - 3:
                            peer_name, peer_model = (
                                ("deepseek", DEEPSEEK_V41_FLASH_MODEL_KEY)
                                if "muse-ember" in str(model_key).lower()
                                else ("ember", MUSE_EMBER_MODEL_KEY)
                            )
                            if live_state is not None:
                                live_state["stageText"] = f"Check failed twice — {peer_name} is trying a rescue in a separate copy…"
                            rescue_sid = f"{session_id}_rescue_{peer_name}"

                            async def _run_rescue_peer(copy_dir: str, rescue_prompt: str, pname: str) -> Any:
                                from .packets import route_packets as _route_packets

                                return await run_v2_fast_turn(
                                    session_id=rescue_sid,
                                    model_key=peer_model,
                                    prompt=rescue_prompt,
                                    prior_messages=[],
                                    packet_route=_route_packets(prompt, workspace=copy_dir, top_k=2),
                                    server_port=server_port,
                                    emit=emit,
                                    live_state=None,
                                    assistant_id=f"{assistant_id}_rescue_{pname}",
                                    workspace=copy_dir,
                                    policy_mode="workspace_write",
                                    tool_policies=tool_policies,
                                    reasoning_effort="high",
                                    max_rounds=RESCUE_MAX_ROUNDS,
                                    peer_depth=1,
                                    locked_workspace=copy_dir,
                                )

                            res = await run_rescue(
                                workspace=workspace,
                                snapshot_ref=snapshot_ref,
                                command=shell_cmd,
                                original_prompt=prompt,
                                peer_name=peer_name,
                                run_shell=lambda d, c, t: _ws_run_shell(d, c, t, policy_mode="workspace_write", secrets=secrets),
                                run_peer=_run_rescue_peer,
                                peer_cost=lambda: float(get_session_proxy_state(rescue_sid).turn_telemetry_dict().get("cost_usd") or 0.0),
                            )
                            for nm in names:
                                check_fails.pop(nm, None)
                            rescue_note = res.pop("note", "")
                            ran_peer = res["status"] in ("passed", "failed", "error")
                            oracle_rescue_info.update(res, triggered=ran_peer, passed=res["status"] == "passed")
                            if rescue_note:
                                output = f"{results_map[idx][1]}\n\n{rescue_note}"  # replaces the generic stall advice

                # Dup-call loop guard (#12)
                if seen_calls[call_sig] >= 2 and tname not in ("browser_snapshot", "browser_act") and not rescue_note:
                    output = (
                        f"{output}\n\n[Harness Loop Guard: Identical `{tname}` call already ran {seen_calls[call_sig]}× — "
                        "do not repeat unchanged calls; proceed to edits, verification, or final answer.]"
                    )

                if img_url and supports_vision:
                    if isinstance(img_url, list):
                        for u in img_url[:3]:
                            pending_vision_images.append((tname, u))
                    else:
                        pending_vision_images.append((tname, img_url))

                entry["status"] = "done" if ok else "error"
                entry["result"] = output[:1200]
                emit(
                    "tool_result" if ok else "tool_error",
                    {
                        "session_id": session_id,
                        "message_id": assistant_id,
                        "name": tname,
                        "result": entry["result"],
                        "error": "" if ok else entry["result"],
                    },
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": tname,
                        "content": _cap_tool_output(output, 40000),
                    }
                )

            # Attach visual screenshots / rendered PDF pages cleanly after tool outputs for vision models (up to 3/round)
            if pending_vision_images:
                chosen_imgs = pending_vision_images[-3:]
                srcs = ", ".join(dict.fromkeys(s for s, _ in chosen_imgs))
                content_parts: list[dict[str, Any]] = [
                    {"type": "text", "text": f"[Visual capture ({len(chosen_imgs)} image(s) from `{srcs}`) — inspect layout, text, and visual details directly.]"}
                ]
                for _, img_data_url in chosen_imgs:
                    content_parts.append({"type": "image_url", "image_url": {"url": img_data_url}})
                messages.append({"role": "user", "content": content_parts})

        # If all tool rounds completed without a final non-tool summary, force 1 crisp tool-free wrap-up turn
        if not final_content:
            _compact_old_tool_messages(messages, char_budget=28000, keep_recent_msgs=6, max_keep_chars=500)
            messages.append(
                {
                    "role": "user",
                    "content": "Summarize your exact findings, any files you edited, and exact test results now (no further tool calls).",
                }
            )
            fresp = await client.post(
                base_url,
                json={
                    "model": model_key,
                    "messages": messages,
                    "reasoning_effort": "low",
                    "stream": False,
                },
            )
            if fresp.status_code == 200:
                fchoice = (fresp.json().get("choices") or [{}])[0]
                final_content = str((fchoice.get("message") or {}).get("content") or "").strip()
                if final_content:
                    if live_state is not None:
                        live_state["content"] = final_content
                    emit("text_delta", {"session_id": session_id, "message_id": assistant_id, "delta": final_content})

    finally:
        await browser_sess.aclose()
        await mcp_mgr.aclose()
        await lock_stack.aclose()
        shutil.rmtree(scratch_dir, ignore_errors=True)

    receipt = _build_verification_receipt(
        workspace if use_ws else None,
        edited_files,
        shell_checks,
        verify_checks,
    )
    if use_ws and workspace and shell_checks:
        receipt["shell_sandbox"] = sandbox_status(workspace, eff_policy)
    if snapshot_ref:
        receipt["snapshot_ref"] = snapshot_ref
    if oracle_rescue_info.get("status"):
        receipt["oracle_rescue"] = oracle_rescue_info

    return {
        "content": final_content,
        "thoughts": "\n\n".join(thoughts_parts).strip(),
        "tool_calls": tool_events,
        "engine_mode": "v2_fast_workspace" if use_ws else "v2_fast_path",
        "truncated": was_truncated,
        "outcome": outcome,
        "verification_receipt": receipt,
    }
