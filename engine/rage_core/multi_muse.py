"""Feature-flagged Multi-Muse orchestration primitives for clean A/B testing.

All calls route strictly through host `rage_core.proxy` (fail-closed ZDR locks) and
return full token + USD cost telemetry so benchmark accounting stays 100% honest.

Components (each independently toggleable):
1. `run_requirements_checklist`: Lightweight parallel Turn-0 explicit-requirements extractor
   (~$0.0005, runs concurrently with primary Round 0 for ~0s added wall time).
2. `run_fresh_skeptic_audit`: Fresh-context read-only Muse auditor that inspects the
   workspace on disk after the primary agent declares done, catching silent misses
   (wrong CLI flags, missed constraints, broken output syntax) without tunnel vision.
3. `run_divergent_parallel_rescue`: On-demand 2-way parallel fresh-context Muse rescue
   (`Blank-Slate Scoped` vs `Diagnostic Pivot`) operating in isolated `/tmp/v3_rescue_{a,b}`
   sandboxes — cancels the slower sibling on first verified fix (`STATUS: VERIFIED_FIX`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

from rage_core.autotuner import TuningProfile
from rage_core.proxy import (
    get_model_profile,
    get_session_proxy_state,
    reset_turn_stats,
    set_session_profile,
)
from rage_core.v2_fast_runner import (
    PARALLEL_SAFE_TOOLS,
    _cap_tool_output,
    _compact_old_tool_messages,
)

ToolExecutor = Callable[[str, dict[str, Any], int], Awaitable[tuple[bool, str, str | None]]]


@dataclass
class SubMuseTelemetry:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    rounds: int = 0
    duration_sec: float = 0.0

    def add(self, other: "SubMuseTelemetry") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.cached_tokens += other.cached_tokens
        self.completion_tokens += other.completion_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.cost_usd += other.cost_usd
        self.rounds += other.rounds

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "rounds": self.rounds,
            "duration_sec": round(self.duration_sec, 2),
        }


@dataclass
class ChecklistResult:
    checklist: str = ""
    telemetry: SubMuseTelemetry = field(default_factory=SubMuseTelemetry)


@dataclass
class SkepticResult:
    verdict: str = "PASS"  # "PASS" | "FAIL" | "ERROR"
    report: str = ""
    telemetry: SubMuseTelemetry = field(default_factory=SubMuseTelemetry)


@dataclass
class RescueWorkerResult:
    label: str
    status: str  # "VERIFIED_FIX" | "DIAGNOSIS" | "CANCELLED" | "ERROR"
    report: str
    telemetry: SubMuseTelemetry = field(default_factory=SubMuseTelemetry)


@dataclass
class RescueResult:
    winner: str = ""
    brief: str = ""
    workers: list[RescueWorkerResult] = field(default_factory=list)
    telemetry: SubMuseTelemetry = field(default_factory=SubMuseTelemetry)


def _snapshot_session_telemetry(sid: str, duration_sec: float) -> SubMuseTelemetry:
    tel = get_session_proxy_state(sid).turn_telemetry_dict()
    return SubMuseTelemetry(
        prompt_tokens=int(tel.get("prompt_tokens") or 0),
        cached_tokens=int(tel.get("cached_tokens") or 0),
        completion_tokens=int(tel.get("completion_tokens") or 0),
        reasoning_tokens=int(tel.get("reasoning_tokens") or 0),
        cost_usd=float(tel.get("cost_usd") or 0.0),
        rounds=int(tel.get("rounds") or 0),
        duration_sec=duration_sec,
    )


def _init_sub_session(
    model_key: str,
    *,
    prefix: str,
    reasoning_effort: str,
    max_tokens: int | None = None,
    temperature: float = 0.3,
    top_p: float = 0.9,
) -> tuple[str, int]:
    sid = f"{prefix}_{uuid.uuid4().hex[:8]}"
    mprof = get_model_profile(model_key)
    prof = TuningProfile(
        temperature=temperature,
        top_p=top_p,
        max_tokens=32768,
        thinking_level=reasoning_effort,  # type: ignore[arg-type]
    )
    prof.max_tokens = int(max_tokens or mprof.get("max_tokens") or 32768)
    set_session_profile(sid, prof, loaded_context_length=262144)
    reset_turn_stats(sid)
    compact_budget = int(mprof.get("compact_chars") or 320000)
    return sid, compact_budget


_RETRYABLE_HTTP_STATUSES = {408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}
_BACKOFF_DELAYS = (2.0, 5.0, 10.0, 20.0, 40.0, 60.0)


def is_retryable_http_status(status_code: int) -> bool:
    """Retry every 5xx server/gateway error plus 408/429; never retry fatal 4xx (401/402/403)."""
    return status_code >= 500 or status_code in (408, 429)


def _step_down_effort(effort: str) -> str:
    order = {"max": "xhigh", "xhigh": "high", "high": "medium"}
    return order.get(str(effort or "").lower(), effort)


async def _post_proxy_completion(
    client: httpx.AsyncClient,
    proxy_port: int,
    sid: str,
    req_body: dict[str, Any],
    *,
    max_attempts: int = 6,
) -> dict[str, Any] | None:
    url = f"http://127.0.0.1:{proxy_port}/lmstudio-proxy/{sid}/v1/chat/completions"
    for attempt in range(max_attempts):
        try:
            resp = await client.post(url, json=req_body)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in _RETRYABLE_HTTP_STATUSES and attempt < max_attempts - 1:
                ra = resp.headers.get("retry-after")
                try:
                    delay = min(90.0, max(1.0, float(ra))) if ra else _BACKOFF_DELAYS[min(attempt, len(_BACKOFF_DELAYS) - 1)]
                except ValueError:
                    delay = _BACKOFF_DELAYS[min(attempt, len(_BACKOFF_DELAYS) - 1)]
                await asyncio.sleep(delay)
                continue
            return None
        except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError):
            if attempt < max_attempts - 1:
                await asyncio.sleep(_BACKOFF_DELAYS[min(attempt, len(_BACKOFF_DELAYS) - 1)])
                continue
            return None
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
    return None


async def run_requirements_checklist(
    *,
    proxy_port: int,
    model_key: str,
    instruction: str,
    reasoning_effort: str = "low",
) -> ChecklistResult:
    """Turn-0 lightweight extractor of explicit requirements stated in the instruction."""
    t0 = time.monotonic()
    sid, _ = _init_sub_session(
        model_key,
        prefix="tb_chk",
        reasoning_effort=reasoning_effort,
        max_tokens=2048,
    )
    sys_prompt = (
        "Extract a concise, numbered checklist of EVERY explicit requirement stated in the task instruction.\n"
        "Include exact file paths, CLI flags/arguments, output formats/schemas, numeric bounds/thresholds, "
        "permissions, services/ports, and explicitly mentioned edge cases.\n"
        "Rules: Be strictly faithful to the text — invent NOTHING that is not stated. Keep under 20 short bullets."
    )
    req_body = {
        "model": model_key,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": instruction},
        ],
        "reasoning_effort": reasoning_effort,
        "stream": False,
    }
    timeout = httpx.Timeout(connect=15.0, read=60.0, write=20.0, pool=15.0)
    checklist = ""
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            data = await _post_proxy_completion(client, proxy_port, sid, req_body)
            if data:
                msg = ((data.get("choices") or [{}])[0]).get("message") or {}
                checklist = str(msg.get("content") or "").strip()
    except asyncio.CancelledError:
        raise
    except Exception:
        checklist = ""
    return ChecklistResult(
        checklist=checklist,
        telemetry=_snapshot_session_telemetry(sid, time.monotonic() - t0),
    )


async def _run_sub_tool_loop(
    *,
    proxy_port: int,
    sid: str,
    model_key: str,
    reasoning_effort: str,
    compact_budget: int,
    system_prompt: str,
    user_prompt: str,
    tools: list[dict[str, Any]],
    tool_executor: ToolExecutor,
    max_rounds: int = 80,
    wall_timeout_sec: float = 1800.0,
    adaptive_escalate_to: str | None = None,
    read_timeout_sec: float = 600.0,
) -> tuple[str, list[str]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    timeout = httpx.Timeout(connect=15.0, read=read_timeout_sec, write=30.0, pool=15.0)
    final_text = ""
    current_effort = reasoning_effort
    escalations: list[str] = []
    recent_sigs: deque[str] = deque(maxlen=12)
    spin_nudged = False
    empty_or_len_retries = 0
    consec_len_hits = 0
    t_start = time.monotonic()

    def _maybe_escalate(reason: str) -> None:
        nonlocal current_effort
        if adaptive_escalate_to and current_effort != adaptive_escalate_to:
            escalations.append(f"{current_effort}->{adaptive_escalate_to} ({reason})")
            current_effort = adaptive_escalate_to

    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        for r_idx in range(max_rounds):
            if wall_timeout_sec > 0 and (time.monotonic() - t_start) >= wall_timeout_sec:
                messages.append(
                    {
                        "role": "user",
                        "content": "Time budget reached. Give your concise final grounded verdict now with no tool calls.",
                    }
                )
                data_end = await _post_proxy_completion(
                    client,
                    proxy_port,
                    sid,
                    {
                        "model": model_key,
                        "messages": messages,
                        "reasoning_effort": "low",
                        "stream": False,
                    },
                )
                if data_end:
                    m_end = ((data_end.get("choices") or [{}])[0]).get("message") or {}
                    final_text = str(m_end.get("content") or "").strip()
                break

            _compact_old_tool_messages(messages, char_budget=compact_budget, keep_recent_msgs=10)
            req_body = {
                "model": model_key,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "reasoning_effort": current_effort,
                "stream": False,
            }
            data = await _post_proxy_completion(client, proxy_port, sid, req_body)
            if not data:
                break
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "").strip()
            tool_calls = msg.get("tool_calls") or []
            finish_reason = str(choice.get("finish_reason") or "")
            if not tool_calls:
                if (finish_reason == "length" or not content) and empty_or_len_retries < 3 and r_idx < max_rounds - 1:
                    empty_or_len_retries += 1
                    consec_len_hits = (consec_len_hits + 1) if finish_reason == "length" else 0
                    if consec_len_hits >= 2:
                        stepped = _step_down_effort(current_effort)
                        if stepped != current_effort:
                            escalations.append(f"{current_effort}->{stepped} (r{r_idx}:length_relief)")
                            current_effort = stepped
                    if content:
                        messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[Harness Continuation] Your previous turn hit the token limit or returned empty content "
                                "before emitting a tool call or final verdict. Continue concisely from where you left off."
                            ),
                        }
                    )
                    continue
                final_text = content
                break
            consec_len_hits = 0

            assistant_tc: dict[str, Any] = {
                "role": "assistant",
                "content": content or None,
                "tool_calls": tool_calls,
            }
            if msg.get("reasoning_details"):
                assistant_tc["reasoning_details"] = msg["reasoning_details"]
            elif msg.get("reasoning") or msg.get("reasoning_content"):
                assistant_tc["reasoning"] = str(msg.get("reasoning") or msg.get("reasoning_content"))
            messages.append(assistant_tc)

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
            other_idx = [i for i, p in enumerate(pending) if p[1] not in PARALLEL_SAFE_TOOLS]
            res_map: dict[int, tuple[bool, str, str | None]] = {}

            if read_idx:
                r_res = await asyncio.gather(
                    *(tool_executor(pending[i][1], pending[i][2], r_idx) for i in read_idx),
                    return_exceptions=True,
                )
                for i, r in zip(read_idx, r_res):
                    res_map[i] = (False, str(r), None) if isinstance(r, Exception) else r
            for i in other_idx:
                try:
                    res_map[i] = await tool_executor(pending[i][1], pending[i][2], r_idx)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    res_map[i] = (False, str(exc), None)

            pending_imgs: list[tuple[str, str]] = []
            hard_spin = False
            for i, (tc_id, tname, targs) in enumerate(pending):
                ok, out, img_url = res_map[i]
                if img_url:
                    pending_imgs.append((str(targs.get("path") or tname), img_url))
                # Grounded failure signal inside sub-agent verification => escalate thinking effort
                if tname == "run_shell" and (not ok or "FAIL" in out or "AssertionError" in out or "Traceback" in out):
                    _maybe_escalate(f"r{r_idx}:grounded_shell_signal")
                sig = hashlib.md5(
                    f"{tname}|{json.dumps(targs, sort_keys=True, default=str)[:250]}|{ok}|{out[:300]}".encode("utf-8", errors="ignore")
                ).hexdigest()[:12]
                recent_sigs.append(sig)
                cnt = recent_sigs.count(sig)
                if cnt >= 8:
                    hard_spin = True
                elif cnt >= 5 and not spin_nudged:
                    spin_nudged = True
                    out += "\n[Sub-agent Spin Guard: identical call+output repeated 5x — pivot or conclude.]"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": tname,
                        "content": _cap_tool_output(out, 40000),
                    }
                )
            if pending_imgs:
                chosen = pending_imgs[-2:]
                parts: list[dict[str, Any]] = [
                    {"type": "text", "text": "[Attached image(s) for visual inspection.]"}
                ]
                for _, iurl in chosen:
                    parts.append({"type": "image_url", "image_url": {"url": iurl}})
                messages.append({"role": "user", "content": parts})

            if hard_spin or r_idx == max_rounds - 1:
                messages.append(
                    {
                        "role": "user",
                        "content": "Give your concise final grounded verdict now with no tool calls.",
                    }
                )
                data_end = await _post_proxy_completion(
                    client,
                    proxy_port,
                    sid,
                    {
                        "model": model_key,
                        "messages": messages,
                        "reasoning_effort": "low",
                        "stream": False,
                    },
                )
                if data_end:
                    m_end = ((data_end.get("choices") or [{}])[0]).get("message") or {}
                    final_text = str(m_end.get("content") or "").strip()
                break
    return final_text, escalations


_SKEPTIC_SYSTEM_PROMPT = (
    "You are an independent, fresh-context Skeptic Auditor verifying another engineer's finished work.\n"
    "Rules:\n"
    "1. NEVER modify, overwrite, or delete any workspace or deliverable files. Only read files and run "
    "strictly non-destructive verification commands (write any temporary test scripts ONLY under `/tmp/v3_skeptic/`).\n"
    "2. Assume there is at least one subtle defect until you verify it directly on disk: missing requirement, "
    "wrong CLI flag/argument name, wrong output path/format/syntax, boundary/numeric constraint violation, "
    "unhandled edge case, or broken file written at the last second.\n"
    "3. Be fast and surgical: batch reads and shell verification checks in as few rounds as possible.\n"
    "4. Do NOT invent requirements that were NOT requested in the task instruction. Only report concrete, "
    "reproducible defects backed by actual file contents or command output.\n"
    "5. End your final response with EXACTLY one of:\n"
    "   - `VERDICT: PASS` (if every explicit requirement checks out on disk)\n"
    "   - `VERDICT: FAIL` followed by a concise numbered list of concrete, reproducible issues (file/line, command, actual vs expected)."
)


async def run_fresh_skeptic_audit(
    *,
    proxy_port: int,
    model_key: str,
    instruction: str,
    checklist: str,
    edited_files: list[str],
    primary_summary: str,
    readonly_tools: list[dict[str, Any]],
    tool_executor: ToolExecutor,
    reasoning_effort: str = "high",
    max_rounds: int = 80,
    wall_timeout_sec: float = 1800.0,
    adaptive_escalate_to: str | None = None,
) -> SkepticResult:
    """Spawn a fresh-context read-only Muse auditor to catch silent misses."""
    t0 = time.monotonic()
    sid, compact_budget = _init_sub_session(
        model_key,
        prefix="tb_skep",
        reasoning_effort=reasoning_effort,
        max_tokens=16384,
    )
    unique_files = list(dict.fromkeys(f for f in edited_files if f))[:30]
    files_block = "\n".join(f"- {f}" for f in unique_files) if unique_files else "(none recorded via edit_file/write_file — inspect workspace)"
    chk_block = f"\n=== EXPLICIT REQUIREMENTS CHECKLIST ===\n{checklist}\n" if checklist else ""
    user_prompt = (
        f"=== ORIGINAL TASK INSTRUCTION ===\n{instruction}\n"
        f"{chk_block}"
        f"\n=== FILES TOUCHED BY PRIMARY ENGINEER ===\n{files_block}\n"
        f"\n=== PRIMARY ENGINEER'S COMPLETION CLAIM ===\n{(primary_summary or '(no summary)')[:1400]}\n"
        "\nIndependently verify the actual state on disk right now. Do NOT trust the claim without checking."
    )
    try:
        report, _ = await _run_sub_tool_loop(
            proxy_port=proxy_port,
            sid=sid,
            model_key=model_key,
            reasoning_effort=reasoning_effort,
            compact_budget=compact_budget,
            system_prompt=_SKEPTIC_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            tools=readonly_tools,
            tool_executor=tool_executor,
            max_rounds=max_rounds,
            wall_timeout_sec=wall_timeout_sec,
            adaptive_escalate_to=adaptive_escalate_to,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return SkepticResult(
            verdict="ERROR",
            report=str(exc),
            telemetry=_snapshot_session_telemetry(sid, time.monotonic() - t0),
        )

    verdict = "UNFINISHED"
    if re.search(r"VERDICT\s*:\s*FAIL\b", report, re.IGNORECASE):
        verdict = "FAIL"
    elif re.search(r"VERDICT\s*:\s*PASS\b", report, re.IGNORECASE):
        verdict = "PASS"
    return SkepticResult(
        verdict=verdict,
        report=report,
        telemetry=_snapshot_session_telemetry(sid, time.monotonic() - t0),
    )


_DUAL_SPEC_AUDITOR_PROMPT = (
    "You are Verifier-A (Blind Literal Spec & Workspace-Constraint Verifier).\n"
    "You are intentionally NOT shown the primary engineer's summary so you verify independently from disk.\n"
    "Rules:\n"
    "1. NEVER modify, overwrite, or delete any workspace or deliverable files. Only read files and write temporary "
    "verification scripts under `/tmp/v3_skeptic_a/`.\n"
    "2. CALIBRATION: A false `PASS` (missing a real bug) and a false `FAIL` (inventing an unrequested requirement or "
    "false alarm) are equally bad. Be thorough, fair, and strictly grounded.\n"
    "3. Check EVERY explicit requirement in the prompt, EVERY CLI flag/exit code, EVERY output path/schema, AND EVERY "
    "constraint defined in untouched workspace data/config files. Do NOT stop on the first bug — finish checking every requirement.\n"
    "4. MANDATORY EVIDENCE FORMAT: For every concrete defect you find, output a block with ALL THREE plain-text labels (no backticks around the label):\n"
    "   - SPEC QUOTE: exact verbatim requirement or untouched workspace file/field violated\n"
    "   - REPRO_CMD: a single-line non-mutating command/script in `/tmp/v3_skeptic_a/` that exits NON-ZERO (rc != 0) if "
    "and ONLY if the bug is present (the harness will execute this command mechanically and drop findings that exit 0; "
    "write `REPRO_CMD: NONE` ONLY for purely visual/non-mechanical checks)\n"
    "   - ACTUAL vs REQUIRED: exact observed output vs quoted requirement\n"
    "5. End with EXACTLY `VERDICT: PASS` or `VERDICT: FAIL` followed by the numbered blocks above."
)

_DUAL_ADVERSARIAL_BREAKER_PROMPT = (
    "You are Verifier-B (Blind In-Spec Edge-Case & Generalization Verifier).\n"
    "You are intentionally NOT shown the primary engineer's summary. Your job is to verify that the deliverable handles "
    "valid, in-spec edge cases, boundary inputs, and generalization cleanly.\n"
    "Rules:\n"
    "1. NEVER modify workspace or deliverable files. Write temporary test inputs, scripts, or copied fixtures ONLY inside `/tmp/v3_skeptic_b/`.\n"
    "2. CALIBRATION: A false `PASS` (missing a real bug) and a false `FAIL` (inventing an unrequested requirement or "
    "breaking explicit task preconditions) are equally bad.\n"
    "3. Test realistic, in-spec edge cases through the deliverable's public interface: boundary values (zero, max, negative, "
    "empty, single-item, duplicate), tricky valid/malformed payloads where the task handles untrusted input, alternative valid "
    "CLI flags, and determinism. Whenever the task specifies generalizing across arbitrary inputs or configurations, you MAY "
    "test valid synthetic/mutated copies in `/tmp/v3_skeptic_b/` that obey the task's stated schema and preconditions — NEVER "
    "construct scenarios that contradict explicit task preconditions. Do NOT stop on the first failure.\n"
    "4. MANDATORY EVIDENCE FORMAT: For every reproducible failure, output a block with ALL THREE plain-text labels (no backticks around the label):\n"
    "   - SPEC QUOTE: exact verbatim requirement violated\n"
    "   - REPRO_CMD: a single-line non-mutating command/script in `/tmp/v3_skeptic_b/` that exits NON-ZERO (rc != 0) if "
    "and ONLY if the bug is present (the harness will execute this command mechanically and drop findings that exit 0; "
    "write `REPRO_CMD: NONE` ONLY for purely visual/non-mechanical checks)\n"
    "   - ACTUAL vs REQUIRED: observed crash/output vs required behavior\n"
    "5. End with EXACTLY `VERDICT: PASS` or `VERDICT: FAIL` followed by the numbered blocks above."
)

_TRI_NULL_HYPOTHESIS_PROMPT = (
    "You are Verifier-C (Blind First-Principles Invariant Verifier).\n"
    "You are intentionally NOT shown the primary engineer's summary. Your job is to independently verify core math, "
    "data consistency, and domain invariants against the raw workspace inputs.\n"
    "Rules:\n"
    "1. NEVER modify workspace or deliverable files. Write independent verification scripts ONLY inside `/tmp/v3_skeptic_c/`.\n"
    "2. CALIBRATION: A false `PASS` (missing a real bug) and a false `FAIL` (inventing an unrequested requirement) are equally bad.\n"
    "3. Independently recompute and check ALL core invariants against the raw inputs and workspace specs without stopping on the first discrepancy.\n"
    "4. MANDATORY EVIDENCE FORMAT: Report `VERDICT: FAIL` ONLY when an executed script shows a concrete numerical, logical, "
    "or invariant violation — citing `SPEC QUOTE:`, `REPRO_CMD:` (exits non-zero iff broken), and `ACTUAL vs REQUIRED:`.\n"
    "5. End with EXACTLY `VERDICT: PASS` or `VERDICT: FAIL` followed by the numbered blocks above."
)

_TARGETED_RECHECK_PROMPT = (
    "You are a concise, blind Targeted Recheck Verifier.\n"
    "An earlier audit found concrete defects, and the primary engineer just patched the workspace. Your job is a FAST, "
    "surgical recheck:\n"
    "1. NEVER modify workspace or deliverable files. Put any temporary check scripts ONLY under `/tmp/v3_recheck/`.\n"
    "2. CALIBRATION: A false `PASS` (missing an unfixed bug, bad shortcut, or regression) and a false `FAIL` (inventing "
    "unrequested requirements) are equally bad.\n"
    "3. Verify TWO things only:\n"
    "   (a) Every earlier defect is genuinely fixed at the root cause (without breaking invariants or relaxing constraints).\n"
    "   (b) The patch did NOT introduce a regression or expose a newly visible downstream spec failure.\n"
    "4. For any remaining or newly exposed defect, include `SPEC QUOTE:`, `REPRO_CMD:` (single-line command exiting non-zero "
    "iff broken, or `NONE` only for visual checks), and `ACTUAL vs REQUIRED:`.\n"
    "5. End with EXACTLY `VERDICT: PASS` or `VERDICT: FAIL`."
)


_REPRO_CMD_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*|\d+[.)]\s*)?[`*_]*REPRO_CMD[`*_]*\s*:?[`*_]*\s*:?\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def extract_repro_commands(report: str) -> tuple[list[str], bool]:
    """Extract runnable `REPRO_CMD:` lines from a verifier report (handles backticks, bold, bullets, etc.).

    Returns `(commands, has_non_mechanical_item)` where `has_non_mechanical_item` is True if
    the report explicitly marked an item `REPRO_CMD: NONE` (e.g. visual/image check) or
    had no `REPRO_CMD` lines at all.
    """
    cmds: list[str] = []
    has_non_mech = False
    matches = _REPRO_CMD_LINE_RE.findall(report or "")
    if not matches:
        return [], True
    for raw in matches:
        cleaned = raw.strip().lstrip(":").strip().strip("`").strip()
        if not cleaned or cleaned.upper().startswith("NONE") or cleaned.upper().startswith("N/A"):
            has_non_mech = True
            continue
        if cleaned not in cmds:
            cmds.append(cleaned)
    return cmds, has_non_mech


async def verify_repro_commands(
    commands: list[str],
    shell_runner: Callable[[str], Awaitable[tuple[str | bool, str]]],
) -> dict[str, Any]:
    """Execute each `REPRO_CMD` mechanically via `shell_runner(cmd)`.

    `shell_runner` returns `(status, output)` where `status` is one of:
    - `"verified_fail"` (or bool `False`): command ran and exited non-zero -> real verified bug
    - `"dropped_rc0"` (or bool `True`): command ran and exited 0 -> did NOT reproduce a failure
    - `"skipped_unsafe"`: safety check refused to execute it -> NEVER treated as `dropped_rc0`!
    """
    verified: list[dict[str, Any]] = []
    dropped_rc0: list[dict[str, Any]] = []
    skipped_unsafe: list[dict[str, Any]] = []
    for cmd in commands:
        try:
            status, out = await shell_runner(cmd)
        except Exception as exc:
            status, out = "verified_fail", f"runner_error: {exc}"
        if status is True or status == "dropped_rc0":
            norm = "dropped_rc0"
        elif status == "skipped_unsafe":
            norm = "skipped_unsafe"
        else:
            norm = "verified_fail"
        entry = {"cmd": cmd, "status": norm, "ok": norm == "dropped_rc0", "out_tail": (out or "")[-600:]}
        if norm == "dropped_rc0":
            dropped_rc0.append(entry)
        elif norm == "skipped_unsafe":
            skipped_unsafe.append(entry)
        else:
            verified.append(entry)
    return {"verified": verified, "dropped_rc0": dropped_rc0, "skipped_unsafe": skipped_unsafe}


async def run_targeted_recheck_audit(
    *,
    proxy_port: int,
    model_key: str,
    instruction: str,
    checklist: str,
    edited_files: list[str],
    prior_findings_report: str,
    repro_recheck_summary: str,
    readonly_tools: list[dict[str, Any]],
    tool_executor: ToolExecutor,
    reasoning_effort: str = "high",
    max_rounds: int = 40,
    wall_timeout_sec: float = 900.0,
    adaptive_escalate_to: str | None = None,
) -> SkepticResult:
    """Short Cycle-2 targeted recheck verifying Cycle-1 fixes and checking for regressions."""
    t0 = time.monotonic()
    sid, compact_budget = _init_sub_session(
        model_key,
        prefix="tb_rchk",
        reasoning_effort=reasoning_effort,
        max_tokens=16384,
        temperature=0.05,
        top_p=0.85,
    )
    unique_files = list(dict.fromkeys(f for f in edited_files if f))[:30]
    files_block = "\n".join(f"- {f}" for f in unique_files) if unique_files else "(inspect workspace)"
    chk_block = f"\n=== EXPLICIT REQUIREMENTS CHECKLIST ===\n{checklist}\n" if checklist else ""
    mech_block = (
        f"\n=== MECHANICAL RE-RUN OF CYCLE-1 REPRO COMMANDS (AFTER FIX) ===\n{repro_recheck_summary}\n"
        if repro_recheck_summary
        else ""
    )
    user_prompt = (
        f"=== ORIGINAL TASK INSTRUCTION ===\n{instruction}\n"
        f"{chk_block}"
        f"\n=== WORKSPACE FILES MODIFIED ===\n{files_block}\n"
        f"\n=== CYCLE-1 VERIFIED DEFECTS (NOW CLAIMED FIXED) ===\n{prior_findings_report[:12000]}\n"
        f"{mech_block}"
        "\nPerform a fast, focused recheck on disk now: confirm Cycle-1 defects are genuinely fixed and check for any "
        "newly exposed downstream spec failure or regression."
    )
    try:
        rep, _ = await _run_sub_tool_loop(
            proxy_port=proxy_port,
            sid=sid,
            model_key=model_key,
            reasoning_effort=reasoning_effort,
            compact_budget=compact_budget,
            system_prompt=_TARGETED_RECHECK_PROMPT,
            user_prompt=user_prompt,
            tools=readonly_tools,
            tool_executor=tool_executor,
            max_rounds=max_rounds,
            wall_timeout_sec=wall_timeout_sec,
            adaptive_escalate_to=adaptive_escalate_to,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return SkepticResult(
            verdict="ERROR",
            report=str(exc),
            telemetry=_snapshot_session_telemetry(sid, time.monotonic() - t0),
        )
    if re.search(r"VERDICT\s*:\s*FAIL\b", rep, re.IGNORECASE):
        verdict = "FAIL"
    elif re.search(r"VERDICT\s*:\s*PASS\b", rep, re.IGNORECASE):
        verdict = "PASS"
    else:
        verdict = "UNFINISHED"
    return SkepticResult(
        verdict=verdict,
        report=rep,
        telemetry=_snapshot_session_telemetry(sid, time.monotonic() - t0),
    )


async def run_single_edge_verifier(
    *,
    proxy_port: int,
    model_key: str,
    instruction: str,
    checklist: str,
    edited_files: list[str],
    readonly_tools: list[dict[str, Any]],
    tool_executor: ToolExecutor,
    reasoning_effort: str = "high",
    max_rounds: int = 80,
    wall_timeout_sec: float = 1800.0,
    adaptive_escalate_to: str | None = None,
) -> tuple[SkepticResult, list[str]]:
    """Run ONLY Verifier-B (Blind In-Spec Edge-Case & Generalization Verifier, temp=0.65).

    Lean single-agent verifier designed to pair with harness-executed REPRO_CMD gating and
    a $0 mechanical post-fix re-run loop (zero Cycle-2 LLM overhead).
    """
    t0 = time.monotonic()
    sid, compact_budget = _init_sub_session(
        model_key,
        prefix="tb_edge",
        reasoning_effort=reasoning_effort,
        max_tokens=16384,
        temperature=0.65,
        top_p=0.92,
    )
    unique_files = list(dict.fromkeys(f for f in edited_files if f))[:30]
    files_block = "\n".join(f"- {f}" for f in unique_files) if unique_files else "(inspect workspace to locate outputs)"
    chk_block = f"\n=== EXPLICIT REQUIREMENTS CHECKLIST ===\n{checklist}\n" if checklist else ""
    user_prompt = (
        f"=== ORIGINAL TASK INSTRUCTION ===\n{instruction}\n"
        f"{chk_block}"
        f"\n=== FILES CREATED/MODIFIED (NO SUMMARY PROVIDED — VERIFY DIRECTLY) ===\n{files_block}\n"
        "\nInspect the workspace and run concrete non-destructive edge-case & generalization checks now."
    )
    try:
        rep, esc = await _run_sub_tool_loop(
            proxy_port=proxy_port,
            sid=sid,
            model_key=model_key,
            reasoning_effort=reasoning_effort,
            compact_budget=compact_budget,
            system_prompt=_DUAL_ADVERSARIAL_BREAKER_PROMPT,
            user_prompt=user_prompt,
            tools=readonly_tools,
            tool_executor=tool_executor,
            max_rounds=max_rounds,
            wall_timeout_sec=wall_timeout_sec,
            adaptive_escalate_to=adaptive_escalate_to,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return (
            SkepticResult(
                verdict="ERROR",
                report=str(exc),
                telemetry=_snapshot_session_telemetry(sid, time.monotonic() - t0),
            ),
            [],
        )
    if re.search(r"VERDICT\s*:\s*FAIL\b", rep, re.IGNORECASE):
        verdict = "FAIL"
    elif re.search(r"VERDICT\s*:\s*PASS\b", rep, re.IGNORECASE):
        verdict = "PASS"
    else:
        verdict = "UNFINISHED"
    return (
        SkepticResult(
            verdict=verdict,
            report=rep,
            telemetry=_snapshot_session_telemetry(sid, time.monotonic() - t0),
        ),
        esc,
    )


@dataclass
class DualSkepticResult:
    verdict: str = "PASS"  # "PASS" | "FAIL"
    report: str = ""
    auditors: list[dict[str, Any]] = field(default_factory=list)
    telemetry: SubMuseTelemetry = field(default_factory=SubMuseTelemetry)


async def run_parallel_dual_skeptic_audit(
    *,
    proxy_port: int,
    model_key: str,
    instruction: str,
    checklist: str,
    edited_files: list[str],
    readonly_tools: list[dict[str, Any]],
    tool_executor_factory: Callable[[str], ToolExecutor],
    reasoning_effort: str = "high",
    max_rounds: int = 80,
    wall_timeout_sec: float = 1800.0,
    adaptive_escalate_to: str | None = None,
    num_skeptics: int = 2,
) -> DualSkepticResult:
    """Run 2 or 3 (strictly capped at 3) blindfolded orthogonal Skeptics concurrently."""
    t0 = time.monotonic()
    unique_files = list(dict.fromkeys(f for f in edited_files if f))[:30]
    files_block = "\n".join(f"- {f}" for f in unique_files) if unique_files else "(inspect workspace to locate outputs)"
    chk_block = f"\n=== EXPLICIT REQUIREMENTS CHECKLIST ===\n{checklist}\n" if checklist else ""
    base_user_prompt = (
        f"=== ORIGINAL TASK INSTRUCTION ===\n{instruction}\n"
        f"{chk_block}"
        f"\n=== FILES CREATED/MODIFIED (NO SUMMARY PROVIDED — VERIFY DIRECTLY) ===\n{files_block}\n"
        "\nInspect the workspace and run concrete non-destructive checks now."
    )

    all_specs = [
        ("spec_auditor", _DUAL_SPEC_AUDITOR_PROMPT, "/tmp/v3_skeptic_a", 0.05, 0.85),
        ("adversarial_breaker", _DUAL_ADVERSARIAL_BREAKER_PROMPT, "/tmp/v3_skeptic_b", 0.65, 0.92),
        ("null_hypothesis_verifier", _TRI_NULL_HYPOTHESIS_PROMPT, "/tmp/v3_skeptic_c", 0.20, 0.90),
    ]
    n_active = max(1, min(int(num_skeptics or 2), 3))  # Hard cap: at most 3 skeptics
    specs = all_specs[:n_active]

    async def _run_one(label: str, sys_p: str, sdir: str, temp: float, top_p: float) -> tuple[str, SkepticResult, list[str]]:
        wt0 = time.monotonic()
        sid, compact_budget = _init_sub_session(
            model_key,
            prefix=f"tb_{label[:4]}",
            reasoning_effort=reasoning_effort,
            max_tokens=16384,
            temperature=temp,
            top_p=top_p,
        )
        try:
            rep, esc = await _run_sub_tool_loop(
                proxy_port=proxy_port,
                sid=sid,
                model_key=model_key,
                reasoning_effort=reasoning_effort,
                compact_budget=compact_budget,
                system_prompt=sys_p,
                user_prompt=base_user_prompt,
                tools=readonly_tools,
                tool_executor=tool_executor_factory(sdir),
                max_rounds=max_rounds,
                wall_timeout_sec=wall_timeout_sec,
                adaptive_escalate_to=adaptive_escalate_to,
            )
            if re.search(r"VERDICT\s*:\s*FAIL\b", rep, re.IGNORECASE):
                verdict = "FAIL"
            elif re.search(r"VERDICT\s*:\s*PASS\b", rep, re.IGNORECASE):
                verdict = "PASS"
            else:
                verdict = "UNFINISHED"
            return label, SkepticResult(
                verdict=verdict,
                report=rep,
                telemetry=_snapshot_session_telemetry(sid, time.monotonic() - wt0),
            ), esc
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return label, SkepticResult(
                verdict="ERROR",
                report=str(exc),
                telemetry=_snapshot_session_telemetry(sid, time.monotonic() - wt0),
            ), []

    results = await asyncio.gather(*(_run_one(*sp) for sp in specs))
    total_tel = SubMuseTelemetry(duration_sec=time.monotonic() - t0)
    auditors_meta: list[dict[str, Any]] = []
    fail_sections: list[str] = []
    for label, res, esc in results:
        total_tel.add(res.telemetry)
        auditors_meta.append(
            {
                "label": label,
                "verdict": res.verdict,
                "escalations": esc,
                "report": res.report,
                "report_preview": res.report[:500],
                **res.telemetry.to_dict(),
            }
        )
        if res.verdict == "FAIL" and res.report.strip():
            fail_sections.append(f"=== {label} (VERDICT: FAIL) ===\n{res.report[:8000]}")

    if fail_sections:
        overall = "FAIL"
    elif all(a["verdict"] == "PASS" for a in auditors_meta):
        overall = "PASS"
    else:
        overall = "UNFINISHED"
    return DualSkepticResult(
        verdict=overall,
        report="\n\n".join(fail_sections),
        auditors=auditors_meta,
        telemetry=total_tel,
    )


def _rescue_system_prompt(mode: str, scratch_dir: str) -> str:
    if mode == "blank_slate":
        angle = (
            "You are Rescue Muse-A (Blank-Slate Scoped Specialist).\n"
            "You have a completely fresh context with NO bias from prior failed attempts. "
            "Diagnose the failing check from first principles."
        )
    else:
        angle = (
            "You are Rescue Muse-B (Diagnostic Pivot Specialist).\n"
            "The primary engineer's approach repeatedly failed. Do NOT repeat the same patch — "
            "challenge the core assumption and formulate a fundamentally different root-cause hypothesis or algorithm."
        )
    return (
        f"{angle}\n"
        "Sandbox & Safety Rules:\n"
        f"1. NEVER modify files in the main workspace directly. You may ONLY write/edit/test files inside `{scratch_dir}` "
        "(you may copy small source files into your scratch directory to prototype and verify a fix).\n"
        "2. Inspect the failing error and relevant code surgically, test your hypothesis in your scratch directory, "
        "and produce a crisp, actionable fix plan.\n"
        "3. End your final message with:\n"
        "   - `STATUS: VERIFIED_FIX` (if you reproduced the failure and verified your fix passes in scratch)\n"
        "   - OR `STATUS: DIAGNOSIS` (if you identified a concrete root cause & exact patch without full scratch repro)\n"
        "   Followed by: exact root cause, exact file(s) & minimal code changes needed, and the verification command."
    )


async def run_divergent_parallel_rescue(
    *,
    proxy_port: int,
    model_key: str,
    instruction: str,
    failing_command: str,
    failing_output: str,
    prior_attempts_summary: str,
    readonly_tools: list[dict[str, Any]],
    tool_executor_factory: Callable[[str], ToolExecutor],
    reasoning_effort: str = "high",
    max_rounds: int = 80,
    wall_timeout_sec: float = 1800.0,
    adaptive_escalate_to: str | None = None,
    grace_sec: float = 12.0,
) -> RescueResult:
    """Spawn 2 divergent fresh-context Muse workers in parallel; first VERIFIED_FIX cancels sibling."""
    t0 = time.monotonic()
    specs = [
        ("muse_a_blank_slate", "blank_slate", "/tmp/v3_rescue_a"),
        ("muse_b_diagnostic_pivot", "diagnostic_pivot", "/tmp/v3_rescue_b"),
    ]

    async def _run_worker(label: str, mode: str, scratch_dir: str) -> RescueWorkerResult:
        wt0 = time.monotonic()
        sid, compact_budget = _init_sub_session(
            model_key,
            prefix=f"tb_{mode[:4]}",
            reasoning_effort=reasoning_effort,
            max_tokens=16384,
        )
        prior_section = (
            f"\n=== WHAT ALREADY FAILED (DO NOT REPEAT THIS) ===\n{_cap_tool_output(prior_attempts_summary, 6000)}\n"
            if mode == "diagnostic_pivot" and prior_attempts_summary
            else ""
        )
        user_prompt = (
            f"=== ORIGINAL TASK INSTRUCTION ===\n{_cap_tool_output(instruction, 24000)}\n"
            f"\n=== FAILING COMMAND ===\n{_cap_tool_output(failing_command, 2000)}\n"
            f"\n=== FAILING OUTPUT ===\n{_cap_tool_output(failing_output, 12000)}\n"
            f"{prior_section}"
            f"\nInvestigate and prototype/verify your fix ONLY inside `{scratch_dir}` (never modify workspace directly)."
        )
        try:
            report, _ = await _run_sub_tool_loop(
                proxy_port=proxy_port,
                sid=sid,
                model_key=model_key,
                reasoning_effort=reasoning_effort,
                compact_budget=compact_budget,
                system_prompt=_rescue_system_prompt(mode, scratch_dir),
                user_prompt=user_prompt,
                tools=readonly_tools,
                tool_executor=tool_executor_factory(scratch_dir),
                max_rounds=max_rounds,
                wall_timeout_sec=wall_timeout_sec,
                adaptive_escalate_to=adaptive_escalate_to,
            )
            status = "VERIFIED_FIX" if re.search(r"STATUS\s*:\s*VERIFIED_FIX\b", report, re.IGNORECASE) else "DIAGNOSIS"
            return RescueWorkerResult(
                label=label,
                status=status,
                report=report,
                telemetry=_snapshot_session_telemetry(sid, time.monotonic() - wt0),
            )
        except asyncio.CancelledError:
            return RescueWorkerResult(
                label=label,
                status="CANCELLED",
                report="",
                telemetry=_snapshot_session_telemetry(sid, time.monotonic() - wt0),
            )
        except Exception as exc:
            return RescueWorkerResult(
                label=label,
                status="ERROR",
                report=str(exc),
                telemetry=_snapshot_session_telemetry(sid, time.monotonic() - wt0),
            )

    tasks = {
        asyncio.create_task(_run_worker(label, mode, sdir), name=label): label
        for label, mode, sdir in specs
    }
    workers: list[RescueWorkerResult] = []
    winner = ""

    pending_set = set(tasks.keys())
    while pending_set:
        done, pending_set = await asyncio.wait(pending_set, return_when=asyncio.FIRST_COMPLETED)
        verified_found = False
        for d in done:
            res = d.result()
            workers.append(res)
            if res.status == "VERIFIED_FIX" and not winner:
                winner = res.label
                verified_found = True
        if verified_found and pending_set:
            # Give sibling a brief grace window only if nearly done; otherwise cancel immediately
            if grace_sec > 0:
                done2, pending_set = await asyncio.wait(pending_set, timeout=grace_sec)
                for d2 in done2:
                    workers.append(d2.result())
            for p in pending_set:
                p.cancel()
            if pending_set:
                cancelled_results = await asyncio.gather(*pending_set, return_exceptions=True)
                for cr in cancelled_results:
                    if isinstance(cr, RescueWorkerResult):
                        workers.append(cr)
            break

    total_tel = SubMuseTelemetry(duration_sec=time.monotonic() - t0)
    for w in workers:
        total_tel.add(w.telemetry)

    # Build concise handoff brief for the primary engineer
    ordered = sorted(
        [w for w in workers if w.report.strip() and w.status in ("VERIFIED_FIX", "DIAGNOSIS")],
        key=lambda w: (0 if w.status == "VERIFIED_FIX" else 1),
    )
    if not winner and ordered:
        winner = ordered[0].label
    brief_parts = []
    for w in ordered:
        brief_parts.append(f"--- {w.label} ({w.status}) ---\n{w.report[:3000]}")
    brief = "\n\n".join(brief_parts)
    return RescueResult(winner=winner, brief=brief, workers=workers, telemetry=total_tel)
