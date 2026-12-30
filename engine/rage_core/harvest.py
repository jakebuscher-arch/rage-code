"""Best-of-N Candidate Harvesting Primitives (Zero Hidden-Grader Leakage).

Implements two genuinely distinct, generalizable methods for harvesting `Muse Ember 1.1`'s
`pass@1 -> pass@2` (+11.4 pt) spread without seeing any hidden tests:

1. `testsuite` (`run_t0_blind_test_author` + mechanical scoring):
   - Writes an independent black-box verification script at `T0` BEFORE seeing either candidate.
   - Runs Attempt 1 (`temp=0.35`) -> scores on `T0` suite. Early-exits if 100% pass (saving Attempt 2!).
   - Otherwise restores `T0`, runs fresh Attempt 2 (`temp=0.70`) -> scores both on the exact same
     mechanical `T0` suite -> higher score wins (with Disagreement Adjudicator breaking ties!).

2. `duel` (`run_disagreement_adjudicator` with `switch_candidate` differential testing):
   - Runs two independent attempts (`cand_1` @ `temp=0.35`, `cand_2` @ `temp=0.70`) from clean `T0`.
   - If `cand_1` and `cand_2` produce identical files -> instant exit ($0 adjudicator cost!).
   - If they disagree -> spawns a Blind Adjudicator (`xhigh`, `temp=0.1`) that sees the EXACT
     side-by-side diff of where `cand_1` and `cand_2` diverge, writes discriminating verification
     tests in `/tmp/v3_duel/`, calls `switch_candidate("cand_1"|"cand_2")` to run those tests
     mechanically against BOTH candidates, and picks `WINNER: CAND_1` or `WINNER: CAND_2`!
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from rage_core.multi_muse import (
    SubMuseTelemetry,
    ToolExecutor,
    _init_sub_session,
    _run_sub_tool_loop,
    _snapshot_session_telemetry,
)


@dataclass
class TestAuthorResult:
    script_path: str = ""
    summary: str = ""
    telemetry: SubMuseTelemetry = field(default_factory=SubMuseTelemetry)


@dataclass
class AdjudicatorResult:
    winner: str = "cand_1"  # "cand_1" | "cand_2"
    rationale: str = ""
    verdict_explicit: bool = False
    telemetry: SubMuseTelemetry = field(default_factory=SubMuseTelemetry)


_T0_TEST_AUTHOR_PROMPT = (
    "You are a Blind Independent Black-Box Acceptance Test Author.\n"
    "You are running BEFORE any engineer edits the workspace (`T0`). Your job is to write a clean, self-contained, "
    "reproducible black-box verification script at `/tmp/v3_harvest_suite/run_tests.py` that grades ANY candidate solution "
    "strictly against the explicit requirements in the task prompt and the raw `T0` workspace data/config files.\n"
    "Rules:\n"
    "1. NEVER modify workspace files! Write ONLY inside `/tmp/v3_harvest_suite/`.\n"
    "2. Inspect the task instruction and unmodified `T0` workspace files (data/config/existing code) so your checks are "
    "100% grounded in explicit requirements — NEVER invent unrequested constraints or depend on internal helper names.\n"
    "3. Write `/tmp/v3_harvest_suite/run_tests.py` so that running `python3 /tmp/v3_harvest_suite/run_tests.py`:\n"
    "   - Tests EVERY key explicit requirement (exact output paths/schemas, CLI flags, numeric/domain invariants from `T0` "
    "data files, edge cases, determinism, non-empty/valid outputs) as independent named checks.\n"
    "   - Catches exceptions per check so ALL checks run even if one fails.\n"
    "   - Prints a clear per-check `[PASS] <name>` or `[FAIL] <name>: <reason>` line.\n"
    "   - Prints a final JSON line EXACTLY in the format: `HARVEST_SCORE: {\"passed\": <int>, \"total\": <int>}`\n"
    "   - Exits 0 if `passed == total` and `total > 0`, else exits 1.\n"
    "4. Test-run `python3 /tmp/v3_harvest_suite/run_tests.py` once on `T0` to confirm it has NO syntax/import bugs of its own "
    "(checks are expected to FAIL on unmodified `T0`, which proves they actually test the solution!).\n"
    "5. Conclude with `SUITE_READY: /tmp/v3_harvest_suite/run_tests.py` and a short bullet list of checks written."
)


async def run_t0_blind_test_author(
    *,
    proxy_port: int,
    model_key: str,
    instruction: str,
    orient: str,
    readonly_tools: list[dict[str, Any]],
    tool_executor: ToolExecutor,
    reasoning_effort: str = "high",
    max_rounds: int = 60,
    wall_timeout_sec: float = 1200.0,
) -> TestAuthorResult:
    """Author a blind black-box acceptance test suite from `T0` before seeing any candidate."""
    t0 = time.monotonic()
    sid, compact_budget = _init_sub_session(
        model_key,
        prefix="tb_suite",
        reasoning_effort=reasoning_effort,
        max_tokens=65536,
        temperature=0.2,
        top_p=0.9,
    )
    user_prompt = (
        f"=== CONTAINER ORIENTATION (T0) ===\n{orient}\n\n"
        f"=== ORIGINAL TASK INSTRUCTION ===\n{instruction}\n\n"
        "Inspect the `T0` workspace and write `/tmp/v3_harvest_suite/run_tests.py` now."
    )
    try:
        rep, _ = await _run_sub_tool_loop(
            proxy_port=proxy_port,
            sid=sid,
            model_key=model_key,
            reasoning_effort=reasoning_effort,
            compact_budget=compact_budget,
            system_prompt=_T0_TEST_AUTHOR_PROMPT,
            user_prompt=user_prompt,
            tools=readonly_tools,
            tool_executor=tool_executor,
            max_rounds=max_rounds,
            wall_timeout_sec=wall_timeout_sec,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return TestAuthorResult(
            script_path="",
            summary=f"error: {exc}",
            telemetry=_snapshot_session_telemetry(sid, time.monotonic() - t0),
        )
    m = re.search(r"SUITE_READY\s*:\s*(\S+)", rep)
    script_path = m.group(1).strip().strip("`") if m else "/tmp/v3_harvest_suite/run_tests.py"
    return TestAuthorResult(
        script_path=script_path,
        summary=rep,
        telemetry=_snapshot_session_telemetry(sid, time.monotonic() - t0),
    )


def parse_harvest_suite_score(output: str) -> tuple[int, int]:
    """Parse `HARVEST_SCORE: {"passed": X, "total": Y}` (or fallback `[PASS]`/`[FAIL]` counts)."""
    matches = re.findall(r"HARVEST_SCORE\s*:\s*(\{[^\n]+\})", output or "")
    if matches:
        try:
            obj = json.loads(matches[-1])
            return int(obj.get("passed") or 0), int(obj.get("total") or 0)
        except Exception:
            pass
    p_cnt = len(re.findall(r"\[PASS\]", output or ""))
    f_cnt = len(re.findall(r"\[FAIL\]", output or ""))
    return p_cnt, p_cnt + f_cnt


SWITCH_CANDIDATE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "switch_candidate",
        "description": (
            "Restore the container workspace to Candidate 1 (`cand_1`) or Candidate 2 (`cand_2`) so you can run "
            "the exact same discriminating verification scripts against BOTH candidates head-to-head. "
            "Never modifies `/tmp/v3_duel/`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "candidate": {"type": "string", "enum": ["cand_1", "cand_2"]},
            },
            "required": ["candidate"],
        },
    },
}


_DISAGREEMENT_ADJUDICATOR_PROMPT = (
    "You are a Blind Differential Adjudicator choosing the BETTER of two independent candidate solutions (`cand_1` vs `cand_2`).\n"
    "You have `switch_candidate(candidate='cand_1'|'cand_2')` plus read/shell tools (write temporary test scripts ONLY in `/tmp/v3_duel/`).\n"
    "Rules:\n"
    "1. NEVER modify workspace files directly (the harness restores your chosen candidate cleanly afterward).\n"
    "2. Focus IMMEDIATELY on the concrete points where `cand_1` and `cand_2` DISAGREE (shown in the diff below) — "
    "those disagreements spotlight the exact decisions where one candidate succeeded and the other slipped!\n"
    "3. Write 1 concise discriminating Python/shell verification script in `/tmp/v3_duel/discriminate.py` grounded strictly "
    "in the original task prompt and raw workspace data/config files.\n"
    "4. Run `/tmp/v3_duel/discriminate.py` against BOTH `cand_1` (after `switch_candidate('cand_1')`) AND `cand_2` "
    "(after `switch_candidate('cand_2')`) and compare the real observed results!\n"
    "5. Do NOT pick based on code style or length — pick strictly based on which candidate satisfies MORE explicit "
    "task requirements and invariants on real execution.\n"
    "6. End your final message with EXACTLY ONE line:\n"
    "   `WINNER: CAND_1`  OR  `WINNER: CAND_2`\n"
    "   followed by a crisp summary of the discriminating test results on both candidates."
)


async def run_disagreement_adjudicator(
    *,
    proxy_port: int,
    model_key: str,
    instruction: str,
    diff_summary: str,
    differing_files: list[dict[str, Any]],
    extra_scores_note: str,
    readonly_tools: list[dict[str, Any]],
    tool_executor: ToolExecutor,
    reasoning_effort: str = "xhigh",
    max_rounds: int = 80,
    wall_timeout_sec: float = 1800.0,
    diff_truncated: bool = False,
) -> AdjudicatorResult:
    """Differentially test `cand_1` vs `cand_2` on their points of disagreement and pick winner."""
    t0 = time.monotonic()
    sid, compact_budget = _init_sub_session(
        model_key,
        prefix="tb_duel",
        reasoning_effort=reasoning_effort,
        max_tokens=65536,
        temperature=0.1,
        top_p=0.85,
    )
    files_txt = "\n".join(
        f"- {d['path']} (cand_1={d.get('cand_1')}, cand_2={d.get('cand_2')})"
        for d in differing_files[:80]
    )
    if len(differing_files) > 80:
        files_txt += f"\n... (+{len(differing_files) - 80} more differing files)"
    extra_block = f"\n=== PRIOR MECHANICAL SUITE SCORES ===\n{extra_scores_note}\n" if extra_scores_note else ""
    was_truncated = bool(diff_truncated) or (len(diff_summary) > 36000)
    trunc_banner = (
        "\n[DIFF TRUNCATED — some hunks or large files were omitted from this summary. "
        "Use `read_file` on any differing files after `switch_candidate` to inspect the full differences.]\n"
        if was_truncated
        else ""
    )
    user_prompt = (
        f"=== ORIGINAL TASK INSTRUCTION ===\n{instruction}\n"
        f"{extra_block}"
        f"\n=== FILES WHERE cand_1 AND cand_2 DIFFER ({len(differing_files)}) ===\n{files_txt}\n"
        f"\n=== SIDE-BY-SIDE DIFF (cand_1 vs cand_2) ===\n{diff_summary[:36000]}\n"
        f"{trunc_banner}"
        "\nUse `switch_candidate` + `/tmp/v3_duel/` to test BOTH candidates on their disagreements and declare `WINNER: CAND_1` or `WINNER: CAND_2`."
    )
    adjudicator_tools = [*readonly_tools, SWITCH_CANDIDATE_TOOL]
    try:
        rep, _ = await _run_sub_tool_loop(
            proxy_port=proxy_port,
            sid=sid,
            model_key=model_key,
            reasoning_effort=reasoning_effort,
            compact_budget=compact_budget,
            system_prompt=_DISAGREEMENT_ADJUDICATOR_PROMPT,
            user_prompt=user_prompt,
            tools=adjudicator_tools,
            tool_executor=tool_executor,
            max_rounds=max_rounds,
            wall_timeout_sec=wall_timeout_sec,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return AdjudicatorResult(
            winner="cand_1",
            rationale=f"adjudicator_error: {exc}",
            verdict_explicit=False,
            telemetry=_snapshot_session_telemetry(sid, time.monotonic() - t0),
        )
    winner = "cand_1"
    m = re.search(r"WINNER\s*:\s*(CAND_1|CAND_2)\b", rep, re.IGNORECASE)
    verdict_explicit = bool(m)
    if m:
        winner = m.group(1).lower()
    return AdjudicatorResult(
        winner=winner,
        rationale=rep,
        verdict_explicit=verdict_explicit,
        telemetry=_snapshot_session_telemetry(sid, time.monotonic() - t0),
    )
