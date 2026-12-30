"""Orchestrator + Local Worker Engine for RAGE Code.

Pairs a chosen high-level Orchestrator (e.g. Gemini 4 Neon / Gemini 3.8 Pro /
Gemini 3.8 Flash, or Local Smart Planner) with a fast 50+ tok/s local Qwen 4
worker running inside the official Google coding harness harness:

1. Orchestrator inspects the workspace & user task, produces:
   - A surgical, scoped worker brief (exact target files/areas & acceptance checks)
   - An Auto-Tuned super-user TuningProfile tailored to the exact task
2. Local Qwen 4 35B A3B executes the brief inside the real coding harness harness
3. Optional Orchestrator review verifies the worker's output & catches false positives
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
from pydantic import BaseModel, Field

from .autotuner import (
    TuningProfile,
    compute_auto_tune,
    get_gemini_api_key,
    get_openrouter_api_key,
    inspect_workspace,
)
from .proxy import MUSE_EMBER_MODEL_KEY, OPENROUTER_BASE_URL, build_openrouter_payload

ORCHESTRATOR_OPTIONS = [
    {
        "id": "muse-ember-1.1",
        "label": "Muse Ember 1.1 (OpenRouter ZDR Locked)",
        "provider": "openrouter",
    },
    {
        "id": "gemini-4-neon",
        "label": "Gemini 4 Neon (Frontier + Fast)",
        "provider": "gemini",
    },
    {
        "id": "gemini-4-carbon",
        "label": "Gemini 4 Carbon (Deepest Reasoning)",
        "provider": "gemini",
    },
    {
        "id": "gemini-4-hydrogen",
        "label": "Gemini 4 Hydrogen (Fast Balanced)",
        "provider": "gemini",
    },
    {
        "id": "local-planner",
        "label": "Local Smart Planner (100% Offline)",
        "provider": "local",
    },
]


class OrchestratorPlan(BaseModel):
    scoped_brief: str = Field(
        description="Crisp, actionable worker prompt scoping exact files, goals, and verification checks for Local Qwen."
    )
    target_paths: list[str] = Field(
        default_factory=list,
        description="Key relative file paths or directories the local worker should focus on.",
    )
    acceptance_checks: list[str] = Field(
        default_factory=list,
        description="1-4 concrete checks to verify the worker's result.",
    )
    tuning_profile: TuningProfile = Field(
        description="Super-user Auto-Tuned sampling, thinking, and context parameters for the local worker."
    )
    orchestrator_notes: str = Field(
        default="",
        description="Brief 1-2 sentence explanation of the orchestration strategy.",
    )


async def _call_openrouter_chat(
    *,
    system_prompt: str,
    user_content: str,
    temperature: float = 0.25,
    max_tokens: int = 2048,
    json_mode: bool = False,
    reasoning_effort: str = "high",
) -> str | None:
    """Call Muse Ember 1.1 via OpenRouter using proxy.py's single-source-of-truth host & ZDR privacy lock."""
    or_key = get_openrouter_api_key()
    if not or_key:
        return None
    headers = {
        "Authorization": f"Bearer {or_key}",
        "HTTP-Referer": "https://rage-code.google",
        "X-Title": "RAGE Code V3 Orchestrator",
        "Content-Type": "application/json",
    }
    raw_body: dict[str, Any] = {
        "model": MUSE_EMBER_MODEL_KEY,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    if json_mode:
        raw_body["response_format"] = {"type": "json_object"}
    locked_body = build_openrouter_payload(raw_body, TuningProfile(temperature=temperature, max_tokens=max_tokens), False)

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0), trust_env=True) as client:
        for attempt in range(3):
            resp = await client.post(f"{OPENROUTER_BASE_URL}/chat/completions", headers=headers, json=locked_body)
            if resp.status_code in (429, 502, 503) and attempt < 2:
                await asyncio.sleep(2.0 * (2**attempt))
                continue
            if resp.status_code != 200:
                return None
            data = resp.json()
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            text = str(msg.get("content") or "").strip()
            return text or None
    return None


async def build_orchestrator_plan(
    *,
    user_prompt: str,
    workspace_path: str | None,
    worker_model_key: str,
    orchestrator_id: str = "muse-ember-1.1",
) -> OrchestratorPlan:
    """Have the selected Orchestrator scope the task AND Auto-Tune the local worker."""
    workspace_info = await asyncio.to_thread(inspect_workspace, workspace_path)
    api_key = get_gemini_api_key()
    or_key = get_openrouter_api_key()

    if orchestrator_id == "muse-ember-1.1" and or_key:
        try:
            sys_prompt = (
                "You are a senior staff software architect acting as the Orchestrator "
                "for a fast local Qwen 4 35B A3B coding worker running inside the V3 Harness.\n"
                "Inspect the workspace fingerprint and user request, then return ONLY valid JSON with keys:\n"
                "- `scoped_brief` (string): tight, surgical prompt for the local Qwen worker naming exact target files, goals, and verification steps.\n"
                "- `target_paths` (list of strings): key relative paths/directories.\n"
                "- `acceptance_checks` (list of 1-4 strings): concrete checks to verify the result.\n"
                "- `orchestrator_notes` (string): 1-2 sentence strategy summary.\n"
                "- `tuning_profile` (object): {temperature (0.3-0.7), top_p (0.9-0.95), top_k (20), min_p (0.05), repeat_penalty (1.04), "
                "thinking_level ('low'|'medium'|'high'|'xhigh'), context_length (32768-49152), compaction_threshold (26000-40000), "
                "task_category (string), rationale (string)}."
            )
            payload = json.dumps(
                {
                    "user_request": user_prompt[:3000],
                    "worker_model": worker_model_key,
                    "workspace": workspace_info,
                },
                indent=2,
            )
            raw_text = await _call_openrouter_chat(
                system_prompt=sys_prompt,
                user_content=payload,
                temperature=0.25,
                max_tokens=2048,
                json_mode=True,
                reasoning_effort="high",
            )
            if raw_text:
                # Strip markdown code fence if wrapped
                if raw_text.startswith("```"):
                    raw_text = raw_text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
                plan = OrchestratorPlan.model_validate_json(raw_text)
                plan.tuning_profile.tuner_source = "orchestrator-openrouter"
                plan.tuning_profile.tuner_model = "meta/muse-ember-1.1"
                return plan
            fallback_note = " (Muse Ember orchestrator returned empty response; using Local Smart Planner.)"
        except Exception as exc:
            fallback_note = f" (Muse Ember orchestrator fallback: {type(exc).__name__})"
    elif orchestrator_id not in ("local-planner", "muse-ember-1.1") and api_key:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            sys_prompt = (
                "You are a senior staff software architect acting as the Orchestrator "
                "for a fast local Qwen 4 35B A3B coding worker running inside the Google "
                "coding harness harness on a 48 GB Apple M5 Pro.\n"
                "Your job:\n"
                "1. Inspect the workspace fingerprint and the user's request.\n"
                "2. Write a tight, surgical `scoped_brief` for the local Qwen worker so it "
                "reads only the relevant files (avoiding giant monolithic dumps that waste context), "
                "keeps its internal reasoning crisp, and verifies every claim in code.\n"
                "3. Choose the ideal super-user `tuning_profile` for Qwen 4 (temperature 0.58-0.70, "
                "top_p 0.95, top_k 20, min_p 0.0, repeat_penalty 1.0, presence_penalty 0.5-0.8, "
                "thinking_level in ['off','minimal','low','medium','high','xhigh'] skewed slightly "
                "toward quality while keeping speed crisp, context_length 32768-49152, "
                "compaction_threshold ~82% of context_length).\n"
                "Return JSON matching the schema."
            )
            payload = json.dumps(
                {
                    "user_request": user_prompt[:3000],
                    "worker_model": worker_model_key,
                    "workspace": workspace_info,
                },
                indent=2,
            )
            interaction = await client.aio.interactions.create(
                model=orchestrator_id,
                input=payload,
                system_instruction=sys_prompt,
                generation_config={"temperature": 0.25},
                response_format=OrchestratorPlan.model_json_schema(),
                store=False,
            )
            raw_text = interaction.output_text
            if raw_text:
                plan = OrchestratorPlan.model_validate_json(raw_text)
                plan.tuning_profile.tuner_source = "orchestrator-gemini"
                plan.tuning_profile.tuner_model = orchestrator_id
                return plan
        except Exception as exc:
            # Graceful fallback to local planner if API call fails
            fallback_note = f" (Cloud orchestrator fallback: {type(exc).__name__})"
        else:
            fallback_note = ""
    else:
        fallback_note = (
            ""
            if orchestrator_id == "local-planner"
            else " (Add a Gemini API key in Tuning for cloud Orchestrator planning; using Local Smart Planner.)"
        )

    profile = await compute_auto_tune(
        prompt=user_prompt,
        workspace_path=workspace_path,
        model_key=worker_model_key,
    )
    profile.tuner_source = "orchestrator-local"
    profile.tuner_model = "local-planner"

    entries = workspace_info.get("top_entries") or []
    scope_hint = (
        f"\nWorkspace top-level layout: {', '.join(entries[:18])}." if entries else ""
    )
    scoped_brief = (
        f"Orchestrated Task:\n{user_prompt.strip()}\n{scope_hint}\n\n"
        "Execution Guidelines:\n"
        "- Inspect only the directly relevant files first (prefer targeted searches over reading giant files whole).\n"
        "- Verify every bug, edit, or conclusion directly in the code you read and cite exact file:line references.\n"
        "- Keep internal thinking concise and structured, then deliver a crisp, actionable answer."
    )
    return OrchestratorPlan(
        scoped_brief=scoped_brief,
        target_paths=entries[:6],
        acceptance_checks=[
            "Every claim cites exact file paths and line numbers read during this turn.",
            "Any proposed fix is minimal, scoped, and preserves existing behavior.",
        ],
        tuning_profile=profile,
        orchestrator_notes=(
            f"Scoped task for {worker_model_key} with {profile.thinking_level} thinking "
            f"and {profile.context_length:,} ctx.{fallback_note}"
        ),
    )


async def review_worker_output(
    *,
    user_prompt: str,
    plan: OrchestratorPlan,
    worker_content: str,
    tool_calls: list[dict[str, Any]],
    orchestrator_id: str = "muse-ember-1.1",
) -> str | None:
    """Optionally have the cloud Orchestrator sanity-check the local worker's result."""
    if orchestrator_id == "local-planner" or not worker_content.strip():
        return None
    tools_summary = [
        {"name": t.get("name"), "args": t.get("args"), "status": t.get("status")}
        for t in tool_calls[:15]
    ]
    review_prompt = json.dumps(
        {
            "original_request": user_prompt[:1500],
            "acceptance_checks": plan.acceptance_checks,
            "tools_used_by_worker": tools_summary,
            "worker_final_answer": worker_content[:5000],
        },
        indent=2,
    )
    review_sys = (
        "You are the Orchestrator reviewing a local Qwen 4 worker's output. "
        "In 2-4 concise bullet points, give a quick quality verdict (Pass / Needs Check), "
        "highlight any likely false positives or missed edge cases, and suggest the best next step."
    )

    if orchestrator_id == "muse-ember-1.1":
        if not get_openrouter_api_key():
            return None
        try:
            return await _call_openrouter_chat(
                system_prompt=review_sys,
                user_content=review_prompt,
                temperature=0.2,
                max_tokens=600,
                json_mode=False,
                reasoning_effort="high",
            )
        except Exception:
            return None

    api_key = get_gemini_api_key()
    if not api_key:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        interaction = await client.aio.interactions.create(
            model=orchestrator_id,
            input=review_prompt,
            system_instruction=review_sys,
            generation_config={"temperature": 0.2, "max_output_tokens": 350},
            store=False,
        )
        return (interaction.output_text or "").strip() or None
    except Exception:
        return None
