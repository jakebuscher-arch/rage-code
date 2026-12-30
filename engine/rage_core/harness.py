"""Lean V3 Harness Orchestrator for RAGE Code & OpenRouter Cloud Workers.

Manages multi-turn sessions across:
- Local LM Studio models (Qwen 4 35B A3B primary, Qwen 3.8 27B fallback) with
  Two-Tier Memory Pre-Flight, Sticky Loading, and Auto-Tuning.
- OpenRouter cloud workers with smart task-based routing (`openrouter:auto` ->
  Muse Ember 1.1 for coding, terminal & PDF/Office docs;
  DeepSeek V4.1 Flash 1214 for browser QA & code review).
- Real-time SSE event broadcasting for the coding harness Side Pane & MCP delegation.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .autotuner import TuningProfile, compute_auto_tune, get_gemini_api_key, get_openrouter_api_key
from .lmstudio import (
    DEFAULT_MODEL_KEY,
    MULTITASKING_FALLBACK_MODEL,
    get_loaded_models,
    load_model,
    resolve_sticky_model,
)
from .memory_manager import (
    check_model_estimate,
    run_tier1_auto_clean,
    scan_memory_candidates,
)
from .orchestrator_mode import build_orchestrator_plan, review_worker_output
from .packet_evolution import evolve_packets_with_neon
from .packets import record_telemetry, resolve_repo_card_from_prompt, route_packets
from .proxy import (
    get_model_profile,
    get_session_proxy_state,
    is_openrouter_model,
    reset_turn_stats,
    resolve_cloud_model,
    set_session_profile,
)
from .v2_fast_runner import normalize_domain_mode, normalize_policy_mode, run_v2_fast_turn

# Ensure local WebSocket/HTTP connections to 127.0.0.1 bypass any ambient HTTP_PROXY
for _no_proxy_var in ("NO_PROXY", "no_proxy"):
    _cur = os.environ.get(_no_proxy_var, "")
    _parts = [p.strip() for p in _cur.split(",") if p.strip()]
    for _host in ("127.0.0.1", "localhost"):
        if _host not in _parts:
            _parts.append(_host)
    os.environ[_no_proxy_var] = ",".join(_parts)

PolicyMode = Literal["readonly", "qa_readonly", "workspace_write", "autonomous", "sandboxed"]

SESSIONS_DIR = Path.home() / ".gemini" / "rage-code" / "rage-code-sessions"
APP_DATA_DIR = Path.home() / ".gemini" / "rage-code" / "rage-code-appdata"


@dataclass
class SessionRecord:
    session_id: str
    title: str
    model_key: str
    auto_tuned: bool
    workspace: str
    policy_mode: PolicyMode = "workspace_write"
    domain_mode: str = "software"
    v2_harness: bool = True
    training_mode: bool = True
    reasoning_effort: str = "high"
    orchestrator_mode: bool = False
    orchestrator_id: str = "muse-ember-1.1"
    source: Literal["ui", "delegated"] = "ui"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    conversation_id: str | None = None
    active_profile: TuningProfile = field(default_factory=TuningProfile)
    messages: list[dict[str, Any]] = field(default_factory=list)
    running: bool = False
    live_state: dict[str, Any] | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _task: asyncio.Task[dict[str, Any]] | None = field(default=None, repr=False)

    def to_summary(self) -> dict[str, Any]:
        proxy_state = get_session_proxy_state(self.session_id)
        return {
            "session_id": self.session_id,
            "title": self.title,
            "model_key": self.model_key,
            "auto_tuned": self.auto_tuned,
            "v2_harness": True,
            "training_mode": self.training_mode,
            "reasoning_effort": self.reasoning_effort,
            "orchestrator_mode": self.orchestrator_mode,
            "orchestrator_id": self.orchestrator_id,
            "workspace": self.workspace,
            "policy_mode": normalize_policy_mode(self.policy_mode),
            "domain_mode": normalize_domain_mode(self.domain_mode),
            "source": self.source,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "conversation_id": self.conversation_id,
            "active_profile": self.active_profile.model_dump(),
            "message_count": len(self.messages),
            "running": self.running,
            "telemetry": proxy_state.turn_telemetry_dict(),
        }

    def to_detail(self) -> dict[str, Any]:
        data = self.to_summary()
        data["messages"] = self.messages
        data["live_state"] = self.live_state
        return data


class LocalQwenOrchestrator:
    """Manages V3 harness sessions and live Side Pane SSE event streams."""

    def __init__(self) -> None:
        self.sessions: dict[str, SessionRecord] = {}
        self.subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self.server_port: int | None = None
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        APP_DATA_DIR.mkdir(parents=True, exist_ok=True)

    def set_server_port(self, port: int) -> None:
        self.server_port = port

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=500)
        self.subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self.subscribers.discard(q)

    def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        event = {"type": event_type, "ts": time.time(), **payload}
        for q in list(self.subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass

    def create_session(
        self,
        *,
        model_key: str = DEFAULT_MODEL_KEY,
        auto_tuned: bool = True,
        v2_harness: bool = True,
        training_mode: bool = True,
        reasoning_effort: str = "high",
        orchestrator_mode: bool = False,
        orchestrator_id: str = "muse-ember-1.1",
        workspace: str | None = None,
        policy_mode: PolicyMode = "workspace_write",
        domain_mode: str = "software",
        title: str | None = None,
        source: Literal["ui", "delegated"] = "ui",
        profile: TuningProfile | None = None,
    ) -> SessionRecord:
        sid = uuid.uuid4().hex[:12]
        ws = str(Path(workspace or os.getcwd()).expanduser().resolve())
        norm_policy = normalize_policy_mode(policy_mode)
        rec = SessionRecord(
            session_id=sid,
            title=title or ("Delegated Task" if source == "delegated" else "New Local Chat"),
            model_key=model_key,
            auto_tuned=auto_tuned,
            v2_harness=True,
            training_mode=training_mode,
            reasoning_effort=reasoning_effort or "high",
            orchestrator_mode=orchestrator_mode,
            orchestrator_id=orchestrator_id,
            workspace=ws,
            policy_mode=norm_policy,  # type: ignore[arg-type]
            domain_mode=normalize_domain_mode(domain_mode),
            source=source,
            active_profile=profile or TuningProfile(),
        )
        self.sessions[sid] = rec
        set_session_profile(sid, rec.active_profile, workspace=ws)
        self.emit("session_created", {"session": rec.to_summary()})
        return rec

    def get_session(self, session_id: str) -> SessionRecord:
        if session_id not in self.sessions:
            raise KeyError(f"Unknown session: {session_id}")
        return self.sessions[session_id]

    def list_sessions(self) -> list[dict[str, Any]]:
        ordered = sorted(
            self.sessions.values(), key=lambda s: s.updated_at, reverse=True
        )
        return [s.to_summary() for s in ordered]

    def start_turn_background(
        self,
        session_id: str,
        prompt: str,
        *,
        model_key: str | None = None,
        auto_tuned: bool | None = None,
        v2_harness: bool | None = None,
        training_mode: bool | None = None,
        reasoning_effort: str | None = None,
        orchestrator_mode: bool | None = None,
        orchestrator_id: str | None = None,
        workspace: str | None = None,
        policy_mode: PolicyMode | None = None,
        domain_mode: str | None = None,
        explicit_profile: dict[str, Any] | None = None,
        tool_policies: dict[str, str] | None = None,
    ) -> asyncio.Task[dict[str, Any]]:
        """Launch a turn as a background task that runs until completion."""
        session = self.get_session(session_id)
        task = asyncio.create_task(
            self.run_turn(
                session_id,
                prompt,
                model_key=model_key,
                auto_tuned=auto_tuned,
                v2_harness=v2_harness,
                training_mode=training_mode,
                reasoning_effort=reasoning_effort,
                orchestrator_mode=orchestrator_mode,
                orchestrator_id=orchestrator_id,
                workspace=workspace,
                policy_mode=policy_mode,
                domain_mode=domain_mode,
                explicit_profile=explicit_profile,
                tool_policies=tool_policies,
            )
        )
        session._task = task
        return task

    async def wait_for_session(
        self, session_id: str, wait_seconds: float = 120.0
    ) -> dict[str, Any]:
        """Wait up to `wait_seconds` for an active session WITHOUT cancelling it if still working."""
        session = self.get_session(session_id)
        task = session._task
        if task and not task.done() and wait_seconds > 0:
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=wait_seconds)
            except asyncio.TimeoutError:
                pass
        latest_msg = session.messages[-1] if session.messages else None
        if session.running:
            return {
                "status": "running",
                "session_id": session.session_id,
                "model_key": session.model_key,
                "orchestrator_mode": session.orchestrator_mode,
                "orchestrator_id": session.orchestrator_id,
                "live_state": session.live_state,
                "message": (
                    "Worker is still actively working (not interrupted). "
                    "Call local_qwen_get_session(session_id, wait_seconds=120) to keep waiting."
                ),
            }
        return {
            "status": "completed" if not (latest_msg and latest_msg.get("error")) else "error",
            "session_id": session.session_id,
            "conversation_id": session.conversation_id,
            "model_key": (latest_msg or {}).get("model_key") or session.model_key,
            "cloud_route_reason": (latest_msg or {}).get("cloud_route_reason"),
            "orchestrator_mode": session.orchestrator_mode,
            "orchestrator_id": session.orchestrator_id,
            "profile": (latest_msg or {}).get("profile") or session.active_profile.model_dump(),
            "orchestrator_plan": (latest_msg or {}).get("orchestrator_plan"),
            "orchestrator_review": (latest_msg or {}).get("orchestrator_review"),
            "content": (latest_msg or {}).get("content", ""),
            "thoughts": (latest_msg or {}).get("thoughts", ""),
            "tool_calls": (latest_msg or {}).get("tool_calls", []),
            "verification_receipt": (latest_msg or {}).get("verification_receipt"),
            "telemetry": (latest_msg or {}).get("telemetry", {}),
            "error": bool((latest_msg or {}).get("error", False)),
            "guardrail_blocked": bool((latest_msg or {}).get("guardrail_blocked", False)),
            "needs_memory_approval": bool((latest_msg or {}).get("needs_memory_approval", False)),
            "memory_preflight": (latest_msg or {}).get("memory_preflight"),
            "hint": (latest_msg or {}).get("hint"),
        }

    async def cancel_session(self, session_id: str) -> dict[str, Any]:
        """Explicitly cancel a running session ONLY when the user asks to stop it."""
        session = self.get_session(session_id)
        if session._task and not session._task.done():
            session._task.cancel()
            try:
                await session._task
            except (asyncio.CancelledError, Exception):
                pass
            return {"ok": True, "cancelled": True, "session_id": session_id}
        return {"ok": True, "cancelled": False, "session_id": session_id}

    async def run_turn(
        self,
        session_id: str,
        prompt: str,
        *,
        model_key: str | None = None,
        auto_tuned: bool | None = None,
        v2_harness: bool | None = None,
        training_mode: bool | None = None,
        reasoning_effort: str | None = None,
        orchestrator_mode: bool | None = None,
        orchestrator_id: str | None = None,
        workspace: str | None = None,
        policy_mode: PolicyMode | None = None,
        domain_mode: str | None = None,
        explicit_profile: dict[str, Any] | None = None,
        tool_policies: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Run one full V3 Harness turn on a local Qwen or OpenRouter cloud model."""
        session = self.get_session(session_id)

        async with session._lock:
            if model_key:
                session.model_key = model_key
            if auto_tuned is not None:
                session.auto_tuned = auto_tuned
            if training_mode is not None:
                session.training_mode = training_mode
            if reasoning_effort:
                session.reasoning_effort = reasoning_effort
            if orchestrator_mode is not None:
                session.orchestrator_mode = orchestrator_mode
            if orchestrator_id:
                session.orchestrator_id = orchestrator_id
            if workspace:
                session.workspace = str(Path(workspace).expanduser().resolve())
            if policy_mode:
                session.policy_mode = normalize_policy_mode(policy_mode)  # type: ignore[assignment]
            else:
                session.policy_mode = normalize_policy_mode(session.policy_mode)  # type: ignore[assignment]
            if domain_mode:
                session.domain_mode = normalize_domain_mode(domain_mode)
            else:
                session.domain_mode = normalize_domain_mode(session.domain_mode)

            if not session.messages:
                short = prompt.strip().splitlines()[0][:52]
                session.title = short + ("…" if len(prompt.strip()) > 52 else "")

            session.running = True
            session.updated_at = time.time()
            reset_turn_stats(session_id)
            turn_t0 = time.perf_counter()

            session.live_state = {
                "stageText": "Routing & Auto-Tuning…",
                "thoughts": "",
                "content": "",
                "tool_calls": [],
                "profile": None,
                "model_key": session.model_key,
                "auto_tuned": session.auto_tuned,
            }

            user_msg = {
                "id": uuid.uuid4().hex[:10],
                "role": "user",
                "content": prompt,
                "ts": time.time(),
            }
            session.messages.append(user_msg)
            self.emit(
                "turn_start",
                {
                    "session_id": session_id,
                    "session": session.to_summary(),
                    "message": user_msg,
                },
            )

            try:
                # Auto-bind known Repo Memory Card workspace if the prompt names a known project
                if not workspace:
                    resolved_repo = resolve_repo_card_from_prompt(prompt)
                    if resolved_repo:
                        session.workspace = resolved_repo[0]

                # Step 1: Deterministic Packet Pre-Router (<2 ms) + Smart Cloud Model Router
                packet_route = route_packets(prompt, workspace=session.workspace, top_k=3)
                eff_model_key, cloud_route_reason = resolve_cloud_model(
                    session.model_key,
                    prompt,
                    packet_route=packet_route,
                    policy_mode=str(session.policy_mode),
                )
                is_or_model = is_openrouter_model(eff_model_key)

                if not is_or_model:
                    resolved_local, _already_loaded = await resolve_sticky_model(eff_model_key)
                    if resolved_local != eff_model_key:
                        eff_model_key = resolved_local
                        session.model_key = resolved_local

                session.live_state["model_key"] = eff_model_key
                session.live_state["cloud_route_reason"] = cloud_route_reason

                orchestrator_plan = None
                worker_prompt = prompt

                if session.orchestrator_mode and not explicit_profile:
                    session.live_state["stageText"] = (
                        f"Orchestrator ({session.orchestrator_id}) scoping & Auto-Tuning…"
                    )
                    self.emit(
                        "status",
                        {
                            "session_id": session_id,
                            "stage": "orchestrator_plan",
                            "detail": session.live_state["stageText"],
                        },
                    )
                    orchestrator_plan = await build_orchestrator_plan(
                        user_prompt=prompt,
                        workspace_path=session.workspace,
                        worker_model_key=eff_model_key,
                        orchestrator_id=session.orchestrator_id,
                    )
                    profile = orchestrator_plan.tuning_profile
                    worker_prompt = orchestrator_plan.scoped_brief
                    session.active_profile = profile
                    session.live_state["orchestrator_plan"] = orchestrator_plan.model_dump()
                elif session.auto_tuned or explicit_profile:
                    session.live_state["stageText"] = "Auto-Tuning for project & task…"
                    self.emit(
                        "status",
                        {
                            "session_id": session_id,
                            "stage": "autotune",
                            "detail": "Auto-Tuning for project & task…",
                        },
                    )
                    profile = await compute_auto_tune(
                        prompt=prompt,
                        workspace_path=session.workspace,
                        model_key=eff_model_key,
                        explicit_profile=explicit_profile,
                    )
                    session.active_profile = profile
                else:
                    profile = session.active_profile

                if is_or_model:
                    mprof = get_model_profile(eff_model_key)
                    # Respect explicit reasoning_effort; otherwise default to the model profile's effort
                    chosen_eff = (
                        reasoning_effort
                        if reasoning_effort in ("off", "minimal", "low", "medium", "high", "xhigh", "max")
                        else (
                            session.reasoning_effort
                            if (session.model_key != "openrouter:auto" and session.reasoning_effort in ("off", "minimal", "low", "medium", "high", "xhigh", "max"))
                            else str(mprof.get("default_effort") or "high")
                        )
                    )
                    profile.thinking_level = chosen_eff  # type: ignore[assignment]
                    profile.context_length = 262144
                    profile.max_tokens = int(mprof.get("max_tokens") or 65536)
                    session.active_profile = profile

                set_session_profile(session_id, profile, workspace=session.workspace)
                session.live_state["profile"] = profile.model_dump()
                self.emit(
                    "autotune_ready",
                    {
                        "session_id": session_id,
                        "profile": profile.model_dump(),
                        "resolved_model_key": eff_model_key,
                        "cloud_route_reason": cloud_route_reason,
                    },
                )

                # Step 2: Model readiness (OpenRouter skips LM Studio completely)
                preflight: dict[str, Any] = {"auto_cleaned": [], "estimated_reclaimed_mb": 0.0}
                if is_or_model:
                    if not get_openrouter_api_key():
                        load_res: dict[str, Any] = {
                            "ok": False,
                            "error": "OpenRouter API key not found.",
                            "hint": "Paste your OpenRouter key into ~/.config/rage-code/config.json (openrouter_api_key) or ⚙ Tune.",
                        }
                    else:
                        load_res = {
                            "ok": True,
                            "already_loaded": True,
                            "model_key": eff_model_key,
                            "context_length": 1048576,
                        }
                else:
                    loaded_now = await get_loaded_models()
                    loaded_entry = loaded_now.get(eff_model_key)
                    loaded_ctx = int((loaded_entry or {}).get("contextLength") or 0)

                    if loaded_entry and loaded_ctx >= 16384 and (
                        loaded_ctx >= profile.context_length or profile.context_length <= 32768
                    ):
                        load_res = {
                            "ok": True,
                            "already_loaded": True,
                            "model_key": eff_model_key,
                            "context_length": loaded_ctx,
                        }
                    else:
                        session.live_state["stageText"] = "Freeing background memory…"
                        self.emit(
                            "status",
                            {
                                "session_id": session_id,
                                "stage": "memory_preflight",
                                "detail": "Freeing background memory…",
                            },
                        )
                        preflight = await run_tier1_auto_clean(eff_model_key)

                        session.live_state["stageText"] = (
                            f"Loading {eff_model_key} ({profile.context_length:,} ctx)…"
                        )
                        self.emit(
                            "status",
                            {
                                "session_id": session_id,
                                "stage": "loading_model",
                                "detail": session.live_state["stageText"],
                            },
                        )
                        load_res = await load_model(
                            eff_model_key,
                            context_length=profile.context_length,
                        )

                if not load_res.get("ok"):
                    err_msg = load_res.get("error", "Failed to load model.")
                    hint = load_res.get("hint")
                    guardrail_blocked = bool(load_res.get("guardrail_blocked"))
                    latest_scan = scan_memory_candidates()
                    estimate = (
                        await check_model_estimate(
                            eff_model_key, context_length=profile.context_length
                        )
                        if guardrail_blocked
                        else None
                    )
                    memory_preflight = {
                        "auto_cleaned": preflight.get("auto_cleaned", []),
                        "estimated_reclaimed_mb": preflight.get("estimated_reclaimed_mb", 0.0),
                        "memory": latest_scan["memory"],
                        "tier2_candidates": latest_scan["tier2_ask"],
                        "auto_quit_apps": latest_scan["auto_quit_apps"],
                        "estimate": estimate,
                        "retry_prompt": prompt,
                        "model_key": eff_model_key,
                        "fallback_model_key": MULTITASKING_FALLBACK_MODEL,
                        "context_length": profile.context_length,
                    }
                    assistant_msg = {
                        "id": uuid.uuid4().hex[:10],
                        "role": "assistant",
                        "content": f"**Could not load `{eff_model_key}`**\n\n{err_msg}"
                        + (f"\n\n**How to fix:** {hint}" if hint else ""),
                        "error": True,
                        "guardrail_blocked": guardrail_blocked,
                        "needs_memory_approval": guardrail_blocked
                        or "memory" in err_msg.lower()
                        or "resource" in err_msg.lower(),
                        "memory_preflight": memory_preflight,
                        "hint": hint,
                        "profile": profile.model_dump(),
                        "thoughts": "",
                        "tool_calls": [],
                        "ts": time.time(),
                    }
                    session.messages.append(assistant_msg)
                    self.emit(
                        "turn_error",
                        {
                            "session_id": session_id,
                            "error": err_msg,
                            "hint": hint,
                            "guardrail_blocked": guardrail_blocked,
                            "needs_memory_approval": assistant_msg["needs_memory_approval"],
                            "memory_preflight": memory_preflight,
                            "message": assistant_msg,
                        },
                    )
                    return assistant_msg

                actual_ctx = int(load_res.get("context_length") or profile.context_length)
                if actual_ctx < profile.context_length:
                    profile.context_length = actual_ctx
                    profile.compaction_threshold = max(8192, int(actual_ctx * 0.82))
                set_session_profile(
                    session_id,
                    profile,
                    loaded_context_length=actual_ctx,
                    workspace=session.workspace,
                )

                # Step 3: Execute inside the V3 Fast Runner
                if session.live_state is not None:
                    session.live_state["stageText"] = f"Generating with {eff_model_key}…"
                self.emit(
                    "status",
                    {
                        "session_id": session_id,
                        "stage": "running",
                        "detail": f"Generating with {eff_model_key}…",
                    },
                )

                assistant_id = uuid.uuid4().hex[:10]
                fast_res = await run_v2_fast_turn(
                    session_id=session_id,
                    model_key=eff_model_key,
                    prompt=(worker_prompt if session.orchestrator_mode else prompt),
                    prior_messages=session.messages[:-1],
                    packet_route=packet_route,
                    server_port=self.server_port,
                    emit=self.emit,
                    live_state=session.live_state,
                    assistant_id=assistant_id,
                    workspace=session.workspace,
                    policy_mode=str(session.policy_mode),
                    domain_mode=str(session.domain_mode),
                    tool_policies=tool_policies,
                    reasoning_effort=profile.thinking_level if is_or_model else None,
                )

                engine_mode = fast_res.get("engine_mode") or "v2_fast_path"
                was_truncated = bool(fast_res.get("truncated", False))
                final_thoughts = str(fast_res.get("thoughts") or "").strip()
                final_text = str(fast_res.get("content") or "").strip()
                tool_events: list[dict[str, Any]] = list(fast_res.get("tool_calls") or [])
                receipt = fast_res.get("verification_receipt")
                outcome = str(fast_res.get("outcome") or ("ok" if final_text else "empty"))

                for item in tool_events:
                    if item["status"] == "running":
                        item["status"] = "done"

                # Optional Orchestrator Review pass
                orchestrator_review = None
                if orchestrator_plan is not None:
                    if session.live_state is not None:
                        session.live_state["stageText"] = (
                            f"Orchestrator ({session.orchestrator_id}) reviewing worker result…"
                        )
                    orchestrator_review = await review_worker_output(
                        user_prompt=prompt,
                        plan=orchestrator_plan,
                        worker_content=final_text,
                        tool_calls=tool_events,
                        orchestrator_id=session.orchestrator_id,
                    )

                proxy_state = get_session_proxy_state(session_id)
                turn_tel = proxy_state.turn_telemetry_dict()
                turn_tel["wall_sec"] = round(time.perf_counter() - turn_t0, 2)

                # Record cumulative telemetry + outcome to `_telemetry.jsonl`
                loaded_pkts: list[str] = []
                browsed_tree = False
                used_solver = False
                used_search = False
                try:
                    for tc in tool_events:
                        tname = tc.get("name")
                        if tname == "load_packet":
                            pids = (tc.get("args") or {}).get("packet_ids") or []
                            loaded_pkts.extend([str(p) for p in (pids if isinstance(pids, list) else [pids])])
                        elif tname == "browse_packets":
                            browsed_tree = True
                        elif tname == "run_python":
                            used_solver = True
                        elif tname in ("web_search", "web_fetch", "stock_lookup", "browser_open", "browser_goto", "browser_act", "browser_snapshot"):
                            used_search = True
                    tool_errors = [
                        {"name": tc.get("name"), "result": str(tc.get("result") or "")[:240]}
                        for tc in tool_events
                        if tc.get("status") == "error"
                    ]
                    record_telemetry(
                        {
                            "session_id": session_id,
                            "model_key": eff_model_key,
                            "requested_model_key": session.model_key,
                            "resolved_model": turn_tel.get("resolved_model"),
                            "cloud_route_reason": cloud_route_reason,
                            "policy_mode": session.policy_mode,
                            "v2_harness": True,
                            "training_mode": session.training_mode,
                            "engine_mode": engine_mode,
                            "outcome": outcome,
                            "prompt_excerpt": prompt[:400],
                            "response_excerpt": final_text[:500],
                            "deterministic_top": [
                                {"id": m["id"], "score": m["score"], "confidence": m["confidence"]}
                                for m in (packet_route.get("top_matches") or [])
                            ],
                            "loaded_packet_cmds": loaded_pkts,
                            "browsed_or_searched_tree": browsed_tree,
                            "used_solver": used_solver,
                            "used_search_or_stock": used_search,
                            "rounds": turn_tel.get("rounds"),
                            "tool_count": len(tool_events),
                            "tool_errors": tool_errors,
                            "prompt_tokens": turn_tel.get("prompt_tokens"),
                            "cached_tokens": turn_tel.get("cached_tokens"),
                            "cache_hit_pct": turn_tel.get("cache_hit_pct"),
                            "completion_tokens": turn_tel.get("completion_tokens"),
                            "reasoning_tokens": turn_tel.get("reasoning_tokens"),
                            "tokens_per_sec": turn_tel.get("tokens_per_sec"),
                            "avg_ttft_sec": turn_tel.get("avg_ttft_sec"),
                            "elapsed_sec": turn_tel.get("elapsed_sec"),
                            "wall_sec": turn_tel.get("wall_sec"),
                            "cost_usd": turn_tel.get("cost_usd"),
                            "had_content": bool(final_text),
                            "receipt_warnings": (receipt or {}).get("warnings") or [],
                            "snapshot_ref": (receipt or {}).get("snapshot_ref"),
                            "oracle_rescue_triggered": bool(((receipt or {}).get("oracle_rescue") or {}).get("triggered")),
                            "oracle_rescue_winner": ((receipt or {}).get("oracle_rescue") or {}).get("peer") or "",
                            "oracle_rescue_passed": bool(((receipt or {}).get("oracle_rescue") or {}).get("passed")),
                        }
                    )
                except Exception:
                    pass

                # Optional inline Neon V3 Audit when Training Mode is active
                neon_v2_audit = None
                if session.training_mode and not is_or_model and get_gemini_api_key():
                    try:
                        if session.live_state is not None:
                            session.live_state["stageText"] = "Neon V3 Audit checking run…"
                        ev_res = await evolve_packets_with_neon(
                            focus=f"Audit latest V3 Harness run (session {session_id}): {prompt[:240]}",
                            recent_limit=3,
                            apply_changes=False,
                        )
                        if ev_res.get("ok") and ev_res.get("plan"):
                            neon_v2_audit = ev_res["plan"]
                    except Exception:
                        pass

                assistant_msg = {
                    "id": assistant_id,
                    "role": "assistant",
                    "content": final_text,
                    "thoughts": final_thoughts,
                    "tool_calls": tool_events,
                    "model_key": eff_model_key,
                    "requested_model_key": session.model_key,
                    "cloud_route_reason": cloud_route_reason,
                    "auto_tuned": session.auto_tuned,
                    "v2_harness": True,
                    "training_mode": session.training_mode,
                    "engine_mode": engine_mode,
                    "outcome": outcome,
                    "truncated": was_truncated,
                    "verification_receipt": receipt,
                    "routed_packets": [m["id"] for m in (packet_route.get("top_matches") or [])],
                    "v2_audit": {
                        "session_id": session_id,
                        "engine_mode": engine_mode,
                        "routed_packets": [m["id"] for m in (packet_route.get("top_matches") or [])],
                        "loaded_packets": loaded_pkts,
                        "used_solver": used_solver,
                        "used_search": used_search,
                        "tool_count": len(tool_events),
                        "neon_plan": neon_v2_audit,
                    }
                    if (session.training_mode and not is_or_model)
                    else None,
                    "orchestrator_mode": session.orchestrator_mode,
                    "orchestrator_id": session.orchestrator_id,
                    "orchestrator_plan": (
                        orchestrator_plan.model_dump() if orchestrator_plan else None
                    ),
                    "orchestrator_review": orchestrator_review,
                    "profile": profile.model_dump(),
                    "telemetry": turn_tel,
                    "ts": time.time(),
                }
                session.messages.append(assistant_msg)
                session.updated_at = time.time()
                self.emit(
                    "turn_complete",
                    {
                        "session_id": session_id,
                        "session": session.to_summary(),
                        "message": assistant_msg,
                    },
                )
                return assistant_msg

            except (Exception, asyncio.CancelledError) as exc:
                is_cancel = isinstance(exc, asyncio.CancelledError)
                err_text = "Cancelled / timed out" if is_cancel else f"{type(exc).__name__}: {exc}"
                try:
                    proxy_state = get_session_proxy_state(session_id)
                    turn_tel = proxy_state.turn_telemetry_dict()
                    turn_tel["wall_sec"] = round(time.perf_counter() - turn_t0, 2)
                    ls_tools = (session.live_state or {}).get("tool_calls") or []
                    record_telemetry(
                        {
                            "session_id": session_id,
                            "model_key": (session.live_state or {}).get("model_key") or session.model_key,
                            "requested_model_key": session.model_key,
                            "resolved_model": turn_tel.get("resolved_model"),
                            "cloud_route_reason": (session.live_state or {}).get("cloud_route_reason"),
                            "policy_mode": session.policy_mode,
                            "outcome": "cancelled" if is_cancel else "error",
                            "error_excerpt": err_text[:240],
                            "prompt_excerpt": prompt[:400],
                            "rounds": turn_tel.get("rounds"),
                            "tool_count": len(ls_tools),
                            "last_tool": (ls_tools[-1].get("name") if ls_tools else None),
                            "prompt_tokens": turn_tel.get("prompt_tokens"),
                            "cached_tokens": turn_tel.get("cached_tokens"),
                            "cache_hit_pct": turn_tel.get("cache_hit_pct"),
                            "completion_tokens": turn_tel.get("completion_tokens"),
                            "reasoning_tokens": turn_tel.get("reasoning_tokens"),
                            "tokens_per_sec": turn_tel.get("tokens_per_sec"),
                            "wall_sec": turn_tel.get("wall_sec"),
                            "cost_usd": turn_tel.get("cost_usd"),
                            "had_content": False,
                        }
                    )
                except Exception:
                    pass
                if is_cancel:
                    raise
                assistant_msg = {
                    "id": uuid.uuid4().hex[:10],
                    "role": "assistant",
                    "content": f"**Error during V3 harness execution**\n\n```\n{err_text}\n```",
                    "error": True,
                    "outcome": "error",
                    "thoughts": "",
                    "tool_calls": [],
                    "ts": time.time(),
                }
                session.messages.append(assistant_msg)
                self.emit(
                    "turn_error",
                    {
                        "session_id": session_id,
                        "error": err_text,
                        "message": assistant_msg,
                    },
                )
                return assistant_msg
            finally:
                session.running = False
                session.live_state = None
                session.updated_at = time.time()
