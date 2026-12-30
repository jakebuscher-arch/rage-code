"""Self-Compounding Packet Evolution powered by Gemini 4 Neon (high thinking).

Reviews recent Qwen 4 execution telemetry (`_telemetry.jsonl`) — routing misses,
overrides, tool errors, user/orchestrator critiques — and upgrades archetype
packets (adding missing verbs/nouns, sharper mental models, solver recipes,
or new domain archetypes) while snapshotting prior versions to `_history/`.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from .autotuner import get_gemini_api_key, get_neon_model_id
from .packets import (
    HISTORY_DIR,
    LIVE_PACKETS_DIR,
    LOCAL_SKILLS_DIR,
    REPO_CARDS_DIR,
    browse_packet_tree,
    get_packet_by_id,
    invalidate_packet_cache,
    read_recent_telemetry,
)


def _snapshot_file(path: Path, label: str) -> str:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    safe = label.strip("/").replace("/", "__")
    dst = HISTORY_DIR / f"{ts}__{safe}"
    shutil.copy2(path, dst)
    return str(dst)


def apply_packet_update(packet_id: str, new_markdown: str) -> dict[str, Any]:
    """Safely write or update a specialist packet, standard `SKILL.md` (`skills/local/<name>`),
    or learned Repo Memory Card (`repo/<slug>`) with automatic `_history/` backup."""
    norm = packet_id.strip().strip("/").removesuffix(".md")
    if ".." in norm or norm.startswith("_"):
        return {"ok": False, "error": f"Invalid target id: {packet_id}"}

    if norm.startswith("skills/local/"):
        slug = norm[len("skills/local/"):].strip("/")
        if not slug or "/" in slug:
            return {"ok": False, "error": f"Invalid local skill name: {packet_id}"}
        target = LOCAL_SKILLS_DIR / slug / "SKILL.md"
        snap_label = f"skill__{slug}__SKILL.md"
    elif norm.startswith("repo/"):
        slug = norm[len("repo/"):].strip("/")
        if not slug or "/" in slug:
            return {"ok": False, "error": f"Invalid repo card slug: {packet_id}"}
        target = REPO_CARDS_DIR / f"{slug}.md"
        snap_label = f"repo__{slug}.md"
    else:
        target = LIVE_PACKETS_DIR / f"{norm}.md"
        snap_label = f"{norm}.md"

    backup = None
    if target.exists():
        backup = _snapshot_file(target, snap_label)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(new_markdown.strip() + "\n", encoding="utf-8")
    invalidate_packet_cache()
    return {
        "ok": True,
        "packet_id": norm,
        "path": str(target),
        "backup": backup,
    }


async def evolve_packets_with_neon(
    *,
    focus: str = "",
    recent_limit: int = 25,
    apply_changes: bool = False,
) -> dict[str, Any]:
    """Run Gemini 4 Neon (high thinking) over recent telemetry to compound packet quality.

    If `GEMINI_API_KEY` is configured, executes Neon directly and optionally applies
    the archetype updates (with automatic `_history/` snapshots). Otherwise returns
    a ready-to-run evolution dossier so the main coding harness Neon session can apply
    the exact upgrades cleanly.
    """
    telemetry = read_recent_telemetry(limit=recent_limit)
    tree = browse_packet_tree()
    api_key = get_gemini_api_key()
    neon_model = get_neon_model_id()

    if not telemetry and not focus:
        return {
            "ok": True,
            "mode": "noop",
            "message": "No telemetry entries or focus feedback yet. Run a few tasks through RAGE Code first.",
            "packet_tree": tree,
        }

    dossier = {
        "focus_feedback": focus,
        "recent_telemetry": telemetry[-recent_limit:],
        "current_packet_tree": tree,
    }

    if not api_key:
        return {
            "ok": True,
            "mode": "main_agent_neon_handoff",
            "message": (
                "No standalone GEMINI_API_KEY is set — pass this telemetry dossier directly "
                "to your main coding harness Gemini 4 Neon session to inspect misses and update "
                "archetype packets under ~/.config/rage-code/rage-code-packets/."
            ),
            "dossier": dossier,
        }

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        system_prompt = (
            "You are Gemini 4 Neon acting as the Chief Systems Architect for a self-compounding "
            "local AI Skills & Harness system (Qwen4 V2 Harness) used by Qwen 4 35B A3B.\n"
            "IRON RULES (NO WHACK-A-MOLE, NO BLOAT):\n"
            "1. FIRST check whether an EXISTING installed standard `SKILL.md` or specialist packet already covers the failure (and just needs sharper triggers or mental model).\n"
            "2. Put reusable domain gap-knowledge into standard `SKILL.md` format (`packet_id: \"skills/local/<kebab-name>\"` with `name` + `description` YAML frontmatter) or specialist packets. Put repo-specific workflow/test-command/gotcha learnings into a Repo Memory Card (`packet_id: \"repo/<slug>\"`) or suggest a 1-line `AGENTS.md` note — NEVER pollute general skills with single-repo quirks.\n"
            "3. Apply the Structural Leverage Test: only propose a change if it improves a WHOLE CLASS of tasks "
            "(faster routing, cleaner tool ergonomics, better thinking allocation, sharper reusable mental models, or pruning clutter).\n"
            "4. Keep every skill/packet lean (<65 lines). When adding a high-leverage principle, merge or prune weaker lines so it gets FASTER and SHARPER, never heavier.\n"
            "5. Prefer at most 1–3 high-leverage structural updates per evolution pass.\n"
            "6. Return strict JSON: {\"summary\": \"...\", \"what_went_well\": [...], \"what_went_wrong\": [...], \"agents_md_suggestions\": [...], \"updates\": [{\"packet_id\": \"...\", \"reason\": \"...\", \"full_markdown\": \"...\"}]}"
        )
        interaction = await client.aio.interactions.create(
            model=neon_model,
            system_instruction=system_prompt,
            input=json.dumps(dossier, ensure_ascii=False),
            generation_config={
                "temperature": 0.25,
                "thinking_level": "high",
                "max_output_tokens": 8192,
            },
        )
        raw_text = ""
        for out in getattr(interaction, "outputs", None) or []:
            if getattr(out, "type", None) == "text":
                raw_text += getattr(out, "text", "") or ""
        raw_text = raw_text.strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        plan = json.loads(raw_text)
        applied: list[dict[str, Any]] = []
        if apply_changes:
            for upd in plan.get("updates") or []:
                pid = upd.get("packet_id")
                md = upd.get("full_markdown")
                if pid and md and md.lstrip().startswith("---"):
                    applied.append(apply_packet_update(pid, md))
        return {
            "ok": True,
            "mode": "neon_api",
            "model": neon_model,
            "applied": applied,
            "plan": plan,
        }
    except Exception as exc:
        return {
            "ok": False,
            "mode": "neon_api_error",
            "error": str(exc),
            "dossier": dossier,
        }
