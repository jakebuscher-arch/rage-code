"""Optional standalone terminal CLI (`rage-local-model`) backed by RAGE Code."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from .harness import LocalQwenOrchestrator
from .lmstudio import DEFAULT_MODEL_KEY, list_models


async def _run_cli(args: argparse.Namespace) -> None:
    if args.list_models:
        models = await list_models()
        for m in models:
            status = "LOADED" if m.loaded else "idle"
            print(f"{m.model_key:32s}  {m.size_gb:5.1f} GB  [{status}]")
        return

    orch = LocalQwenOrchestrator()
    session = orch.create_session(
        model_key=args.model,
        auto_tuned=not args.no_auto_tune,
        workspace=args.workspace or os.getcwd(),
        policy_mode=args.policy,
    )

    queue = orch.subscribe()

    async def printer() -> None:
        in_thought = False
        while True:
            ev = await queue.get()
            et = ev.get("type")
            if et == "autotune_ready":
                p = ev["profile"]
                print(
                    f"\n[Auto-Tuned · {p['tuner_source']}] "
                    f"temp={p['temperature']} top_p={p['top_p']} top_k={p['top_k']} "
                    f"min_p={p['min_p']} think={p['thinking_level']} ctx={p['context_length']}",
                    file=sys.stderr,
                )
            elif et == "thought_delta":
                if not in_thought:
                    print("\n--- Thinking ---", file=sys.stderr)
                    in_thought = True
                print(ev["delta"], end="", flush=True, file=sys.stderr)
            elif et == "tool_call":
                if in_thought:
                    print("\n----------------", file=sys.stderr)
                    in_thought = False
                t = ev["tool"]
                print(f"\n[Tool] {t['name']}({t['args']})", file=sys.stderr)
            elif et == "text_delta":
                if in_thought:
                    print("\n----------------\n", file=sys.stderr)
                    in_thought = False
                print(ev["delta"], end="", flush=True)
            elif et == "turn_complete":
                tel = (ev.get("message") or {}).get("telemetry") or {}
                tps = tel.get("tokens_per_sec")
                comp = tel.get("completion_tokens")
                elapsed = tel.get("elapsed_sec")
                if tps:
                    extra = f" · {comp} tokens" if comp else ""
                    dur = f" · {elapsed}s" if elapsed else ""
                    print(f"\n\n⚡ {tps} tok/s{extra}{dur}")
                else:
                    print()
            elif et == "turn_error":
                print()

    printer_task = asyncio.create_task(printer())
    try:
        if args.prompt:
            await orch.run_turn(session.session_id, args.prompt)
            return

        print(
            f"RAGE Code CLI · model={session.model_key} "
            f"({'Auto-Tuned' if session.auto_tuned else 'Manual'}) · workspace={session.workspace}"
        )
        print("Type 'exit' or Ctrl+D to quit.\n")
        while True:
            try:
                user_input = await asyncio.to_thread(input, "You> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "/exit", "/quit"}:
                break
            await orch.run_turn(session.session_id, user_input)
            print()
    finally:
        printer_task.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rage-local-model",
        description="Run local Qwen models inside RAGE Code.",
    )
    parser.add_argument("prompt", nargs="?", help="One-shot prompt (omit for interactive loop).")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL_KEY, help="LM Studio model key.")
    parser.add_argument("-w", "--workspace", default=None, help="Workspace directory path.")
    parser.add_argument(
        "--policy",
        choices=["sandboxed", "autonomous", "readonly"],
        default="sandboxed",
        help="Tool execution safety policy.",
    )
    parser.add_argument("--no-auto-tune", action="store_true", help="Disable Auto-Tuned mode.")
    parser.add_argument("--list-models", action="store_true", help="List local LM Studio models.")
    args = parser.parse_args()
    asyncio.run(_run_cli(args))


if __name__ == "__main__":
    main()
