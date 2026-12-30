import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "engine"))

import rage_agent as A  # noqa: E402
import rage_cascade_local as C  # noqa: E402
import rage_switches as RS  # noqa: E402
from rage_core import local_tools as LT  # noqa: E402
from rage_core import proxy as P  # noqa: E402


def test_auto_profile_and_switches():
    assert RS.detect_profile("openrouter:meta/muse-ember-1.1") == "ember"
    assert RS.detect_profile("openrouter:deepseek/deepseek-v4.1-flash") == "deepseek"
    assert RS.detect_profile("openrouter:mistralai/mistral-5-nano") == "mistral"
    sw_e, _ = RS.effective_switches("openrouter:meta/muse-ember-1.1", {"auto_profile", "fail_note"})
    sw_d, _ = RS.effective_switches("openrouter:deepseek/deepseek-v4.1-flash", {"auto_profile", "fail_note"})
    assert {"smart_read", "cap_out", "edit_echo", "search_short"} <= sw_e
    assert "smart_read" in sw_d and "edit_echo" not in sw_d and "fail_note" not in sw_d


def test_loop_guard():
    chunk = "Wait, let me reconsider whether index i could be off by one when the buffer wraps around to zero or remains negative during rollover. "
    assert A._detect_repetition_loop(chunk * 10)
    normal = "".join(f"Step {i}: value {i * 17} hash {i * 9973 % 100003}\n" for i in range(900))
    assert not A._detect_repetition_loop(normal)


def test_proxy_zdr_and_private_lock(monkeypatch):
    monkeypatch.setenv("RAGE_PRIVATE_ONLY", "1")
    _, p_e = P.get_approved_openrouter_provider("openrouter:meta/muse-ember-1.1")
    assert p_e["only"] == ["google-vertex/global"] and p_e["zdr"] is True
    with pytest.raises(P.OpenRouterPolicyError):
        P.get_approved_openrouter_provider("openrouter:mistralai/mistral-5-nano")

    monkeypatch.setenv("RAGE_PRIVATE_ONLY", "0")
    _, p_ds = P.get_approved_openrouter_provider("openrouter:deepseek/deepseek-v4.1-flash")
    assert p_ds["only"] == ["river", "deepinfra/fp8"] and p_ds["zdr"] is True


def test_cascade_fast_exit_and_proof_gate(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAGE_PRIVATE_ONLY", "0")
    d = tmp_path / "proj"
    d.mkdir()
    (d / "main.py").write_text("x = 'helo'\n", encoding="utf-8")

    async def fake_go(folder, task, logs, level, read_only=False, hide=None, model=None):
        (Path(folder) / "main.py").write_text("x = 'hello'\n", encoding="utf-8")
        return {"stopped": "completed", "cost_usd": 0.001, "steps": 2, "sec": 4.0, "answer": "fixed"}

    out = asyncio.run(
        C.run_cascade_local(
            d, "fix typo", tmp_path / "logs" / "r1",
            go=fake_go,
            classify_fn=lambda *_: {"obviously_tiny": True, "domain": "code_swe", "confidence": "high", "reason": "typo", "cost_usd": 0.0},
            home=tmp_path / "tries",
            poll_sec=0.05,
        )
    )
    assert out["stopped"] == "completed" and out["pick"] == "A" and out["judge"] is None
    assert (d / "main.py").read_text(encoding="utf-8") == "x = 'hello'\n"

    bad = "PICK: NEITHER\nCLOSEST: B\nPROVEN_FAILURES:\n- [A] looks wrong\n- [B] NONE"
    assert C.parse_judge_verdict(bad, mode="ab")["pick"] == "B"


def test_routing_table_daily_driver():
    for dom in ("code_swe", "frontend_ui", "default"):
        assert C.ROUTING_TABLE[dom]["w1"] == C.EMBER_MODEL
        assert C.ROUTING_TABLE[dom]["w2"] == C.NANO_MODEL
        assert C.ROUTING_TABLE[dom]["judge"] == C.FLASH_MODEL
        assert C.ROUTING_TABLE[dom]["w3"] == C.DEEPSEEK_MODEL
    assert C.ROUTING_TABLE["systems_tb"]["w2"] == C.DEEPSEEK_MODEL
    assert C.ROUTING_TABLE["systems_tb"]["judge"] == C.DEEPSEEK_MODEL


def test_local_tools_cli_help():
    with pytest.raises(SystemExit) as exc:
        LT.main(["--help"])
    assert exc.value.code == 0
