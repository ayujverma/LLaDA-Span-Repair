"""CLI smoke tests for SV-T2M Stage 0."""

from __future__ import annotations

import json

from sv_t2m.cli import main


def test_cli_env_report(capsys) -> None:
    rc = main(["env-report", "--device", "cpu"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["device"] == "cpu"
    assert "torch" in out


def test_cli_doctor_cpu_with_checkpointing(capsys) -> None:
    rc = main(["doctor", "--device", "cpu", "--gradient-checkpointing"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["total_params"] == 1_049_728
    assert out["meter"]["step_nfes"] == 1
    assert out["grad_norm"] > 0.0


def test_cli_sample_smoke_tiny(capsys) -> None:
    rc = main(["sample-smoke", "--backbone", "tiny", "--device", "cpu", "--budget", "16", "--max-new-tokens", "16"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    for name in ("ordinary", "remdm_conf", "span_t2m"):
        assert out["samplers"][name]["ok"] is True
        assert out["samplers"][name]["realized_nfes"] <= 16
        assert out["samplers"][name]["masks_remaining"] == 0
