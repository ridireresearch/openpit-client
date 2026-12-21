"""Unit tests for QuantCortex (arXiv:2611.39297) EvaluationContract & 3 new audit guards in openpit-client."""

from __future__ import annotations

import random

from openpit_client import AuditBundle, EvaluationContract, audit_strategy_payload, check, list_guards


def test_sdk_guard_registry_and_contract() -> None:
    guards = list_guards()
    assert len(guards) == 13
    for g in ("check_execution_timing", "check_accounting_sensitivity", "check_deflated_sharpe"):
        assert g in guards
    c = EvaluationContract(cost_bps=15.0, n_trials=3).to_dict()
    assert len(c["contract_hash"]) == 16


def test_sdk_quantcortex_guards_end_to_end() -> None:
    rng = random.Random(2026)
    rets = [{"SPY": rng.gauss(0.014, 0.018), "QQQ": rng.gauss(0.016, 0.022)} for _ in range(60)]
    weights = [{"SPY": 0.55, "QQQ": 0.45} for _ in range(60)]
    causal = [0.55 * rets[t]["SPY"] + 0.45 * rets[t]["QQQ"] for t in range(1, len(rets))]
    rep = check(
        AuditBundle(
            target_weights=weights,
            asset_returns=rets,
            returns=causal,
            periods_per_year=12,
            n_trials=2,
            min_dsr=0.95,
        ),
        guards=["check_execution_timing", "check_accounting_sensitivity", "check_deflated_sharpe"],
    )
    gate = rep.audit(required=["check_execution_timing", "check_accounting_sensitivity", "check_deflated_sharpe"])
    assert gate["verdict"] == "PROMOTE"

    out = audit_strategy_payload(returns=causal, periods_per_year=12, n_trials=500, required_guards=["check_deflated_sharpe"])
    assert out["guards"]["check_deflated_sharpe"]["metrics"]["n_trials"] == 500
    assert "evaluation_contract" in out
