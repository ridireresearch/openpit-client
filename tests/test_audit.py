"""Unit tests for openpit_client.audit executable integrity guards."""

from __future__ import annotations

import sys
from pathlib import Path

from openpit_client.audit import AuditBundle, assert_causal, check, list_guards


def test_audit_exports_and_causal_guard() -> None:
    assert len(list_guards()) == 12
    rows = [
        {"ticker": "AAPL", "as_of_date": f"2023-{m:02d}-28", "close": 100.0 + 3.0 * m}
        for m in range(1, 13)
    ]
    leaky = assert_causal(
        lambda p: [float(p[i + 1]["close"]) if i + 1 < len(p) else float("nan") for i in range(len(p))],
        rows,
    )
    assert leaky.status == "FAIL"

    clean = assert_causal(
        lambda p: [(float(p[i]["close"]) / float(p[i - 2]["close"])) - 1.0 if i >= 2 else float("nan") for i in range(len(p))],
        rows,
    )
    assert clean.status == "PASS"


def test_audit_withheld_on_missing_required_inputs() -> None:
    rep = check(AuditBundle(returns=[0.02, 0.01, 0.03, 0.015], turnover=0.1, periods_per_year=12))
    gate = rep.audit(required=["cost_curve", "check_pit_timestamps"])
    assert gate["verdict"] == "WITHHELD"


def test_sdk_leak_benchmark_passes_100_pct() -> None:
    bench_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import openpit_leak_bench

    res = openpit_leak_bench.run_leak_benchmark()
    assert res["summary"]["true_positive_rate"] == 1.0
    assert res["summary"]["false_positive_rate"] == 0.0
