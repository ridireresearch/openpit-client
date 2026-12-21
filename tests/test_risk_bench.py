"""Unit tests for openpit-risk-bench (QL-PRISM-inspired portfolio risk reliability suite)."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_openpit_risk_bench_passes_all_invariants() -> None:
    bench_path = Path(__file__).resolve().parents[1] / "benchmarks" / "openpit_risk_bench.py"
    spec = importlib.util.spec_from_file_location("openpit_risk_bench", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.run_risk_benchmark()
    summary = out["summary"]
    assert summary["checks_total"] >= 30
    assert summary["pass_rate"] == 1.0, [c for c in out["checks"] if not c["passed"]]
