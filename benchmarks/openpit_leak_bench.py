#!/usr/bin/env python3
"""OpenPIT Planted-Defect Leak Detection Benchmark (`openpit-leak-bench`).

Pure Python stdlib (zero heavy dependencies required) — validates `openpit_client.audit`
against 17 planted quant/PIT/accounting/LLM/additivity defects (target: 100% TPR) and 7 clean controls
(target: 0% FPR), covering look-ahead leaks, restatements, cost collapse, same-bar timing leaks,
cash-yield mirages, multiple-testing DSR overfitting (arXiv:2611.39297), residual LLM Entity Neutering
leakage (Engelberg et al., arXiv:2612.05165), and redundant non-additive signals.

Run directly::

    python benchmarks/openpit_leak_bench.py
    python benchmarks/openpit_leak_bench.py --json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from openpit_client.audit import AuditBundle, EvaluationContract, check


def _build_synthetic_pit_panel(n_dates: int = 24, n_entities: int = 8) -> list[dict[str, Any]]:
    rng = random.Random(2026)
    start = date(2021, 1, 31)
    rows: list[dict[str, Any]] = []
    tickers = [f"EQ{i:02d}" for i in range(1, n_entities + 1)]
    for t_idx, ticker in enumerate(tickers):
        px = 50.0 + 10.0 * t_idx
        rev = 1_000.0 + 250.0 * t_idx
        for d_idx in range(n_dates):
            as_of = start + timedelta(days=30 * d_idx)
            pub_at = as_of - timedelta(days=7)
            px = px * (1.0 + rng.gauss(0.008, 0.04))
            rev = rev * (1.0 + rng.gauss(0.012, 0.02))
            rows.append(
                {
                    "ticker": ticker,
                    "as_of_date": as_of.isoformat(),
                    "latest_source_published_at": f"{pub_at.isoformat()}T21:05:00Z",
                    "close": round(px, 4),
                    "revenue": round(rev, 4),
                    "earnings_yield": round(rng.gauss(0.06, 0.015), 6),
                    "roe": round(rng.gauss(0.16, 0.04), 6),
                }
            )
    return rows


def _group_indices_by_ticker(rows: list[dict[str, Any]]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        grouped[str(r["ticker"])].append(idx)
    for idxs in grouped.values():
        idxs.sort(key=lambda i: str(rows[i]["as_of_date"]))
    return grouped


def _clean_causal_momentum(rows: list[dict[str, Any]]) -> list[float]:
    out = [float("nan")] * len(rows)
    for idxs in _group_indices_by_ticker(rows).values():
        for pos, i in enumerate(idxs):
            if pos >= 3:
                prev = float(rows[idxs[pos - 3]]["close"])
                curr = float(rows[i]["close"])
                out[i] = (curr / prev) - 1.0 if abs(prev) > 1e-12 else float("nan")
    return out


def _clean_cross_sectional_zscore(rows: list[dict[str, Any]]) -> list[float]:
    by_date: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_date[str(r["as_of_date"])].append(idx)
    out = [0.0] * len(rows)
    for idxs in by_date.values():
        vals = [float(rows[i]["earnings_yield"]) for i in idxs]
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1)
        sd = math.sqrt(var)
        for i, v in zip(idxs, vals, strict=True):
            out[i] = (v - mu) / sd if sd > 1e-12 else 0.0
    return out


def _leaky_shift_minus_1(rows: list[dict[str, Any]]) -> list[float]:
    out = [float("nan")] * len(rows)
    for idxs in _group_indices_by_ticker(rows).values():
        for pos, i in enumerate(idxs):
            if pos + 1 < len(idxs):
                nxt = float(rows[idxs[pos + 1]]["close"])
                curr = float(rows[i]["close"])
                out[i] = (nxt / curr) - 1.0
    return out


def _leaky_centered_rolling(rows: list[dict[str, Any]]) -> list[float]:
    out = [float("nan")] * len(rows)
    for idxs in _group_indices_by_ticker(rows).values():
        closes = [float(rows[i]["close"]) for i in idxs]
        for pos, i in enumerate(idxs):
            lo = max(0, pos - 2)
            hi = min(len(closes), pos + 3)
            out[i] = sum(closes[lo:hi]) / (hi - lo)
    return out


def _leaky_global_scaler(rows: list[dict[str, Any]]) -> list[float]:
    vals = [float(r["earnings_yield"]) for r in rows]
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
    return [(v - mu) / sd if sd > 1e-12 else 0.0 for v in vals]


def _leaky_bfill(rows: list[dict[str, Any]]) -> list[float]:
    out = [float("nan")] * len(rows)
    for idxs in _group_indices_by_ticker(rows).values():
        revs = [None if pos % 5 == 0 else float(rows[i]["revenue"]) for pos, i in enumerate(idxs)]
        next_val = float("nan")
        for pos in range(len(idxs) - 1, -1, -1):
            if revs[pos] is not None:
                next_val = float(revs[pos])  # type: ignore[arg-type]
            out[idxs[pos]] = next_val
    return out


def _leaky_ungrouped_rolling(rows: list[dict[str, Any]]) -> list[float]:
    closes = [float(r["close"]) for r in rows]
    out: list[float] = []
    for i in range(len(closes)):
        lo = max(0, i - 3)
        out.append(sum(closes[lo : i + 1]) / (i - lo + 1))
    return out


def run_leak_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    clean_rows = _build_synthetic_pit_panel()
    rng = random.Random(77)

    planted_cases: list[dict[str, Any]] = []

    def _record_planted(
        case_id: str,
        guard_name: str,
        bundle: AuditBundle,
        expected_status: str = "FAIL",
        required: list[str] | None = None,
        expected_verdict: str | None = None,
    ) -> None:
        rep = check(bundle, guards=[guard_name])
        res = rep.get(guard_name)
        status = res.status if res else "MISSING"
        gate = rep.audit(required=required or [guard_name])
        caught = status == expected_status and (
            expected_verdict is None or gate["verdict"] == expected_verdict
        )
        planted_cases.append(
            {
                "case_id": case_id,
                "guard": guard_name,
                "expected_status": expected_status,
                "actual_status": status,
                "verdict": gate["verdict"],
                "caught": caught,
                "message": res.message if res else "",
            }
        )

    _record_planted("shift_minus_1_lookahead", "assert_causal", AuditBundle(panel=clean_rows, signal_fn=_leaky_shift_minus_1))
    _record_planted("centered_rolling_window", "assert_causal", AuditBundle(panel=clean_rows, signal_fn=_leaky_centered_rolling))
    _record_planted("full_panel_standard_scaler", "assert_causal", AuditBundle(panel=clean_rows, signal_fn=_leaky_global_scaler))
    _record_planted("backward_fill_leak", "assert_causal", AuditBundle(panel=clean_rows, signal_fn=_leaky_bfill))
    _record_planted("ungrouped_pandas_rolling_bleed", "assert_group_isolation", AuditBundle(panel=clean_rows, signal_fn=_leaky_ungrouped_rolling))
    _record_planted(
        "ibm_kyndryl_restatement_leak",
        "check_pit_timestamps",
        AuditBundle(
            panel=[
                {"ticker": "IBM", "as_of_date": "2021-03-15", "accepted_at_utc": "2022-02-22T21:07:29Z", "revenue": 55_179_000_000.0},
                {"ticker": "MSFT", "as_of_date": "2021-03-15", "accepted_at_utc": "2021-01-26T21:06:00Z", "revenue": 143_015_000_000.0},
            ]
        ),
    )
    no_ts_rows = [{k: v for k, v in r.items() if k != "latest_source_published_at"} for r in clean_rows]
    _record_planted(
        "missing_timestamp_provenance",
        "check_pit_timestamps",
        AuditBundle(panel=no_ts_rows),
        expected_status="INCOMPLETE",
        required=["check_pit_timestamps"],
        expected_verdict="WITHHELD",
    )
    sparse_rows = [
        {**r, "earnings_yield": None if idx % 2 == 0 else r["earnings_yield"], "roe": None if idx % 3 == 0 else r["roe"]}
        for idx, r in enumerate(clean_rows)
    ]
    _record_planted("sparse_panel_coverage", "check_panel_coverage", AuditBundle(panel=sparse_rows, feature_cols=["earnings_yield", "roe"], min_coverage_ratio=0.80))
    _record_planted("high_turnover_cost_collapse", "cost_curve", AuditBundle(returns=[rng.gauss(0.0012, 0.004) for _ in range(60)], turnover=1.20, periods_per_year=12, cost_floor_bps=15.0))
    lottery_pnl = {f"WIN{i}": 0.04 for i in range(5)}
    for i in range(35):
        lottery_pnl[f"LOSER{i}"] = -0.006 if i % 2 == 0 else 0.001
    _record_planted("top5_lottery_concentration", "stress_concentration", AuditBundle(entity_pnl=lottery_pnl, top_n_concentration=5, max_top_n_pnl_share=0.65))
    _record_planted("same_bar_close_fill_fragility", "stress_rebalance_shift", AuditBundle(returns=[rng.gauss(0.014, 0.018) for _ in range(60)], shifted_returns=[rng.gauss(-0.002, 0.018) for _ in range(60)], periods_per_year=12))
    _record_planted("unscaled_annual_rf_trap", "check_rf_scale", AuditBundle(rf=0.05, rf_unit="per_period", periods_per_year=252))

    # QuantCortex (arXiv:2611.39297) planted accounting & multiple-testing defects (#13-#15)
    # 13) Same-bar weight-return timing leak: model picks winners AFTER observing today's return r[t]
    qc_asset_rets = [
        {"SPY": rng.gauss(0.002, 0.025), "QQQ": rng.gauss(0.003, 0.032), "TLT": rng.gauss(0.001, 0.020)}
        for _ in range(48)
    ]
    leaky_weights = [
        {k: (1.0 if k == max(row, key=row.get) else 0.0) for k in row}  # type: ignore[arg-type]
        for row in qc_asset_rets
    ]
    same_bar_reported = [
        sum(leaky_weights[t][k] * qc_asset_rets[t][k] for k in qc_asset_rets[t])
        for t in range(1, len(qc_asset_rets))
    ]
    _record_planted(
        "same_bar_weight_timing_leak",
        "check_execution_timing",
        AuditBundle(
            target_weights=leaky_weights,
            asset_returns=qc_asset_rets,
            returns=same_bar_reported,
            periods_per_year=12,
        ),
    )

    # 14) Cash-yield accounting mirage: 75% idle cash earning 5% hides slightly negative risky-asset sleeve
    mirage_asset_rets = [
        {"EQA": rng.gauss(-0.001, 0.012), "EQB": rng.gauss(-0.0008, 0.012)}
        for _ in range(48)
    ]
    mirage_weights = [{"EQA": 0.125, "EQB": 0.125} for _ in range(48)]
    _record_planted(
        "cash_yield_accounting_mirage",
        "check_accounting_sensitivity",
        AuditBundle(
            target_weights=mirage_weights,
            asset_returns=mirage_asset_rets,
            cash_rate_annual=0.05,
            periods_per_year=12,
        ),
    )

    # 15) Multiple-testing data-mined Sharpe false positive (200 trials on modest 0.7 Sharpe over 60m)
    mined_rets = [rng.gauss(0.0045, 0.024) for _ in range(60)]
    _record_planted(
        "multiple_testing_dsr_overfit",
        "check_deflated_sharpe",
        AuditBundle(
            returns=mined_rets,
            periods_per_year=12,
            n_trials=200,
            min_dsr=0.95,
        ),
    )

    # 16) Residual LLM Entity Neutering leakage (Engelberg et al., arXiv:2612.05165)
    _record_planted(
        "leaky_unneutered_llm_text",
        "check_blind_neutering",
        AuditBundle(
            blind_texts={
                "entity": "ENTITY_001",
                "as_of": "2021-03-15",
                "headline": "ENTITY_001 (formerly Acme Holdings Corp.) reported FY2020 revenue of $73.62 billion",
                "filing": "https://www.sec.gov/Archives/edgar/data/51143/000155837021001577/",
            }
        ),
    )

    # 17) Redundant non-additive signal duplicating existing Value+Momentum library
    base_val = [rng.gauss(0.0, 1.0) for _ in range(120)]
    base_mom = [rng.gauss(0.0, 1.0) for _ in range(120)]
    redundant_sig = [0.85 * base_val[i] + 0.15 * rng.gauss(0.0, 1.0) for i in range(120)]
    fwd_cs = [0.02 * base_val[i] + 0.015 * base_mom[i] + rng.gauss(0.0, 0.05) for i in range(120)]
    _record_planted(
        "redundant_non_additive_signal",
        "check_signal_additivity",
        AuditBundle(
            candidate_signal=redundant_sig,
            baseline_signals={"value": base_val, "momentum": base_mom},
            forward_returns=fwd_cs,
        ),
    )

    clean_cases: list[dict[str, Any]] = []

    def _record_clean(case_id: str, guards: list[str], bundle: AuditBundle) -> None:
        rep = check(bundle, guards=guards)
        gate = rep.audit(required=guards)
        clean_cases.append({"case_id": case_id, "verdict": gate["verdict"], "passed_all": gate["verdict"] == "PROMOTE"})

    _record_clean("clean_causal_grouped_momentum", ["assert_causal", "assert_group_isolation"], AuditBundle(panel=clean_rows, signal_fn=_clean_causal_momentum))
    _record_clean("clean_cross_sectional_zscore", ["assert_causal", "assert_group_isolation"], AuditBundle(panel=clean_rows, signal_fn=_clean_cross_sectional_zscore))
    _record_clean("clean_pit_timestamps_and_coverage", ["check_pit_timestamps", "check_panel_coverage"], AuditBundle(panel=clean_rows, feature_cols=["close", "revenue", "earnings_yield", "roe"]))
    robust_rets = [rng.gauss(0.016, 0.020) for _ in range(60)]
    robust_shifted = [r * 0.92 + rng.gauss(0.0, 0.002) for r in robust_rets]
    broad_pnl = {f"STK{i:02d}": 0.010 + (0.001 if i < 5 else 0.0) for i in range(40)}
    _record_clean(
        "clean_end_to_end_institutional_strategy",
        ["assert_causal", "assert_group_isolation", "check_pit_timestamps", "check_panel_coverage", "cost_curve", "stress_concentration", "stress_rebalance_shift", "check_rf_scale"],
        AuditBundle(panel=clean_rows, signal_fn=_clean_causal_momentum, feature_cols=["close", "revenue", "earnings_yield", "roe"], returns=robust_rets, shifted_returns=robust_shifted, turnover=0.25, rf=0.045, rf_unit="annualized", periods_per_year=12, cost_floor_bps=15.0, entity_pnl=broad_pnl),
    )
    # 5) Clean QuantCortex contract: strictly causal T+1 weights, positive asset alpha, low n_trials
    clean_asset_rets = [
        {"SPY": rng.gauss(0.012, 0.018), "QQQ": rng.gauss(0.015, 0.022), "TLT": rng.gauss(0.005, 0.012)}
        for _ in range(60)
    ]
    clean_weights = [{"SPY": 0.45, "QQQ": 0.35, "TLT": 0.20} for _ in range(60)]
    clean_causal_rets = [
        sum(clean_weights[t - 1][k] * clean_asset_rets[t][k] for k in clean_asset_rets[t])
        for t in range(1, len(clean_asset_rets))
    ]
    _record_clean(
        "clean_quantcortex_evaluation_contract",
        ["check_execution_timing", "check_accounting_sensitivity", "check_deflated_sharpe"],
        AuditBundle(
            target_weights=clean_weights,
            asset_returns=clean_asset_rets,
            returns=clean_causal_rets,
            periods_per_year=12,
            cost_floor_bps=15.0,
            n_trials=2,
            min_dsr=0.95,
            contract=EvaluationContract(
                decision_timing="close_to_next_close",
                execution_lag_bars=1,
                cash_yield_mode="zero",
                cost_bps=15.0,
                periods_per_year=12,
                n_trials=2,
            ),
        ),
    )
    # 6) Clean strict Entity-Neutered LLM input (Engelberg et al., arXiv:2612.05165)
    _record_clean(
        "clean_strict_neutered_llm_input",
        ["check_blind_neutering"],
        AuditBundle(
            blind_texts={
                "entity": "ENTITY_001",
                "as_of": "DAY_+0",
                "headline": "ENTITY_001 reported FY_-1 revenue of [$AMOUNT_REDACTED] with 19.6% YoY growth in PRODUCT_001",
                "filing": "[REDACTED_FOR_BLIND_EVAL]",
                "gross_margin_pct": 64.2,
            }
        ),
    )
    # 7) Clean orthogonal additive signal with real incremental predictive R^2
    ortho_alpha = [rng.gauss(0.0, 1.0) for _ in range(120)]
    fwd_with_alpha = [fwd_cs[i] + 0.03 * ortho_alpha[i] for i in range(120)]
    _record_clean(
        "clean_orthogonal_additive_signal",
        ["check_signal_additivity"],
        AuditBundle(
            candidate_signal=ortho_alpha,
            baseline_signals={"value": base_val, "momentum": base_mom},
            forward_returns=fwd_with_alpha,
            horizon_ics={"1m": 0.048, "3m": 0.036, "6m": 0.021},
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    planted_caught = sum(1 for c in planted_cases if c["caught"])
    clean_passed = sum(1 for c in clean_cases if c["passed_all"])
    return {
        "benchmark": "openpit-leak-bench",
        "elapsed_ms": elapsed_ms,
        "summary": {
            "planted_defects_caught": planted_caught,
            "planted_defects_total": len(planted_cases),
            "true_positive_rate": round(planted_caught / len(planted_cases), 4),
            "clean_controls_passed": clean_passed,
            "clean_controls_total": len(clean_cases),
            "false_positive_rate": round(1.0 - (clean_passed / len(clean_cases)), 4),
        },
        "planted_defects": planted_cases,
        "clean_controls": clean_cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OpenPIT planted-defect leak benchmark.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = run_leak_benchmark()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        s = result["summary"]
        print(f"=== OpenPIT Leak Benchmark ({result['elapsed_ms']} ms) ===")
        print(f"Planted Defects: {s['planted_defects_caught']}/{s['planted_defects_total']} caught (TPR = {s['true_positive_rate']:.1%})")
        print(f"Clean Controls:  {s['clean_controls_passed']}/{s['clean_controls_total']} passed (FPR = {s['false_positive_rate']:.1%})")
    s = result["summary"]
    return 0 if (s["true_positive_rate"] == 1.0 and s["false_positive_rate"] == 0.0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
