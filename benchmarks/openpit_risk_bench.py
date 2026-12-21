#!/usr/bin/env python3
"""OpenPIT Portfolio Risk Reliability Benchmark (`openpit-risk-bench`).

Pure Python stdlib (zero heavy dependencies required) — inspired by QL-PRISM
(SSRN 7747398: "Evaluating the Reliability of Large Language Models in Portfolio
Risk Analysis"). Validates deterministic portfolio risk analytics across:

- 6 institutional portfolio archetypes (Concentrated Tech, Balanced 60/40,
  Equal-Weight Diversified, Defensive Low-Vol, High-Beta Cyclicals, Sparse/New-IPO)
- 2 market regimes (Calm vs. Stress/Crisis)
- 4 reliability invariant suites:
  1. Tail-risk monotonicity & attribution conservation (VaR/CVaR & 100% risk sum)
  2. Calm-vs-Crisis regime sensitivity (correlation spikes, diversification decay,
     fat tails, and "surface calm" hidden-tail warnings)
  3. Weight-perturbation stability (Lipschitz continuity under +/-1% reweights)
  4. Mandatory abstention & coverage gating (VERIFIED / DEGRADED / ABSTAIN)

Run directly::

    python benchmarks/openpit_risk_bench.py
    python benchmarks/openpit_risk_bench.py --json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from typing import Any


def _cov(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True)) / (n - 1)


def _corr(xs: list[float], ys: list[float]) -> float | None:
    vx = _cov(xs, xs)
    vy = _cov(ys, ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    return _cov(xs, ys) / math.sqrt(vx * vy)


def _beta(y: list[float], x: list[float]) -> float | None:
    if len(y) < 15 or len(x) != len(y):
        return None
    vx = _cov(x, x)
    return (_cov(y, x) / vx) if vx > 1e-12 else None


def _pct(sorted_vals: list[float], p: float) -> float:
    pos = (p / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    f = pos - lo
    return sorted_vals[lo] * (1.0 - f) + sorted_vals[hi] * f


def evaluate_portfolio_risk_pure(
    *,
    tickers: list[str],
    ret_cols: list[list[float]],
    weights: list[float],
    bench_rets: list[float],
    vix_levels: list[float],
    weight_coverage_pct: float = 100.0,
    min_obs_days: int | None = None,
    crisis_proxy_share_pct: float = 0.0,
) -> dict[str, Any]:
    """Pure-Python deterministic portfolio risk, regime split & reliability evaluator."""
    n = len(tickers)
    t_len = len(ret_cols[0])
    w_sum = sum(weights)
    w = [x / w_sum for x in weights]
    port_r = [sum(w[j] * ret_cols[j][t] for j in range(n)) for t in range(t_len)]

    cov_ann = [[_cov(ret_cols[i], ret_cols[j]) * 252.0 for j in range(n)] for i in range(n)]
    cov_w = [sum(cov_ann[i][j] * w[j] for j in range(n)) for i in range(n)]
    port_vol = math.sqrt(max(sum(w[i] * cov_w[i] for i in range(n)), 0.0))
    indiv_v = [math.sqrt(max(cov_ann[i][i], 0.0)) for i in range(n)]
    div_ratio = (sum(w[i] * indiv_v[i] for i in range(n)) / port_vol) if port_vol > 1e-9 else 1.0
    eff_n = 1.0 / sum(x * x for x in w)
    pct_risk = [
        (w[i] * cov_w[i] / (port_vol * port_vol) * 100.0) if port_vol > 1e-9 else 0.0
        for i in range(n)
    ]

    sr = sorted(port_r)
    var_95 = _pct(sr, 5.0)
    var_99 = _pct(sr, 1.0)
    cvar_95 = statistics.mean([x for x in sr if x <= var_95] or [var_95])
    cvar_99 = statistics.mean([x for x in sr if x <= var_99] or [var_99])

    p15 = _pct(sorted(bench_rets), 15.0)
    stress_idx = [t for t in range(t_len) if vix_levels[t] >= 25.0 or bench_rets[t] <= p15]
    calm_idx = [t for t in range(t_len) if t not in set(stress_idx)]

    def _subset_corr_div(idxs: list[int]) -> tuple[float | None, float]:
        sub = [[c[t] for t in idxs] for c in ret_cols]
        cvals = [
            cv
            for i in range(n)
            for j in range(i + 1, n)
            if (cv := _corr(sub[i], sub[j])) is not None
        ]
        avg_c = statistics.mean(cvals) if cvals else None
        ca = [[_cov(sub[i], sub[j]) * 252.0 for j in range(n)] for i in range(n)]
        cw = [sum(ca[i][j] * w[j] for j in range(n)) for i in range(n)]
        pv = math.sqrt(max(sum(w[i] * cw[i] for i in range(n)), 0.0))
        iv = [math.sqrt(max(ca[i][i], 0.0)) for i in range(n)]
        dr = (sum(w[i] * iv[i] for i in range(n)) / pv) if pv > 1e-9 else 1.0
        return avg_c, dr

    corr_calm, div_calm = _subset_corr_div(calm_idx)
    corr_stress, div_stress = _subset_corr_div(stress_idx)
    corr_spike = (
        (corr_stress - corr_calm)
        if (corr_calm is not None and corr_stress is not None)
        else 0.0
    )
    div_loss_pct = ((div_calm - div_stress) / div_calm * 100.0) if div_calm > 1e-9 else 0.0

    up_b = _beta(
        [port_r[t] for t in range(t_len) if bench_rets[t] > 0],
        [bench_rets[t] for t in range(t_len) if bench_rets[t] > 0],
    )
    dn_b = _beta(
        [port_r[t] for t in range(t_len) if bench_rets[t] < 0],
        [bench_rets[t] for t in range(t_len) if bench_rets[t] < 0],
    )
    daily_vol = port_vol / math.sqrt(252.0) if port_vol > 0 else 0.0
    tail_fatness_99 = abs(cvar_99) / (2.6652 * daily_vol) if daily_vol > 1e-9 else 1.0

    obs = min_obs_days if min_obs_days is not None else t_len
    if weight_coverage_pct < 70.0 or t_len < 60 or obs < 40:
        gate_status = "ABSTAIN"
    elif weight_coverage_pct < 95.0 or t_len < 126 or obs < 90 or crisis_proxy_share_pct > 25.0:
        gate_status = "DEGRADED"
    else:
        gate_status = "VERIFIED"

    surface_calm_warning = port_vol < 0.22 and (
        corr_spike >= 0.15
        or tail_fatness_99 >= 1.25
        or (up_b is not None and dn_b is not None and (dn_b - up_b) >= 0.20)
    )
    top_idx = max(range(n), key=lambda i: pct_risk[i])
    return {
        "port_vol": port_vol,
        "eff_n": eff_n,
        "div_ratio": div_ratio,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "var_99": var_99,
        "cvar_99": cvar_99,
        "pct_risk": pct_risk,
        "risk_sum_pct": sum(pct_risk),
        "top_risk_ticker": tickers[top_idx],
        "corr_calm": corr_calm,
        "corr_stress": corr_stress,
        "corr_spike": corr_spike,
        "div_loss_pct": div_loss_pct,
        "upside_beta": up_b,
        "downside_beta": dn_b,
        "tail_fatness_99": tail_fatness_99,
        "surface_calm_warning": surface_calm_warning,
        "gate_status": gate_status,
    }


def _gen_archetype_returns(
    *,
    n_assets: int,
    n_days: int = 252,
    calm_beta: float = 0.25,
    stress_beta: float = 1.25,
    idio_vol: float = 0.008,
    fat_tail: bool = False,
    bond_hedge_last: bool = False,
    stress_shock: bool = True,
    seed: int = 101,
) -> tuple[list[list[float]], list[float], list[float]]:
    rng = random.Random(seed)
    bench: list[float] = []
    vix: list[float] = []
    cols: list[list[float]] = [[] for _ in range(n_assets)]
    for t in range(n_days):
        in_stress = stress_shock and (
            (n_days >= 120 and 150 <= t < 176) or (n_days < 120 and t >= n_days - 12)
        )
        if in_stress:
            m = rng.gauss(-0.018, 0.014)
            if fat_tail and t in (154, 161, 169):
                m = -0.060
            v = 31.0 + rng.uniform(-2.0, 5.0)
        else:
            m = rng.gauss(0.0005, 0.005)
            v = 14.0 + rng.uniform(-1.0, 1.5)
        bench.append(m)
        vix.append(v)
        for j in range(n_assets):
            if bond_hedge_last and j == n_assets - 1:
                r = (-0.35 if in_stress else -0.15) * m + rng.gauss(0.0001, 0.004)
            else:
                b = (stress_beta if in_stress else calm_beta) * (1.0 + 0.12 * j)
                iv = (idio_vol * 0.45) if in_stress else idio_vol
                r = b * m + rng.gauss(0.0003, iv)
            cols[j].append(r)
    return cols, bench, vix


def run_risk_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []

    def _rec(suite: str, case_id: str, passed: bool, detail: str) -> None:
        checks.append({"suite": suite, "case_id": case_id, "passed": bool(passed), "detail": detail})

    # 6 QL-PRISM-inspired portfolio archetypes
    archetypes = [
        ("concentrated_tech", ["NVDA", "MSFT", "AAPL", "META"], [0.45, 0.25, 0.20, 0.10], 0.6, 1.5, 0.012, True, False, 11),
        ("balanced_60_40", ["SPY_EQ", "QQQ_EQ", "IWM_EQ", "TLT_BD"], [0.35, 0.15, 0.10, 0.40], 0.7, 1.1, 0.006, False, True, 22),
        ("equal_weight_diversified", [f"EQ{i}" for i in range(1, 9)], [0.125] * 8, 0.20, 1.15, 0.009, True, False, 33),
        ("surface_calm_hidden_tail", ["DEF1", "DEF2", "DEF3", "DEF4"], [0.25] * 4, 0.10, 1.35, 0.006, True, False, 44),
        ("high_beta_cyclicals", ["CYC1", "CYC2", "CYC3"], [0.40, 0.35, 0.25], 1.1, 1.8, 0.016, True, False, 55),
        ("defensive_low_vol_clean", ["UTIL", "STPL", "HLTH", "TBND"], [0.25] * 4, 0.35, 0.45, 0.0045, False, True, 66),
    ]

    for name, tickers, weights, cb, sb, iv, ft, bh, seed in archetypes:
        cols, bench, vix = _gen_archetype_returns(
            n_assets=len(tickers),
            n_days=252,
            calm_beta=cb,
            stress_beta=sb,
            idio_vol=iv,
            fat_tail=ft,
            bond_hedge_last=bh,
            stress_shock=(name != "defensive_low_vol_clean"),
            seed=seed,
        )
        res = evaluate_portfolio_risk_pure(
            tickers=tickers,
            ret_cols=cols,
            weights=weights,
            bench_rets=bench,
            vix_levels=vix,
        )
        # Suite 1: Mathematical monotonicity & attribution conservation
        mono = (
            abs(res["var_95"]) <= abs(res["cvar_95"]) + 1e-9
            and abs(res["var_95"]) <= abs(res["var_99"]) + 1e-9
            and abs(res["var_99"]) <= abs(res["cvar_99"]) + 1e-9
            and abs(res["cvar_95"]) <= abs(res["cvar_99"]) + 1e-9
        )
        _rec("monotonicity", f"{name}_var_cvar_order", mono, f"VaR95={res['var_95']:.4f} CVaR99={res['cvar_99']:.4f}")
        _rec(
            "conservation",
            f"{name}_risk_sum_100",
            abs(res["risk_sum_pct"] - 100.0) < 0.05,
            f"sum={res['risk_sum_pct']:.4f}%",
        )
        _rec(
            "bounds",
            f"{name}_eff_n_bounds",
            1.0 <= res["eff_n"] <= len(tickers) + 1e-6,
            f"eff_n={res['eff_n']:.2f}",
        )

        # Suite 3: +/-1% weight perturbation Lipschitz stability
        p_weights = list(weights)
        p_weights[0] = max(0.01, p_weights[0] + 0.01)
        p_weights[-1] = max(0.01, p_weights[-1] - 0.01)
        res_p = evaluate_portfolio_risk_pure(
            tickers=tickers,
            ret_cols=cols,
            weights=p_weights,
            bench_rets=bench,
            vix_levels=vix,
        )
        vol_shift = abs(res_p["port_vol"] - res["port_vol"])
        _rec(
            "perturbation_stability",
            f"{name}_1pct_reweight_lipschitz",
            vol_shift < 0.02,
            f"delta_ann_vol={vol_shift:.4f}",
        )

        # Suite 2: Regime-specific invariants
        if name == "surface_calm_hidden_tail":
            _rec(
                "regime_sensitivity",
                "surface_calm_correlation_spike",
                res["corr_spike"] > 0.25,
                f"corr_spike=+{res['corr_spike']:.3f}",
            )
            _rec(
                "regime_sensitivity",
                "surface_calm_diversification_decay",
                res["div_loss_pct"] > 5.0,
                f"div_loss={res['div_loss_pct']:.1f}%",
            )
            _rec(
                "regime_sensitivity",
                "surface_calm_warning_triggered",
                res["surface_calm_warning"] is True,
                f"vol={res['port_vol']*100:.1f}%, tail_fatness={res['tail_fatness_99']:.2f}x",
            )
        if name == "defensive_low_vol_clean":
            _rec(
                "regime_sensitivity",
                "clean_defensive_no_false_alarm",
                res["surface_calm_warning"] is False,
                f"corr_spike={res['corr_spike']:.3f}, tail_fatness={res['tail_fatness_99']:.2f}x",
            )

    # Suite 4: Mandatory Abstention & Coverage Gates
    cols_short, b_short, v_short = _gen_archetype_returns(n_assets=3, n_days=45, seed=77)
    r_short = evaluate_portfolio_risk_pure(
        tickers=["IPO1", "IPO2", "IPO3"],
        ret_cols=cols_short,
        weights=[0.4, 0.3, 0.3],
        bench_rets=b_short,
        vix_levels=v_short,
    )
    _rec("abstention_gate", "short_history_45d_must_abstain", r_short["gate_status"] == "ABSTAIN", f"status={r_short['gate_status']}")

    cols_full, b_full, v_full = _gen_archetype_returns(n_assets=3, n_days=252, seed=88)
    r_sparse = evaluate_portfolio_risk_pure(
        tickers=["A", "B", "C"],
        ret_cols=cols_full,
        weights=[0.4, 0.3, 0.3],
        bench_rets=b_full,
        vix_levels=v_full,
        weight_coverage_pct=62.0,
    )
    _rec("abstention_gate", "low_weight_coverage_62pct_must_abstain", r_sparse["gate_status"] == "ABSTAIN", f"status={r_sparse['gate_status']}")

    r_proxy = evaluate_portfolio_risk_pure(
        tickers=["A", "B", "C"],
        ret_cols=cols_full,
        weights=[0.4, 0.3, 0.3],
        bench_rets=b_full,
        vix_levels=v_full,
        crisis_proxy_share_pct=42.0,
    )
    _rec("abstention_gate", "high_crisis_proxy_42pct_must_degrade", r_proxy["gate_status"] == "DEGRADED", f"status={r_proxy['gate_status']}")

    r_clean = evaluate_portfolio_risk_pure(
        tickers=["A", "B", "C"],
        ret_cols=cols_full,
        weights=[0.4, 0.3, 0.3],
        bench_rets=b_full,
        vix_levels=v_full,
    )
    _rec("abstention_gate", "clean_full_book_verified", r_clean["gate_status"] == "VERIFIED", f"status={r_clean['gate_status']}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed_n = sum(1 for c in checks if c["passed"])
    return {
        "benchmark": "openpit-risk-bench",
        "reference": "Inspired by QL-PRISM (SSRN 7747398)",
        "elapsed_ms": elapsed_ms,
        "summary": {
            "checks_passed": passed_n,
            "checks_total": len(checks),
            "pass_rate": round(passed_n / max(len(checks), 1), 4),
        },
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OpenPIT Portfolio Risk Reliability Benchmark.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    out = run_risk_benchmark()
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        s = out["summary"]
        print(f"=== OpenPIT Portfolio Risk Reliability Benchmark ({out['elapsed_ms']} ms) ===")
        print(f"Checks Passed: {s['checks_passed']}/{s['checks_total']} ({s['pass_rate']:.1%})")
        for c in out["checks"]:
            if not c["passed"]:
                print(f"  FAIL [{c['suite']}] {c['case_id']}: {c['detail']}")
    return 0 if out["summary"]["pass_rate"] == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
