"""Unit tests for the openpit Terminal CLI."""

from __future__ import annotations

import json

import httpx

from openpit_client import OpenPIT
from openpit_client.cli import main


def test_cli_port_curve_vol_pharma_tearsheet(capsys: object) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        p = request.url.path
        if p == "/v1/research/portfolio-risk":
            return httpx.Response(
                200,
                json={
                    "reliability_gate": {
                        "status": "VERIFIED",
                        "weight_coverage_pct": 100.0,
                        "lookback_trading_days": 252,
                        "abstention_reason": None,
                    },
                    "regime_risk_comparison": {
                        "calm_regime": {"trading_days": 210, "ann_vol_pct": 14.2, "avg_pairwise_corr": 0.22, "diversification_ratio": 1.48},
                        "stress_regime": {"trading_days": 42, "ann_vol_pct": 39.8, "avg_pairwise_corr": 0.74, "diversification_ratio": 1.12},
                        "upside_beta": 1.15,
                        "downside_beta": 1.48,
                        "correlation_spike_stress_minus_calm": 0.52,
                        "tail_fatness_ratio_99_vs_gaussian": 1.41,
                    },
                    "risk_verdict_facts": {
                        "surface_calm_warning": True,
                        "surface_calm_reason": "pairwise correlation spikes +0.52 in stress days",
                    },
                    "risk_summary": {
                        "annualized_return_pct": 18.6,
                        "annualized_volatility_pct": 26.6,
                        "sharpe_ratio_rf0": 0.7,
                        "max_drawdown_pct": -22.6,
                        "var_95_1d_pct": -2.75,
                        "cvar_95_1d_pct": -4.01,
                        "var_99_1d_pct": -4.43,
                        "cvar_99_1d_pct": -6.26,
                        "effective_n_positions": 4.76,
                        "diversification_ratio": 1.38,
                        "weighted_days_to_liquidate_10pct_adv": 0.002,
                    },
                    "factor_sensitivities": {"market_beta_spx": 1.32},
                    "holdings_risk_attribution": [
                        {
                            "ticker": "NVDA",
                            "weight_pct": 50.0,
                            "pct_of_total_risk": 62.0,
                            "standalone_vol_pct": 44.0,
                            "beta_to_benchmark": 1.7,
                        }
                    ],
                    "crisis_stress_replays": [
                        {
                            "label": "2020 COVID Crash",
                            "estimated_portfolio_return_pct": -26.01,
                            "benchmark_return_pct": -33.92,
                            "relative_outperformance_pct": 7.92,
                        }
                    ],
                },
            )
        if p == "/v1/research/portfolio-exposure":
            return httpx.Response(
                200,
                json={
                    "portfolio_geo_exposure": {
                        "us_exposure_pct": 56.7,
                        "china_exposure_pct": 10.6,
                        "europe_emea_exposure_pct": 6.7,
                        "intl_ex_us_pct": 33.3,
                    },
                    "portfolio_industry_exposure": {
                        "by_gics_sector_pct": {"Information Technology": 50.0},
                        "by_revenue_standardized_sector_pct": {"Information Technology": 60.0},
                    },
                },
            )
        if p == "/v1/research/macro/rates-curve":
            return httpx.Response(
                200,
                json={
                    "curve_regime": "NORMAL_UPWARD_SLOPING",
                    "nominal_treasury_curve": [
                        {
                            "tenor": "2Y",
                            "yield_pct": 3.38,
                            "chg_1w_bps": -2.0,
                            "chg_1m_bps": -14.0,
                            "chg_3m_bps": -20.0,
                            "chg_1y_bps": -60.0,
                            "percentile_5y": 42.0,
                        },
                        {
                            "tenor": "10Y",
                            "yield_pct": 3.97,
                            "chg_1w_bps": -3.0,
                            "chg_1m_bps": -29.0,
                            "chg_3m_bps": -15.0,
                            "chg_1y_bps": -30.0,
                            "percentile_5y": 60.0,
                        },
                    ],
                    "curve_geometry": {
                        "2s10s": {"spread_bps": 59.0, "chg_1m_bps": -15.0, "zscore_5y": 0.66, "percentile_20y": 40.9}
                    },
                    "policy_and_credit_stress": {"hy_oas": {"value": 3.12, "percentile_20y": 56.1}},
                },
            )
        if p == "/v1/research/prices/volatility":
            return httpx.Response(
                200,
                json={
                    "target": "^GSPC",
                    "ohlc_estimators_21d": {
                        "close_to_close_21d_pct": 12.89,
                        "parkinson_high_low_21d_pct": 12.37,
                        "garman_klass_ohlc_21d_pct": 12.38,
                    },
                    "volatility_cones": [
                        {
                            "window_days": 21,
                            "current_vol_pct": 12.89,
                            "current_percentile": 46.2,
                            "p10_pct": 8.0,
                            "median_pct": 13.5,
                            "p90_pct": 24.0,
                            "max_pct": 45.0,
                        }
                    ],
                    "cross_asset_vol_regime": {
                        "vix_level": 19.86,
                        "move_bond_vol_level": 73.38,
                        "move_to_vix_ratio": 3.69,
                        "spx_volatility_risk_premium_pts": 6.97,
                        "stock_bond_60d_corr_spx_tlt": 0.051,
                    },
                },
            )
        if p == "/v1/research/fundamentals/cost-input-exposure":
            return httpx.Response(
                200,
                json={
                    "ticker": "DAL",
                    "pricing_power_pass_through_score": 32.2,
                    "pricing_power_tier": "COST_TAKER_VULNERABLE",
                    "latest_gross_margin_pct": 18.4,
                    "margin_compression_early_warning": {
                        "status": "HIGH_COMPRESSION_RISK",
                        "estimated_live_headwind_bps": -645.7,
                    },
                    "input_cost_sensitivities": [
                        {
                            "input_id": "retail_gasoline",
                            "symbol": "GASREGW",
                            "margin_bps_per_10pct_input_shock": -126.0,
                            "margin_correlation": -0.61,
                            "live_input_1y_chg_pct": 11.4,
                            "exposure_classification": "COST_HEADWIND",
                        }
                    ],
                },
            )
        if p == "/v1/research/alt/theme-triangulation":
            return httpx.Response(
                200,
                json={
                    "theme": "AI",
                    "companies": [
                        {
                            "ticker": "UPS",
                            "scores": {
                                "fundamental_reality_score": 35.0,
                                "alt_operational_score": 40.0,
                                "market_pricing_sentiment_score": 100.0,
                            },
                            "narrative_minus_reality_gap": 63.2,
                            "divergence_verdict": "NARRATIVE_AHEAD_OF_FUNDAMENTALS",
                        }
                    ],
                },
            )
        if p == "/v1/research/catalog/dataset-health":
            return httpx.Response(
                200,
                json={
                    "overall_status": "HEALTHY",
                    "healthy_planes": 11,
                    "total_planes_checked": 11,
                    "anomaly_count": 0,
                    "planes": [
                        {
                            "dataset_id": "market_benchmarks",
                            "max_date": "2026-12-21",
                            "staleness_days": 0,
                            "sla_days": 7,
                            "status": "HEALTHY",
                        }
                    ],
                },
            )
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    with OpenPIT(
        api_key="op_test_123",
        http_client=httpx.Client(base_url="https://api.ridireresearch.com", transport=transport),
    ) as pit:
        assert main(["--as-of", "2026-03-01", "--no-color", "port", "NVDA:50", "AMZN:50"], client=pit) == 0
        out_port = capsys.readouterr().out  # type: ignore[attr-defined]
        assert "OPENPIT <PORTFOLIO RISK>" in out_port
        assert "Reliability Gate: VERIFIED" in out_port
        assert "SURFACE CALM WARNING:" in out_port
        assert "2020 COVID Crash" in out_port

        assert main(["--as-of", "2026-03-01", "--no-color", "curve"], client=pit) == 0
        out_curve = capsys.readouterr().out  # type: ignore[attr-defined]
        assert "OPENPIT <YIELD CURVE>" in out_curve
        assert "+59.0 bps" in out_curve

        assert main(["--as-of", "2026-03-01", "--json", "vol", "^GSPC"], client=pit) == 0
        vol_json = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
        assert vol_json["cross_asset_vol_regime"]["spx_volatility_risk_premium_pts"] == 6.97

        assert main(["--as-of", "2026-03-01", "--no-color", "cost", "DAL"], client=pit) == 0
        out_cost = capsys.readouterr().out  # type: ignore[attr-defined]
        assert "COST_TAKER_VULNERABLE" in out_cost
        assert "HIGH_COMPRESSION_RISK" in out_cost

        assert main(["--as-of", "2026-03-01", "--no-color", "theme", "AI", "UPS"], client=pit) == 0
        out_theme = capsys.readouterr().out  # type: ignore[attr-defined]
        assert "NARRATIVE_AHEAD_OF_FUNDAMENTALS" in out_theme

        assert main(["--as-of", "2026-12-21", "--no-color", "health"], client=pit) == 0
        out_health = capsys.readouterr().out  # type: ignore[attr-defined]
        assert "market_benchmarks" in out_health
        assert "11/11" in out_health
