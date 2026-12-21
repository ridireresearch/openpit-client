"""OpenPIT Institutional Terminal CLI — interactive PIT research screens in your shell.

Zero extra dependencies (pure Python + httpx via openpit-client). Works in any terminal
with crisp emerald-and-obsidian ANSI tables, sparkbars, and ``--json`` scripting output.

Examples::

    openpit tearsheet AAPL
    openpit port NVDA:25 AMZN:25 AAPL:20 JPM:15 LLY:15
    openpit curve
    openpit vol ^GSPC
    openpit credit AAPL
    openpit pharma LLY
    openpit earnings NVDA
    openpit calendar NVDA AAPL LLY ABBV
    openpit screen --universe SPX --china-min 15 --sort china_exposure_pct
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from typing import Any

from openpit_client import OpenPIT, OpenPITError, __version__


class _Style:
    def __init__(self, enabled: bool) -> None:
        self.on = enabled

    def _w(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.on else text

    def bold(self, s: str) -> str:
        return self._w("1", s)

    def dim(self, s: str) -> str:
        return self._w("2", s)

    def emerald(self, s: str) -> str:
        return self._w("1;32", s)

    def amber(self, s: str) -> str:
        return self._w("33", s)

    def red(self, s: str) -> str:
        return self._w("1;31", s)

    def cyan(self, s: str) -> str:
        return self._w("36", s)


def _fmt_usd(val: Any) -> str:
    if val is None:
        return "—"
    v = float(val)
    av = abs(v)
    sign = "-" if v < 0 else ""
    if av >= 1e12:
        return f"{sign}${av / 1e12:.2f}T"
    if av >= 1e9:
        return f"{sign}${av / 1e9:.2f}B"
    if av >= 1e6:
        return f"{sign}${av / 1e6:.1f}M"
    return f"{sign}${av:,.0f}"


def _fmt_pct(val: Any, *, signed: bool = False, decimals: int = 2) -> str:
    if val is None:
        return "—"
    v = float(val)
    prefix = "+" if (signed and v > 0) else ""
    return f"{prefix}{v:.{decimals}f}%"


def _bar(pct: float, width: int = 20) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round(clamped / 100.0 * width))
    return "█" * filled + "░" * (width - filled)


def _header(st: _Style, tag: str, title: str, as_of: str) -> None:
    line = "═" * 78
    print(st.dim(line))
    print(f" {st.emerald(f'OPENPIT <{tag}>')}  {st.bold(title)}   {st.dim(f'AS OF {as_of}')}")
    print(st.dim(line))


def _parse_holdings(specs: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw in specs:
        if ":" in raw:
            t, w_s = raw.split(":", 1)
            out.append({"ticker": t.strip().upper(), "weight": float(w_s)})
        else:
            out.append({"ticker": raw.strip().upper(), "weight": 1.0})
    return out


def _cmd_tearsheet(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    tk = args.ticker.strip().upper()
    graph = pit.company_graph(ticker=tk, as_of=args.as_of, top_holders_limit=5)
    kpis = pit.industry_kpis(ticker=tk, as_of=args.as_of)
    payload = {"company_graph": graph, "industry_kpis": kpis}
    if args.json:
        return payload

    ent = graph.get("entity", {})
    _header(st, "DES / KG", f"{ent.get('ticker') or tk} — {ent.get('entity_name')}", args.as_of)
    print(
        f"  GICS: {st.cyan(str(ent.get('gics_sector') or '—'))} / {ent.get('gics_industry_group') or '—'}  "
        f"| Vertical: {st.emerald(str(kpis.get('vertical') or '—'))}  "
        f"| CIK: {ent.get('cik')}  | CUSIP: {ent.get('cusip') or '—'}"
    )

    derived = kpis.get("derived_ratios") or {}
    if derived:
        print(f"\n{st.bold('  INDUSTRY KPI RATIOS')}")
        for k, v in list(derived.items())[:8]:
            print(f"    {k:34s} {v}")

    ind = graph.get("industry_standardized") or {}
    if ind.get("by_sector_pct"):
        print(f"\n{st.bold('  REVENUE-STANDARDIZED INDUSTRY MIX (3-LEVEL TAXONOMY)')}")
        for sec, pct in ind["by_sector_pct"].items():
            print(f"    {sec:28s} {_bar(float(pct), 18)}  {float(pct):6.2f}%")

    geo = graph.get("geo_standardized") or {}
    if geo:
        print(f"\n{st.bold('  4-LEVEL GEOGRAPHIC REVENUE EXPOSURE')}")
        print(
            f"    US: {_fmt_pct(geo.get('us_exposure_pct'))}  |  "
            f"China: {_fmt_pct(geo.get('china_exposure_pct'))}  |  "
            f"Europe/EMEA: {_fmt_pct(geo.get('europe_emea_exposure_pct'))}  |  "
            f"HHI: {geo.get('geo_concentration_hhi')}"
        )

    prods = (graph.get("products_and_brands") or {}).get("xbrl_product_lines") or []
    if prods:
        print(f"\n{st.bold('  TOP PRODUCT / BRAND LINES (SEC XBRL)')}")
        for p in prods[:6]:
            print(
                f"    {str(p.get('product_line'))[:30]:30s} {_fmt_usd(p.get('revenue_usd')):>10s}  "
                f"({_fmt_pct(p.get('pct_revenue')):>6s})  YoY {_fmt_pct(p.get('yoy_revenue_growth_pct'), signed=True)}"
            )

    holders = (graph.get("ownership") or {}).get("top_13f_holders") or []
    if holders:
        print(f"\n{st.bold('  TOP FORM 13F INSTITUTIONAL HOLDERS')}")
        for h in holders[:5]:
            print(
                f"    {str(h.get('manager_name'))[:38]:38s}  "
                f"{_fmt_usd(h.get('value_usd')):>10s}  ({_fmt_pct(h.get('pct_of_13f_shares'))})"
            )
    return None


def _cmd_port(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    holdings = _parse_holdings(args.holdings)
    risk = pit.portfolio_risk(
        holdings,
        as_of=args.as_of,
        lookback_days=args.lookback,
        benchmark=args.benchmark,
        portfolio_nav_usd=args.nav,
    )
    expo = pit.portfolio_exposure(holdings, as_of=args.as_of)
    payload = {"portfolio_risk": risk, "portfolio_exposure": expo}
    if args.json:
        return payload

    _header(st, "PORTFOLIO RISK", f"Portfolio Risk, Regime Attribution & Crisis Stress ({len(holdings)} holdings)", args.as_of)
    rs = risk.get("risk_summary", {})
    fs = risk.get("factor_sensitivities", {})
    rg = risk.get("reliability_gate") or {}
    if rg:
        g_status = str(rg.get("status") or "VERIFIED")
        g_badge = st.emerald(g_status) if g_status == "VERIFIED" else (st.red(g_status) if g_status == "ABSTAIN" else st.amber(g_status))
        print(
            f"  Reliability Gate: {g_badge}  |  "
            f"Weight Coverage: {_fmt_pct(rg.get('weight_coverage_pct'), decimals=1)}  |  "
            f"Lookback: {rg.get('lookback_trading_days')}d"
        )
        if rg.get("abstention_reason"):
            print(f"  {st.red('ABSTAIN REASON:')} {rg['abstention_reason']}")
    print(
        f"  Ann Ret: {st.emerald(_fmt_pct(rs.get('annualized_return_pct'), signed=True))}  |  "
        f"Ann Vol: {st.amber(_fmt_pct(rs.get('annualized_volatility_pct')))}  |  "
        f"Sharpe: {rs.get('sharpe_ratio_rf0')}  |  "
        f"Max DD: {st.red(_fmt_pct(rs.get('max_drawdown_pct')))}"
    )
    print(
        f"  95% VaR/CVaR: {_fmt_pct(rs.get('var_95_1d_pct'))} / {_fmt_pct(rs.get('cvar_95_1d_pct'))}  |  "
        f"99% VaR/CVaR: {_fmt_pct(rs.get('var_99_1d_pct'))} / {_fmt_pct(rs.get('cvar_99_1d_pct'))}  |  "
        f"Beta({args.benchmark}): {fs.get('market_beta_spx')}"
    )
    print(
        f"  Effective N: {rs.get('effective_n_positions')}  |  "
        f"Div Ratio: {rs.get('diversification_ratio')}x  |  "
        f"DTL(10% ADV): {rs.get('weighted_days_to_liquidate_10pct_adv')}d"
    )

    rcmp = risk.get("regime_risk_comparison") or {}
    rvf = risk.get("risk_verdict_facts") or {}
    if rcmp.get("calm_regime") and rcmp.get("stress_regime"):
        cr, sr = rcmp["calm_regime"], rcmp["stress_regime"]
        print(f"\n{st.bold('  CALM VS. STRESS REGIME RISK (ANTI-SURFACE-CALM)')}")
        print(
            f"    Calm ({cr.get('trading_days')}d):   Vol {_fmt_pct(cr.get('ann_vol_pct'))}  |  "
            f"Avg Corr {cr.get('avg_pairwise_corr')}  |  Div Ratio {cr.get('diversification_ratio')}x"
        )
        print(
            f"    Stress ({sr.get('trading_days')}d): Vol {st.red(_fmt_pct(sr.get('ann_vol_pct')))}  |  "
            f"Avg Corr {st.amber(str(sr.get('avg_pairwise_corr')))}  |  Div Ratio {sr.get('diversification_ratio')}x"
        )
        print(
            f"    Up/Down Beta: {rcmp.get('upside_beta')} / {rcmp.get('downside_beta')}  |  "
            f"Corr Spike: {rcmp.get('correlation_spike_stress_minus_calm')}  |  "
            f"Tail Fatness(99%): {rcmp.get('tail_fatness_ratio_99_vs_gaussian')}x Gaussian"
        )
        if rvf.get("surface_calm_warning"):
            print(f"    {st.amber('SURFACE CALM WARNING:')} {rvf.get('surface_calm_reason')}")

    print(f"\n{st.bold('  RISK CONTRIBUTION BY HOLDING')}")
    for h in risk.get("holdings_risk_attribution", [])[:10]:
        pr = float(h.get("pct_of_total_risk") or 0.0)
        print(
            f"    {str(h['ticker']):6s}  Wt {float(h['weight_pct']):5.1f}%  |  "
            f"Risk {pr:5.1f}% {_bar(pr, 16)}  |  Vol {float(h['standalone_vol_pct']):5.1f}%  Beta {h.get('beta_to_benchmark')}"
        )

    geo = expo.get("portfolio_geo_exposure") or {}
    ind = expo.get("portfolio_industry_exposure") or {}
    print(f"\n{st.bold('  LOOK-THROUGH GEO & REVENUE-STANDARDIZED SECTORS')}")
    print(
        f"    US: {_fmt_pct(geo.get('us_exposure_pct'))}  |  "
        f"China: {st.amber(_fmt_pct(geo.get('china_exposure_pct')))}  |  "
        f"Europe/EMEA: {_fmt_pct(geo.get('europe_emea_exposure_pct'))}  |  "
        f"Intl ex-US: {_fmt_pct(geo.get('intl_ex_us_pct'))}"
    )
    for sec, pct in list((ind.get("by_revenue_standardized_sector_pct") or {}).items())[:5]:
        gics_p = (ind.get("by_gics_sector_pct") or {}).get(sec, 0.0)
        print(f"    {sec:26s} Rev-Std: {float(pct):5.1f}%  (Headline GICS: {float(gics_p):5.1f}%)")

    replays = risk.get("crisis_stress_replays") or []
    if replays:
        print(f"\n{st.bold('  HISTORICAL CRISIS STRESS REPLAYS')}")
        for c in replays:
            pr = float(c["estimated_portfolio_return_pct"])
            br = float(c["benchmark_return_pct"])
            rel = float(c["relative_outperformance_pct"])
            rel_s = st.emerald(f"{rel:+.2f}%") if rel >= 0 else st.red(f"{rel:+.2f}%")
            print(f"    {str(c['label'])[:38]:38s}  Port: {st.red(f'{pr:+.2f}%'):>18s}  Bench: {br:+.2f}%  Rel: {rel_s}")
    return None


def _cmd_curve(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    rc = pit.rates_curve(as_of=args.as_of)
    if args.json:
        return rc

    _header(st, "YIELD CURVE", f"US Treasury Nominal, Real TIPS & Breakeven Curves ({rc.get('curve_regime')})", args.as_of)
    print(f"  {'TENOR':8s} {'YIELD':>8s} {'1W':>8s} {'1M':>8s} {'3M':>8s} {'1Y':>8s} {'5Y PCT':>8s}")
    for row in rc.get("nominal_treasury_curve", []):
        def _bp(x: Any) -> str:
            return f"{float(x):+.0f}bp" if x is not None else "—"
        print(
            f"  {row['tenor']:8s} {float(row['yield_pct']):7.2f}% {_bp(row.get('chg_1w_bps')):>8s} "
            f"{_bp(row.get('chg_1m_bps')):>8s} {_bp(row.get('chg_3m_bps')):>8s} "
            f"{_bp(row.get('chg_1y_bps')):>8s} {str(row.get('percentile_5y')) + '%':>8s}"
        )

    geom = rc.get("curve_geometry") or {}
    print(f"\n{st.bold('  CURVE GEOMETRY & 5Y Z-SCORES')}")
    for k in ("2s10s", "3m10y", "5s30s"):
        g = geom.get(k)
        if g:
            print(f"    {k:10s} {float(g['spread_bps']):+6.1f} bps  (1M: {g.get('chg_1m_bps')}bp | 5Y Z: {g.get('zscore_5y')} | 20Y Pct: {g.get('percentile_20y')}%)")
    fly = geom.get("2s5s10s_butterfly")
    if fly:
        print(f"    {'2s5s10s':10s} {float(fly['butterfly_bps']):+6.1f} bps  (5Y Z: {fly.get('zscore_5y')} | 20Y Pct: {fly.get('percentile_20y')}%)")

    print(f"\n{st.bold('  POLICY & CREDIT STRESS (20Y PERCENTILES)')}")
    for k, v in (rc.get("policy_and_credit_stress") or {}).items():
        print(f"    {k:24s} {v['value']:>8}  (20Y Pct: {v.get('percentile_20y')}%)")
    return None


def _cmd_vol(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    tgt = args.target.strip().upper()
    kw = {"symbol": tgt} if (tgt.startswith("^") or tgt in {"TLT", "HYG", "GLD", "UUP", "SPY", "QQQ", "IWM"}) else {"ticker": tgt}
    va = pit.volatility_analytics(as_of=args.as_of, lookback_years=args.years, **kw)
    if args.json:
        return va

    _header(st, "VOLATILITY", f"Realized Volatility Cones, OHLC Estimators & VRP — {va.get('target')}", args.as_of)
    o21 = va.get("ohlc_estimators_21d") or {}
    print(
        f"  21D Close: {st.emerald(_fmt_pct(o21.get('close_to_close_21d_pct')))}  |  "
        f"Parkinson: {_fmt_pct(o21.get('parkinson_high_low_21d_pct'))}  |  "
        f"Garman-Klass: {_fmt_pct(o21.get('garman_klass_ohlc_21d_pct'))}"
    )
    print(f"\n  {'WINDOW':>8s} {'CURRENT':>9s} {'PCTILE':>8s} {'P10':>8s} {'MEDIAN':>8s} {'P90':>8s} {'MAX':>8s}")
    for c in va.get("volatility_cones", []):
        print(
            f"  {str(c['window_days']) + 'D':>8s} {c['current_vol_pct']:8.2f}% {str(c['current_percentile']) + '%':>8s} "
            f"{c['p10_pct']:7.2f}% {c['median_pct']:7.2f}% {c['p90_pct']:7.2f}% {c['max_pct']:7.2f}%"
        )
    mv = va.get("cross_asset_vol_regime") or {}
    if mv:
        print(f"\n{st.bold('  CROSS-ASSET MACRO VOL REGIME')}")
        print(
            f"    VIX: {mv.get('vix_level')}  |  MOVE: {mv.get('move_bond_vol_level')} "
            f"(MOVE/VIX: {mv.get('move_to_vix_ratio')}x)  |  "
            f"SPX VRP: {st.emerald(str(mv.get('spx_volatility_risk_premium_pts')) + ' pts')}  |  "
            f"60D SPX-TLT Corr: {mv.get('stock_bond_60d_corr_spx_tlt')}"
        )
    return None


def _cmd_credit(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    tk = args.ticker.strip().upper()
    mc = pit.merton_credit(ticker=tk, as_of=args.as_of)
    dr = pit.dilution_radar(ticker=tk, as_of=args.as_of)
    payload = {"merton_credit": mc, "dilution_radar": dr}
    if args.json:
        return payload

    _header(st, "CREDIT", f"{tk} — Structural Credit (Merton DTD) & Dilution Radar", args.as_of)
    mm = mc.get("merton_structural_model") or {}
    lv = mc.get("leverage_and_coverage") or {}
    print(
        f"  Credit Regime: {st.emerald(str(mc.get('credit_regime')))}  |  "
        f"Synthetic Rating: {st.bold(str(mc.get('synthetic_credit_rating') or '—'))}  |  "
        f"Merton DTD: {mm.get('distance_to_default_sigma')}σ  |  "
        f"1Y PD: {_fmt_pct(mm.get('implied_1y_default_prob_pct'), decimals=4)}"
    )
    print(
        f"  Total Debt: {_fmt_usd(lv.get('total_debt_usd'))}  |  Net Debt: {_fmt_usd(lv.get('net_debt_usd'))}  |  "
        f"EBIT/Int: {lv.get('interest_coverage_ebit_x')}x  |  NetDebt/EBITDA: {lv.get('net_debt_to_ebitda_x')}x"
    )
    sb = dr.get("share_count_and_buybacks") or {}
    sec = dr.get("sec_offering_and_presale_summary") or {}
    print(f"\n{st.bold('  DILUTION, BUYBACKS & FORM 144 RADAR')}  ({dr.get('dilution_verdict')})")
    print(
        f"    1Y Share Chg: {_fmt_pct(sb.get('share_count_change_1y_pct'), signed=True)}  |  "
        f"3Y Share Chg: {_fmt_pct(sb.get('share_count_change_3y_pct'), signed=True)}  |  "
        f"Buybacks: {_fmt_usd(sb.get('annual_buybacks_usd'))}  |  SBC: {_fmt_usd(sb.get('annual_sbc_usd'))}  |  "
        f"BB/SBC: {sb.get('buyback_to_sbc_ratio')}x"
    )
    print(
        f"    Form 144 Pre-Sales: {sec.get('form_144_presale_notices')}  |  "
        f"S-3/F-3 Shelves: {sec.get('active_s3_f3_shelf_filings')}  |  "
        f"424B5 ATM Offerings: {sec.get('prospectus_424b5_offerings')}"
    )
    return None


def _cmd_pharma(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    tk = args.ticker.strip().upper()
    ob = pit.pharma_products(ticker=tk, as_of_date=args.as_of, limit=args.limit)
    if args.json:
        return ob

    _header(st, "FDA LOE", f"{tk} — Official FDA Orange Book Approved Drugs & Patent Cliffs", args.as_of)
    print(
        f"  Approved Drugs: {ob.get('drug_count')}  |  "
        f"Patent-Protected: {st.emerald(str(ob.get('patent_protected_count')))}  |  "
        f"LOE Within 3Y: {st.amber(str(ob.get('upcoming_loe_within_3y')))}"
    )
    print(f"\n  {'BRAND':24s} {'INGREDIENT':26s} {'EFF. LOE':12s} {'YRS':>6s} {'GENERICS':>8s}")
    for p in ob.get("products", [])[: args.limit]:
        print(
            f"  {str(p['trade_name'])[:24]:24s} {str(p['ingredient'])[:26]:26s} "
            f"{str(p.get('effective_loe_date') or '—'):12s} {str(p.get('years_to_loe') or '—'):>6s} "
            f"{int(p.get('approved_generic_count') or 0):>8d}"
        )
    return None


def _cmd_earnings(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    tk = args.ticker.strip().upper()
    ea = pit.earnings_analytics(ticker=tk, as_of=args.as_of, limit=args.limit)
    if args.json:
        return ea

    _header(st, "EARNINGS", f"{tk} — Earnings Reaction Matrix, Gap/Fade & PEAD", args.as_of)
    sm = ea.get("summary") or {}
    print(
        f"  Session: {sm.get('dominant_session')}  |  "
        f"Avg |1D Move|: {st.amber(_fmt_pct(sm.get('avg_abs_1d_move_pct')))}  |  "
        f"Pos Hit Rate: {_fmt_pct(sm.get('positive_1d_hit_rate_pct'), decimals=1)}  |  "
        f"5D PEAD: {_fmt_pct(sm.get('avg_5d_pead_pct'), signed=True)}  |  "
        f"21D PEAD: {_fmt_pct(sm.get('avg_21d_pead_pct'), signed=True)}"
    )
    print(f"\n  {'FILING DATE':12s} {'SESS':6s} {'1D MOVE':>9s} {'GAP':>8s} {'INTRADAY':>9s} {'5D PEAD':>9s} {'GUIDANCE':11s}")
    for ev in ea.get("events", [])[: args.limit]:
        print(
            f"  {str(ev['filing_date']):12s} {str(ev['earnings_session']):6s} "
            f"{_fmt_pct(ev.get('reaction_1d_pct'), signed=True):>9s} "
            f"{_fmt_pct(ev.get('overnight_gap_pct'), signed=True):>8s} "
            f"{_fmt_pct(ev.get('intraday_drift_pct'), signed=True):>9s} "
            f"{_fmt_pct(ev.get('pead_5d_post_reaction_pct'), signed=True):>9s} "
            f"{str(ev.get('guidance_signal') or 'NONE'):11s}"
        )
    return None


def _cmd_calendar(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    tks = [t.strip().upper() for t in args.tickers]
    cal = pit.catalyst_calendar(tks, as_of=args.as_of, horizon_days=args.horizon)
    if args.json:
        return cal

    _header(st, "CALENDAR", f"Watchlist Catalyst Calendar ({len(tks)} tickers, +{args.horizon}d)", args.as_of)
    for c in cal.get("catalysts", [])[:25]:
        ctype = f"{str(c['catalyst_type']):22s}"
        print(
            f"  {str(c['expected_date']):12s} (+{int(c['days_from_as_of']):3d}d)  "
            f"{st.cyan(ctype)}  {c['title']}"
        )
    return None


def _cmd_screen(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    flt: dict[str, Any] = {}
    if args.china_min is not None:
        flt["china_exposure_pct_min"] = args.china_min
    if args.rule40_min is not None:
        flt["rule_of_40_min"] = args.rule40_min
    if args.sbc_max is not None:
        flt["sbc_pct_revenue_max"] = args.sbc_max
    if args.pe_max is not None:
        flt["pe_max"] = args.pe_max
    if args.roe_min is not None:
        flt["roe_min"] = args.roe_min
    res = pit.call_tool(
        "screen_equities",
        {
            "operation": "us",
            "universe": args.universe.upper(),
            "as_of": args.as_of,
            "filters": flt,
            "sort_by": args.sort,
            "limit": args.limit,
        },
    )
    if args.json:
        return res

    rows = res.get("results", res) if isinstance(res, dict) else res
    _header(st, "SCREENER", f"Equity Screener ({args.universe.upper()}, sort={args.sort})", args.as_of)
    print(f"  {'TICKER':8s} {'SECTOR':22s} {'P/E':>7s} {'CHINA%':>8s} {'RULE40':>8s} {'SBC%':>7s} {'F-SCR':>6s}")
    for r in (rows or [])[: args.limit]:
        print(
            f"  {str(r.get('ticker') or '—'):8s} {str(r.get('sector') or '—')[:22]:22s} "
            f"{str(round(r['pe'], 1)) if r.get('pe') is not None else '—':>7s} "
            f"{_fmt_pct(r.get('china_exposure_pct'), decimals=1):>8s} "
            f"{str(r.get('rule_of_40') or '—'):>8s} "
            f"{_fmt_pct(r.get('sbc_pct_revenue'), decimals=1):>7s} "
            f"{str(r.get('piotroski_f') or '—'):>6s}"
        )
    return None


def _cmd_cost(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    tk = args.ticker.strip().upper()
    ce = pit.cost_input_exposure(ticker=tk, as_of=args.as_of, lookback_years=args.years)
    if args.json:
        return ce

    _header(st, "COST INPUT", f"{tk} — Cost-Input Margin Sensitivity & Pricing Power", args.as_of)
    warn = ce.get("margin_compression_early_warning") or {}
    print(
        f"  Pricing Power: {st.emerald(str(ce.get('pricing_power_pass_through_score')) + '/100')} "
        f"({ce.get('pricing_power_tier')})  |  Latest GM: {_fmt_pct(ce.get('latest_gross_margin_pct'))}  |  "
        f"Compression Risk: {st.amber(str(warn.get('status')))} ({warn.get('estimated_live_headwind_bps')} bps)"
    )
    print(f"\n  {'INPUT':26s} {'SYM':8s} {'BPS/+10%':>10s} {'CORR':>7s} {'1Y CHG':>9s} {'CLASS':18s}")
    for s in ce.get("input_cost_sensitivities", []):
        bps = s.get("margin_bps_per_10pct_input_shock")
        bps_s = f"{float(bps):+.1f}bp" if bps is not None else "—"
        print(
            f"  {str(s['input_id'])[:26]:26s} {str(s['symbol']):8s} {bps_s:>10s} "
            f"{str(s.get('margin_correlation') or '—'):>7s} {_fmt_pct(s.get('live_input_1y_chg_pct'), signed=True):>9s} "
            f"{str(s.get('exposure_classification')):18s}"
        )
    return None


def _cmd_theme(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    tks = [t.strip().upper() for t in args.tickers]
    tt = pit.theme_triangulation(args.theme, tks, as_of=args.as_of, lookback_days=args.lookback)
    if args.json:
        return tt

    _header(st, "THEME", f"3-Pillar Thematic Triangulation — '{tt.get('theme')}' ({len(tks)} tickers)", args.as_of)
    print(f"  {'TICKER':8s} {'FUND':>6s} {'ALT':>6s} {'MKT':>6s} {'GAP':>7s} {'VERDICT':32s}")
    for c in tt.get("companies", []):
        sc = c.get("scores") or {}
        gap = float(c.get("narrative_minus_reality_gap") or 0.0)
        v = str(c.get("divergence_verdict"))
        v_s = st.emerald(v) if v == "UNDERPRICED_FUNDAMENTAL_ADOPTION" else (st.amber(v) if v == "NARRATIVE_AHEAD_OF_FUNDAMENTALS" else v)
        print(
            f"  {str(c['ticker']):8s} {float(sc.get('fundamental_reality_score') or 0):6.1f} "
            f"{float(sc.get('alt_operational_score') or 0):6.1f} {float(sc.get('market_pricing_sentiment_score') or 0):6.1f} "
            f"{gap:+7.1f}  {v_s}"
        )
    return None


def _cmd_health(pit: OpenPIT, args: argparse.Namespace, st: _Style) -> Any:
    dh = pit.dataset_health(as_of=args.as_of)
    if args.json:
        return dh

    _header(st, "HEALTH", f"Dataset Freshness SLAs & Coverage Anomalies ({dh.get('overall_status')})", args.as_of)
    print(f"  Healthy Planes: {dh.get('healthy_planes')}/{dh.get('total_planes_checked')}  |  Anomalies: {dh.get('anomaly_count')}")
    print(f"\n  {'DATASET':32s} {'MAX DATE':12s} {'STALE':>7s} {'SLA':>6s} {'STATUS':14s}")
    for p in dh.get("planes", []):
        st_s = str(p.get("status"))
        badge = st.emerald(st_s) if st_s == "HEALTHY" else st.amber(st_s)
        print(
            f"  {str(p['dataset_id'])[:32]:32s} {str(p.get('max_date') or '—'):12s} "
            f"{str(p.get('staleness_days')) + 'd':>7s} {str(p.get('sla_days')) + 'd':>6s} {badge}"
        )
    return None


def build_parser() -> argparse.ArgumentParser:
    today_s = date.today().isoformat()
    p = argparse.ArgumentParser(
        prog="openpit",
        description="OpenPIT Institutional Terminal CLI (point-in-time screens for quants & analysts).",
    )
    p.add_argument("--version", action="version", version=f"openpit-client {__version__}")
    p.add_argument("--api-key", default=None, help="OpenPIT API key (or set OPENPIT_API_KEY).")
    p.add_argument("--base-url", default=None, help="Override API base URL.")
    p.add_argument("--as-of", default=today_s, help=f"Strict PIT cutoff date YYYY-MM-DD (default: {today_s}).")
    p.add_argument("--json", action="store_true", help="Emit raw JSON for piping/scripting.")
    p.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")

    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("tearsheet", help="1-call company knowledge graph, sector KPIs, segments & 13F holders.")
    sp.add_argument("ticker", help="US ticker symbol (e.g. AAPL).")

    sp = sub.add_parser("port", help="Portfolio VaR/CVaR, calm/stress regime risk, reliability gate & crisis replays.")
    sp.add_argument("holdings", nargs="+", help="Holdings as TICKER:WEIGHT (e.g. NVDA:25 AMZN:25 AAPL:20).")
    sp.add_argument("--lookback", type=int, default=252, help="Trading-day lookback (default: 252).")
    sp.add_argument("--benchmark", default="^GSPC", help="Benchmark symbol (default: ^GSPC).")
    sp.add_argument("--nav", type=float, default=10_000_000.0, help="Portfolio NAV USD for liquidity DTL.")

    sub.add_parser("curve", help="Nominal/TIPS/Breakeven yield curves, butterfly & credit cycle.")

    sp = sub.add_parser("vol", help="Realized volatility cones (10D..252D), OHLC vol & VRP.")
    sp.add_argument("target", help="Ticker or benchmark symbol (e.g. ^GSPC, NVDA, TLT).")
    sp.add_argument("--years", type=int, default=5, help="Lookback years for vol cones (default: 5).")

    sp = sub.add_parser("credit", help="KMV-Merton DTD, synthetic rating, Form 144 & dilution radar.")
    sp.add_argument("ticker", help="US ticker symbol (e.g. AAPL, F, PLTR).")

    sp = sub.add_parser("pharma", help="Official FDA Orange Book approved drugs & patent LOE cliffs.")
    sp.add_argument("ticker", help="Biopharma ticker (e.g. LLY, ABBV, PFE).")
    sp.add_argument("--limit", type=int, default=12, help="Max drug rows to print.")

    sp = sub.add_parser("earnings", help="Historical 1D move, gap/fade, 5D/21D PEAD & guidance.")
    sp.add_argument("ticker", help="US ticker symbol (e.g. NVDA).")
    sp.add_argument("--limit", type=int, default=12, help="Max earnings events.")

    sp = sub.add_parser("calendar", help="Watchlist earnings, ex-dividend & FDA LOE catalyst calendar.")
    sp.add_argument("tickers", nargs="+", help="Watchlist tickers (e.g. NVDA AAPL LLY ABBV).")
    sp.add_argument("--horizon", type=int, default=120, help="Forward horizon in days (default: 120).")

    sp = sub.add_parser("screen", help="Cross-sectional PIT equity screener (GEO, Rule of 40, SBC, P/E).")
    sp.add_argument("--universe", default="SPX", help="Index universe: SPX, NDX, RAY.")
    sp.add_argument("--china-min", type=float, default=None, help="Min China revenue exposure %%.")
    sp.add_argument("--rule40-min", type=float, default=None, help="Min Rule of 40 score.")
    sp.add_argument("--sbc-max", type=float, default=None, help="Max SBC %% of revenue.")
    sp.add_argument("--pe-max", type=float, default=None, help="Max P/E ratio.")
    sp.add_argument("--roe-min", type=float, default=None, help="Min ROE (decimal).")
    sp.add_argument("--sort", default="piotroski_f", help="Sort column (default: piotroski_f).")
    sp.add_argument("--limit", type=int, default=15, help="Max rows to display.")

    sp = sub.add_parser("cost", help="Cost-input margin sensitivity (oil/copper/PPI/wages) & pricing power.")
    sp.add_argument("ticker", help="US ticker symbol (e.g. DAL, CAT, AAPL).")
    sp.add_argument("--years", type=int, default=10, help="Lookback years (default: 10).")

    sp = sub.add_parser("theme", help="3-pillar thematic triangulation separating hype from fundamental adoption.")
    sp.add_argument("theme", help="Theme keyword (e.g. 'AI', 'data center', 'GLP-1', 'tariff').")
    sp.add_argument("tickers", nargs="+", help="1-25 tickers to compare.")
    sp.add_argument("--lookback", type=int, default=365, help="Filing lookback days (default: 365).")

    sub.add_parser("health", help="Automated dataset freshness SLAs, coverage anomalies & release changelog.")

    return p


def main(argv: list[str] | None = None, *, client: OpenPIT | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    st = _Style(enabled=(not args.no_color and not args.json and sys.stdout.isatty()))

    handlers = {
        "tearsheet": _cmd_tearsheet,
        "port": _cmd_port,
        "curve": _cmd_curve,
        "vol": _cmd_vol,
        "credit": _cmd_credit,
        "pharma": _cmd_pharma,
        "earnings": _cmd_earnings,
        "calendar": _cmd_calendar,
        "screen": _cmd_screen,
        "cost": _cmd_cost,
        "theme": _cmd_theme,
        "health": _cmd_health,
    }

    try:
        if client is not None:
            out = handlers[args.command](client, args, st)
        else:
            kwargs: dict[str, Any] = {}
            if args.api_key:
                kwargs["api_key"] = args.api_key
            if args.base_url:
                kwargs["base_url"] = args.base_url
            with OpenPIT(**kwargs) as pit:
                out = handlers[args.command](pit, args, st)
        if out is not None:
            print(json.dumps(out, indent=2, default=str))
        return 0
    except OpenPITError as exc:
        print(f"OpenPIT error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
