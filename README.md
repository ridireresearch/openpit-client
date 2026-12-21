# openpit-client

Official lightweight Python SDK for **OpenPIT by Ridire Research**.

Financial AI workflows face a **two-layer look-ahead trap**: overwritten historical databases *and* LLM weights that already memorized past market outcomes. OpenPIT solves both by enforcing strict bitemporal PIT visibility at the schema layer while letting Claude, Codex, Gemini, or Python orchestrate deterministic quantitative pipelines over 38+ years of SEC & global equity data, all 11 GICS industry KPIs, 4-level GEO & 3-level revenue-standardized industry segments, cost-input pricing power, 3-pillar thematic triangulation, automated dataset SLA monitoring, look-through portfolio attribution, 1-call PIT company knowledge graphs, FDA Orange Book drug/LOE cliffs, survivorship-free index universes, 215 PIT macro series (724k ALFRED vintages), 214 benchmarks (1885–2026), smart-money flows (13F, Form 4, short interest, dark pool), ML-ready & factor Apache Parquet panels (up to 507 columns for Polars, pandas, PyArrow & ArcticDB), 13 zero-dependency executable leak & signal-additivity guards (`openpit_client.audit`), and **14 consolidated read-only MCP tools (backing all 97 research operations)**.

- **Website & Free 7-Day Trial:** https://getopenpit.com
- **Docs:** https://getopenpit.com/docs/
- **Remote MCP Endpoint:** `https://api.ridireresearch.com/mcp`

## Installation

```bash
pip install openpit-client
```

## Interactive Terminal CLI (`openpit`)

Installing `openpit-client` also installs the `openpit` interactive shell CLI (zero extra dependencies — supports `--as-of YYYY-MM-DD` and `--json`):

```bash
openpit tearsheet AAPL                                      # Company graph, sector KPIs, segments/GEO, 13F
openpit port NVDA:25 AMZN:25 AAPL:20 JPM:15 LLY:15          # Portfolio VaR/CVaR, risk attr, 2008/2020/2022 stress
openpit curve                                               # Nominal/TIPS/Breakeven yield curves & butterfly
openpit vol ^GSPC                                           # 10D..252D vol cones, Garman-Klass OHLC & VRP
openpit credit AAPL                                         # KMV-Merton DTD, rating, Form 144 & buybacks
openpit pharma LLY                                          # FDA Orange Book approved drugs & patent LOE cliffs
openpit earnings NVDA                                       # Earnings 1D move, gap/fade, 5D/21D PEAD & guidance
openpit calendar NVDA AAPL LLY ABBV                         # Watchlist earnings, ex-div & patent LOE calendar
openpit cost DAL                                            # Cost-input margin sensitivity & pricing-power score
openpit theme AI NVDA MSFT AMZN IBM UPS                     # 3-pillar theme triangulation (hype vs. reality)
openpit health                                              # Automated dataset freshness SLAs & anomaly audit
openpit screen --universe SPX --china-min 15 --sort china_exposure_pct
```

Install optional DataFrame extras for zero-copy Parquet loading:

```bash
pip install "openpit-client[polars]"   # Polars DataFrames
pip install "openpit-client[pandas]"   # pandas DataFrames (includes pyarrow)
pip install "openpit-client[pyarrow]"  # PyArrow Tables
pip install "openpit-client[all]"      # Polars + pandas + PyArrow
```

## Quickstart

Set your API key once in your environment (`export OPENPIT_API_KEY="op_..."`) or pass `api_key="..."` directly:

```python
from openpit_client import OpenPIT

with OpenPIT() as pit:
    # 1. Survivorship-free S&P 500 constituents on June 30, 2008
    # (includes Wachovia, WaMu, Lehman Brothers before their late-2008 exits)
    spx_2008 = pit.universe("SPX", as_of="2008-06-30")
    print(f"SPX members on 2008-06-30: {spx_2008['total_members']}")

    # 2. Strictly point-in-time SEC fundamentals with clickable SEC EDGAR provenance URLs
    rev = pit.fundamentals(
        tickers=["NVDA", "AAPL"],
        metrics=["std.income.revenue", "std.income.operating_income"],
        public_as_of="2020-03-23T23:59:59Z",
    )
    first = rev["observations"][0]
    print(first["metric_id"], first["value_numeric"], first["sec_filing_url"])
```

## Stream ML-Ready Parquet Panels

Pull a 416-feature (507-column) institutional PIT panel directly into Polars, pandas, PyArrow, ArcticDB, or a local `.parquet` file in one API call:

```python
from openpit_client import OpenPIT

with OpenPIT() as pit:
    # Direct into Polars
    df = pit.panel(
        universe="SPX",
        as_of_dates=["2024-03-15", "2024-06-14"],
        metric_preset="institutional_full",
        include_prices_and_ratios=True,
        response_format="polars",
    )
    print(df.shape)

    # Or save straight to disk as zstd-compressed Parquet
    path = pit.panel(
        universe="SPX",
        as_of_dates=["2024-03-15"],
        metric_preset="core_valuation",
        response_format="parquet",
        output_path="spx_core_20240315.parquet",
    )
    print(f"Saved {path}")
```

## Zero-Dependency Executable Leak Guards (`openpit_client.audit`)

Prove your local Python features, scalers, and backtests have zero look-ahead bias, cross-entity `.groupby()` bleed, or cost-curve collapse in <20 ms (pure Python stdlib — works with `pandas`, `polars`, `numpy`, or plain dicts/lists):

```python
from openpit_client.audit import AuditBundle, check

report = check(
    AuditBundle(
        panel=df,
        signal_fn=my_signal_fn,
        returns=oos_monthly_returns,
        turnover=0.25,
        rf=0.045,
        rf_unit="annualized",
        periods_per_year=12,
        cost_floor_bps=15.0,
    )
)
print(
    report.summary(
        required=[
            "assert_causal",
            "assert_group_isolation",
            "check_pit_timestamps",
            "check_panel_coverage",
            "cost_curve",
        ]
    )
)
```

Every guard emits `PASS`, `FAIL`, or `INCOMPLETE` with structured remediation hints and rolls up to `PROMOTE`, `FAIL`, or `WITHHELD` (missing inputs never silently pass).

## Industry KPIs, Look-Through Exposure, Knowledge Graph & FDA LOE Cliffs

```python
from openpit_client import OpenPIT

with OpenPIT() as pit:
    # All 11 GICS sector KPIs (Banks, REITs, SaaS, Energy, Utilities, Retail, Healthcare + FDA LOE, etc.)
    jpm = pit.industry_kpis(ticker="JPM", as_of="2026-03-01")
    # 4-level GEO & 3-level revenue-standardized industry segments
    amzn = pit.segment_analytics(ticker="AMZN", as_of="2026-03-01")
    # Portfolio look-through GEO (China/US/EMEA) & revenue-weighted sector attribution
    port = pit.portfolio_exposure(
        [{"ticker": "NVDA", "weight": 0.5}, {"ticker": "AMZN", "weight": 0.5}],
        as_of="2026-03-01",
    )
    # 1-call PIT Company Knowledge Graph (products/brands, segments, supply chain, debt, 13F/13D)
    graph = pit.company_graph(ticker="AAPL", as_of="2026-03-01")
    # Official FDA Orange Book approved drugs, patent expiration (LOE) cliffs & generic counts
    lly = pit.pharma_products(ticker="LLY", as_of_date="2026-03-01")
    # Factor panel with GEO & sector KPIs streamed directly into Polars via Parquet
    fp = pit.factor_panel(
        as_of_date="2026-03-01",
        universe="SPX",
        include_geo_and_sector_kpis=True,
        response_format="polars",
    )
    # Institutional portfolio risk, VaR/CVaR, marginal risk contribution & 2008/2020/2022 crisis stress replays
    risk = pit.portfolio_risk(
        [{"ticker": "NVDA", "weight": 0.5}, {"ticker": "AMZN", "weight": 0.5}],
        as_of="2026-03-01",
    )
    # KMV-Merton Distance-to-Default & Form 144 / S-3 dilution radar
    credit = pit.merton_credit(ticker="F", as_of="2026-03-01")
    dil = pit.dilution_radar(ticker="AAPL", as_of="2026-03-01")
    # Earnings reaction matrix (1D move / PEAD) & watchlist catalyst calendar
    ern = pit.earnings_analytics(ticker="NVDA", as_of="2026-03-01")
    cal = pit.catalyst_calendar(["NVDA", "AAPL", "LLY"], as_of="2026-03-01")
    # Cross-sector R&D velocity & patent/IP analytics
    ip = pit.patent_analytics(ticker="NVDA", as_of="2026-03-01")
    # Nominal/TIPS/Breakeven yield curves & realized volatility cones/VRP
    curve = pit.rates_curve(as_of="2026-03-01")
    vol = pit.volatility_analytics(symbol="^GSPC", as_of="2026-03-01")
    # Cost-input pricing power, 3-pillar thematic triangulation & dataset freshness SLA health
    cost = pit.cost_input_exposure(ticker="DAL", as_of="2026-03-01")
    theme = pit.theme_triangulation("AI", ["NVDA", "MSFT", "IBM", "UPS"], as_of="2026-03-01")
    health = pit.dataset_health()
```

## Call Any of the 14 Consolidated MCP Tools (or 97 Underlying Operations) from Python

Every tool exposed on the OpenPIT Remote MCP server (`https://api.ridireresearch.com/mcp`) can also be called directly from Python scripts, notebooks, or agent frameworks:

```python
from openpit_client import OpenPIT

with OpenPIT() as pit:
    # Public tool discovery (works even without an API key)
    tools = pit.list_tools()
    print(f"{len(tools)} OpenPIT tools available")

    # Map any plain-English quant prompt to exact (tool, operation) calls & skills
    rec = pit.recommend_workflow("screen distressed stocks with 2027 debt walls")
    print(rec["recommended_calls"][0])

    # Run hosted deterministic strategy audit over MCP
    gate = pit.audit_strategy(returns=[0.02, -0.005, 0.018, 0.014], turnover=0.25, periods_per_year=12)
    print(gate["gate"]["verdict"])
```

## Privacy & Provenance

- Zero prompt logging or query-intent training.
- Every SEC fundamental, filing, and panel cell includes a clickable `sec_filing_url` pointing directly to the exact SEC EDGAR accession index.

## License

MIT License. See [LICENSE](LICENSE).
