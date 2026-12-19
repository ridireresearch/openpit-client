# openpit-client

Official lightweight Python SDK for **OpenPIT by Ridire Research**.

Financial AI workflows face a **two-layer look-ahead trap**: overwritten historical databases *and* LLM weights that already memorized past market outcomes. OpenPIT solves both by enforcing strict bitemporal PIT visibility at the schema layer while letting Claude, Codex, Gemini, or Python orchestrate deterministic quantitative pipelines over 38+ years of SEC & global equity data, survivorship-free index universes, 171 PIT FRED macro series, smart-money flows (13F, Form 4, short interest, dark pool), ML-ready Apache Parquet panels (up to 507 columns for Polars, pandas, PyArrow & ArcticDB), zero-dependency executable leak guards (`openpit_client.audit`), and **14 consolidated read-only MCP tools (backing all 78 research operations)**.

- **Website & Free 7-Day Trial:** https://getopenpit.com
- **Docs:** https://getopenpit.com/docs/
- **Remote MCP Endpoint:** `https://api.ridireresearch.com/mcp`

## Installation

```bash
pip install openpit-client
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

## Call Any of the 14 Consolidated MCP Tools (or 78 Underlying Operations) from Python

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
