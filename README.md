# openpit-client

Official lightweight Python SDK for **OpenPIT by Ridire Research**.

Financial AI workflows face a **two-layer look-ahead trap**: overwritten historical databases *and* LLM weights that already memorized past market outcomes. OpenPIT solves both by enforcing strict bitemporal PIT visibility at the schema layer while letting Claude, Codex, Gemini, or Python orchestrate deterministic quantitative pipelines over 35+ years of SEC & global equity data, survivorship-free index universes, 171 PIT FRED macro series, smart-money flows (13F, Form 4, short interest, dark pool), ML-ready Apache Parquet panels (up to 507 columns for Polars, pandas, PyArrow & ArcticDB), and all 76 hosted Remote MCP tools.

- **Website:** https://openpit.ridireresearch.com/
- **Docs:** https://openpit.ridireresearch.com/docs/
- **Free 3-Day Trial Key:** https://openpit.ridireresearch.com/#demo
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

## Call Any of the 76 Hosted OpenPIT MCP Tools from Python

Every tool exposed on the OpenPIT Remote MCP server (`https://api.ridireresearch.com/mcp`) can also be called directly from Python scripts, notebooks, or agent frameworks:

```python
from openpit_client import OpenPIT

with OpenPIT() as pit:
    # Public tool discovery (works even without an API key)
    tools = pit.list_tools()
    print(f"{len(tools)} OpenPIT tools available")

    # Invoke any MCP tool by name
    audit = pit.call_tool(
        "audit_restatements",
        {"ticker": "NVDA", "metric_id": "std.income.revenue", "limit": 10},
    )
    print(audit)
```

## Privacy & Provenance

- Zero prompt logging or query-intent training.
- Every SEC fundamental, filing, and panel cell includes a clickable `sec_filing_url` pointing directly to the exact SEC EDGAR accession index.

## License

MIT License. See [LICENSE](LICENSE).
