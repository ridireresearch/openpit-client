"""Thin synchronous HTTP and Remote MCP client for OpenPIT by Ridire Research."""

from __future__ import annotations

import io
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx

DEFAULT_BASE_URL = "https://api.ridireresearch.com"
MCP_PROTOCOL_VERSION = "2025-06-18"

PanelOutputFormat = Literal["json", "parquet", "polars", "pandas", "pyarrow"]


class OpenPITError(RuntimeError):
    """Raised when the OpenPIT API or Remote MCP endpoint returns an error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        detail: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.detail = detail


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if v is not None}


def _extract_error(response: httpx.Response) -> OpenPITError:
    detail: Any = None
    error_code: str | None = None
    message = f"OpenPIT API request failed with HTTP {response.status_code}"
    try:
        body = response.json()
        detail = body.get("detail", body) if isinstance(body, dict) else body
        if isinstance(detail, dict):
            error_code = str(detail.get("error")) if detail.get("error") is not None else None
            if detail.get("message"):
                message = f"HTTP {response.status_code}: {detail['message']}"
            else:
                message = f"HTTP {response.status_code}: {detail}"
        elif isinstance(detail, str):
            message = f"HTTP {response.status_code}: {detail}"
    except Exception:
        text = response.text.strip()
        if text:
            detail = text
            message = f"HTTP {response.status_code}: {text[:300]}"
    return OpenPITError(
        message,
        status_code=response.status_code,
        error_code=error_code,
        detail=detail,
    )


class OpenPIT:
    """Thin client for the OpenPIT REST Research API and hosted Remote MCP server.

    Example:
        >>> from openpit_client import OpenPIT
        >>> with OpenPIT(api_key="op_pro_...") as pit:
        ...     members = pit.universe("SPX", as_of="2008-06-30")
        ...     df = pit.panel(
        ...         as_of_dates=["2024-03-15"],
        ...         universe="SPX",
        ...         metric_preset="institutional_full",
        ...         response_format="polars",
        ...     )
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 120.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        raw_key = api_key if api_key is not None else os.environ.get("OPENPIT_API_KEY", "")
        self.api_key = raw_key.strip() or None
        self.base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._rpc_id = 0
        self._client = http_client or httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout),
            headers={"User-Agent": "openpit-client/0.1.0"},
        )

    def close(self) -> None:
        """Close the underlying HTTP transport if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenPIT:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _headers(
        self,
        *,
        require_auth: bool = True,
        extra: dict[str, str] | None = None,
    ) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif require_auth:
            raise OpenPITError(
                "Missing OpenPIT API key. Pass api_key=... or set OPENPIT_API_KEY. "
                "Get a free 3-day trial key at https://openpit.ridireresearch.com/#demo"
            )
        if extra:
            headers.update(extra)
        return headers

    def _get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        require_auth: bool = True,
    ) -> dict[str, Any]:
        resp = self._client.get(
            path,
            params=_clean_params(params or {}),
            headers=self._headers(require_auth=require_auth),
        )
        if resp.status_code >= 400:
            raise _extract_error(resp)
        data = resp.json()
        if not isinstance(data, dict):
            return {"data": data}
        return data

    def _post_json(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        require_auth: bool = True,
    ) -> dict[str, Any]:
        resp = self._client.post(
            path,
            json=_clean_params(payload),
            headers=self._headers(require_auth=require_auth),
        )
        if resp.status_code >= 400:
            raise _extract_error(resp)
        data = resp.json()
        if not isinstance(data, dict):
            return {"data": data}
        return data

    # ------------------------------------------------------------------
    # Discovery & Metadata
    # ------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        """Check API health and version (no API key required)."""
        return self._get("/health", require_auth=False)

    def coverage(self) -> dict[str, Any]:
        """Return dataset coverage counts and historical date spans."""
        return self._get("/v1/research/coverage")

    def datasets(self) -> dict[str, Any]:
        """Return the full machine-readable OpenPIT dataset catalog."""
        return self._get("/v1/research/datasets")

    def metrics(
        self,
        *,
        query: str | None = None,
        statement_category: str | None = None,
    ) -> dict[str, Any]:
        """Search standardized point-in-time financial metrics."""
        return self._get(
            "/v1/research/metrics",
            params={"query": query, "statement_category": statement_category},
        )

    def securities(
        self,
        *,
        ticker: str | None = None,
        cik: int | None = None,
        cusip: str | None = None,
        query: str | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Resolve tickers, CIKs, CUSIPs, or issuer names in the security master."""
        return self._get(
            "/v1/research/securities",
            params={
                "ticker": ticker,
                "cik": cik,
                "cusip": cusip,
                "query": query,
                "limit": limit,
            },
        )

    # ------------------------------------------------------------------
    # Universes, Fundamentals, Prices & ML Panels
    # ------------------------------------------------------------------

    def universe(
        self,
        index_code: str,
        *,
        as_of: str,
        effective_at: str | None = None,
        receipt_as_of: str | None = None,
        include_cik_bridge: bool = True,
        offset: int = 0,
        limit: int = 500,
    ) -> dict[str, Any]:
        """Fetch survivorship-bias-free index constituents (SPX, NDX, DJI, RAY, etc.)."""
        code = index_code.strip().upper()
        return self._get(
            f"/v1/research/universes/{code}/members",
            params={
                "as_of": as_of,
                "effective_at": effective_at,
                "receipt_as_of": receipt_as_of,
                "include_cik_bridge": include_cik_bridge,
                "offset": offset,
                "limit": limit,
            },
        )

    def fundamentals(
        self,
        *,
        metrics: Sequence[str],
        public_as_of: str,
        ciks: Sequence[int] | None = None,
        tickers: Sequence[str] | None = None,
        receipt_as_of: str | None = None,
        source_plane: str = "auto",
        period_end_from: str | None = None,
        period_end_to: str | None = None,
        limit: int = 5000,
    ) -> dict[str, Any]:
        """Query strictly point-in-time SEC fundamentals with clickable sec_filing_url."""
        return self._post_json(
            "/v1/research/fundamentals",
            {
                "metrics": list(metrics),
                "public_as_of": public_as_of,
                "ciks": list(ciks) if ciks is not None else None,
                "tickers": list(tickers) if tickers is not None else None,
                "receipt_as_of": receipt_as_of,
                "source_plane": source_plane,
                "period_end_from": period_end_from,
                "period_end_to": period_end_to,
                "limit": limit,
            },
        )

    def prices(
        self,
        cusip: str,
        *,
        start_date: str,
        end_date: str,
        as_of_date: str | None = None,
        mode: str = "pit_split_adjusted_as_known",
        prefer_ohlcv: bool = True,
    ) -> dict[str, Any]:
        """Fetch daily price series with point-in-time split adjustment."""
        return self._post_json(
            "/v1/research/prices",
            {
                "cusip": cusip,
                "start_date": start_date,
                "end_date": end_date,
                "as_of_date": as_of_date,
                "mode": mode,
                "prefer_ohlcv": prefer_ohlcv,
            },
        )

    def returns(
        self,
        cusips: Sequence[str],
        *,
        start_date: str,
        end_date: str,
        lookback_days: int = 20,
        prefer_ohlcv: bool = True,
    ) -> dict[str, Any]:
        """Compute total holding-period returns across a list of CUSIPs."""
        return self._post_json(
            "/v1/research/returns",
            {
                "cusips": list(cusips),
                "start_date": start_date,
                "end_date": end_date,
                "lookback_days": lookback_days,
                "prefer_ohlcv": prefer_ohlcv,
            },
        )

    def panel(
        self,
        *,
        as_of_dates: Sequence[str],
        metrics: Sequence[str] | None = None,
        metric_preset: Literal[
            "institutional_full", "core_valuation", "quality_forensics", "bank_financials"
        ]
        | None = None,
        universe: str | None = None,
        ciks: Sequence[int] | None = None,
        tickers: Sequence[str] | None = None,
        frequency: Literal["ttm", "latest_quarterly", "latest_annual"] = "ttm",
        layout: Literal["wide", "long"] = "wide",
        source_plane: str = "auto",
        receipt_as_of: str | None = None,
        max_staleness_days: int | None = 540,
        include_cik_bridge: bool = True,
        include_prices_and_ratios: bool = False,
        price_lookback_days: int = 30,
        response_format: PanelOutputFormat = "json",
        output_path: str | Path | None = None,
        column_aliases: dict[str, str] | None = None,
        key_columns: Sequence[str] | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> Any:
        """Build a PIT ML-ready panel as JSON, Parquet bytes/file, Polars, pandas, or PyArrow.

        When ``response_format`` is ``"parquet"``, ``"polars"``, ``"pandas"``, or ``"pyarrow"``,
        the server streams zstd-compressed Apache Parquet bytes directly.
        """
        wants_parquet = response_format != "json"
        wire_format = "parquet" if wants_parquet else "json"
        payload: dict[str, Any] = {
            "as_of_dates": list(as_of_dates),
            "metrics": list(metrics) if metrics is not None else None,
            "metric_preset": metric_preset,
            "universe": universe,
            "ciks": list(ciks) if ciks is not None else None,
            "tickers": list(tickers) if tickers is not None else None,
            "frequency": frequency,
            "layout": layout,
            "source_plane": source_plane,
            "receipt_as_of": receipt_as_of,
            "max_staleness_days": max_staleness_days,
            "include_cik_bridge": include_cik_bridge,
            "include_prices_and_ratios": include_prices_and_ratios,
            "price_lookback_days": price_lookback_days,
            "response_format": wire_format,
            "column_aliases": column_aliases,
            "key_columns": list(key_columns) if key_columns is not None else None,
            "offset": offset,
            "limit": limit,
        }
        if not wants_parquet:
            return self._post_json("/v1/research/panels", payload)

        resp = self._client.post(
            "/v1/research/panels",
            json=_clean_params(payload),
            headers=self._headers(
                extra={"Accept": "application/vnd.apache.parquet, application/json"}
            ),
        )
        if resp.status_code >= 400:
            raise _extract_error(resp)
        raw_bytes = resp.content

        if output_path is not None:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw_bytes)
            if response_format == "parquet":
                return dest

        if response_format == "parquet":
            return raw_bytes
        if response_format == "polars":
            try:
                import polars as pl
            except ImportError as exc:
                raise ImportError(
                    "Install polars support with: pip install 'openpit-client[polars]'"
                ) from exc
            return pl.read_parquet(io.BytesIO(raw_bytes))
        if response_format == "pandas":
            try:
                import pandas as pd
            except ImportError as exc:
                raise ImportError(
                    "Install pandas support with: pip install 'openpit-client[pandas]'"
                ) from exc
            return pd.read_parquet(io.BytesIO(raw_bytes))
        if response_format == "pyarrow":
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise ImportError(
                    "Install pyarrow support with: pip install 'openpit-client[pyarrow]'"
                ) from exc
            return pq.read_table(io.BytesIO(raw_bytes))
        raise ValueError(f"Unsupported response_format: {response_format}")

    # ------------------------------------------------------------------
    # Factors, Screening, Backtesting, Macro, Consensus & Filings
    # ------------------------------------------------------------------

    def factor_panel(
        self,
        *,
        as_of_date: str,
        universe: str | None = None,
        ciks: Sequence[int] | None = None,
        tickers: Sequence[str] | None = None,
        include_smart_money: bool = True,
        include_sector_zscores: bool = True,
        offset: int = 0,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Build a cross-sectional ML factor matrix with smart-money signals and sector Z-scores."""
        return self._post_json(
            "/v1/research/factor-panel",
            {
                "as_of_date": as_of_date,
                "universe": universe,
                "ciks": list(ciks) if ciks is not None else None,
                "tickers": list(tickers) if tickers is not None else None,
                "include_smart_money": include_smart_money,
                "include_sector_zscores": include_sector_zscores,
                "offset": offset,
                "limit": limit,
            },
        )

    def screen(
        self,
        *,
        as_of_date: str,
        universe: str = "SPX",
        filters: dict[str, Any] | None = None,
        sort_by: str | None = None,
        descending: bool = True,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Run a point-in-time US equity screen."""
        return self._post_json(
            "/v1/research/screen",
            {
                "as_of_date": as_of_date,
                "universe": universe,
                "filters": filters,
                "sort_by": sort_by,
                "descending": descending,
                "limit": limit,
            },
        )

    def backtest(
        self,
        *,
        universe: str = "SPX",
        factor_column: str = "piotroski_f_score",
        start_date: str = "2020-03-31",
        end_date: str = "2025-12-31",
        rebalance_freq: str = "quarterly",
        quantiles: int = 5,
        ascending: bool = False,
        long_short: bool = True,
        benchmark_symbol: str = "^GSPC",
    ) -> dict[str, Any]:
        """Run a survivorship-free single-factor US PIT quantile backtest."""
        return self._post_json(
            "/v1/research/backtest",
            {
                "universe": universe,
                "factor_column": factor_column,
                "start_date": start_date,
                "end_date": end_date,
                "rebalance_freq": rebalance_freq,
                "quantiles": quantiles,
                "ascending": ascending,
                "long_short": long_short,
                "benchmark_symbol": benchmark_symbol,
            },
        )

    def multifactor_backtest(
        self,
        *,
        region: str = "GLOBAL",
        country_code: str | None = None,
        factor_weights: dict[str, float] | None = None,
        start_date: str = "2022-06-30",
        end_date: str = "2026-01-01",
        rebalance_freq: str = "quarterly",
        quantiles: int = 5,
        neutralize_by: str | None = None,
        weighting: str = "equal",
        transaction_cost_bps: float = 10.0,
        min_market_cap_usd: float = 1_000_000_000.0,
        convert_to_usd: bool = True,
        max_universe: int = 350,
    ) -> dict[str, Any]:
        """Run a global or regional multi-factor backtest with transaction costs."""
        return self._post_json(
            "/v1/research/multifactor-backtest",
            {
                "region": region,
                "country_code": country_code,
                "factor_weights": factor_weights,
                "start_date": start_date,
                "end_date": end_date,
                "rebalance_freq": rebalance_freq,
                "quantiles": quantiles,
                "neutralize_by": neutralize_by,
                "weighting": weighting,
                "transaction_cost_bps": transaction_cost_bps,
                "min_market_cap_usd": min_market_cap_usd,
                "convert_to_usd": convert_to_usd,
                "max_universe": max_universe,
            },
        )

    def macro_series(
        self,
        *,
        query: str | None = None,
        domain: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Discover point-in-time macroeconomic series (FRED ALFRED vintages)."""
        return self._get(
            "/v1/research/macro/series",
            params={"query": query, "domain": domain, "limit": limit},
        )

    def macro_vintages(
        self,
        series: str | int,
        *,
        as_of: str,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 5000,
    ) -> dict[str, Any]:
        """Fetch historical macroeconomic values as originally published on as_of."""
        return self._post_json(
            "/v1/research/macro/vintages",
            {
                "series": series,
                "as_of": as_of,
                "start_date": start_date,
                "end_date": end_date,
                "limit": limit,
            },
        )

    def macro_regime(self, *, as_of_date: str) -> dict[str, Any]:
        """Return the point-in-time macro liquidity and yield-curve regime snapshot."""
        return self._get("/v1/research/macro-regime", params={"as_of_date": as_of_date})

    def analyst_consensus(
        self,
        *,
        as_of: str | None = None,
        universe: str | None = None,
        tickers: Sequence[str] | None = None,
        ciks: Sequence[int] | None = None,
        cusips: Sequence[str] | None = None,
        period_code: str | None = None,
        limit: int = 500,
    ) -> dict[str, Any]:
        """Fetch point-in-time forward EPS/revenue consensus estimates and revisions."""
        return self._post_json(
            "/v1/research/analyst-consensus",
            {
                "as_of": as_of,
                "universe": universe,
                "tickers": list(tickers) if tickers is not None else None,
                "ciks": list(ciks) if ciks is not None else None,
                "cusips": list(cusips) if cusips is not None else None,
                "period_code": period_code,
                "limit": limit,
            },
        )

    def earnings_surprises(
        self,
        *,
        as_of: str | None = None,
        start_date: str | None = None,
        tickers: Sequence[str] | None = None,
        ciks: Sequence[int] | None = None,
        cusips: Sequence[str] | None = None,
        source: str = "auto",
        limit: int = 200,
    ) -> dict[str, Any]:
        """Fetch historical EPS and revenue surprises with release timing."""
        return self._post_json(
            "/v1/research/earnings-surprises",
            {
                "as_of": as_of,
                "start_date": start_date,
                "tickers": list(tickers) if tickers is not None else None,
                "ciks": list(ciks) if ciks is not None else None,
                "cusips": list(cusips) if cusips is not None else None,
                "source": source,
                "limit": limit,
            },
        )

    def financial_statements(
        self,
        cik: int,
        *,
        as_of: str,
        statement: str = "all",
        frequency: str = "annual",
        periods: int = 6,
    ) -> dict[str, Any]:
        """Fetch point-in-time multi-period income, balance-sheet, and cash-flow statements."""
        return self._get(
            f"/v1/research/financial-statements/{cik}",
            params={
                "as_of": as_of,
                "statement": statement,
                "frequency": frequency,
                "periods": periods,
            },
        )

    def sec_filing_document(
        self,
        *,
        ticker: str | None = None,
        cik: int | None = None,
        accession_number: str | None = None,
        form_type: str = "10-K",
        as_of: str | None = None,
        section: str = "item7",
        max_chars: int = 24000,
    ) -> dict[str, Any]:
        """Retrieve a specific SEC filing section (MD&A, Risk Factors, etc.) with sec_filing_url."""
        return self._get(
            "/v1/research/filings/document",
            params={
                "ticker": ticker,
                "cik": cik,
                "accession_number": accession_number,
                "form_type": form_type,
                "as_of": as_of,
                "section": section,
                "max_chars": max_chars,
            },
        )

    # ------------------------------------------------------------------
    # Hosted Remote MCP (all 76 native OpenPIT tools)
    # ------------------------------------------------------------------

    def _mcp_rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        require_auth: bool = True,
    ) -> dict[str, Any]:
        self._rpc_id += 1
        rpc_body: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._rpc_id,
            "method": method,
        }
        if params is not None:
            rpc_body["params"] = params

        resp = self._client.post(
            "/mcp",
            json=rpc_body,
            headers=self._headers(
                require_auth=require_auth,
                extra={
                    "Accept": "application/json, text/event-stream",
                    "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
                },
            ),
        )
        if resp.status_code >= 400:
            raise _extract_error(resp)

        data = resp.json()
        if not isinstance(data, dict):
            raise OpenPITError("Unexpected non-object JSON-RPC response from /mcp")
        if "error" in data and data["error"] is not None:
            err = data["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise OpenPITError(f"MCP error: {msg}", status_code=resp.status_code, detail=err)
        result = data.get("result")
        return result if isinstance(result, dict) else {"result": result}

    def list_tools(self) -> list[dict[str, Any]]:
        """List all available OpenPIT Remote MCP tools (no API key required)."""
        res = self._mcp_rpc("tools/list", {}, require_auth=False)
        tools = res.get("tools", [])
        return tools if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Invoke any of the 78 hosted OpenPIT MCP operations (or 14 facade tools) from Python.

        Automatically unwraps JSON text payloads returned by MCP tool calls.
        """
        res = self._mcp_rpc(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
            require_auth=True,
        )
        if res.get("isError"):
            raise OpenPITError(f"MCP tool '{name}' failed", detail=res)
        content = res.get("content")
        if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
            text = content[0].get("text")
            if isinstance(text, str):
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return text
        return res

    def recommend_workflow(self, query: str, *, limit: int = 3) -> Any:
        """Map a plain-English quant prompt to exact OpenPIT (tool, operation) calls & skills."""
        return self.call_tool(
            "discover_catalog",
            {"operation": "recommend_workflow", "query": query, "limit": limit},
        )

    def audit_strategy(self, **options: Any) -> Any:
        """Run OpenPIT's hosted deterministic research-integrity audit gate over MCP."""
        return self.call_tool(
            "run_backtest",
            {"operation": "audit_strategy", "options": options},
        )

    def event_study(self, **options: Any) -> Any:
        """Run OpenPIT's unified PIT Cumulative Abnormal Return (CAR) event-study engine."""
        return self.call_tool(
            "run_backtest",
            {"operation": "event_study", "options": options},
        )

    def custom_formula_backtest(
        self,
        formula: str,
        *,
        region: str = "USA",
        rebalance_freq: str = "quarterly",
        transaction_cost_bps: float = 15.0,
        regime_filter: str | None = None,
        start_date: str = "2020-01-01",
        end_date: str = "2026-01-01",
        **extra_options: Any,
    ) -> Any:
        """Run OpenPIT's sandboxed AST custom alpha-formula backtester with auto audit gate."""
        opts = {"formula": formula, **extra_options}
        if regime_filter:
            opts["regime_filter"] = regime_filter
        return self.call_tool(
            "run_backtest",
            {
                "operation": "custom_formula",
                "region": region,
                "rebalance_freq": rebalance_freq,
                "transaction_cost_bps": transaction_cost_bps,
                "start_date": start_date,
                "end_date": end_date,
                "options": opts,
            },
        )

    def industry_kpis(
        self,
        *,
        ticker: str | None = None,
        cik: int | None = None,
        as_of: str,
        sector: str = "auto",
        include_clinical_trials: bool = True,
    ) -> dict[str, Any]:
        """Query standardized PIT industry KPIs across all 11 GICS verticals."""
        return self._post_json(
            "/v1/research/industry-kpis",
            {
                "ticker": ticker,
                "cik": cik,
                "as_of": as_of,
                "sector": sector,
                "include_clinical_trials": include_clinical_trials,
            },
        )

    def segment_analytics(
        self,
        *,
        ticker: str | None = None,
        cik: int | None = None,
        as_of: str,
        segment_type: str | None = None,
        duration_quarters: int = 4,
        standardize_geo: bool = True,
    ) -> dict[str, Any]:
        """Query PIT multi-metric segment matrix + 4-level GEO & 3-level standardized industry mix (2009-2026)."""
        return self._post_json(
            "/v1/research/segments/analytics",
            {
                "ticker": ticker,
                "cik": cik,
                "as_of": as_of,
                "segment_type": segment_type,
                "duration_quarters": duration_quarters,
                "standardize_geo": standardize_geo,
            },
        )

    def portfolio_exposure(
        self,
        holdings: Sequence[dict[str, Any]],
        *,
        as_of: str,
        normalize_weights: bool = True,
    ) -> dict[str, Any]:
        """Compute strict PIT look-through GEO & revenue-standardized industry exposures across a portfolio."""
        return self._post_json(
            "/v1/research/portfolio-exposure",
            {
                "holdings": list(holdings),
                "as_of": as_of,
                "normalize_weights": normalize_weights,
            },
        )

    def company_graph(
        self,
        *,
        ticker: str | None = None,
        cik: int | None = None,
        as_of: str,
        include_holders: bool = True,
        include_debt: bool = True,
        include_supply_chain: bool = True,
        include_alt_catalysts: bool = True,
        top_holders_limit: int = 10,
    ) -> dict[str, Any]:
        """Fetch a 1-call PIT Company Knowledge Graph (products/brands, segments, supply chain, debt, 13F/13D & catalysts)."""
        return self._post_json(
            "/v1/research/company-graph",
            {
                "ticker": ticker,
                "cik": cik,
                "as_of": as_of,
                "include_holders": include_holders,
                "include_debt": include_debt,
                "include_supply_chain": include_supply_chain,
                "include_alt_catalysts": include_alt_catalysts,
                "top_holders_limit": top_holders_limit,
            },
        )

    def factor_panel(
        self,
        *,
        as_of_date: str,
        universe: str | None = None,
        ciks: Sequence[int] | None = None,
        tickers: Sequence[str] | None = None,
        include_smart_money: bool = True,
        include_sector_zscores: bool = True,
        include_geo_and_sector_kpis: bool = False,
        response_format: PanelOutputFormat = "json",
        output_path: str | Path | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> Any:
        """Build a cross-sectional PIT factor panel (with optional GEO & sector KPIs) as JSON, Parquet, Polars, pandas, or PyArrow."""
        wants_parquet = response_format != "json"
        payload: dict[str, Any] = {
            "as_of_date": as_of_date,
            "universe": universe,
            "ciks": list(ciks) if ciks is not None else None,
            "tickers": list(tickers) if tickers is not None else None,
            "include_smart_money": include_smart_money,
            "include_sector_zscores": include_sector_zscores,
            "include_geo_and_sector_kpis": include_geo_and_sector_kpis,
            "response_format": "parquet" if wants_parquet else "json",
            "offset": offset,
            "limit": limit,
        }
        if not wants_parquet:
            return self._post_json("/v1/research/factor-panel", payload)

        resp = self._client.post(
            "/v1/research/factor-panel",
            json=_clean_params(payload),
            headers=self._headers(
                extra={"Accept": "application/vnd.apache.parquet, application/json"}
            ),
        )
        if resp.status_code >= 400:
            raise _extract_error(resp)
        raw_bytes = resp.content
        if output_path is not None:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw_bytes)
            if response_format == "parquet":
                return dest
        if response_format == "parquet":
            return raw_bytes
        if response_format == "polars":
            import polars as pl

            return pl.read_parquet(io.BytesIO(raw_bytes))
        if response_format == "pandas":
            import pandas as pd

            return pd.read_parquet(io.BytesIO(raw_bytes))
        if response_format == "pyarrow":
            import pyarrow.parquet as pq

            return pq.read_table(io.BytesIO(raw_bytes))
        raise ValueError(f"Unsupported response_format: {response_format!r}")

    def adjustment_factors(
        self,
        cusip_or_ticker: str,
        *,
        start_date: str,
        end_date: str,
        as_of_date: str | None = None,
    ) -> dict[str, Any]:
        """Fetch strict PIT daily price, volume, share-count, and total-return adjustment factors."""
        return self._post_json(
            "/v1/research/adjustment-factors",
            {
                "cusip_or_ticker": cusip_or_ticker,
                "start_date": start_date,
                "end_date": end_date,
                "as_of_date": as_of_date,
            },
        )

    def pharma_products(
        self,
        *,
        ticker: str | None = None,
        cik: int | None = None,
        company_query: str | None = None,
        drug_query: str | None = None,
        as_of_date: str | None = None,
        include_generics: bool = False,
        include_discontinued: bool = False,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Query official FDA Orange Book approved drugs, patent expiration (LOE) cliffs, and generic competition."""
        return self._post_json(
            "/v1/research/alt/pharma-products",
            {
                "ticker": ticker,
                "cik": cik,
                "company_query": company_query,
                "drug_query": drug_query,
                "as_of_date": as_of_date,
                "include_generics": include_generics,
                "include_discontinued": include_discontinued,
                "limit": limit,
            },
        )

    def portfolio_risk(
        self,
        holdings: Sequence[dict[str, Any]],
        *,
        as_of: str,
        lookback_days: int = 252,
        benchmark: str = "^GSPC",
        portfolio_nav_usd: float = 10_000_000.0,
        normalize_weights: bool = True,
        include_crisis_stress: bool = True,
    ) -> dict[str, Any]:
        """Institutional PIT portfolio risk, VaR/CVaR, factor betas, liquidity & crisis stress replays."""
        return self._post_json(
            "/v1/research/portfolio-risk",
            {
                "holdings": list(holdings),
                "as_of": as_of,
                "lookback_days": lookback_days,
                "benchmark": benchmark,
                "portfolio_nav_usd": portfolio_nav_usd,
                "normalize_weights": normalize_weights,
                "include_crisis_stress": include_crisis_stress,
            },
        )

    def merton_credit(
        self,
        *,
        ticker: str | None = None,
        cik: int | None = None,
        as_of: str,
    ) -> dict[str, Any]:
        """Compute PIT KMV-Merton Distance-to-Default, 1Y PD, synthetic credit rating & 424B bond filings."""
        return self._post_json(
            "/v1/research/forensics/merton-credit",
            {"ticker": ticker, "cik": cik, "as_of": as_of},
        )

    def dilution_radar(
        self,
        *,
        ticker: str | None = None,
        cik: int | None = None,
        as_of: str,
        lookback_days: int = 730,
    ) -> dict[str, Any]:
        """Track PIT Form 144 pre-sale notices, S-3 shelves, 424B5 offerings & Buyback vs SBC efficiency."""
        return self._post_json(
            "/v1/research/forensics/dilution-radar",
            {"ticker": ticker, "cik": cik, "as_of": as_of, "lookback_days": lookback_days},
        )

    def earnings_analytics(
        self,
        *,
        ticker: str | None = None,
        cik: int | None = None,
        as_of: str,
        limit: int = 16,
    ) -> dict[str, Any]:
        """Institutional PIT earnings reaction matrix (1D move, gap/fade, 5D/21D PEAD, BMO/AMC & guidance)."""
        return self._post_json(
            "/v1/research/earnings/analytics",
            {"ticker": ticker, "cik": cik, "as_of": as_of, "limit": limit},
        )

    def catalyst_calendar(
        self,
        tickers: Sequence[str],
        *,
        as_of: str,
        horizon_days: int = 120,
    ) -> dict[str, Any]:
        """Institutional PIT watchlist catalyst calendar (earnings cadence, ex-dividends & FDA LOE cliffs)."""
        return self._post_json(
            "/v1/research/catalysts/calendar",
            {"tickers": list(tickers), "as_of": as_of, "horizon_days": horizon_days},
        )

    def patent_analytics(
        self,
        *,
        ticker: str | None = None,
        cik: int | None = None,
        as_of: str,
        years: int = 5,
    ) -> dict[str, Any]:
        """Cross-sector PIT R&D velocity, XBRL patent/IP balance-sheet metrics, FDA & USPTO patents."""
        return self._post_json(
            "/v1/research/alt/patents",
            {"ticker": ticker, "cik": cik, "as_of": as_of, "years": years},
        )

    def rates_curve(self, *, as_of: str) -> dict[str, Any]:
        """Institutional PIT Nominal/Real TIPS/Breakeven Yield Curves, Spreads, Butterfly & Credit Cycle."""
        return self._post_json("/v1/research/macro/rates-curve", {"as_of": as_of})

    def volatility_analytics(
        self,
        *,
        ticker: str | None = None,
        cusip: str | None = None,
        symbol: str | None = None,
        as_of: str,
        lookback_years: int = 5,
    ) -> dict[str, Any]:
        """PIT Realized Vol Cones (10D..252D), Parkinson/Garman-Klass OHLC Vol, VRP & Stock-Bond Corr."""
        return self._post_json(
            "/v1/research/prices/volatility",
            {
                "ticker": ticker,
                "cusip": cusip,
                "symbol": symbol,
                "as_of": as_of,
                "lookback_years": lookback_years,
            },
        )

    def cost_input_exposure(
        self,
        *,
        ticker: str | None = None,
        cik: int | None = None,
        as_of: str,
        lookback_years: int = 10,
    ) -> dict[str, Any]:
        """PIT cost-input margin sensitivity (commodities, PPI, fuel, wages) & pricing-power score."""
        return self._post_json(
            "/v1/research/fundamentals/cost-input-exposure",
            {
                "ticker": ticker,
                "cik": cik,
                "as_of": as_of,
                "lookback_years": lookback_years,
            },
        )

    def theme_triangulation(
        self,
        theme: str,
        tickers: Sequence[str],
        *,
        as_of: str,
        lookback_days: int = 365,
    ) -> dict[str, Any]:
        """PIT 3-pillar thematic triangulation separating priced-in hype from underpriced adoption."""
        return self._post_json(
            "/v1/research/alt/theme-triangulation",
            {
                "theme": theme,
                "tickers": list(tickers),
                "as_of": as_of,
                "lookback_days": lookback_days,
            },
        )

    def dataset_health(self, *, as_of: str | None = None) -> dict[str, Any]:
        """Automated dataset freshness SLAs, cross-sectional coverage anomaly checks & release notes."""
        return self._post_json("/v1/research/catalog/dataset-health", {"as_of": as_of})
