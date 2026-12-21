"""Unit tests for the standalone openpit-client SDK using httpx.MockTransport."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import polars as pl
import pytest

from openpit_client import OpenPIT, OpenPITError


def _sample_parquet_bytes() -> bytes:
    buf = io.BytesIO()
    pl.DataFrame(
        {
            "as_of_date": ["2024-03-15", "2024-03-15"],
            "ticker": ["AAPL", "NVDA"],
            "std.income.revenue": [385_000_000_000.0, 60_922_000_000.0],
        }
    ).write_parquet(buf, compression="zstd")
    return buf.getvalue()


def test_rest_endpoints_and_sec_filing_url_passthrough() -> None:
    seen: list[tuple[str, str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers.get("authorization")))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "version": "1.1.0"})
        if request.url.path == "/v1/research/universes/SPX/members":
            assert request.url.params["as_of"] == "2008-06-30"
            return httpx.Response(
                200, json={"index_code": "SPX", "total_members": 500, "members": []}
            )
        if request.url.path == "/v1/research/fundamentals":
            body = json.loads(request.content.decode())
            assert body["tickers"] == ["NVDA"]
            return httpx.Response(
                200,
                json={
                    "total_observations": 1,
                    "returned": 1,
                    "observations": [
                        {
                            "cik": 1045810,
                            "metric_id": "std.income.revenue",
                            "accession_number": "0001045810-25-000023",
                            "sec_filing_url": (
                                "https://www.sec.gov/Archives/edgar/data/1045810/"
                                "000104581025000023/0001045810-25-000023-index.htm"
                            ),
                        }
                    ],
                },
            )
        return httpx.Response(404, json={"detail": "Not Found"})

    transport = httpx.MockTransport(handler)
    with OpenPIT(
        api_key="op_test_123",
        http_client=httpx.Client(base_url="https://api.ridireresearch.com", transport=transport),
    ) as pit:
        assert pit.health()["status"] == "ok"
        uni = pit.universe("spx", as_of="2008-06-30")
        assert uni["total_members"] == 500
        fund = pit.fundamentals(
            metrics=["std.income.revenue"],
            public_as_of="2025-03-01",
            tickers=["NVDA"],
        )
        assert fund["observations"][0]["sec_filing_url"].endswith("0001045810-25-000023-index.htm")

    assert seen[0] == ("GET", "/health", "Bearer op_test_123")
    assert seen[1] == ("GET", "/v1/research/universes/SPX/members", "Bearer op_test_123")


def test_panel_parquet_bytes_file_and_polars(tmp_path: Path) -> None:
    parquet_bytes = _sample_parquet_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/research/panels"
        body = json.loads(request.content.decode())
        assert body["response_format"] == "parquet"
        return httpx.Response(
            200,
            content=parquet_bytes,
            headers={"Content-Type": "application/vnd.apache.parquet"},
        )

    transport = httpx.MockTransport(handler)
    with OpenPIT(
        api_key="op_test_123",
        http_client=httpx.Client(base_url="https://api.ridireresearch.com", transport=transport),
    ) as pit:
        raw = pit.panel(
            as_of_dates=["2024-03-15"],
            universe="SPX",
            metric_preset="core_valuation",
            response_format="parquet",
        )
        assert isinstance(raw, bytes)
        assert raw == parquet_bytes

        out_file = tmp_path / "panel.parquet"
        saved = pit.panel(
            as_of_dates=["2024-03-15"],
            universe="SPX",
            response_format="parquet",
            output_path=out_file,
        )
        assert saved == out_file
        assert out_file.read_bytes() == parquet_bytes

        df = pit.panel(
            as_of_dates=["2024-03-15"],
            universe="SPX",
            response_format="polars",
        )
        assert isinstance(df, pl.DataFrame)
        assert df.height == 2
        assert df["ticker"].to_list() == ["AAPL", "NVDA"]


def test_mcp_list_tools_and_call_tool() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/mcp"
        body = json.loads(request.content.decode())
        if body["method"] == "tools/list":
            assert "authorization" not in {k.lower() for k in request.headers}
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {"tools": [{"name": "get_universe"}]},
                },
            )
        if body["method"] == "tools/call":
            assert request.headers["authorization"] == "Bearer op_test_123"
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps({"ok": True, "count": 500})}
                        ]
                    },
                },
            )
        return httpx.Response(400)

    transport = httpx.MockTransport(handler)
    # Public list_tools works with no API key
    with OpenPIT(
        api_key=None,
        http_client=httpx.Client(base_url="https://api.ridireresearch.com", transport=transport),
    ) as anon_pit:
        tools = anon_pit.list_tools()
        assert tools == [{"name": "get_universe"}]
        with pytest.raises(OpenPITError, match="Missing OpenPIT API key"):
            anon_pit.call_tool("get_universe", {"index_code": "SPX"})

    with OpenPIT(
        api_key="op_test_123",
        http_client=httpx.Client(base_url="https://api.ridireresearch.com", transport=transport),
    ) as pit:
        out = pit.call_tool("get_universe", {"index_code": "SPX", "as_of": "2008-06-30"})
        assert out == {"ok": True, "count": 500}


def test_http_errors_raise_openpit_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"detail": {"error": "invalid_api_key", "message": "Invalid OpenPIT API key."}},
        )

    transport = httpx.MockTransport(handler)
    with OpenPIT(
        api_key="op_bad",
        http_client=httpx.Client(base_url="https://api.ridireresearch.com", transport=transport),
    ) as pit:
        with pytest.raises(OpenPITError) as exc_info:
            pit.coverage()
        assert exc_info.value.status_code == 401
        assert exc_info.value.error_code == "invalid_api_key"


def test_cofi_pit_v03_endpoints() -> None:
    seen: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        seen.append((request.url.path, body))
        return httpx.Response(200, json={"ok": True, "path": request.url.path})

    transport = httpx.MockTransport(handler)
    with OpenPIT(
        api_key="op_test_123",
        http_client=httpx.Client(base_url="https://api.ridireresearch.com", transport=transport),
    ) as pit:
        assert pit.industry_kpis(ticker="JPM", as_of="2026-12-01")["ok"] is True
        assert pit.segment_analytics(ticker="AAPL", as_of="2026-12-01")["ok"] is True
        assert (
            pit.adjustment_factors(
                "AAPL", start_date="2020-01-01", end_date="2026-01-01", as_of_date="2026-12-01"
            )["ok"]
            is True
        )
        assert pit.pharma_products(ticker="LLY", as_of_date="2026-12-01")["ok"] is True

    assert [p for p, _ in seen] == [
        "/v1/research/industry-kpis",
        "/v1/research/segments/analytics",
        "/v1/research/adjustment-factors",
        "/v1/research/alt/pharma-products",
    ]
    assert seen[0][1]["ticker"] == "JPM"
    assert seen[1][1]["standardize_geo"] is True
    assert seen[2][1]["cusip_or_ticker"] == "AAPL"
    assert seen[3][1]["ticker"] == "LLY"


def test_cofi_pit_v04_endpoints_and_factor_panel_parquet() -> None:
    parquet_bytes = _sample_parquet_bytes()
    seen: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        seen.append((request.url.path, body))
        if request.url.path == "/v1/research/factor-panel" and body.get("response_format") == "parquet":
            return httpx.Response(
                200,
                content=parquet_bytes,
                headers={"Content-Type": "application/vnd.apache.parquet"},
            )
        return httpx.Response(200, json={"ok": True, "path": request.url.path})

    transport = httpx.MockTransport(handler)
    with OpenPIT(
        api_key="op_test_123",
        http_client=httpx.Client(base_url="https://api.ridireresearch.com", transport=transport),
    ) as pit:
        assert (
            pit.portfolio_exposure(
                [{"ticker": "NVDA", "weight": 0.5}, {"ticker": "AMZN", "weight": 0.5}],
                as_of="2026-03-01",
            )["ok"]
            is True
        )
        assert pit.company_graph(ticker="AAPL", as_of="2026-03-01")["ok"] is True
        df = pit.factor_panel(
            as_of_date="2026-03-01",
            universe="SPX",
            include_geo_and_sector_kpis=True,
            response_format="polars",
        )
        assert isinstance(df, pl.DataFrame)
        assert df.height == 2

    assert [p for p, _ in seen] == [
        "/v1/research/portfolio-exposure",
        "/v1/research/company-graph",
        "/v1/research/factor-panel",
    ]
    assert seen[2][1]["include_geo_and_sector_kpis"] is True
    assert seen[2][1]["response_format"] == "parquet"


def test_bloomberg_parity_v05_endpoints() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={"ok": True, "path": request.url.path})

    transport = httpx.MockTransport(handler)
    with OpenPIT(
        api_key="op_test_123",
        http_client=httpx.Client(base_url="https://api.ridireresearch.com", transport=transport),
    ) as pit:
        assert pit.portfolio_risk([{"ticker": "NVDA", "weight": 1.0}], as_of="2026-03-01")["ok"] is True
        assert pit.merton_credit(ticker="F", as_of="2026-03-01")["ok"] is True
        assert pit.dilution_radar(ticker="AAPL", as_of="2026-03-01")["ok"] is True
        assert pit.earnings_analytics(ticker="NVDA", as_of="2026-03-01")["ok"] is True
        assert pit.catalyst_calendar(["NVDA", "LLY"], as_of="2026-03-01")["ok"] is True
        assert pit.patent_analytics(ticker="NVDA", as_of="2026-03-01")["ok"] is True
        assert pit.rates_curve(as_of="2026-03-01")["ok"] is True
        assert pit.volatility_analytics(symbol="^GSPC", as_of="2026-03-01")["ok"] is True

    assert seen == [
        "/v1/research/portfolio-risk",
        "/v1/research/forensics/merton-credit",
        "/v1/research/forensics/dilution-radar",
        "/v1/research/earnings/analytics",
        "/v1/research/catalysts/calendar",
        "/v1/research/alt/patents",
        "/v1/research/macro/rates-curve",
        "/v1/research/prices/volatility",
    ]
