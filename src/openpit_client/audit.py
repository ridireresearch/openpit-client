"""Executable zero-dependency point-in-time & backtest integrity guards for OpenPIT.

Turns OpenPIT AutoQuant's Skeptic Pass and WITHHELD verdict gate into deterministic,
fast (<50 ms) pure-Python checks with strict 3-state outcomes (``PASS`` | ``FAIL`` | ``INCOMPLETE``).
Zero external dependencies required — duck-types ``pandas.DataFrame``, ``polars.DataFrame``,
``numpy.ndarray``, or plain Python lists/dicts seamlessly.

Missing required inputs return ``INCOMPLETE`` and trigger ``VERDICT: WITHHELD`` rather than
silently passing.

Usage::

    from openpit.client.audit import AuditBundle, check

    bundle = AuditBundle(
        returns=strategy_returns,
        turnover=0.35,
        periods_per_year=12,
        panel=pit_df,
        signal_fn=my_signal_fn,
    )
    report = check(bundle)
    print(report.summary())
    gate = report.audit(["assert_causal", "check_pit_timestamps", "cost_curve"])
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Literal

GuardStatus = Literal["PASS", "FAIL", "INCOMPLETE"]
AuditVerdict = Literal["PROMOTE", "FAIL", "WITHHELD"]

_DEFAULT_DATE_COLS: tuple[str, ...] = (
    "as_of_date",
    "as_of",
    "decision_date",
    "trade_date",
    "rebalance_date",
    "date",
)
_DEFAULT_ENTITY_COLS: tuple[str, ...] = (
    "entity_id",
    "cik",
    "issuer_cik",
    "cusip",
    "ticker",
    "symbol",
)
_DEFAULT_PUBLISHED_COLS: tuple[str, ...] = (
    "latest_source_published_at",
    "accepted_at_utc",
    "published_at",
    "source_published_at",
    "available_date",
    "known_from",
    "filing_date",
)
_DEFAULT_METADATA_COLS: frozenset[str] = frozenset(
    {
        "as_of_date",
        "as_of",
        "decision_date",
        "trade_date",
        "rebalance_date",
        "date",
        "entity_id",
        "cik",
        "issuer_cik",
        "cusip",
        "cusip8",
        "cusip9",
        "ticker",
        "symbol",
        "symbol_code",
        "company_name",
        "entity_name",
        "gics_sector",
        "sector",
        "country",
        "country_code",
        "currency",
        "latest_source_published_at",
        "accepted_at_utc",
        "published_at",
        "source_published_at",
        "available_date",
        "known_from",
        "filing_date",
        "period_end",
        "sec_filing_url",
        "accession_number",
    }
)

# Remote MCP DoS caps (strictly bounded in-memory auditing)
MAX_REMOTE_RETURNS = 20_000
MAX_REMOTE_ENTITY_PNL = 10_000
MAX_REMOTE_PANEL_ROWS = 50_000


@dataclass(frozen=True)
class GuardResult:
    """Result of one deterministic research-integrity guard."""

    guard: str
    status: GuardStatus
    message: str
    metrics: dict[str, Any] = field(default_factory=dict)
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "guard": self.guard,
            "status": self.status,
            "message": self.message,
            "metrics": self.metrics,
        }
        if self.remediation:
            out["remediation"] = self.remediation
        return out


@dataclass
class AuditBundle:
    """Typed container holding strategy/backtest/panel artifacts for unified auditing."""

    returns: Any = None
    turnover: float | Sequence[float] | None = None
    rf: float | Sequence[float] | None = None
    rf_unit: Literal["per_period", "annualized"] = "per_period"
    periods_per_year: int = 252
    cost_bps_grid: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 30.0, 50.0)
    cost_floor_bps: float = 15.0
    min_net_sharpe: float = 0.0
    entity_pnl: Mapping[str, float] | Sequence[Mapping[str, Any]] | None = None
    top_n_concentration: int = 5
    max_top_n_pnl_share: float = 0.65
    shifted_returns: Any = None
    max_shift_sharpe_decay: float = 0.60
    panel: Any = None
    signal_fn: Callable[[Any], Any] | None = None
    date_col: str | None = None
    entity_col: str | None = None
    published_col: str | None = None
    decision_col: str | None = None
    cutoff_dates: Sequence[Any] | None = None
    feature_cols: Sequence[str] | None = None
    min_coverage_ratio: float = 0.80
    expected_start_date: str | None = None
    expected_end_date: str | None = None


@dataclass
class AuditReport:
    """Aggregated outcome of running OpenPIT research integrity guards."""

    results: dict[str, GuardResult]

    def get(self, guard_name: str) -> GuardResult | None:
        return self.results.get(guard_name)

    def audit(self, required: Sequence[str] | None = None) -> dict[str, Any]:
        """Compute strict release verdict: ``PROMOTE`` | ``FAIL`` | ``WITHHELD``.

        Any required guard that is ``INCOMPLETE`` forces ``WITHHELD`` so missing
        artifacts can never silently pass a release gate.
        """
        target_names = list(required) if required is not None else list(self.results.keys())
        passed: list[str] = []
        failed: list[str] = []
        incomplete: list[str] = []
        remediations: list[dict[str, str]] = []

        for name in target_names:
            res = self.results.get(name)
            if res is None:
                incomplete.append(name)
                remediations.append(
                    {
                        "guard": name,
                        "status": "INCOMPLETE",
                        "remediation": f"Guard '{name}' was not evaluated; include required inputs and re-run.",
                    }
                )
                continue
            if res.status == "PASS":
                passed.append(name)
            elif res.status == "FAIL":
                failed.append(name)
                if res.remediation:
                    remediations.append(
                        {"guard": name, "status": "FAIL", "remediation": res.remediation}
                    )
            else:
                incomplete.append(name)
                if res.remediation:
                    remediations.append(
                        {"guard": name, "status": "INCOMPLETE", "remediation": res.remediation}
                    )

        if failed:
            verdict: AuditVerdict = "FAIL"
            reason = f"Failed {len(failed)} guard(s): {', '.join(failed)}."
        elif required is not None and incomplete:
            verdict = "WITHHELD"
            reason = f"Required guard(s) incomplete: {', '.join(incomplete)}."
        elif not passed:
            verdict = "WITHHELD"
            reason = "No guards completed with PASS; provide backtest or panel artifacts."
        else:
            verdict = "PROMOTE"
            reason = f"All {len(passed)} evaluated guard(s) passed."

        return {
            "verdict": verdict,
            "reason": reason,
            "passed": passed,
            "failed": failed,
            "incomplete": incomplete,
            "remediations": remediations,
        }

    def summary(self, required: Sequence[str] | None = None) -> str:
        gate = self.audit(required=required)
        lines = [f"OpenPIT Audit Verdict: {gate['verdict']} — {gate['reason']}"]
        for name, res in self.results.items():
            lines.append(f"  [{res.status:10s}] {name}: {res.message}")
            if res.remediation and res.status != "PASS":
                lines.append(f"               fix -> {res.remediation}")
        return "\n".join(lines)

    def to_dict(self, required: Sequence[str] | None = None) -> dict[str, Any]:
        return {
            "gate": self.audit(required=required),
            "guards": {k: v.to_dict() for k, v in self.results.items()},
        }


# ---------------------------------------------------------------------------
# Pure-Python normalization helpers (duck-types pandas, polars, numpy, lists)
# ---------------------------------------------------------------------------


def _is_numeric_value(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    # Duck-type numpy scalar types without importing numpy
    mod = type(val).__module__
    if mod.startswith("numpy"):
        try:
            return math.isfinite(float(val))
        except (TypeError, ValueError):
            return False
    return False


def _to_float_or_nan(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _to_float_list(seq: Any) -> list[float] | None:
    if seq is None:
        return None
    if hasattr(seq, "tolist"):
        raw = seq.tolist()
    elif hasattr(seq, "to_list"):
        raw = seq.to_list()
    else:
        raw = list(seq)
    return [_to_float_or_nan(x) for x in raw]


def _parse_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, 23, 59, 59, tzinfo=timezone.utc)
    if hasattr(value, "to_pydatetime"):
        py_dt = value.to_pydatetime()
        if isinstance(py_dt, datetime):
            return py_dt if py_dt.tzinfo is not None else py_dt.replace(tzinfo=timezone.utc)
    s = str(value).strip()
    if not s or s.lower() in {"none", "nan", "nat", "null"}:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            d = date.fromisoformat(s)
            return datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=timezone.utc)
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _panel_kind(panel: Any) -> Literal["pandas", "polars", "rows", "none"]:
    if panel is None:
        return "none"
    mod = type(panel).__module__
    if mod.startswith("pandas") and hasattr(panel, "columns") and hasattr(panel, "iloc"):
        return "pandas"
    if mod.startswith("polars") and hasattr(panel, "columns") and hasattr(panel, "to_dicts"):
        return "polars"
    if isinstance(panel, Sequence) and not isinstance(panel, (str, bytes)):
        return "rows"
    return "none"


def _panel_columns(panel: Any) -> list[str]:
    kind = _panel_kind(panel)
    if kind in ("pandas", "polars"):
        return [str(c) for c in panel.columns]
    if kind == "rows":
        cols: list[str] = []
        seen: set[str] = set()
        for row in panel:
            if isinstance(row, Mapping):
                for k in row.keys():
                    ks = str(k)
                    if ks not in seen:
                        seen.add(ks)
                        cols.append(ks)
        return cols
    return []


def _panel_to_rows(panel: Any) -> list[dict[str, Any]]:
    kind = _panel_kind(panel)
    if kind == "pandas":
        return list(panel.to_dict(orient="records"))
    if kind == "polars":
        return list(panel.to_dicts())
    if kind == "rows":
        return [dict(r) for r in panel if isinstance(r, Mapping)]
    return []


def _panel_from_rows(rows: list[dict[str, Any]], template: Any) -> Any:
    kind = _panel_kind(template)
    if kind == "pandas":
        import pandas as pd

        return pd.DataFrame(rows)
    if kind == "polars":
        import polars as pl

        return pl.DataFrame(rows)
    return rows


def _detect_column(columns: Sequence[str], explicit: str | None, candidates: tuple[str, ...]) -> str | None:
    if explicit:
        return explicit if explicit in columns else None
    col_set = set(columns)
    for cand in candidates:
        if cand in col_set:
            return cand
    return None


def _coerce_signal_rows(raw: Any, expected_len: int) -> list[list[float]]:
    """Normalize a 1D or 2D signal_fn output into list[list[float]] of length expected_len."""
    if isinstance(raw, Mapping):
        raise ValueError("signal_fn returned a dict; return a Series, DataFrame, array, or list.")
    if hasattr(raw, "to_numpy"):
        seq = raw.to_numpy().tolist()
    elif hasattr(raw, "tolist"):
        seq = raw.tolist()
    elif hasattr(raw, "to_list"):
        seq = raw.to_list()
    else:
        seq = list(raw)

    if len(seq) != expected_len:
        raise ValueError(
            f"signal_fn output length ({len(seq)}) does not match panel row count ({expected_len})."
        )

    out: list[list[float]] = []
    for item in seq:
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            out.append([_to_float_or_nan(v) for v in item])
        else:
            out.append([_to_float_or_nan(item)])
    return out


def _signals_match(
    a: list[list[float]],
    b: list[list[float]],
    *,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> tuple[bool, int | None, float]:
    if len(a) != len(b):
        return False, 0, float("inf")
    max_diff = 0.0
    first_bad: int | None = None
    for idx, (row_a, row_b) in enumerate(zip(a, b, strict=True)):
        if len(row_a) != len(row_b):
            return False, idx, float("inf")
        for va, vb in zip(row_a, row_b, strict=True):
            a_nan = math.isnan(va)
            b_nan = math.isnan(vb)
            if a_nan and b_nan:
                continue
            if a_nan ^ b_nan:
                return False, idx, float("inf")
            diff = abs(va - vb)
            if diff > max_diff:
                max_diff = diff
            if diff > atol + rtol * abs(vb):
                if first_bad is None:
                    first_bad = idx
    if first_bad is not None:
        return False, first_bad, max_diff
    return True, None, max_diff


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals)


def _sample_std(vals: Sequence[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mu = _mean(vals)
    var = sum((x - mu) ** 2 for x in vals) / (n - 1)
    return math.sqrt(max(var, 0.0))


def _compute_perf_metrics(
    returns: Sequence[float],
    periods_per_year: int,
    rf_per_period: float = 0.0,
) -> dict[str, float | None]:
    clean = [x for x in returns if math.isfinite(x)]
    n = len(clean)
    if n < 2:
        return {
            "n_periods": n,
            "cagr": None,
            "sharpe": None,
            "sortino": None,
            "max_drawdown": None,
            "calmar": None,
        }

    excess = [x - rf_per_period for x in clean]
    mean_ex = _mean(excess)
    std_ex = _sample_std(excess)
    sharpe = (mean_ex / std_ex) * math.sqrt(periods_per_year) if std_ex > 1e-12 else None

    downside = [x for x in excess if x < 0.0]
    down_std = math.sqrt(sum(x * x for x in downside) / len(downside)) if downside else 0.0
    sortino = (mean_ex / down_std) * math.sqrt(periods_per_year) if down_std > 1e-12 else None

    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in clean:
        equity *= max(1.0 + r, 1e-6)
        if equity > peak:
            peak = equity
        dd = (equity / peak) - 1.0
        if dd < max_dd:
            max_dd = dd

    years = n / float(periods_per_year)
    cagr = (equity ** (1.0 / years) - 1.0) if (years > 0 and equity > 0) else -1.0
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else None

    return {
        "n_periods": n,
        "cagr": round(cagr, 6),
        "sharpe": round(sharpe, 4) if sharpe is not None else None,
        "sortino": round(sortino, 4) if sortino is not None else None,
        "max_drawdown": round(max_dd, 6),
        "calmar": round(calmar, 4) if calmar is not None else None,
    }


def _extract_rf_scalar(rf: float | Sequence[float]) -> float:
    if isinstance(rf, (int, float)):
        return float(rf)
    vals = _to_float_list(rf) or []
    finite = [v for v in vals if math.isfinite(v)]
    return _mean(finite) if finite else float("nan")


# ---------------------------------------------------------------------------
# Executable Guards
# ---------------------------------------------------------------------------


def guard_assert_causal(bundle: AuditBundle) -> GuardResult:
    """Verify signal_fn(panel) never peeks past cutoff timestamp/index k.

    Runs BOTH:
    1. Future perturbation (mutates numeric feature values strictly after t_k while
       preserving row count — catches centered rolling windows, .bfill(), and
       full-panel scalers/imputers).
    2. Future truncation (drops all rows strictly after cutoff t_k — catches
       full-sample statistics and length-dependent leakage).
    """
    if bundle.panel is None or bundle.signal_fn is None:
        return GuardResult(
            guard="assert_causal",
            status="INCOMPLETE",
            message="Missing panel or signal_fn; cannot verify causal invariance.",
            remediation="Pass both `panel` and `signal_fn` in AuditBundle to run causal perturbation tests.",
        )

    rows = _panel_to_rows(bundle.panel)
    n = len(rows)
    if n < 6:
        return GuardResult(
            guard="assert_causal",
            status="INCOMPLETE",
            message=f"Panel has only {n} rows (need >= 6 for causal cutoff perturbation).",
            remediation="Provide a multi-date panel with at least 6 rows.",
        )

    cols = _panel_columns(bundle.panel)
    date_col = _detect_column(cols, bundle.date_col, _DEFAULT_DATE_COLS)
    entity_col = _detect_column(cols, bundle.entity_col, _DEFAULT_ENTITY_COLS)

    try:
        base_out = _coerce_signal_rows(bundle.signal_fn(bundle.panel), n)
    except Exception as exc:
        return GuardResult(
            guard="assert_causal",
            status="FAIL",
            message=f"signal_fn raised an error on base panel: {exc}",
            remediation="Ensure signal_fn(panel) returns a 1D/2D numeric Series/array/list matching len(panel).",
        )

    protect_cols = set(_DEFAULT_METADATA_COLS)
    if date_col:
        protect_cols.add(date_col)
    if entity_col:
        protect_cols.add(entity_col)
    perturb_cols = [
        c
        for c in cols
        if c not in protect_cols and any(_is_numeric_value(r.get(c)) for r in rows[: min(n, 50)])
    ]
    if not perturb_cols:
        return GuardResult(
            guard="assert_causal",
            status="INCOMPLETE",
            message="No numeric feature columns found to perturb after cutoff.",
            remediation="Include numeric price/fundamental feature columns in panel.",
        )

    cutoffs_spec: list[tuple[str, list[int], list[int]]] = []
    if date_col:
        parsed_dates = [_parse_timestamp(r.get(date_col)) for r in rows]
        valid_dates = sorted({d for d in parsed_dates if d is not None})
        if len(valid_dates) < 3:
            return GuardResult(
                guard="assert_causal",
                status="INCOMPLETE",
                message=f"Need >= 3 distinct timestamps in '{date_col}' (found {len(valid_dates)}).",
                remediation="Supply a panel spanning at least 3 distinct dates.",
            )
        if bundle.cutoff_dates:
            chosen = [d for d in (_parse_timestamp(x) for x in bundle.cutoff_dates) if d is not None]
        else:
            idxs = sorted({max(0, int(len(valid_dates) * q) - 1) for q in (0.4, 0.7)})
            chosen = [valid_dates[i] for i in idxs if i < len(valid_dates) - 1]
        for cut in chosen:
            pre_idx = [i for i, d in enumerate(parsed_dates) if d is not None and d <= cut]
            post_idx = [i for i, d in enumerate(parsed_dates) if d is not None and d > cut]
            if pre_idx and post_idx:
                cutoffs_spec.append((cut.date().isoformat(), pre_idx, post_idx))
    else:
        idxs = sorted({int(n * 0.4), int(n * 0.7)})
        for k in idxs:
            if 1 <= k < n - 1:
                cutoffs_spec.append((f"index={k}", list(range(k + 1)), list(range(k + 1, n))))

    if not cutoffs_spec:
        return GuardResult(
            guard="assert_causal",
            status="INCOMPLETE",
            message="Could not construct a valid pre/post split from cutoff_dates.",
            remediation="Provide cutoff_dates strictly between the first and last panel timestamps.",
        )

    rng = random.Random(42)
    for label, pre_idx, post_idx in cutoffs_spec:
        # Test 1: Future Perturbation (same row count)
        pert_rows = [dict(r) for r in rows]
        for i in post_idx:
            row = pert_rows[i]
            for c in perturb_cols:
                v = row.get(c)
                if _is_numeric_value(v):
                    scale = max(abs(float(v)), 1.0)
                    row[c] = float(v) + rng.uniform(2.5, 7.5) * scale
        pert_panel = _panel_from_rows(pert_rows, bundle.panel)
        try:
            pert_out = _coerce_signal_rows(bundle.signal_fn(pert_panel), n)
        except Exception as exc:
            return GuardResult(
                guard="assert_causal",
                status="FAIL",
                message=f"signal_fn failed on future-perturbed panel after {label}: {exc}",
                metrics={"cutoff": label, "test": "future_perturbation"},
                remediation="Make signal_fn numerically stable and independent of future bars.",
            )
        base_pre = [base_out[i] for i in pre_idx]
        pert_pre = [pert_out[i] for i in pre_idx]
        ok, first_pos, max_diff = _signals_match(base_pre, pert_pre)
        if not ok:
            orig_row_idx = pre_idx[first_pos or 0]
            leak_date = rows[orig_row_idx].get(date_col) if date_col else orig_row_idx
            leak_entity = rows[orig_row_idx].get(entity_col) if entity_col else None
            return GuardResult(
                guard="assert_causal",
                status="FAIL",
                message=(
                    f"Look-ahead leak detected (future perturbation after {label}): "
                    f"past signal shifted at row {orig_row_idx} (date={leak_date}, entity={leak_entity}, max_diff={max_diff:.3e})."
                ),
                metrics={
                    "cutoff": label,
                    "test": "future_perturbation",
                    "first_leaking_row": orig_row_idx,
                    "first_leaking_date": str(leak_date),
                    "first_leaking_entity": str(leak_entity) if leak_entity is not None else None,
                    "max_abs_diff": None if math.isinf(max_diff) else round(max_diff, 8),
                },
                remediation=(
                    "Remove future-peeking operations: eliminate negative shifts (.shift(-k)), "
                    "centered rolling windows (center=True), .bfill(), or full-panel scalers/imputers "
                    "(fit StandardScaler/SimpleImputer only inside each expanding training fold or per as_of_date)."
                ),
            )

        # Test 2: Future Truncation (drop rows after cutoff)
        trunc_rows = [dict(rows[i]) for i in pre_idx]
        trunc_panel = _panel_from_rows(trunc_rows, bundle.panel)
        try:
            trunc_out = _coerce_signal_rows(bundle.signal_fn(trunc_panel), len(pre_idx))
        except Exception as exc:
            return GuardResult(
                guard="assert_causal",
                status="FAIL",
                message=f"signal_fn failed on truncated panel <= {label}: {exc}",
                metrics={"cutoff": label, "test": "future_truncation"},
                remediation="Ensure signal_fn works on expanding prefixes without requiring full-sample length.",
            )
        ok_t, first_pos_t, max_diff_t = _signals_match(base_pre, trunc_out)
        if not ok_t:
            orig_row_idx = pre_idx[first_pos_t or 0]
            leak_date = rows[orig_row_idx].get(date_col) if date_col else orig_row_idx
            return GuardResult(
                guard="assert_causal",
                status="FAIL",
                message=(
                    f"Look-ahead leak detected (truncation at {label}): "
                    f"signal changed when future rows were dropped (row {orig_row_idx}, date={leak_date}, max_diff={max_diff_t:.3e})."
                ),
                metrics={
                    "cutoff": label,
                    "test": "future_truncation",
                    "first_leaking_row": orig_row_idx,
                    "first_leaking_date": str(leak_date),
                    "max_abs_diff": None if math.isinf(max_diff_t) else round(max_diff_t, 8),
                },
                remediation=(
                    "Your transform depends on future sample statistics or full-panel length. "
                    "Compute scalers/imputations strictly per as_of_date or on expanding <= t slices."
                ),
            )

    return GuardResult(
        guard="assert_causal",
        status="PASS",
        message=(
            f"Causal invariance verified across {len(cutoffs_spec)} cutoff(s) "
            f"(both future-perturbation and prefix-truncation matched bitwise)."
        ),
        metrics={
            "cutoffs_tested": [c[0] for c in cutoffs_spec],
            "perturbed_columns": len(perturb_cols),
            "rows_checked": n,
        },
    )


def guard_assert_group_isolation(bundle: AuditBundle) -> GuardResult:
    """Detect missing `.groupby(entity_col)` before rolling/shift/ffill on stacked panels.

    Permutes entity ordering (date-interleaved & entity-reversed stacked while preserving
    each entity's internal chronological order). Both valid `groupby(entity)` time-series
    transforms and valid `groupby(date)` cross-sectional transforms stay 100% invariant;
    ungrouped `df['close'].rolling()` fails immediately.
    """
    if bundle.panel is None or bundle.signal_fn is None:
        return GuardResult(
            guard="assert_group_isolation",
            status="INCOMPLETE",
            message="Missing panel or signal_fn; cannot verify multi-entity groupby isolation.",
            remediation="Pass both `panel` (with entity + date columns) and `signal_fn` in AuditBundle.",
        )

    rows = _panel_to_rows(bundle.panel)
    cols = _panel_columns(bundle.panel)
    date_col = _detect_column(cols, bundle.date_col, _DEFAULT_DATE_COLS)
    entity_col = _detect_column(cols, bundle.entity_col, _DEFAULT_ENTITY_COLS)

    if not entity_col or not date_col:
        return GuardResult(
            guard="assert_group_isolation",
            status="INCOMPLETE",
            message="Panel lacks explicit entity_col or date_col; cannot test cross-entity bleed.",
            remediation="Include both an entity identifier column (ticker/cik/entity_id) and date column.",
        )

    entities = sorted({str(r.get(entity_col)) for r in rows if r.get(entity_col) is not None})
    if len(entities) < 2:
        return GuardResult(
            guard="assert_group_isolation",
            status="INCOMPLETE",
            message=f"Only {len(entities)} entity in panel; need >= 2 entities to test cross-entity bleed.",
            remediation="Run group isolation on a multi-entity panel.",
        )

    keys = [(str(r.get(entity_col)), str(r.get(date_col))) for r in rows]
    if len(set(keys)) != len(keys):
        return GuardResult(
            guard="assert_group_isolation",
            status="INCOMPLETE",
            message="Duplicate (entity, date) keys detected; cannot align permuted panel rows uniquely.",
            remediation="Deduplicate panel on (entity_col, date_col) before running group isolation.",
        )

    n = len(rows)
    try:
        base_out = _coerce_signal_rows(bundle.signal_fn(bundle.panel), n)
    except Exception as exc:
        return GuardResult(
            guard="assert_group_isolation",
            status="FAIL",
            message=f"signal_fn failed on base panel: {exc}",
            remediation="Fix signal_fn execution error on the base panel.",
        )

    entity_rank = {e: idx for idx, e in enumerate(reversed(entities))}
    indexed_rows = list(enumerate(rows))
    order_interleaved = sorted(
        indexed_rows,
        key=lambda pair: (
            _parse_timestamp(pair[1].get(date_col)) or datetime.min.replace(tzinfo=timezone.utc),
            entity_rank.get(str(pair[1].get(entity_col)), 0),
        ),
    )
    order_stacked = sorted(
        indexed_rows,
        key=lambda pair: (
            entity_rank.get(str(pair[1].get(entity_col)), 0),
            _parse_timestamp(pair[1].get(date_col)) or datetime.min.replace(tzinfo=timezone.utc),
        ),
    )

    for order_name, ordered in (
        ("date_interleaved", order_interleaved),
        ("entity_reversed_stacked", order_stacked),
    ):
        perm_indices = [idx for idx, _ in ordered]
        perm_rows = [dict(r) for _, r in ordered]
        perm_panel = _panel_from_rows(perm_rows, bundle.panel)
        try:
            perm_out = _coerce_signal_rows(bundle.signal_fn(perm_panel), n)
        except Exception as exc:
            return GuardResult(
                guard="assert_group_isolation",
                status="FAIL",
                message=f"signal_fn failed on reordered panel ({order_name}): {exc}",
                remediation=f"Sort explicitly by ({entity_col}, {date_col}) and group by {entity_col} inside signal_fn.",
            )
        realigned: list[list[float]] = [[] for _ in range(n)]
        for new_pos, orig_idx in enumerate(perm_indices):
            realigned[orig_idx] = perm_out[new_pos]

        ok, first_idx, max_diff = _signals_match(base_out, realigned)
        if not ok:
            bad_row = rows[first_idx or 0]
            return GuardResult(
                guard="assert_group_isolation",
                status="FAIL",
                message=(
                    f"Cross-entity bleed detected under '{order_name}' ordering at "
                    f"{entity_col}={bad_row.get(entity_col)}, {date_col}={bad_row.get(date_col)} "
                    f"(max_diff={max_diff:.3e})."
                ),
                metrics={
                    "ordering_test": order_name,
                    "entity_col": entity_col,
                    "date_col": date_col,
                    "first_bleed_entity": str(bad_row.get(entity_col)),
                    "first_bleed_date": str(bad_row.get(date_col)),
                    "max_abs_diff": None if math.isinf(max_diff) else round(max_diff, 8),
                },
                remediation=(
                    f"Wrap all rolling, shift, diff, pct_change, and ffill calls in "
                    f"df.sort_values(['{entity_col}', '{date_col}']).groupby('{entity_col}') "
                    f"so one ticker's history never bleeds into the next ticker."
                ),
            )

    return GuardResult(
        guard="assert_group_isolation",
        status="PASS",
        message=f"Zero cross-entity bleed across {len(entities)} entities ({n} rows).",
        metrics={"entities_checked": len(entities), "rows_checked": n, "entity_col": entity_col},
    )


def guard_check_pit_timestamps(bundle: AuditBundle) -> GuardResult:
    """Assert published_at <= decision_date on every non-null row (exact PIT provenance)."""
    if bundle.panel is None:
        return GuardResult(
            guard="check_pit_timestamps",
            status="INCOMPLETE",
            message="No panel supplied; cannot verify PIT filing/publication timestamps.",
            remediation="Pass panel rows containing both decision date and publication timestamp columns.",
        )

    rows = _panel_to_rows(bundle.panel)
    if not rows:
        return GuardResult(
            guard="check_pit_timestamps",
            status="INCOMPLETE",
            message="Panel is empty; cannot verify PIT timestamps.",
            remediation="Supply a non-empty PIT panel.",
        )

    cols = _panel_columns(bundle.panel)
    pub_col = _detect_column(cols, bundle.published_col, _DEFAULT_PUBLISHED_COLS)
    dec_col = _detect_column(cols, bundle.decision_col or bundle.date_col, _DEFAULT_DATE_COLS)
    entity_col = _detect_column(cols, bundle.entity_col, _DEFAULT_ENTITY_COLS)

    if not pub_col or not dec_col:
        return GuardResult(
            guard="check_pit_timestamps",
            status="INCOMPLETE",
            message=(
                f"Missing PIT timestamp column(s): published_col={pub_col!r}, decision_col={dec_col!r}. "
                "Cannot confirm zero restatement/publication-lag leakage."
            ),
            metrics={"published_col": pub_col, "decision_col": dec_col, "available_columns": cols[:20]},
            remediation=(
                "Retain `latest_source_published_at` / `accepted_at_utc` and `as_of_date` "
                "from OpenPIT panel responses instead of dropping timestamp provenance columns."
            ),
        )

    checked = 0
    missing_pub = 0
    violations: list[dict[str, Any]] = []
    max_leak_days = 0.0

    for idx, row in enumerate(rows):
        dec_dt = _parse_timestamp(row.get(dec_col))
        pub_dt = _parse_timestamp(row.get(pub_col))
        if dec_dt is None:
            continue
        if pub_dt is None:
            missing_pub += 1
            continue
        checked += 1
        if pub_dt > dec_dt:
            leak_days = (pub_dt - dec_dt).total_seconds() / 86400.0
            max_leak_days = max(max_leak_days, leak_days)
            if len(violations) < 10:
                violations.append(
                    {
                        "row": idx,
                        "entity": str(row.get(entity_col)) if entity_col else None,
                        "decision_at": str(row.get(dec_col)),
                        "published_at": str(row.get(pub_col)),
                        "leak_days": round(leak_days, 2),
                    }
                )

    if checked == 0:
        return GuardResult(
            guard="check_pit_timestamps",
            status="INCOMPLETE",
            message=f"Found '{pub_col}' and '{dec_col}' columns, but 0 rows had parseable timestamp pairs.",
            metrics={"rows": len(rows), "missing_published_at": missing_pub},
            remediation="Populate ISO-8601 dates/timestamps in published_col and decision_col.",
        )

    if violations:
        return GuardResult(
            guard="check_pit_timestamps",
            status="FAIL",
            message=(
                f"PIT timestamp violation: {len(violations)} row(s) (up to {max_leak_days:.1f} days future leak) "
                f"have {pub_col} > {dec_col}."
            ),
            metrics={
                "rows_checked": checked,
                "violation_count": len(violations),
                "max_leak_days": round(max_leak_days, 2),
                "sample_violations": violations[:5],
            },
            remediation=(
                "Filter every observation strictly by `published_at <= as_of` (e.g., use OpenPIT "
                "`get_fundamentals` / `get_pit_panel` with `public_as_of` <= trade decision date so "
                "later restatements or filing lags cannot leak backward)."
            ),
        )

    return GuardResult(
        guard="check_pit_timestamps",
        status="PASS",
        message=f"All {checked} timestamped rows satisfy {pub_col} <= {dec_col} (zero publication-lag leakage).",
        metrics={
            "rows_checked": checked,
            "missing_published_at": missing_pub,
            "published_col": pub_col,
            "decision_col": dec_col,
        },
    )


def guard_check_panel_coverage(bundle: AuditBundle) -> GuardResult:
    """Check feature non-null coverage against AutoQuant's 80% floor & date scope match."""
    if bundle.panel is None:
        return GuardResult(
            guard="check_panel_coverage",
            status="INCOMPLETE",
            message="No panel supplied; cannot audit feature coverage or window scope.",
            remediation="Pass `panel` in AuditBundle to check non-null coverage and evaluated window.",
        )

    rows = _panel_to_rows(bundle.panel)
    if not rows:
        return GuardResult(
            guard="check_panel_coverage",
            status="FAIL",
            message="Panel has 0 rows (0.0% coverage).",
            metrics={"rows": 0, "coverage_ratio": 0.0},
            remediation="Check universe code, date range, and metric availability.",
        )

    cols = _panel_columns(bundle.panel)
    date_col = _detect_column(cols, bundle.date_col, _DEFAULT_DATE_COLS)
    if bundle.feature_cols:
        feat_cols = [c for c in bundle.feature_cols if c in cols]
    else:
        feat_cols = [c for c in cols if c not in _DEFAULT_METADATA_COLS]

    if not feat_cols:
        return GuardResult(
            guard="check_panel_coverage",
            status="INCOMPLETE",
            message="No feature columns found outside metadata columns.",
            remediation="Specify `feature_cols` explicitly or include factor/fundamental columns.",
        )

    col_coverage: dict[str, float] = {}
    total_cells = 0
    non_null_cells = 0
    for c in feat_cols:
        valid = 0
        for r in rows:
            v = r.get(c)
            if v is not None and not (isinstance(v, float) and math.isnan(v)) and str(v).strip() != "":
                valid += 1
        cov = valid / len(rows)
        col_coverage[c] = round(cov, 4)
        non_null_cells += valid
        total_cells += len(rows)

    overall_cov = non_null_cells / max(total_cells, 1)
    sparse_cols = [c for c, cov in col_coverage.items() if cov < bundle.min_coverage_ratio]

    scope_mismatch: str | None = None
    actual_start: str | None = None
    actual_end: str | None = None
    if date_col:
        parsed = sorted(d for d in (_parse_timestamp(r.get(date_col)) for r in rows) if d is not None)
        if parsed:
            actual_start = parsed[0].date().isoformat()
            actual_end = parsed[-1].date().isoformat()
            if bundle.expected_start_date:
                exp_s = _parse_timestamp(bundle.expected_start_date)
                if exp_s and (parsed[0] - exp_s).days > 45:
                    scope_mismatch = (
                        f"Actual panel starts {actual_start}, missing >45d from expected start {bundle.expected_start_date}."
                    )
            if bundle.expected_end_date and scope_mismatch is None:
                exp_e = _parse_timestamp(bundle.expected_end_date)
                if exp_e and (exp_e - parsed[-1]).days > 45:
                    scope_mismatch = (
                        f"Actual panel ends {actual_end}, missing >45d before expected end {bundle.expected_end_date}."
                    )

    if overall_cov < bundle.min_coverage_ratio or scope_mismatch is not None:
        reasons = []
        if overall_cov < bundle.min_coverage_ratio:
            reasons.append(
                f"overall feature coverage {overall_cov:.1%} < {bundle.min_coverage_ratio:.0%} floor "
                f"({len(sparse_cols)} sparse col(s): {', '.join(sparse_cols[:5])})"
            )
        if scope_mismatch:
            reasons.append(scope_mismatch)
        return GuardResult(
            guard="check_panel_coverage",
            status="FAIL",
            message="Coverage/scope gate failed: " + "; ".join(reasons),
            metrics={
                "rows": len(rows),
                "overall_coverage": round(overall_cov, 4),
                "min_coverage_ratio": bundle.min_coverage_ratio,
                "sparse_columns": sparse_cols[:15],
                "actual_start_date": actual_start,
                "actual_end_date": actual_end,
            },
            remediation=(
                "Emit VERDICT: WITHHELD or narrow the evaluated window/universe to periods with >=80% "
                "non-null PIT coverage; never silently extrapolate over sparse historical columns."
            ),
        )

    return GuardResult(
        guard="check_panel_coverage",
        status="PASS",
        message=(
            f"Coverage {overall_cov:.1%} across {len(feat_cols)} feature(s) and {len(rows)} rows "
            f"(floor {bundle.min_coverage_ratio:.0%})."
        ),
        metrics={
            "rows": len(rows),
            "feature_count": len(feat_cols),
            "overall_coverage": round(overall_cov, 4),
            "actual_start_date": actual_start,
            "actual_end_date": actual_end,
        },
    )


def guard_cost_curve(bundle: AuditBundle) -> GuardResult:
    """Stress-test net Sharpe/CAGR across a two-leg bps cost curve & compute break-even bps."""
    rets = _to_float_list(bundle.returns)
    if rets is None or len(rets) < 2 or bundle.turnover is None:
        return GuardResult(
            guard="cost_curve",
            status="INCOMPLETE",
            message="Missing returns (>=2 periods) or turnover; cannot evaluate transaction-cost survival.",
            remediation="Supply both `returns` and two-way `turnover` (scalar or per-period array) in AuditBundle.",
        )

    if isinstance(bundle.turnover, (int, float)):
        to_list = [float(bundle.turnover)] * len(rets)
    else:
        to_list = _to_float_list(bundle.turnover)
        if to_list is None or len(to_list) != len(rets):
            return GuardResult(
                guard="cost_curve",
                status="FAIL",
                message="turnover length does not match returns length.",
                remediation="Pass turnover either as a scalar average two-way turnover or an array matching len(returns).",
            )

    if any(t < 0 or not math.isfinite(t) for t in to_list):
        return GuardResult(
            guard="cost_curve",
            status="FAIL",
            message="Negative or non-finite turnover values detected.",
            remediation="Turnover must be finite and non-negative (two-way turnover fraction per rebalance period).",
        )

    rf_per_period = 0.0
    if bundle.rf is not None:
        rf_val = _extract_rf_scalar(bundle.rf)
        if math.isfinite(rf_val):
            rf_per_period = (rf_val / float(bundle.periods_per_year)) if bundle.rf_unit == "annualized" else rf_val

    grid = sorted({float(b) for b in bundle.cost_bps_grid} | {0.0, float(bundle.cost_floor_bps)})
    curve: list[dict[str, Any]] = []
    floor_metrics: dict[str, Any] | None = None

    for bps in grid:
        rate = bps / 10_000.0
        net = [r - (to * rate) for r, to in zip(rets, to_list, strict=True)]
        m = _compute_perf_metrics(net, bundle.periods_per_year, rf_per_period=rf_per_period)
        entry = {"cost_bps": bps, **m}
        curve.append(entry)
        if abs(bps - bundle.cost_floor_bps) < 1e-9:
            floor_metrics = entry

    finite_pairs = [(r, to) for r, to in zip(rets, to_list, strict=True) if math.isfinite(r) and math.isfinite(to)]
    mean_gross_excess = _mean([r - rf_per_period for r, _ in finite_pairs]) if finite_pairs else 0.0
    mean_to = _mean([to for _, to in finite_pairs]) if finite_pairs else 0.0
    if mean_to > 1e-12:
        breakeven_bps = (mean_gross_excess / mean_to) * 10_000.0
    else:
        breakeven_bps = float("inf") if mean_gross_excess > 0 else 0.0

    gross_m = curve[0]
    floor_sharpe = floor_metrics.get("sharpe") if floor_metrics else None
    floor_cagr = floor_metrics.get("cagr") if floor_metrics else None

    if floor_sharpe is None or floor_sharpe <= bundle.min_net_sharpe:
        return GuardResult(
            guard="cost_curve",
            status="FAIL",
            message=(
                f"Alpha collapses under {bundle.cost_floor_bps:.0f} bps two-leg costs: "
                f"gross Sharpe={gross_m['sharpe']}, net@{bundle.cost_floor_bps:.0f}bps Sharpe={floor_sharpe}, "
                f"CAGR={floor_cagr}, break-even={breakeven_bps:.1f} bps (avg 2-way TO={mean_to:.2%}/period)."
            ),
            metrics={
                "cost_floor_bps": bundle.cost_floor_bps,
                "min_net_sharpe": bundle.min_net_sharpe,
                "gross_sharpe": gross_m["sharpe"],
                "net_sharpe_at_floor": floor_sharpe,
                "net_cagr_at_floor": floor_cagr,
                "avg_two_way_turnover": round(mean_to, 6),
                "breakeven_bps": None if math.isinf(breakeven_bps) else round(breakeven_bps, 2),
                "curve": curve,
            },
            remediation=(
                "Strategy fails net of institutional friction. Slow rebalance cadence, add a turnover "
                "buffer / rank hysteresis band, or KILL the hypothesis per AutoQuant Gate."
            ),
        )

    return GuardResult(
        guard="cost_curve",
        status="PASS",
        message=(
            f"Survives {bundle.cost_floor_bps:.0f} bps two-leg costs: "
            f"net Sharpe={floor_sharpe:.2f} (gross {gross_m['sharpe']}), "
            f"break-even={breakeven_bps:.1f} bps, avg 2-way TO={mean_to:.1%}/period."
        ),
        metrics={
            "cost_floor_bps": bundle.cost_floor_bps,
            "gross_sharpe": gross_m["sharpe"],
            "net_sharpe_at_floor": floor_sharpe,
            "net_cagr_at_floor": floor_cagr,
            "avg_two_way_turnover": round(mean_to, 6),
            "breakeven_bps": None if math.isinf(breakeven_bps) else round(breakeven_bps, 2),
            "curve": curve,
        },
    )


def guard_stress_concentration(bundle: AuditBundle) -> GuardResult:
    """Remove top-N single-name P&L contributors to catch lottery-ticket alpha illusions."""
    if bundle.entity_pnl is None:
        return GuardResult(
            guard="stress_concentration",
            status="INCOMPLETE",
            message="No per-entity P&L breakdown supplied; cannot run top-N single-name concentration stress.",
            remediation="Pass `entity_pnl` as {ticker: total_pnl} or [{ticker, pnl}] to run AutoQuant concentration stress.",
        )

    pnl_map: dict[str, float] = {}
    if isinstance(bundle.entity_pnl, Mapping):
        for k, v in bundle.entity_pnl.items():
            if _is_numeric_value(v):
                pnl_map[str(k)] = float(v)
    else:
        for row in bundle.entity_pnl:
            if not isinstance(row, Mapping):
                continue
            ekey = next((row[c] for c in _DEFAULT_ENTITY_COLS if c in row and row[c] is not None), None)
            pval = next((row[c] for c in ("pnl", "total_pnl", "contribution", "return_contribution") if c in row), None)
            if ekey is not None and _is_numeric_value(pval):
                pnl_map[str(ekey)] = pnl_map.get(str(ekey), 0.0) + float(pval)

    if len(pnl_map) < max(bundle.top_n_concentration + 1, 6):
        return GuardResult(
            guard="stress_concentration",
            status="INCOMPLETE",
            message=f"Only {len(pnl_map)} entities in entity_pnl (need > {bundle.top_n_concentration}).",
            remediation="Provide full universe per-entity P&L contributions.",
        )

    total_pnl = sum(pnl_map.values())
    ranked = sorted(pnl_map.items(), key=lambda kv: kv[1], reverse=True)
    top_n = ranked[: bundle.top_n_concentration]
    top_n_sum = sum(v for _, v in top_n)
    ex_top_n = total_pnl - top_n_sum
    pos_total = sum(v for v in pnl_map.values() if v > 0)
    top_n_pos_share = (sum(max(v, 0.0) for _, v in top_n) / pos_total) if pos_total > 1e-12 else 1.0

    failed = (total_pnl > 0 and ex_top_n <= 0) or (top_n_pos_share > bundle.max_top_n_pnl_share)
    metrics = {
        "entities_count": len(pnl_map),
        "top_n": bundle.top_n_concentration,
        "total_pnl": round(total_pnl, 6),
        "top_n_pnl": round(top_n_sum, 6),
        "ex_top_n_pnl": round(ex_top_n, 6),
        "top_n_share_of_positive_pnl": round(top_n_pos_share, 4),
        "max_allowed_share": bundle.max_top_n_pnl_share,
        "top_contributors": [{"entity": k, "pnl": round(v, 6)} for k, v in top_n],
    }

    if failed:
        return GuardResult(
            guard="stress_concentration",
            status="FAIL",
            message=(
                f"Single-name concentration trap: top {bundle.top_n_concentration} names account for "
                f"{top_n_pos_share:.1%} of positive P&L; ex-top-{bundle.top_n_concentration} P&L={ex_top_n:.4f}."
            ),
            metrics=metrics,
            remediation=(
                "Alpha is driven by a handful of outliers. Enforce position caps, sector/country "
                "neutralization, or winsorized rank weighting and verify alpha persists ex-top-5."
            ),
        )

    return GuardResult(
        guard="stress_concentration",
        status="PASS",
        message=(
            f"Broad alpha across {len(pnl_map)} names: top {bundle.top_n_concentration} represent "
            f"{top_n_pos_share:.1%} of positive P&L (ex-top-{bundle.top_n_concentration} P&L={ex_top_n:.4f})."
        ),
        metrics=metrics,
    )


def guard_stress_rebalance_shift(bundle: AuditBundle) -> GuardResult:
    """Check whether delaying execution/rebalancing by 1 bar or 1 week collapses Sharpe."""
    base_rets = _to_float_list(bundle.returns)
    shifted = _to_float_list(bundle.shifted_returns)
    if base_rets is None or shifted is None or len(base_rets) < 4 or len(shifted) < 4:
        return GuardResult(
            guard="stress_rebalance_shift",
            status="INCOMPLETE",
            message="Missing returns or shifted_returns (>=4 periods); cannot test execution-delay sensitivity.",
            remediation=(
                "Recompute returns with a +1 bar / +1 week trade execution lag and pass as `shifted_returns` "
                "to prove performance is not an artifact of same-bar close fills."
            ),
        )

    rf_per_period = 0.0
    if bundle.rf is not None:
        rf_val = _extract_rf_scalar(bundle.rf)
        if math.isfinite(rf_val):
            rf_per_period = (rf_val / float(bundle.periods_per_year)) if bundle.rf_unit == "annualized" else rf_val

    base_m = _compute_perf_metrics(base_rets, bundle.periods_per_year, rf_per_period=rf_per_period)
    shift_m = _compute_perf_metrics(shifted, bundle.periods_per_year, rf_per_period=rf_per_period)

    base_sh = base_m["sharpe"]
    shift_sh = shift_m["sharpe"]
    if base_sh is None or shift_sh is None:
        return GuardResult(
            guard="stress_rebalance_shift",
            status="INCOMPLETE",
            message="Zero variance in returns or shifted_returns; Sharpe undefined.",
        )

    decay = ((base_sh - shift_sh) / abs(base_sh)) if abs(base_sh) > 1e-9 else 0.0
    collapsed = (base_sh > 0.25 and shift_sh <= 0.0) or (base_sh > 0.25 and decay > bundle.max_shift_sharpe_decay)

    metrics = {
        "base_sharpe": base_sh,
        "shifted_sharpe": shift_sh,
        "sharpe_decay_ratio": round(decay, 4),
        "max_allowed_decay": bundle.max_shift_sharpe_decay,
        "base_cagr": base_m["cagr"],
        "shifted_cagr": shift_m["cagr"],
    }

    if collapsed:
        return GuardResult(
            guard="stress_rebalance_shift",
            status="FAIL",
            message=(
                f"Execution-timing fragility: Sharpe collapsed from {base_sh:.2f} -> {shift_sh:.2f} "
                f"({decay:.1%} decay) under shifted execution."
            ),
            metrics=metrics,
            remediation=(
                "Check for same-bar close-fill look-ahead (e.g., vectorbt default close execution or "
                "alphalens unlagged returns). Trade strictly at T+1 open/close after signal formation."
            ),
        )

    return GuardResult(
        guard="stress_rebalance_shift",
        status="PASS",
        message=f"Stable under execution shift: Sharpe {base_sh:.2f} -> {shift_sh:.2f} ({decay:.1%} decay).",
        metrics=metrics,
    )


def guard_check_rf_scale(bundle: AuditBundle) -> GuardResult:
    """Catch the empyrical/quantstats bug: passing annualized rf (e.g. 0.05) as a per-period rate."""
    if bundle.rf is None:
        return GuardResult(
            guard="check_rf_scale",
            status="INCOMPLETE",
            message="No risk-free rate `rf` supplied; skipped rf unit/scale sanity check.",
            remediation="Supply `rf` and `rf_unit` ('per_period' or 'annualized') when computing Sharpe/Sortino.",
        )

    rf_val = _extract_rf_scalar(bundle.rf)
    if not math.isfinite(rf_val):
        return GuardResult(
            guard="check_rf_scale",
            status="FAIL",
            message="Non-finite risk-free rate supplied.",
            remediation="Replace NaN/Inf values in `rf` with finite T-bill rates (e.g., FRED DGS3MO/TB3MS).",
        )

    implied_annual = rf_val if bundle.rf_unit == "annualized" else rf_val * float(bundle.periods_per_year)
    metrics = {
        "rf_input": round(rf_val, 8),
        "rf_unit": bundle.rf_unit,
        "periods_per_year": bundle.periods_per_year,
        "implied_annualized_rf": round(implied_annual, 6),
    }

    if bundle.rf_unit == "per_period" and bundle.periods_per_year >= 12 and (implied_annual > 0.25 or implied_annual < -0.05):
        return GuardResult(
            guard="check_rf_scale",
            status="FAIL",
            message=(
                f"Unscaled annualized risk-free rate trap: rf={rf_val} treated as per-period at "
                f"{bundle.periods_per_year}/yr implies {implied_annual:.1%} APR."
            ),
            metrics=metrics,
            remediation=(
                f"Divide annual rf by periods_per_year ({rf_val} / {bundle.periods_per_year} = "
                f"{rf_val / bundle.periods_per_year:.6f}) or pass rf_unit='annualized'."
            ),
        )

    if implied_annual > 0.30 or implied_annual < -0.05:
        return GuardResult(
            guard="check_rf_scale",
            status="FAIL",
            message=f"Implausible implied annualized risk-free rate ({implied_annual:.1%}).",
            metrics=metrics,
            remediation="Express rf as a decimal (e.g. 0.045 for 4.5% APR, not 4.5).",
        )

    return GuardResult(
        guard="check_rf_scale",
        status="PASS",
        message=f"Risk-free rate scale valid (implied APR={implied_annual:.2%} at {bundle.periods_per_year}/yr).",
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Guard Registry & Public API
# ---------------------------------------------------------------------------

_GUARD_REGISTRY: dict[str, Callable[[AuditBundle], GuardResult]] = {
    "assert_causal": guard_assert_causal,
    "assert_group_isolation": guard_assert_group_isolation,
    "check_pit_timestamps": guard_check_pit_timestamps,
    "check_panel_coverage": guard_check_panel_coverage,
    "cost_curve": guard_cost_curve,
    "stress_concentration": guard_stress_concentration,
    "stress_rebalance_shift": guard_stress_rebalance_shift,
    "check_rf_scale": guard_check_rf_scale,
}


def list_guards() -> list[str]:
    """Return all registered executable OpenPIT research integrity guard names."""
    return list(_GUARD_REGISTRY.keys())


def get_guard(name: str) -> Callable[[AuditBundle], GuardResult]:
    """Retrieve one executable guard function by name."""
    if name not in _GUARD_REGISTRY:
        valid = ", ".join(sorted(_GUARD_REGISTRY.keys()))
        raise KeyError(f"Unknown OpenPIT audit guard '{name}'. Valid guards: {valid}")
    return _GUARD_REGISTRY[name]


def check(bundle: AuditBundle, *, guards: Sequence[str] | None = None) -> AuditReport:
    """Run all (or selected) OpenPIT research integrity guards on an AuditBundle."""
    names = list(guards) if guards is not None else list_guards()
    results: dict[str, GuardResult] = {}
    for name in names:
        fn = get_guard(name)
        results[name] = fn(bundle)
    return AuditReport(results=results)


def assert_causal(
    signal_fn: Callable[[Any], Any],
    panel: Any,
    *,
    date_col: str | None = None,
    entity_col: str | None = None,
    cutoff_dates: Sequence[Any] | None = None,
) -> GuardResult:
    """Convenience single-guard entry point verifying causal invariance of signal_fn(panel)."""
    bundle = AuditBundle(
        panel=panel,
        signal_fn=signal_fn,
        date_col=date_col,
        entity_col=entity_col,
        cutoff_dates=cutoff_dates,
    )
    return guard_assert_causal(bundle)


def audit_strategy_payload(
    *,
    returns: Sequence[float] | None = None,
    turnover: float | Sequence[float] | None = None,
    rf: float | None = None,
    rf_unit: Literal["per_period", "annualized"] = "per_period",
    periods_per_year: int = 252,
    cost_bps_grid: Sequence[float] | None = None,
    cost_floor_bps: float = 15.0,
    min_net_sharpe: float = 0.0,
    entity_pnl: Mapping[str, float] | Sequence[Mapping[str, Any]] | None = None,
    top_n_concentration: int = 5,
    max_top_n_pnl_share: float = 0.65,
    shifted_returns: Sequence[float] | None = None,
    max_shift_sharpe_decay: float = 0.60,
    panel_rows: Sequence[Mapping[str, Any]] | None = None,
    date_col: str | None = None,
    entity_col: str | None = None,
    published_col: str | None = None,
    decision_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    min_coverage_ratio: float = 0.80,
    expected_start_date: str | None = None,
    expected_end_date: str | None = None,
    required_guards: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Bounded, JSON-serializable strategy audit entry point for MCP `audit_strategy`.

    Never executes user-supplied code strings (`signal_fn` is local Python SDK only).
    Runs deterministic PIT timestamp, coverage, cost-curve, concentration, execution-shift,
    and risk-free-scale guards with strict PASS / FAIL / INCOMPLETE -> PROMOTE / FAIL / WITHHELD.
    """
    if returns is not None and len(returns) > MAX_REMOTE_RETURNS:
        raise ValueError(f"returns length ({len(returns)}) exceeds maximum allowed ({MAX_REMOTE_RETURNS}).")
    if shifted_returns is not None and len(shifted_returns) > MAX_REMOTE_RETURNS:
        raise ValueError(
            f"shifted_returns length ({len(shifted_returns)}) exceeds maximum allowed ({MAX_REMOTE_RETURNS})."
        )
    if entity_pnl is not None and len(entity_pnl) > MAX_REMOTE_ENTITY_PNL:
        raise ValueError(
            f"entity_pnl size ({len(entity_pnl)}) exceeds maximum allowed ({MAX_REMOTE_ENTITY_PNL})."
        )
    if panel_rows is not None and len(panel_rows) > MAX_REMOTE_PANEL_ROWS:
        raise ValueError(
            f"panel_rows count ({len(panel_rows)}) exceeds maximum allowed ({MAX_REMOTE_PANEL_ROWS})."
        )
    if periods_per_year < 1 or periods_per_year > 365:
        raise ValueError("periods_per_year must be between 1 and 365.")

    remote_guards = [
        "check_pit_timestamps",
        "check_panel_coverage",
        "cost_curve",
        "stress_concentration",
        "stress_rebalance_shift",
        "check_rf_scale",
    ]
    if required_guards is not None:
        unknown = [g for g in required_guards if g not in _GUARD_REGISTRY]
        if unknown:
            raise ValueError(f"Unknown required_guards: {', '.join(unknown)}. Valid: {', '.join(list_guards())}")
        eval_guards = list(dict.fromkeys([*remote_guards, *required_guards]))
    else:
        eval_guards = remote_guards

    bundle = AuditBundle(
        returns=returns,
        turnover=turnover,
        rf=rf,
        rf_unit=rf_unit,
        periods_per_year=int(periods_per_year),
        cost_bps_grid=tuple(float(x) for x in cost_bps_grid) if cost_bps_grid else (0.0, 5.0, 10.0, 15.0, 30.0, 50.0),
        cost_floor_bps=float(cost_floor_bps),
        min_net_sharpe=float(min_net_sharpe),
        entity_pnl=entity_pnl,
        top_n_concentration=int(top_n_concentration),
        max_top_n_pnl_share=float(max_top_n_pnl_share),
        shifted_returns=shifted_returns,
        max_shift_sharpe_decay=float(max_shift_sharpe_decay),
        panel=list(panel_rows) if panel_rows is not None else None,
        date_col=date_col,
        entity_col=entity_col,
        published_col=published_col,
        decision_col=decision_col,
        feature_cols=feature_cols,
        min_coverage_ratio=float(min_coverage_ratio),
        expected_start_date=expected_start_date,
        expected_end_date=expected_end_date,
    )
    report = check(bundle, guards=eval_guards)
    out = report.to_dict(required=required_guards)
    out["sdk_note"] = (
        "For local Python signal_fn causal perturbation (`assert_causal`) and cross-entity "
        "bleed (`assert_group_isolation`), run `from openpit.client.audit import AuditBundle, check`."
    )
    return out


__all__ = [
    "AuditBundle",
    "AuditReport",
    "AuditVerdict",
    "GuardResult",
    "GuardStatus",
    "assert_causal",
    "audit_strategy_payload",
    "check",
    "get_guard",
    "list_guards",
]
