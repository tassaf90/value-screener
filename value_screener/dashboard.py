"""Export everything the dashboard page needs into one JSON file."""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import pandas as pd

from . import config, db, metrics, scoring

LABELS = {
    "roic_avg": "ROIC, average", "roic_hit_rate": "Years with ROIC > 10%", "roe_avg": "ROE, average",
    "gross_margin_std": "Gross margin variation", "fcf_positive_rate": "Years with positive FCF",
    "fcf_conversion": "FCF / net income", "revenue_cagr": "Revenue growth / yr", "eps_cagr": "EPS growth / yr",
    "net_debt_ebitda": "Net debt / EBITDA", "debt_payback_years": "Years of FCF to repay debt",
    "interest_coverage": "Interest coverage", "piotroski": "Piotroski F-score", "altman_z": "Altman Z-score",
    "share_change": "Share count change / yr", "capex_to_ocf": "Capex / operating cash flow",
    "earnings_yield": "EBIT / EV", "fcf_yield": "FCF / EV", "fcfe_yield": "FCFE yield", "dcf_discount": "Discount to DCF value",
    "pe_vs_history": "P/E vs own history", "pe": "P/E", "peg": "PEG", "dividend_yield": "Dividend yield",
    "drawdown_52w": "Off 52-week high",
}
# how to print each metric: pct, x (multiple), n (plain number), yr
FORMAT = {k: "pct" for k in LABELS}
FORMAT.update({"net_debt_ebitda": "x", "interest_coverage": "x", "piotroski": "n", "altman_z": "n",
               "debt_payback_years": "yr", "pe": "n", "peg": "n"})
STAGE_NAMES = {"quality": "Business quality", "price": "Price", "safety": "Financial safety",
               "capital": "Capital allocation", "pabrai": "Cheap after bad news"}


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (float, int)):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else round(f, 5)
    if hasattr(v, "item"):
        return _clean(v.item())
    return v


def _history(f: pd.DataFrame) -> dict:
    f = f.sort_values("fiscal_year").tail(metrics.WINDOW)
    roic = metrics.roic_series(f.reset_index(drop=True))
    fcf = (f["ocf"] - f["capex"].fillna(0)).tolist()
    gm = (f["gross_profit"] / f["revenue"]).tolist()
    return {
        "year": [int(y) for y in f["fiscal_year"]],
        "revenue": [_clean(v) for v in f["revenue"]],
        "net_income": [_clean(v) for v in f["net_income"]],
        "fcf": [_clean(v) for v in fcf],
        "roic": [_clean(v) for v in roic],
        "gross_margin": [_clean(v) for v in gm],
        "shares": [_clean(v) for v in f["shares_diluted"]],
    }


def export(conn, ranking: pd.DataFrame, out: Path, previous: Path | None = None) -> Path:
    funds = pd.read_sql("SELECT * FROM fundamentals", conn)
    funds_by = dict(tuple(funds.groupby("company_id")))
    sectors = dict(conn.execute("SELECT company_id, COALESCE(sector, '') FROM companies").fetchall())
    mshares = dict(conn.execute("SELECT company_id, shares_outstanding FROM market").fetchall())
    companies = []
    for r in ranking.to_dict("records"):
        mk = r["market"]
        names = [k for k in config.THRESHOLDS if mk == "BR" or k not in config.BRAZIL_ONLY_METRICS]
        companies.append({
            "id": r["company_id"], "ticker": r["ticker"], "name": r["name"], "market": mk,
            "sector": sectors.get(r["company_id"]) or None, "segment": _clean(r.get("segment")),
            "rank": _clean(r.get("rank")), "eligible": bool(r["eligible"]), "flags": r.get("flags") or "",
            "total": _clean(r.get("total")), "coverage": _clean(r.get("coverage")),
            "years": _clean(r.get("years")), "price": _clean(r.get("price")),
            "market_cap": _clean(r.get("market_cap")),
            "scores": {s: _clean(r.get(f"score_{s}")) for s in scoring.STAGES},
            "m": {k: _clean(r.get(k)) for k in names},
            "pts": {k: _clean(scoring.score_metric(k, r.get(k))) for k in names},
            "h": _history(scoring.fix_share_units(funds_by[r["company_id"]], mshares.get(r["company_id"]))
                          if mk == "BR" else funds_by[r["company_id"]]) if r["company_id"] in funds_by else None,
        })
    prev_top: list[str] = []
    if previous and previous.exists():
        try:
            old = json.loads(previous.read_text())
            prev_top = [c["id"] for c in old["companies"] if c.get("rank") and c["rank"] <= config.TOP_N]
            prev_date = old.get("generated")
        except (ValueError, KeyError):
            prev_top, prev_date = [], None
    else:
        prev_date = None
    data = {
        "generated": date.today().isoformat(),
        "previous": {"generated": prev_date, "top": prev_top},
        "selic": _clean(db.get_macro(conn, "selic")),
        "weights": config.STAGE_WEIGHTS, "stages": STAGE_NAMES, "top_n": config.TOP_N,
        "metrics": {k: {"label": LABELS[k], "stage": v[0], "zero": v[1], "full": v[2], "fmt": FORMAT[k]}
                    for k, v in config.THRESHOLDS.items()},
        "companies": companies,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    return out
