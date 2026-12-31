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
    "pe_vs_history": "P/E vs own history", "pe": "P/E", "peg": "PEG", "dividend_yield": "Dividend yield", "pb": "Price / book",
    "drawdown_52w": "Off 52-week high",
}
# how to print each metric: pct, x (multiple), n (plain number), yr
FORMAT = {k: "pct" for k in LABELS}
FORMAT.update({"net_debt_ebitda": "x", "interest_coverage": "x", "piotroski": "n", "altman_z": "n",
               "debt_payback_years": "yr", "pe": "n", "peg": "n", "pb": "n"})
STAGE_NAMES = {"quality": "Business quality", "price": "Price", "safety": "Financial safety",
               "capital": "Capital allocation"}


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
    rev = f["revenue"].where(f["revenue"] > 0)
    return {
        "year": [int(y) for y in f["fiscal_year"]],
        "revenue": [_clean(v) for v in f["revenue"]],
        "net_income": [_clean(v) for v in f["net_income"]],
        "fcf": [_clean(v) for v in fcf],
        "roic": [_clean(v) for v in roic],
        "gross_margin": [_clean(v) for v in gm],
        "ebit_margin": [_clean(v) for v in (f["ebit"] / rev)],
        "net_margin": [_clean(v) for v in (f["net_income"] / rev)],
    }


QUAL_PATH = Path(__file__).resolve().parent.parent / "research" / "qualitative.json"


def load_qualitative(path: Path = QUAL_PATH) -> dict:
    """Cached qualitative research, keyed by company_id. Bad press older than 36 months is left out."""
    if not path.exists():
        return {}
    try:
        cache = json.loads(path.read_text()).get("companies", {})
    except ValueError:
        return {}
    cutoff = (pd.Timestamp.today() - pd.DateOffset(months=36)).strftime("%Y-%m")
    for q in cache.values():
        q["bad_press"] = [b for b in q.get("bad_press") or [] if str(b.get("date") or "9999")[:7] >= cutoff]
        q["bad_press"].sort(key=lambda b: str(b.get("date") or ""), reverse=True)
    return cache


def merge_qualitative(dashboard_json: Path, path: Path = QUAL_PATH) -> int:
    """Put the cached research into an existing dashboard data file; returns how many companies got it."""
    data = json.loads(dashboard_json.read_text())
    qual = load_qualitative(path)
    n = 0
    for c in data["companies"]:
        c["q"] = qual.get(c["id"])
        n += c["q"] is not None
    dashboard_json.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    return n


def add_market_ranks(companies: list[dict]) -> None:
    """Rank each market on its own ("mrank"), keeping the combined order of "rank"."""
    for mk in {c["market"] for c in companies}:
        ranked = sorted((c for c in companies if c["market"] == mk and c.get("rank")), key=lambda c: c["rank"])
        for i, c in enumerate(ranked, 1):
            c["mrank"] = i
    for c in companies:
        c.setdefault("mrank", None)


def export(conn, ranking: pd.DataFrame, out: Path, previous: Path | None = None) -> Path:
    funds = pd.read_sql("SELECT * FROM fundamentals", conn)
    funds_by = dict(tuple(funds.groupby("company_id")))
    sectors = dict(conn.execute("SELECT company_id, COALESCE(sector, '') FROM companies").fetchall())
    mshares = dict(conn.execute("SELECT company_id, shares_outstanding FROM market").fetchall())
    cutoff = (pd.Timestamp.today() - pd.DateOffset(months=60)).strftime("%Y-%m")
    px: dict[str, list] = {}
    for cid, month, close in conn.execute(
            "SELECT company_id, month, close FROM prices_monthly WHERE month >= ? ORDER BY company_id, month", (cutoff,)):
        if close is not None and close == close:
            px.setdefault(cid, []).append([month, float(f"{close:.4g}")])
    qual = load_qualitative()
    companies = []
    for r in ranking.to_dict("records"):
        mk = r["market"]
        names = list(config.THRESHOLDS)
        unscored = config.INFO_ONLY_METRICS | (set() if mk == "BR" else config.BRAZIL_ONLY_METRICS)
        companies.append({
            "id": r["company_id"], "ticker": r["ticker"], "name": r["name"], "market": mk,
            "sector": sectors.get(r["company_id"]) or None, "segment": _clean(r.get("segment")),
            "rank": _clean(r.get("rank")), "eligible": bool(r["eligible"]), "review": bool(r.get("review")), "flags": r.get("flags") or "",
            "total": _clean(r.get("total")), "coverage": _clean(r.get("coverage")),
            "years": _clean(r.get("years")), "price": _clean(r.get("price")),
            # reference dates: last annual report, and the end of the last-twelve-months figures when used
            "annual_end": _clean(r.get("annual_end")), "ltm_end": _clean(r.get("ltm_end")),
            "market_cap": _clean(r.get("market_cap")),
            "scores": {s: _clean(r.get(f"score_{s}")) for s in scoring.STAGES},
            "m": {k: _clean(r.get(k)) for k in names},
            "pts": {k: None if k in unscored else _clean(scoring.score_metric(k, r.get(k))) for k in names},
            "px": px.get(r["company_id"]),
            "q": qual.get(r["company_id"]),
            "h": _history(scoring.fix_share_units(funds_by[r["company_id"]], mshares.get(r["company_id"]))
                          if mk == "BR" else funds_by[r["company_id"]]) if r["company_id"] in funds_by else None,
        })
    add_market_ranks(companies)
    prev_top: dict[str, list[str]] = {"US": [], "BR": []}
    prev_date = None
    if previous and previous.exists():
        try:
            old = json.loads(previous.read_text())
            if not all("mrank" in c for c in old["companies"]):
                add_market_ranks(old["companies"])
            prev_top = {mk: [c["id"] for c in old["companies"] if c["market"] == mk and c.get("mrank") and c["mrank"] <= config.TOP_N]
                        for mk in ("US", "BR")}
            prev_date = old.get("generated")
        except (ValueError, KeyError):
            prev_top, prev_date = {"US": [], "BR": []}, None
    data = {
        "generated": date.today().isoformat(),
        "previous": {"generated": prev_date, "top": prev_top},
        "selic": _clean(db.get_macro(conn, "selic")),
        "weights": config.STAGE_WEIGHTS, "stages": STAGE_NAMES, "top_n": config.TOP_N,
        "metrics": {k: {"label": LABELS[k], "stage": v[0], "zero": v[1], "full": v[2], "fmt": FORMAT[k],
                        "info": k in config.INFO_ONLY_METRICS, "br_only": k in config.BRAZIL_ONLY_METRICS}
                    for k, v in config.THRESHOLDS.items()},
        "companies": companies,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    return out
