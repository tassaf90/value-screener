"""Turn metrics into 0-100 stage scores and one weighted total, then rank."""
from __future__ import annotations

import math

import pandas as pd

from . import config, db, metrics

STAGES = list(config.STAGE_WEIGHTS)


def score_metric(name: str, value) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    _, zero, full = config.THRESHOLDS[name]
    frac = (value - zero) / (full - zero)
    return 100.0 * min(1.0, max(0.0, frac))


def score_company(m: dict, market: str) -> dict:
    """Stage scores, weighted total and coverage for one company's metrics."""
    out: dict = {}
    applicable = [k for k in config.THRESHOLDS if (market == "BR" or k not in config.BRAZIL_ONLY_METRICS)
                  and k not in config.INFO_ONLY_METRICS]
    per_stage: dict[str, list[float]] = {s: [] for s in STAGES}
    for name in applicable:
        stage = config.THRESHOLDS[name][0]
        if stage == "pabrai":
            continue
        s = score_metric(name, m.get(name))
        if s is not None:
            per_stage[stage].append(s)
    for stage in STAGES:
        vals = per_stage[stage]
        out[f"score_{stage}"] = sum(vals) / len(vals) if vals else None

    # Pabrai only rewards a drop when the business itself still scores well.
    dd = score_metric("drawdown_52w", m.get("drawdown_52w"))
    if dd is not None:
        quality = out["score_quality"] or 0.0
        out["score_pabrai"] = dd if quality >= config.PABRAI_MIN_QUALITY else 0.0

    known = sum(1 for k in applicable if m.get(k) is not None)
    out["coverage"] = known / len(applicable)

    weights = {s: w for s, w in config.STAGE_WEIGHTS.items() if out.get(f"score_{s}") is not None}
    total_w = sum(weights.values())
    out["total"] = (sum(out[f"score_{s}"] * w for s, w in weights.items()) / total_w) if total_w else None
    return out


def fix_share_units(f: pd.DataFrame, market_shares) -> pd.DataFrame:
    """Some CVM filers report share counts in thousands. Rescale years whose count is about
    1000x below the market's share count, and rebuild EPS from net income."""
    if not market_shares or market_shares <= 0 or f["shares_diluted"].isna().all():
        return f
    f = f.copy()
    ratio = market_shares / f["shares_diluted"]
    scale = ratio.between(300, 3000)
    if scale.any():
        f.loc[scale, "shares_diluted"] = f.loc[scale, "shares_diluted"] * 1000
        ok = f["shares_diluted"] > 0
        f.loc[ok, "eps_diluted"] = f.loc[ok, "net_income"] / f.loc[ok, "shares_diluted"]
    return f


def build_ranking(conn) -> pd.DataFrame:
    companies = pd.read_sql("SELECT * FROM companies", conn)
    funds = pd.read_sql("SELECT * FROM fundamentals", conn)
    market = pd.read_sql("SELECT * FROM market", conn).set_index("company_id")
    closes = pd.read_sql("SELECT * FROM prices_yearly", conn)
    closes_by = {cid: dict(zip(g["year"], g["close"])) for cid, g in closes.groupby("company_id")}
    macro = pd.read_sql("SELECT * FROM macro", conn)
    inflation = {int(k[5:]): v for k, v in zip(macro["key"], macro["value"]) if k.startswith("ipca_")}
    selic = db.get_macro(conn, "selic") or config.BR_FALLBACK_SELIC
    br_rate = selic + config.BR_EQUITY_PREMIUM

    funds_by = dict(tuple(funds.groupby("company_id")))
    records = []
    for c in companies.itertuples():
        f = funds_by.get(c.company_id)
        if f is None:
            continue
        mk = market.loc[c.company_id] if c.company_id in market.index else None
        ctx = metrics.Context(
            market=c.market,
            price=None if mk is None else mk["price"],
            shares_outstanding=None if mk is None else mk["shares_outstanding"],
            high_52w=None if mk is None else mk["high_52w"],
            dividend_yield=None if mk is None else mk["dividend_yield"],
            discount_rate=br_rate if c.market == "BR" else config.US_DISCOUNT_RATE,
            inflation=inflation,
            yearly_close=closes_by.get(c.company_id, {}),
        )
        if c.market == "BR":
            f = fix_share_units(f, ctx.shares_outstanding)
        m = metrics.compute(f, ctx)
        s = score_company(m, c.market)
        flags = []
        if c.is_financial:
            flags.append("financial")
        if c.state_controlled:
            flags.append("state-controlled")
            if s["total"] is not None:
                s["total"] = max(0.0, s["total"] - config.STATE_CONTROLLED_PENALTY)
        floor = config.MIN_AVG_DAILY_VOLUME_BRL if c.market == "BR" else config.MIN_AVG_DAILY_VOLUME_USD
        liquidity = None if mk is None else mk["avg_daily_value"]
        if mk is None:
            flags.append("no price")
        elif liquidity is not None and liquidity < floor:
            flags.append("illiquid")
        # Implausible values are usually data problems (or one-off working-capital swings): flag, keep ranked.
        suspicious = []
        if (m.get("fcf_yield") or 0) > 0.5:
            suspicious.append("FCF yield")
        if (m.get("fcfe_yield") or 0) > 0.5:
            suspicious.append("FCFE yield")
        if (m.get("earnings_yield") or 0) > 0.5:
            suspicious.append("EBIT/EV")
        if (m.get("roic_avg") or 0) > 1.0:
            suspicious.append("ROIC")
        if suspicious:
            flags.append("check " + "/".join(suspicious))
        if m["years"] < config.MIN_YEARS_HISTORY:
            flags.append("short history")
        if s["coverage"] < config.MIN_METRIC_COVERAGE:
            flags.append("low coverage")
        records.append({
            "company_id": c.company_id, "market": c.market, "ticker": c.ticker, "name": c.name,
            "segment": c.listing_segment, **s, **m,
            "price": ctx.price, "flags": ", ".join(flags), "eligible": all(f == "state-controlled" for f in flags),
            # Implausible values (likely data problems) are ranked in a separate list instead of the main one.
            "review": any(f.startswith("check ") for f in flags) and all(f == "state-controlled" or f.startswith("check ") for f in flags),
        })
    df = pd.DataFrame(records)
    if df.empty:
        return df
    df = df.sort_values(["eligible", "total"], ascending=[False, False], na_position="last")
    df["rank"] = None
    df.loc[df["eligible"], "rank"] = range(1, int(df["eligible"].sum()) + 1)
    rev = df["review"] & df["total"].notna()
    df["review_rank"] = None
    df.loc[rev, "review_rank"] = df.loc[rev, "total"].rank(ascending=False, method="first").astype(int)
    return df.reset_index(drop=True)
