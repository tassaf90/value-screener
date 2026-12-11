"""Test variants (US only): score dividend yield, or shareholder yield, in the Price section.

dividend yield: dividends paid over the last 12 months / price, from the price history as of each December.
shareholder yield: dividend yield + net buyback yield, where net buyback yield = -share_change (average yearly
fall in diluted shares over the last 5 fiscal years; issuance counts as negative). Backtest only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from value_screener import config, scoring

LIMITS = {"dividend_yield_us": ("price", 0.02, 0.08), "shareholder_yield": ("price", 0.00, 0.08)}


def shareholder_yield(div_yield, share_change):
    if div_yield is None or share_change is None or pd.isna(share_change):
        return None
    return div_yield - share_change


def rescore(conn, ranking: pd.DataFrame, key: str, values: dict[str, float]) -> pd.DataFrame:
    state = dict(conn.execute("SELECT company_id, state_controlled FROM companies").fetchall())
    saved = config.THRESHOLDS
    config.THRESHOLDS = {**saved, key: LIMITS[key]}
    try:
        totals = []
        for r in ranking.to_dict("records"):
            m = {k: (None if pd.isna(r.get(k)) else r.get(k)) for k in saved if k in r}
            m[key] = values.get(r["company_id"])
            t = scoring.score_company(m, r["market"])["total"]
            if t is not None and state.get(r["company_id"]):
                t = max(0.0, t - config.STATE_CONTROLLED_PENALTY)
            totals.append(t)
    finally:
        config.THRESHOLDS = saved
    out = ranking.copy()
    out["total"] = totals
    ok = out["eligible"] & out["total"].notna()
    out["rank"] = np.nan
    out.loc[ok, "rank"] = out.loc[ok, "total"].rank(ascending=False, method="first")
    return out
