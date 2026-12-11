"""Test variant: in Business quality, replace 10-year revenue growth with revenue growth stability
(standard deviation of yearly revenue growth over the last 10 years, real growth in Brazil; full points at 8% or less,
zero at 40% or more). Everything else as in the live ranking. Backtest only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from value_screener import config, scoring

KEY = "revenue_growth_std"
LIMITS = ("quality", 0.40, 0.08)


def stability(conn) -> dict[str, float]:
    f = pd.read_sql("SELECT company_id, fiscal_year, revenue FROM fundamentals ORDER BY company_id, fiscal_year", conn)
    ipca = {int(k[5:]): v for k, v in conn.execute("SELECT key, value FROM macro WHERE key LIKE 'ipca_%'")}
    out = {}
    for cid, g in f.groupby("company_id"):
        g = g.tail(10)
        rev, yrs = g["revenue"].to_numpy(float), g["fiscal_year"].to_numpy(int)
        br = cid.startswith("BR:")
        yoy = [(rev[i] / rev[i - 1]) / (1 + (ipca.get(yrs[i], 0.045) if br else 0)) - 1
               for i in range(1, len(rev)) if rev[i - 1] > 0 and rev[i] > 0 and yrs[i] - yrs[i - 1] == 1]
        if len(yoy) >= 4:
            out[cid] = float(np.std(yoy))
    return out


def rescore(conn, ranking: pd.DataFrame) -> pd.DataFrame:
    stab = stability(conn)
    state = dict(conn.execute("SELECT company_id, state_controlled FROM companies").fetchall())
    saved = config.THRESHOLDS
    config.THRESHOLDS = {**{k: v for k, v in saved.items() if k != "revenue_cagr"}, KEY: LIMITS}
    try:
        totals = []
        for r in ranking.to_dict("records"):
            m = {k: (None if pd.isna(r.get(k)) else r.get(k)) for k in saved if k in r}
            m[KEY] = stab.get(r["company_id"])
            s = scoring.score_company(m, r["market"])
            t = s["total"]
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
