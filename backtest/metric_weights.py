"""Fixed per-metric weights, one set per market, from the 2013/2015-2025 rank correlations of each metric's points
with next-year returns (weight = correlation / 0.05, rounded; metrics below 0.03 get zero).
Note: these weights were fitted on the same years they are tested on (in-sample); a walk-forward check was done separately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from value_screener import config, scoring

IC = {
    "US": {"fcf_positive_rate": 0.16, "fcfe_yield": 0.141, "gross_margin_std": 0.136, "roe_avg": 0.131, "fcf_yield": 0.125,
           "earnings_yield": 0.123, "roic_avg": 0.12, "interest_coverage": 0.114, "piotroski": 0.104, "roic_hit_rate": 0.094,
           "pe": 0.082, "capex_to_ocf": 0.041, "debt_payback_years": 0.04, "fcf_conversion": 0.037, "dcf_discount": 0.033},
    "BR": {"earnings_yield": 0.197, "dividend_yield": 0.15, "pe": 0.149, "fcf_yield": 0.144, "fcfe_yield": 0.143,
           "piotroski": 0.127, "dcf_discount": 0.09, "roe_avg": 0.084, "net_debt_ebitda": 0.082, "fcf_positive_rate": 0.077,
           "share_change": 0.068, "debt_payback_years": 0.065, "fcf_conversion": 0.063, "gross_margin_std": 0.053,
           "roic_avg": 0.052, "interest_coverage": 0.049, "capex_to_ocf": 0.046},
}
WEIGHTS = {mk: {k: float(max(1, round(v / 0.05))) for k, v in d.items() if v >= 0.03} for mk, d in IC.items()}
EQUAL = {mk: {k: 1.0 for k in d} for mk, d in WEIGHTS.items()}


def rescore(conn, ranking: pd.DataFrame, weights: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Total = weighted mean of the available metric points; eligibility, flags and the state penalty as in the ranking."""
    state = dict(conn.execute("SELECT company_id, state_controlled FROM companies").fetchall())
    out = ranking.copy()
    totals = []
    for r in out.to_dict("records"):
        w = weights.get(r["market"], {})
        num = den = 0.0
        for k, wk in w.items():
            v = r.get(k)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            p = scoring.score_metric(k, v)
            if p is None:
                continue
            num += wk * p
            den += wk
        t = num / den if den else None
        if t is not None and state.get(r["company_id"]):
            t = max(0.0, t - config.STATE_CONTROLLED_PENALTY)
        totals.append(t)
    out["total"] = totals
    ok = out["eligible"] & out["total"].notna()
    out["rank"] = np.nan
    out.loc[ok, "rank"] = out.loc[ok, "total"].rank(ascending=False, method="first")
    return out
