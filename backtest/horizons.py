"""Longer holding periods: rank correlation of each metric with the 1-, 3- and 5-year forward total return
(annualised, dividend-adjusted close), from each 31 December snapshot. A horizon is used only for snapshots whose
end date has passed. Overlapping windows (2013-2018, 2014-2019, ...) are not independent, so read the 5-year
figures as fewer effective observations than the count of years suggests."""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 3, 5, 10)


def forward(adj: pd.Series, start: pd.Timestamp, a0: float | None, years: int, last_on_or_before) -> float | None:
    end = pd.Timestamp(f"{start.year + years}-12-31")
    if not a0 or end > pd.Timestamp.today().normalize():
        return None
    _, a1 = last_on_or_before(adj, end)   # a stock that stopped trading keeps its last price
    if not a1 or a1 <= 0 or a0 <= 0:   # Yahoo has a few non-positive adjusted closes
        return None
    return (a1 / a0) ** (1 / years) - 1


def ic_table(fx: pd.DataFrame, skip: set[str], min_n: int) -> dict:
    out = {}
    for col in fx.columns:
        if col in skip or col.startswith("ret"):
            continue
        row = {}
        for h in HORIZONS:
            rc = f"ret{h}y"
            ics, spreads, by_year = [], [], {}
            for y, g in fx.groupby("year"):
                g = g[[col, rc]].apply(pd.to_numeric, errors="coerce").dropna()
                if len(g) < min_n:
                    continue
                ic = g[col].rank().corr(g[rc].rank())
                if pd.isna(ic):
                    continue
                ics.append(ic)
                by_year[int(y)] = round(float(ic), 3)
                q = pd.qcut(g[col].rank(method="first"), 5, labels=False)
                spreads.append(g[rc][q == 4].mean() - g[rc][q == 0].mean())
            if ics:
                row[f"{h}y"] = {"ic_mean": round(float(np.mean(ics)), 3), "positive_years": int(sum(i > 0 for i in ics)),
                                "years": len(ics), "top_minus_bottom_quintile_per_year": round(float(np.mean(spreads)), 4),
                                "ic_by_year": by_year}
        if row:
            out[col] = row
    return out


def top_portfolios(fx: pd.DataFrame, ns=(5, 10, 20, 50)) -> dict:
    """Average annualised return of the top N by total score, held for 1, 3 or 5 years, vs the average eligible stock."""
    out = {}
    for h in HORIZONS:
        rc, res = f"ret{h}y", {}
        for y, g in fx.groupby("year"):
            g = g.dropna(subset=[rc, "total"]).sort_values("total", ascending=False)
            if g.empty:
                continue
            res[int(y)] = {"avg_stock": round(float(g[rc].mean()), 4),
                           **{f"top{n}": round(float(g[rc].head(n).mean()), 4) for n in ns}}
        if res:
            keys = list(next(iter(res.values())))
            out[f"{h}y"] = {"by_start_year": res,
                            "mean": {k: round(float(np.mean([v[k] for v in res.values()])), 4) for k in keys},
                            "years_top20_beat_avg": sum(v["top20"] > v["avg_stock"] for v in res.values())}
    return out
