"""US walk-forward test: which metrics and section weights predicted the next 12-month return?

Separate from the weekly workflow; works on a copy of the results database (US companies only).
Every December 2013-2025: rebuild the ranking from filings with fiscal periods ending by 30 September and prices up
to the last trading day of December, then measure each stock's total return (dividend-adjusted) to the next December.
Outputs: per-metric rank correlation with the next-year return (IC) and top-minus-bottom quintile spread, and the
average yearly return of the top 10/20/50 under several section weightings, against the average eligible stock and SPY.
Caveat: only companies still filing today are in the database (survivorship bias), so compare portfolios with the
average stock in the same universe rather than with SPY.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from value_screener import config, db, scoring  # noqa: E402
from value_screener.sources.market import market_snapshot, yahoo_symbol, yearly_closes  # noqa: E402
from rolling import _ok, last_on_or_before, reweight, sqlite3_connect  # noqa: E402
import us_yield  # noqa: E402
import horizons  # noqa: E402

YEARS = list(range(2013, 2026))
OUT = Path("backtest_out/us")
CUR = dict(config.STAGE_WEIGHTS)
VARIANTS = {
    "current_40_25_15_10_10": (CUR, False),
    "quality_only": ({"quality": 1.0}, False),
}


def download(symbols: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for i in range(0, len(symbols), 100):
        batch = symbols[i:i + 100]
        for attempt in range(3):
            try:
                df = yf.download(batch, start="2011-06-01", auto_adjust=False, actions=True, group_by="ticker",
                                 threads=True, progress=False)
                break
            except Exception as exc:
                print("retry batch", i, exc, flush=True)
                time.sleep(5)
        else:
            continue
        for s in batch:
            try:
                h = df[s] if isinstance(df.columns, pd.MultiIndex) else df
            except KeyError:
                continue
            h = h.dropna(subset=["Close"])
            if len(h):
                h.index = pd.to_datetime(h.index).tz_localize(None)
                out[s] = h
        print(f"prices {min(i + 100, len(symbols))}/{len(symbols)}", flush=True)
        time.sleep(1)
    return out


def main(src_db: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    us_db = OUT / "us.db"
    shutil.copy(src_db, us_db)
    c = sqlite3_connect(us_db)
    for t in ("companies", "fundamentals", "market", "prices_yearly", "prices_monthly"):
        c.execute(f"DELETE FROM {t} WHERE company_id NOT LIKE 'US:%'")
    c.commit()
    c.execute("VACUUM")
    comps = c.execute("SELECT c.company_id, c.ticker, m.shares_outstanding FROM companies c LEFT JOIN market m USING (company_id) "
                      "WHERE c.ticker IS NOT NULL AND c.is_financial = 0").fetchall()
    latest_shares = dict(c.execute(
        "SELECT company_id, shares_diluted FROM fundamentals f WHERE fiscal_year = "
        "(SELECT MAX(fiscal_year) FROM fundamentals g WHERE g.company_id = f.company_id AND g.shares_diluted > 0)").fetchall())
    c.close()
    sym = {cid: yahoo_symbol("US", tk) for cid, tk, _ in comps}
    px = download(sorted(set(sym.values())) + ["SPY"])
    print("histories", len(px), flush=True)
    spy = px.get("SPY", pd.DataFrame()).get("Adj Close")

    factors, periods = [], []
    dates = [pd.Timestamp(f"{y}-12-31") for y in YEARS] + [pd.Timestamp.today().normalize()]
    for i, year in enumerate(YEARS):
        start, end = dates[i], dates[i + 1]
        work = OUT / "pit.db"
        shutil.copy(us_db, work)
        conn = db.connect(work)
        conn.execute("DELETE FROM fundamentals WHERE period_end IS NULL OR period_end > ?", (f"{year}-09-30",))
        conn.execute("DELETE FROM prices_yearly WHERE year > ?", (year,))
        conn.execute("DELETE FROM prices_monthly")
        conn.execute("DELETE FROM market")
        pit_shares = dict(conn.execute(
            "SELECT company_id, shares_diluted FROM fundamentals f WHERE fiscal_year = "
            "(SELECT MAX(fiscal_year) FROM fundamentals g WHERE g.company_id = f.company_id AND g.shares_diluted > 0)").fetchall())
        rets, mom, divy, fwd, liq = {}, {}, {}, {}, {}
        for cid, tk, shares_now in comps:
            h = px.get(sym[cid])
            if h is None:
                continue
            before = h[h.index <= start]
            if before.empty or (start - before.index[-1]).days > 10:
                continue
            shares = shares_now
            splits = h.loc[h.index > start, "Stock Splits"] if "Stock Splits" in h else pd.Series(dtype=float)
            splits = splits[splits > 0]
            factor = float(np.prod(splits)) if len(splits) else 1.0
            if _ok(shares_now) and pit_shares.get(cid) and latest_shares.get(cid):
                ratio = pit_shares[cid] * factor / latest_shares[cid]
                if 0.3 <= ratio <= 3:
                    shares = shares_now * ratio
            snap = market_snapshot(before, shares)
            if not snap:
                continue
            db.upsert_market(conn, company_id=cid, as_of=start.date().isoformat(), **snap)
            divy[cid] = snap.get("dividend_yield")
            liq[cid] = snap.get("avg_daily_value")
            conn.executemany("INSERT OR REPLACE INTO prices_yearly VALUES (?, ?, ?)",
                             [(cid, y, v) for y, v in yearly_closes(before).items()])
            _, a0 = last_on_or_before(h["Adj Close"], start)
            _, am = last_on_or_before(h["Adj Close"], start - pd.Timedelta(days=365))
            if a0 and am:
                mom[cid] = a0 / am - 1
            _, a1 = last_on_or_before(h["Adj Close"], end)
            if a0 and a1:
                rets[cid] = a1 / a0 - 1
            fwd[cid] = {f"ret{n}y": horizons.forward(h["Adj Close"], start, a0, n, last_on_or_before) for n in horizons.HORIZONS}
        conn.commit()
        ranking = scoring.build_ranking(conn)
        ranking = ranking[ranking["market"] == "US"]
        variants = {v: reweight(conn, ranking, w, g, mom) for v, (w, g) in VARIANTS.items()}
        shy = {r["company_id"]: us_yield.shareholder_yield(divy.get(r["company_id"]), r.get("share_change"))
               for r in ranking.to_dict("records")}
        variants["with_dividend_yield"] = us_yield.rescore(conn, ranking, "dividend_yield_us", divy)
        variants["with_shareholder_yield"] = us_yield.rescore(conn, ranking, "shareholder_yield", shy)
        conn.close()
        elig = ranking[ranking["eligible"]]
        cols = list(config.THRESHOLDS) + [f"score_{s}" for s in scoring.STAGES] + ["total", "market_cap"]
        for r in elig.to_dict("records"):
            if r["company_id"] in rets:
                factors.append({"year": year, "ticker": r["ticker"], "ret": rets[r["company_id"]], **fwd.get(r["company_id"], {}),
                                "momentum_12m": mom.get(r["company_id"]), "dividend_yield_us": divy.get(r["company_id"]), "avg_daily_value": liq.get(r["company_id"]),
                                "shareholder_yield": shy.get(r["company_id"]), **{k: r.get(k) for k in cols}})
        er = [rets[c] for c in elig["company_id"] if c in rets]
        per = {"year": year, "eligible": len(elig), "with_return": len(er),
               "avg_eligible_stock": float(np.mean(er)) if er else None,
               "median_eligible_stock": float(np.median(er)) if er else None}
        if spy is not None:
            _, b0 = last_on_or_before(spy, start)
            _, b1 = last_on_or_before(spy, end)
            per["SPY"] = b1 / b0 - 1 if b0 and b1 else None
        for v, rk in variants.items():
            ranked = rk[rk["rank"].notna()].sort_values("rank")
            for n in (10, 20, 50):
                picks = ranked.head(n)
                r = [rets[c] for c in picks["company_id"] if c in rets]
                per[f"{v}_top{n}"] = float(np.mean(r)) if r else None
                if n == 10:
                    per[f"{v}_top10_picks"] = [f"{t} ({rets.get(c, float('nan')):+.0%})" for t, c in zip(picks["ticker"], picks["company_id"])]
        periods.append(per)
        print(year, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in per.items() if not k.endswith("picks")}, flush=True)

    span = (dates[-1] - dates[0]).days / 365.25
    keys = [k for k in periods[0] if k not in ("year", "eligible", "with_return") and not k.endswith("picks")]
    summary = {}
    for k in keys:
        rs = [p.get(k) if p.get(k) is not None else 0.0 for p in periods]
        g = float(np.prod([1 + x for x in rs]))
        summary[k] = {"cumulative": g - 1, "cagr": g ** (1 / span) - 1,
                      "years_beating_avg_stock": sum(x > (p["avg_eligible_stock"] or 0) for x, p in zip(rs, periods))}
    (OUT / "us_rolling.json").write_text(json.dumps({"summary": summary, "periods": periods}, indent=1, default=str))
    print(json.dumps(summary, indent=1), flush=True)

    fx = pd.DataFrame(factors)
    fx.to_csv(OUT / "us_factors.csv", index=False)
    res = {}
    for col in fx.columns:
        if col in ("year", "ticker") or col.startswith("ret"):
            continue
        ics, spreads, by_year = [], [], {}
        for y, g in fx.groupby("year"):
            g = g[[col, "ret"]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(g) < 50:
                continue
            ic = g[col].rank().corr(g["ret"].rank())
            ics.append(ic)
            by_year[int(y)] = round(float(ic), 3)
            q = pd.qcut(g[col].rank(method="first"), 5, labels=False)
            spreads.append(g["ret"][q == 4].mean() - g["ret"][q == 0].mean())
        if ics:
            res[col] = {"ic_mean": float(np.mean(ics)), "ic_positive_years": int(sum(i > 0 for i in ics)), "years": len(ics),
                        "top_minus_bottom_quintile": float(np.mean(spreads)), "ic_by_year": by_year}
    (OUT / "us_factor_ic.json").write_text(json.dumps(dict(sorted(res.items(), key=lambda kv: -kv[1]["ic_mean"])), indent=1))
    print(json.dumps({k: round(v["ic_mean"], 3) for k, v in res.items()}, indent=1))
    (OUT / "us_horizon_ic.json").write_text(json.dumps(
        horizons.ic_table(fx, {"year", "ticker"}, 50), indent=1))
    (OUT / "us_horizon_top.json").write_text(json.dumps(horizons.top_portfolios(fx), indent=1))
    for p in (us_db, OUT / "pit.db"):
        p.unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1])
