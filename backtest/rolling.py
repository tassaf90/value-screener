"""Rolling walk-forward backtest: rebuild the ranking every December, hold for a year, chain the returns.

Separate from the weekly workflow; works on a copy of the results database.
Variants:
  baseline  - the screen as it is today
  improved  - weights Quality 40% / Price 20%, quality gate (Business quality >= 60), flagged companies excluded, ROE ignores years with
              tiny equity (< 10% of assets), the 52-week-drop reward only when earnings held up,
              Brazil DCF in real terms. Cyclical earnings are NOT normalized.
Point in time: fundamentals with fiscal period ending by 30 September of the test year, prices up to the
last trading day of December, the Selic in force then. Share counts are rebuilt from the filings of the
time; prices are split-adjusted, total return uses Yahoo's dividend-adjusted close.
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
from value_screener import config, db, metrics, scoring  # noqa: E402
from value_screener.sources.market import market_snapshot, yahoo_symbol, yearly_closes  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import horizons  # noqa: E402
import growth_stability  # noqa: E402

SELIC_DEC = {2013: 0.10, 2014: 0.1175, 2015: 0.1425, 2016: 0.1375, 2017: 0.07, 2018: 0.065, 2019: 0.045,
             2020: 0.02, 2021: 0.0925, 2022: 0.1375, 2023: 0.1175, 2024: 0.1225, 2025: 0.15}
YEARS = sorted(SELIC_DEC)
OUT = Path("backtest_out/rolling")
FACTORS: list[dict] = []
QUALITY_GATE = 0.0  # gate removed
IMPROVED_WEIGHTS = {**config.STAGE_WEIGHTS, "quality": config.STAGE_WEIGHTS["quality"] + 0.05,
                    "price": config.STAGE_WEIGHTS["price"] - 0.05}


def _ok(x):
    return x is not None and not (isinstance(x, float) and np.isnan(x))


def last_on_or_before(s: pd.Series, when: pd.Timestamp):
    s = s.dropna()
    s = s[s.index <= when]
    return (s.index[-1], float(s.iloc[-1])) if len(s) else (None, None)


def improve(conn, ranking: pd.DataFrame, selic: float, ipca_last: float, opts=frozenset("flags roe drop dcf weights".split())) -> pd.DataFrame:
    funds = pd.read_sql("SELECT * FROM fundamentals ORDER BY fiscal_year", conn)
    funds_by = dict(tuple(funds.groupby("company_id")))
    state = dict(conn.execute("SELECT company_id, state_controlled FROM companies").fetchall())
    rows = []
    for r in ranking.to_dict("records"):
        cid, mk = r["company_id"], r["market"]
        m = {k: (None if not _ok(r.get(k)) else r.get(k)) for k in config.THRESHOLDS}
        f = funds_by.get(cid)
        sane = True
        if f is not None and len(f):
            f = f.tail(metrics.WINDOW)
            # ROE only over years where equity is a meaningful share of assets
            roe = None if "roe" not in opts else [row.net_income / row.equity for row in f.itertuples()
                   if _ok(row.net_income) and _ok(row.equity) and row.equity > 0
                   and (not _ok(row.total_assets) or row.equity >= 0.10 * row.total_assets)]
            if roe is not None:
                m["roe_avg"] = float(np.mean(roe)) if roe else None
                if m["roe_avg"] is not None and abs(m["roe_avg"]) > 1.0:
                    sane = False
            # 52-week drop rewarded only if the latest earnings held up (>= 80% of the prior 3-year average)
            ni = f["net_income"].dropna()
            if "drop" in opts and _ok(m.get("drawdown_52w")) and len(ni) >= 2:
                prior = ni.iloc[-4:-1].mean()
                if not (ni.iloc[-1] > 0 and prior > 0 and ni.iloc[-1] >= 0.8 * prior):
                    m["drawdown_52w"] = 0.0
            # Brazil DCF in real terms: real discount rate, real revenue growth (revenue_cagr is already real)
            if "dcf" in opts and mk == "BR" and _ok(r.get("market_cap")):
                fcf = (f["ocf"] - f["capex"].fillna(0)).dropna().tail(5)
                base = fcf.mean() if len(fcf) else None
                last = f.iloc[-1]
                net_debt = (last["total_debt"] if _ok(last["total_debt"]) else 0.0) - (last["cash"] if _ok(last["cash"]) else 0.0)
                g = min(max(m.get("revenue_cagr") or 0.0, 0.0), config.DCF_MAX_GROWTH)
                rate = (1 + selic + config.BR_EQUITY_PREMIUM) / (1 + ipca_last) - 1
                if _ok(base):
                    v = metrics.dcf_equity_value(base, g, rate, net_debt)
                    m["dcf_discount"] = (1 - r["market_cap"] / v) if v and v > 0 else -1.0
        saved = config.STAGE_WEIGHTS
        config.STAGE_WEIGHTS = IMPROVED_WEIGHTS if "weights" in opts else saved
        try:
            s = scoring.score_company(m, mk)
        finally:
            config.STAGE_WEIGHTS = saved
        if state.get(cid) and s["total"] is not None:
            s["total"] = max(0.0, s["total"] - config.STATE_CONTROLLED_PENALTY)
        flags = r.get("flags") or ""
        q = s.get("score_quality")
        r.update({"total": s["total"], "score_quality": q,
                  "eligible": bool(r["eligible"]) and (("flags" not in opts) or (sane and "check" not in flags and "low coverage" not in flags))
                  and (QUALITY_GATE <= 0 or (q is not None and q >= QUALITY_GATE))})
        rows.append(r)
    out = pd.DataFrame(rows)
    ok = out["eligible"] & out["total"].notna()
    out["rank"] = np.nan
    out.loc[ok, "rank"] = out.loc[ok, "total"].rank(ascending=False, method="first")
    return out


BASE_W = {"quality": 0.35, "price": 0.25, "safety": 0.20, "capital": 0.10, "pabrai": 0.10}
CUR_W = dict(config.STAGE_WEIGHTS)
VARIANTS = {
}


def reweight(conn, ranking: pd.DataFrame, weights: dict, guard: bool, mom: dict) -> pd.DataFrame:
    """Recombine the existing section scores with new weights; momentum scores 0 at -10% and 100 at +30% over 12 months.
    Guardrails: not eligible with net debt/EBITDA above 4 or a non-positive average ROE."""
    state = dict(conn.execute("SELECT company_id, state_controlled FROM companies").fetchall())
    out = ranking.copy()
    totals, elig = [], []
    for r in out.to_dict("records"):
        sc = {k: r.get(f"score_{k}") for k in ("quality", "price", "safety", "capital", "pabrai")}
        m = mom.get(r["company_id"])
        sc["momentum"] = None if m is None else 100 * min(1, max(0, (m + 0.10) / 0.40))
        w = {k: v for k, v in weights.items() if v > 0 and _ok(sc.get(k))}
        t = sum(sc[k] * v for k, v in w.items()) / sum(w.values()) if w else None
        if t is not None and state.get(r["company_id"]):
            t = max(0.0, t - config.STATE_CONTROLLED_PENALTY)
        totals.append(t)
        ok = bool(r["eligible"])
        if guard:
            nd, roe = r.get("net_debt_ebitda"), r.get("roe_avg")
            if (_ok(nd) and nd > 4) or (_ok(roe) and roe <= 0):
                ok = False
        elig.append(ok)
    out["total"], out["eligible"] = totals, elig
    ok = out["eligible"] & out["total"].notna()
    out["rank"] = np.nan
    out.loc[ok, "rank"] = out.loc[ok, "total"].rank(ascending=False, method="first")
    return out


def main(src_db: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = sqlite3_connect(src_db)
    comps = base.execute("SELECT c.company_id, c.market, c.ticker, m.shares_outstanding FROM companies c "
                         "LEFT JOIN market m USING (company_id) WHERE c.ticker IS NOT NULL AND c.is_financial = 0").fetchall()
    latest_shares = dict(base.execute(
        "SELECT company_id, shares_diluted FROM fundamentals f WHERE fiscal_year = "
        "(SELECT MAX(fiscal_year) FROM fundamentals g WHERE g.company_id = f.company_id AND g.shares_diluted > 0)").fetchall())
    base.close()

    hists = {}
    for cid, mk, ticker, shares in comps:
        try:
            h = yf.Ticker(yahoo_symbol(mk, ticker)).history(start="2005-01-01", auto_adjust=False, actions=True)
        except Exception as exc:
            print("skip", ticker, exc)
            continue
        if h.empty:
            continue
        h.index = h.index.tz_localize(None)
        hists[cid] = (mk, ticker, shares, h)
        time.sleep(0.1)
    bench = {}
    for name, sym in (("Ibovespa", "^BVSP"), ("S&P 500 (SPY)", "SPY")):
        h = yf.Ticker(sym).history(start="2012-01-01", auto_adjust=False)
        h.index = h.index.tz_localize(None)
        bench[name] = h["Adj Close"] if "Adj Close" in h else h["Close"]

    dates = [pd.Timestamp(f"{y}-12-31") for y in YEARS] + [pd.Timestamp.today().normalize()]
    periods = []
    for i, year in enumerate(YEARS):
        start, end = dates[i], dates[i + 1]
        work = OUT / "pit.db"
        shutil.copy(src_db, work)
        conn = db.connect(work)
        conn.execute("DELETE FROM fundamentals WHERE period_end IS NULL OR period_end > ?", (f"{year}-09-30",))
        conn.execute("DELETE FROM prices_yearly WHERE year > ?", (year,))
        conn.execute("DELETE FROM macro WHERE key LIKE 'ipca_%' AND CAST(substr(key, 6) AS INTEGER) > ?", (year,))
        db.set_macro(conn, "selic", SELIC_DEC[year], f"{year}-12-31")
        conn.execute("DELETE FROM market")
        pit_shares = dict(conn.execute(
            "SELECT company_id, shares_diluted FROM fundamentals f WHERE fiscal_year = "
            "(SELECT MAX(fiscal_year) FROM fundamentals g WHERE g.company_id = f.company_id AND g.shares_diluted > 0)").fetchall())
        rets, mom, fwd, liq = {}, {}, {}, {}
        for cid, (mk, ticker, shares_now, h) in hists.items():
            before = h[h.index <= start]
            if before.empty or (start - before.index[-1]).days > 10:
                continue
            shares = shares_now
            splits = h.loc[h.index > start, "Stock Splits"] if "Stock Splits" in h else pd.Series(dtype=float)
            factor = float(np.prod(splits[splits > 0])) if len(splits[splits > 0]) else 1.0
            if _ok(shares_now) and pit_shares.get(cid) and latest_shares.get(cid):
                ratio = pit_shares[cid] * factor / latest_shares[cid]
                if 0.3 <= ratio <= 3:
                    shares = shares_now * ratio
            snap = market_snapshot(before, shares)
            if not snap:
                continue
            db.upsert_market(conn, company_id=cid, as_of=start.date().isoformat(), **snap)
            liq[cid] = snap.get("avg_daily_value")
            conn.executemany("INSERT OR REPLACE INTO prices_yearly VALUES (?, ?, ?)",
                             [(cid, y, c) for y, c in yearly_closes(before).items()])
            _, a0 = last_on_or_before(h["Adj Close"], start)
            _, am = last_on_or_before(h["Adj Close"], start - pd.Timedelta(days=365))
            if a0 and am:
                mom[cid] = a0 / am - 1
            d1, a1 = last_on_or_before(h["Adj Close"], end)
            if a0 and a1:
                rets[cid] = a1 / a0 - 1   # a stock that stopped trading keeps its last price
            fwd[cid] = {f"ret{n}y": horizons.forward(h["Adj Close"], start, a0, n, last_on_or_before) for n in horizons.HORIZONS}
        conn.commit()
        ipca = db.get_macro(conn, f"ipca_{year}") or 0.04
        ranking = scoring.build_ranking(conn)
        variants = {"baseline": ranking}
        for vname, (w, guard) in VARIANTS.items():
            variants[vname] = reweight(conn, ranking, w, guard, mom)
        variants["growth_stability"] = growth_stability.rescore(conn, ranking)
        conn.close()
        fund_pit = pd.read_sql("SELECT company_id, fiscal_year, net_income, ebit, revenue FROM fundamentals ORDER BY fiscal_year", sqlite3_connect(work))
        chg = {}
        for cid, g in fund_pit.groupby("company_id"):
            g = g.dropna(subset=["ebit"])
            if len(g) >= 2 and g["ebit"].iloc[-2] > 0:
                chg[cid] = g["ebit"].iloc[-1] / g["ebit"].iloc[-2] - 1
        cols = list(config.THRESHOLDS) + [f"score_{st}" for st in scoring.STAGES] + ["total", "market_cap"]
        for r in ranking[ranking["eligible"] & (ranking["market"] == "BR")].to_dict("records"):
            if r["company_id"] in rets:
                FACTORS.append({"year": year, "ticker": r["ticker"], "ret": rets[r["company_id"]], **fwd.get(r["company_id"], {}),
                                "momentum_12m": mom.get(r["company_id"]), "ebit_change_1y": chg.get(r["company_id"]), "avg_daily_value": liq.get(r["company_id"]),
                                **{k: r.get(k) for k in cols}})
        per = {"year": year, "start": str(start.date()), "end": str(end.date()), "benchmarks": {}}
        for name, s in bench.items():
            _, b0 = last_on_or_before(s, start)
            _, b1 = last_on_or_before(s, end)
            per["benchmarks"][name] = b1 / b0 - 1
        for vname, rk in variants.items():
            ranked = rk[rk["rank"].notna()].sort_values("rank")
            for scope in ("all", "BR"):
                sel = ranked if scope == "all" else ranked[ranked["market"] == "BR"]
                for n in (5, 10, 20):
                    picks = sel.head(n)
                    r = [rets.get(c) for c in picks["company_id"]]
                    r = [x for x in r if x is not None]
                    per[f"{vname}_{scope}_top{n}"] = {
                        "return": float(np.mean(r)) if r else None,
                        "picks": [f"{t} ({rets.get(c, float('nan')):+.0%})" for t, c in zip(picks["ticker"], picks["company_id"])],
                        "detail": [{"ticker": t, "name": nm, "rank_overall": int(rk_), "rank_in_scope": i + 1,
                                    "score": round(float(sc), 1), "return": rets.get(c)}
                                   for i, (t, nm, rk_, sc, c) in enumerate(zip(picks["ticker"], picks["name"], picks["rank"],
                                                                                picks["total"], picks["company_id"]))]}
            per[f"{vname}_ranked"] = int(len(ranked))
        periods.append(per)
        print(year, {k: (v["return"] if isinstance(v, dict) and "return" in v else v) for k, v in per.items()
                     if k.endswith("top10") or k == "benchmarks"}, flush=True)

    summary = {}
    keys = [k for k in periods[0] if "_top" in k] + list(periods[0]["benchmarks"])
    span = (dates[-1] - dates[0]).days / 365.25
    for k in keys:
        rs = [(p["benchmarks"][k] if k in p["benchmarks"] else p[k]["return"]) for p in periods]
        rs = [x if x is not None else 0.0 for x in rs]
        growth = float(np.prod([1 + x for x in rs]))
        summary[k] = {"cumulative": growth - 1, "cagr": growth ** (1 / span) - 1,
                      "years_beating_ibov": sum(x > p["benchmarks"]["Ibovespa"] for x, p in zip(rs, periods))}
    (OUT / "rolling.json").write_text(json.dumps({"summary": summary, "periods": periods}, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    fx = pd.DataFrame(FACTORS)
    fx.to_csv(OUT / "factors.csv", index=False)
    res = {}
    for col in fx.columns:
        if col in ("year", "ticker", "ret"):
            continue
        ics, spreads = [], []
        for y, g in fx[fx["year"] >= 2015].groupby("year"):
            g = g[[col, "ret"]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(g) < 20:
                continue
            ics.append(g[col].rank().corr(g["ret"].rank()))
            q = pd.qcut(g[col].rank(method="first"), 5, labels=False)
            spreads.append(g["ret"][q == 4].mean() - g["ret"][q == 0].mean())
        if ics:
            res[col] = {"ic_mean": float(np.mean(ics)), "ic_positive_years": int(sum(i > 0 for i in ics)), "years": len(ics),
                        "top_minus_bottom_quintile": float(np.mean(spreads))}
    fxh = fx[fx["year"] >= 2015]
    (OUT / "horizon_ic.json").write_text(json.dumps(horizons.ic_table(fxh, {"year", "ticker"}, 20), indent=1))
    (OUT / "horizon_top.json").write_text(json.dumps(horizons.top_portfolios(fxh), indent=1))
    (OUT / "factor_ic.json").write_text(json.dumps(dict(sorted(res.items(), key=lambda kv: -kv[1]["ic_mean"])), indent=1))
    print(json.dumps(res, indent=1))


def sqlite3_connect(path):
    import sqlite3
    return sqlite3.connect(path)


if __name__ == "__main__":
    main(sys.argv[1])
