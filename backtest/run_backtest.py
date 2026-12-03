"""Walk-forward backtest: rank companies as the screen would have in December 2023, then measure total return since.

Separate from the weekly workflow: it reads a copy of the results database and never changes it.
Point in time: only fundamentals whose fiscal year ended by 2023-09-30 (already filed by December 2023),
prices up to the 2023 year-end, Selic of 11.75% (December 2023). Shares are today's count; prices are
split-adjusted, so market caps are consistent. Total return uses Yahoo's dividend-adjusted close.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from value_screener import config, db, scoring  # noqa: E402
from value_screener.sources.market import market_snapshot, yahoo_symbol, yearly_closes  # noqa: E402

import argparse

p = argparse.ArgumentParser()
p.add_argument("db")
p.add_argument("--as-of", default="2023-12-29")
p.add_argument("--cutoff", default="2023-09-30", help="latest fiscal period end already filed at the test date")
p.add_argument("--selic", type=float, default=0.1175)
ARGS = p.parse_args()
AS_OF = pd.Timestamp(ARGS.as_of)
FUNDAMENTALS_CUTOFF = ARGS.cutoff
SELIC_DEC_2023 = ARGS.selic
YEAR = AS_OF.year
OUT = Path("backtest_out") / ARGS.as_of

# Cyclical businesses: earnings are averaged over the cycle before valuing them.
CYCLICAL_BR = ("Extração Mineral", "Metalurgia", "Siderurgia", "Petróleo", "Papel e Celulose", "Petroquímicos",
               "Química", "Agricultura", "Alimentos", "Construção Civil", "Const. Civil", "Veículos", "Veíc.")
CYCLICAL_SIC = [(1000, 1499), (1520, 1531), (2011, 2015), (2400, 2699), (2800, 2899), (2900, 2999),
                (3300, 3399), (3710, 3716)]


def is_cyclical(market, sector, sic) -> bool:
    if market == "BR":
        return any(k in (sector or "") for k in CYCLICAL_BR)
    return sic is not None and sic == sic and any(a <= int(sic) <= b for a, b in CYCLICAL_SIC)


def adjusted_ranking(conn, ranking: pd.DataFrame) -> pd.DataFrame:
    """Normalize earnings for cyclicals (cycle averages, up to 10 years), rescore, and keep flagged companies out."""
    comp = pd.read_sql("SELECT company_id, sector, sic, state_controlled FROM companies", conn).set_index("company_id")
    funds = pd.read_sql("SELECT * FROM fundamentals ORDER BY fiscal_year", conn)
    funds_by = dict(tuple(funds.groupby("company_id")))
    rows = []
    for r in ranking.to_dict("records"):
        cid, mk = r["company_id"], r["market"]
        c = comp.loc[cid]
        m = {k: r.get(k) for k in config.THRESHOLDS}
        m = {k: (None if isinstance(v, float) and v != v else v) for k, v in m.items()}
        r["cyclical"] = is_cyclical(mk, c["sector"], c["sic"])
        f = funds_by.get(cid)
        mcap = r.get("market_cap")
        if r["cyclical"] and f is not None and mcap and mcap == mcap:
            f = f.tail(10)
            last = f.iloc[-1]
            net_debt = (last["total_debt"] if last["total_debt"] == last["total_debt"] and last["total_debt"] is not None else 0.0) \
                - (last["cash"] if last["cash"] == last["cash"] and last["cash"] is not None else 0.0)
            ev = mcap + net_debt
            ebit = f["ebit"].dropna().mean()
            ni = f["net_income"].dropna().mean()
            fcf = (f["ocf"] - f["capex"].fillna(0)).dropna().mean()
            if ebit == ebit and ev > 0:
                m["earnings_yield"] = ebit / ev
            if ni == ni:
                m["pe"] = mcap / ni if ni > 0 else 99.0
            m["peg"] = None  # growth from one point of the cycle to another says little
            if fcf == fcf and ev > 0:
                m["fcf_yield"] = fcf / ev
            r.update({k: m[k] for k in ("earnings_yield", "pe", "peg", "fcf_yield")})
        s = scoring.score_company(m, mk)
        if c["state_controlled"] and s["total"] is not None:
            s["total"] = max(0.0, s["total"] - config.STATE_CONTROLLED_PENALTY)
        r["total"] = s["total"]
        flags = r.get("flags") or ""
        r["eligible"] = bool(r["eligible"]) and "check" not in flags and "low coverage" not in flags
        rows.append(r)
    out = pd.DataFrame(rows)
    ok = out["eligible"] & out["total"].notna()
    out["rank"] = None
    out.loc[ok, "rank"] = out.loc[ok, "total"].rank(ascending=False, method="first")
    return out


def main(src_db: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / "pit.db"
    shutil.copy(src_db, work)
    conn = db.connect(work)
    conn.execute("DELETE FROM fundamentals WHERE period_end IS NULL OR period_end > ?", (FUNDAMENTALS_CUTOFF,))
    conn.execute(f"DELETE FROM prices_yearly WHERE year > {YEAR}")
    conn.execute("DELETE FROM macro WHERE key LIKE 'ipca_%' AND CAST(substr(key, 6) AS INTEGER) > ?", (YEAR,))
    db.set_macro(conn, "selic", SELIC_DEC_2023, ARGS.as_of)

    rows = conn.execute("SELECT c.company_id, c.market, c.ticker, m.shares_outstanding FROM companies c "
                        "LEFT JOIN market m USING (company_id) WHERE c.ticker IS NOT NULL AND c.is_financial = 0").fetchall()
    adj_start, adj_end, closes_end = {}, {}, {}
    conn.execute("DELETE FROM market")
    for cid, mk, ticker, shares in rows:
        sym = yahoo_symbol(mk, ticker)
        try:
            hist = yf.Ticker(sym).history(start="2005-01-01", auto_adjust=False, actions=True)
        except Exception as exc:
            print("skip", sym, exc)
            continue
        if hist.empty:
            continue
        hist.index = hist.index.tz_localize(None)
        before = hist[hist.index <= AS_OF]
        if before.empty or (AS_OF - before.index[-1]).days > 10:
            continue
        snap = market_snapshot(before, shares)
        if not snap:
            continue
        db.upsert_market(conn, company_id=cid, as_of=ARGS.as_of, **snap)
        conn.executemany("INSERT OR REPLACE INTO prices_yearly VALUES (?, ?, ?)",
                         [(cid, y, c) for y, c in yearly_closes(before).items()])
        adj_start[cid] = float(before["Adj Close"].iloc[-1])
        adj_end[cid] = float(hist["Adj Close"].dropna().iloc[-1])
        closes_end[cid] = (str(hist.index[-1].date()), float(hist["Close"].dropna().iloc[-1]), float(before["Close"].iloc[-1]))
        time.sleep(0.15)
    conn.commit()

    ranking = scoring.build_ranking(conn)
    variants = {"baseline": ranking, "adjusted": adjusted_ranking(conn, ranking)}
    bench = {}
    for name, sym in (("Ibovespa", "^BVSP"), ("S&P 500 (SPY, with dividends)", "SPY")):
        h = yf.Ticker(sym).history(start=(AS_OF - pd.Timedelta(days=40)).date().isoformat(), auto_adjust=False)
        h.index = h.index.tz_localize(None)
        col = "Adj Close" if "Adj Close" in h else "Close"
        bench[name] = float(h[col].dropna().iloc[-1] / h[h.index <= AS_OF][col].iloc[-1] - 1)

    def basket(ranked, n, market=None):
        sel = ranked if market is None else ranked[ranked["market"] == market]
        sel = sel.head(n)
        out = []
        for r in sel.itertuples():
            tr = adj_end[r.company_id] / adj_start[r.company_id] - 1 if r.company_id in adj_start else None
            end_date, end_px, start_px = closes_end.get(r.company_id, (None, None, None))
            out.append({"rank": int(r.rank), "ticker": r.ticker, "name": r.name, "market": r.market,
                        "score": round(float(r.total), 1), "price_2023": start_px, "price_now": end_px,
                        "price_return": (end_px / start_px - 1) if start_px else None, "total_return": tr,
                        "end_date": end_date, "flags": r.flags, "cyclical": bool(getattr(r, "cyclical", False))})
        rets = [x["total_return"] for x in out if x["total_return"] is not None]
        return {"stocks": out, "equal_weight_total_return": sum(rets) / len(rets) if rets else None}

    result = {"as_of": ARGS.as_of, "fundamentals_cutoff": FUNDAMENTALS_CUTOFF, "selic": SELIC_DEC_2023,
              "benchmarks": bench}
    for name, ranking_v in variants.items():
        ranked = ranking_v[ranking_v["rank"].notna()].sort_values("rank")
        result[name] = {"universe_ranked": int(len(ranked)),
                        "universe_by_market": ranked["market"].value_counts().to_dict(),
                        "top5": basket(ranked, 5), "top10": basket(ranked, 10), "top20": basket(ranked, 20),
                        "top5_br": basket(ranked, 5, "BR"), "top5_us": basket(ranked, 5, "US")}
        ranked.head(50).to_csv(OUT / f"ranking_{name}_top50.csv", index=False)
    (OUT / "backtest.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(result, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main(ARGS.db)
