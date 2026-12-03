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

AS_OF = pd.Timestamp("2023-12-29")
FUNDAMENTALS_CUTOFF = "2023-09-30"
SELIC_DEC_2023 = 0.1175
OUT = Path("backtest_out")


def main(src_db: str) -> None:
    OUT.mkdir(exist_ok=True)
    work = OUT / "pit.db"
    shutil.copy(src_db, work)
    conn = db.connect(work)
    conn.execute("DELETE FROM fundamentals WHERE period_end IS NULL OR period_end > ?", (FUNDAMENTALS_CUTOFF,))
    conn.execute("DELETE FROM prices_yearly WHERE year > 2023")
    conn.execute("DELETE FROM macro WHERE key LIKE 'ipca_%' AND CAST(substr(key, 6) AS INTEGER) > 2023")
    db.set_macro(conn, "selic", SELIC_DEC_2023, "2023-12-29")

    rows = conn.execute("SELECT c.company_id, c.market, c.ticker, m.shares_outstanding FROM companies c "
                        "LEFT JOIN market m USING (company_id) WHERE c.ticker IS NOT NULL AND c.is_financial = 0").fetchall()
    adj_start, adj_end, closes_end = {}, {}, {}
    conn.execute("DELETE FROM market")
    for cid, mk, ticker, shares in rows:
        sym = yahoo_symbol(mk, ticker)
        try:
            hist = yf.Ticker(sym).history(start="2014-01-01", auto_adjust=False, actions=True)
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
        db.upsert_market(conn, company_id=cid, as_of="2023-12-29", **snap)
        conn.executemany("INSERT OR REPLACE INTO prices_yearly VALUES (?, ?, ?)",
                         [(cid, y, c) for y, c in yearly_closes(before).items()])
        adj_start[cid] = float(before["Adj Close"].iloc[-1])
        adj_end[cid] = float(hist["Adj Close"].dropna().iloc[-1])
        closes_end[cid] = (str(hist.index[-1].date()), float(hist["Close"].dropna().iloc[-1]), float(before["Close"].iloc[-1]))
        time.sleep(0.15)
    conn.commit()

    ranking = scoring.build_ranking(conn)
    ranked = ranking[ranking["rank"].notna()].sort_values("rank")
    bench = {}
    for name, sym in (("Ibovespa", "^BVSP"), ("S&P 500 (SPY, with dividends)", "SPY")):
        h = yf.Ticker(sym).history(start="2023-12-01", auto_adjust=False)
        h.index = h.index.tz_localize(None)
        col = "Adj Close" if "Adj Close" in h else "Close"
        bench[name] = float(h[col].dropna().iloc[-1] / h[h.index <= AS_OF][col].iloc[-1] - 1)

    def basket(n, market=None):
        sel = ranked if market is None else ranked[ranked["market"] == market]
        sel = sel.head(n)
        out = []
        for r in sel.itertuples():
            tr = adj_end[r.company_id] / adj_start[r.company_id] - 1 if r.company_id in adj_start else None
            end_date, end_px, start_px = closes_end.get(r.company_id, (None, None, None))
            out.append({"rank": int(r.rank), "ticker": r.ticker, "name": r.name, "market": r.market,
                        "score": round(float(r.total), 1), "price_2023": start_px, "price_now": end_px,
                        "price_return": (end_px / start_px - 1) if start_px else None, "total_return": tr,
                        "end_date": end_date, "flags": r.flags})
        rets = [x["total_return"] for x in out if x["total_return"] is not None]
        return {"stocks": out, "equal_weight_total_return": sum(rets) / len(rets) if rets else None}

    result = {"as_of": "2023-12-29", "universe_ranked": int(len(ranked)),
              "universe_by_market": ranked["market"].value_counts().to_dict(),
              "top5": basket(5), "top10": basket(10), "top20": basket(20),
              "top5_br": basket(5, "BR"), "top5_us": basket(5, "US"), "benchmarks": bench}
    (OUT / "backtest.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str))
    ranked.head(50).to_csv(OUT / "ranking_dec2023_top50.csv", index=False)
    print(json.dumps(result, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
