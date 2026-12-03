"""Prices from Yahoo Finance (yfinance) and Brazilian rates from the Central Bank SGS API."""
from __future__ import annotations

import logging
import time
from datetime import date

import pandas as pd
import requests

from .. import db

log = logging.getLogger(__name__)

SGS_RANGE_URL = ("https://api.bcb.gov.br/dados/serie/bcdata.sgs.{series}/dados"
                 "?formato=json&dataInicial={start}&dataFinal={end}")
SELIC_TARGET = 432   # % per year
IPCA_MONTHLY = 433   # % per month


def yahoo_symbol(market: str, ticker: str) -> str:
    if market == "BR":
        return f"{ticker}.SA"
    return ticker.replace(".", "-")  # BRK.B -> BRK-B


def yearly_closes(history: pd.DataFrame) -> dict[int, float]:
    hist = history.dropna(subset=["Close"])
    if hist.empty:
        return {}
    closes = hist["Close"].groupby(hist.index.year).last()
    return {int(y): float(c) for y, c in closes.items()}


def monthly_closes(history: pd.DataFrame) -> dict[str, float]:
    hist = history.dropna(subset=["Close"])
    if hist.empty:
        return {}
    idx = hist.index.tz_localize(None) if getattr(hist.index, "tz", None) is not None else hist.index
    closes = hist["Close"].groupby(idx.strftime("%Y-%m")).last()
    return {str(m): float(c) for m, c in closes.items()}


def market_snapshot(history: pd.DataFrame, shares: float | None) -> dict:
    """Compute price stats from the last year of daily history (Close, Volume, Dividends)."""
    hist = history.dropna(subset=["Close"])
    if not hist.empty:
        hist = hist[hist.index >= hist.index[-1] - pd.Timedelta(days=365)]
    if hist.empty:
        return {}
    price = float(hist["Close"].iloc[-1])
    recent = hist.tail(63)  # about three months of trading days
    divs = float(hist["Dividends"].sum()) if "Dividends" in hist else 0.0
    return {
        "price": price,
        "high_52w": float(hist["Close"].max()),
        "avg_daily_value": float((recent["Close"] * recent["Volume"]).mean()),
        "dividend_yield": divs / price if price else None,
        "shares_outstanding": shares,
    }


YAHOO_FILL = {  # fundamentals field -> (statement, Yahoo row labels in order of preference)
    "gross_profit": ("income_stmt", ["Gross Profit"]),
    "cogs": ("income_stmt", ["Cost Of Revenue", "Reconciled Cost Of Revenue"]),
    "total_debt": ("balance_sheet", ["Total Debt"]),
}


def fill_gaps_from_yahoo(conn, company_id: str, tk) -> int:
    """Fill fields the SEC data lacks (some filers use custom XBRL tags) from Yahoo's annual statements."""
    rows = conn.execute("SELECT fiscal_year, period_end, gross_profit, cogs, total_debt FROM fundamentals "
                        "WHERE company_id = ? AND period_end IS NOT NULL", (company_id,)).fetchall()
    gaps = [r for r in rows if None in r[2:]]
    if not gaps:
        return 0
    tables = {}
    for stmt in {v[0] for v in YAHOO_FILL.values()}:
        try:
            tables[stmt] = getattr(tk, stmt)
        except Exception as exc:  # missing statements on some symbols
            log.warning("yahoo %s %s: %s", company_id, stmt, exc)
    filled = 0
    for fy, period_end, *_ in gaps:
        end = pd.Timestamp(period_end)
        for field, (stmt, labels) in YAHOO_FILL.items():
            t = tables.get(stmt)
            if t is None or t.empty:
                continue
            cols = [c for c in t.columns if abs((pd.Timestamp(c) - end).days) <= 40]
            label = next((l for l in labels if l in t.index), None)
            if not cols or label is None:
                continue
            val = t.at[label, cols[0]]
            if pd.notna(val):
                cur = conn.execute(f"UPDATE fundamentals SET {field} = ? WHERE company_id = ? AND fiscal_year = ? "
                                   f"AND {field} IS NULL", (float(val), company_id, fy))
                filled += cur.rowcount
    return filled


def update_prices(conn, only_missing: bool = False, pause: float = 0.2) -> int:
    import yfinance as yf  # imported here so the rest works without it

    rows = conn.execute(
        "SELECT c.company_id, c.market, c.ticker FROM companies c "
        "LEFT JOIN market m USING (company_id) "
        "WHERE c.ticker IS NOT NULL AND c.is_financial = 0"
        + (" AND m.company_id IS NULL" if only_missing else "")
    ).fetchall()
    done = 0
    for cid, market, ticker in rows:
        sym = yahoo_symbol(market, ticker)
        try:
            tk = yf.Ticker(sym)
            hist = tk.history(period="10y", auto_adjust=False, actions=True)
            try:
                shares = float(tk.fast_info.get("shares") or 0) or None
            except Exception:  # fast_info raises on some delisted symbols
                shares = None
            snap = market_snapshot(hist, shares)
            if market == "US":
                fill_gaps_from_yahoo(conn, cid, tk)
        except Exception as exc:  # network errors, delisted symbols
            log.warning("prices %s: %s", sym, exc)
            continue
        if snap:
            db.upsert_market(conn, company_id=cid, as_of=date.today().isoformat(), **snap)
            conn.executemany("INSERT OR REPLACE INTO prices_yearly VALUES (?, ?, ?)",
                             [(cid, y, c) for y, c in yearly_closes(hist).items()])
            conn.executemany("INSERT OR REPLACE INTO prices_monthly VALUES (?, ?, ?)",
                             [(cid, m, c) for m, c in monthly_closes(hist).items()])
            done += 1
        if done % 50 == 0:
            conn.commit()
        time.sleep(pause)
    conn.commit()
    return done


def _sgs(series: int, start: date, end: date) -> list[dict]:
    """One SGS series between two dates. The API caps windows at 10 years and `ultimos` at 20 points."""
    url = SGS_RANGE_URL.format(series=series, start=start.strftime("%d/%m/%Y"), end=end.strftime("%d/%m/%Y"))
    data = requests.get(url, timeout=30).json()
    if not isinstance(data, list):
        raise ValueError(f"BCB series {series}: unexpected answer {str(data)[:200]}")
    return data


def update_rates(conn) -> dict:
    """Store the current Selic target and IPCA inflation for each calendar year (since 2006)."""
    today = date.today()
    result: dict = {}
    try:
        sel = _sgs(SELIC_TARGET, date(today.year - 1, 1, 1), today)
        selic = float(sel[-1]["valor"].replace(",", ".")) / 100
        db.set_macro(conn, "selic", selic, today.isoformat())
        result["selic"] = selic
    except Exception as exc:  # fall back to config.BR_FALLBACK_SELIC in scoring
        log.warning("Selic download failed: %s", exc)
    try:
        months: list[dict] = []
        for start_year in (today.year - 19, today.year - 9):
            months += _sgs(IPCA_MONTHLY, date(start_year, 1, 1), date(min(start_year + 9, today.year), 12, 31))
        yearly: dict[int, float] = {}
        for m in months:  # "data" looks like "01/03/2025"
            year = int(m["data"][-4:])
            yearly[year] = yearly.get(year, 1.0) * (1 + float(m["valor"].replace(",", ".")) / 100)
        for year, factor in yearly.items():
            db.set_macro(conn, f"ipca_{year}", factor - 1, today.isoformat())
        result["ipca_years"] = len(yearly)
    except Exception as exc:
        log.warning("IPCA download failed: %s", exc)
    conn.commit()
    return result
