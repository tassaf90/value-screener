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


HISTORY_YEARS = 10
SHARES_MAX_AGE_DAYS = 30
GAPS_RETRY_DAYS = 90
BATCH = 100


def merge_history(old: pd.DataFrame | None, new: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Append newly downloaded days to a cached daily history.

    Returns (merged, needs_full_refresh). A split after the cached period changes every split-adjusted
    close before it, so the caller must download the full history again in that case."""
    new = new.dropna(how="all")
    if old is None or old.empty:
        return new, False
    if new.empty:
        return old, False
    last_old = old.index.max()
    fresh = new[new.index > last_old]
    if "Stock Splits" in fresh and (fresh["Stock Splits"].fillna(0) > 0).any():
        return old, True
    merged = pd.concat([old[old.index < new.index.min()], new])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    cutoff = merged.index.max() - pd.DateOffset(years=HISTORY_YEARS)
    return merged[merged.index >= cutoff], False


def _split_download(data: pd.DataFrame, symbols: list[str]) -> dict[str, pd.DataFrame]:
    """yf.download output -> one DataFrame per symbol (handles single and multi-ticker shapes)."""
    out = {}
    if data is None or data.empty:
        return out
    if isinstance(data.columns, pd.MultiIndex):
        level = 0 if set(symbols) & set(data.columns.get_level_values(0)) else 1
        for sym in symbols:
            if sym in data.columns.get_level_values(level):
                df = data.xs(sym, axis=1, level=level).dropna(how="all")
                if not df.empty:
                    out[sym] = df
    elif len(symbols) == 1:
        out[symbols[0]] = data.dropna(how="all")
    return out


def _download(yf, symbols: list[str], **kw) -> dict[str, pd.DataFrame]:
    result = {}
    for i in range(0, len(symbols), BATCH):
        chunk = symbols[i:i + BATCH]
        try:
            data = yf.download(chunk, auto_adjust=False, actions=True, group_by="ticker", threads=True,
                               progress=False, **kw)
        except Exception as exc:  # a failed batch is simply tried again next run
            log.warning("yahoo batch failed: %s", exc)
            data = None
        got = _split_download(data, chunk)
        for sym, df in got.items():
            df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else pd.to_datetime(df.index)
            result[sym] = df
    return result


def update_prices(conn, only_missing: bool = False, pause: float = 0.2, cache_dir=None) -> int:
    """Daily prices are cached between runs; each run downloads only the days since the last one,
    in batches. Share counts are refreshed monthly; SEC gaps are retried from Yahoo every 90 days."""
    import json
    from pathlib import Path

    import yfinance as yf  # imported here so the rest works without it

    cache = Path(cache_dir) if cache_dir else Path("data/prices")
    cache.mkdir(parents=True, exist_ok=True)
    meta_path = cache / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    today = pd.Timestamp.today().normalize()

    rows = conn.execute(
        "SELECT c.company_id, c.market, c.ticker FROM companies c "
        "LEFT JOIN market m USING (company_id) "
        "WHERE c.ticker IS NOT NULL AND c.is_financial = 0"
        + (" AND m.company_id IS NULL" if only_missing else "")
    ).fetchall()
    by_sym = {yahoo_symbol(mk, t): (cid, mk) for cid, mk, t in rows}

    def load(sym):
        f = cache / f"{sym}.pkl"
        try:
            return pd.read_pickle(f) if f.exists() else None
        except Exception:
            return None

    old = {sym: load(sym) for sym in by_sym}
    have = [s for s, h in old.items() if h is not None and not h.empty]
    missing = [s for s in by_sym if s not in have]
    hists: dict[str, pd.DataFrame] = {}

    if have:
        start = (min(old[s].index.max() for s in have) - pd.Timedelta(days=7)).date().isoformat()
        fresh = _download(yf, have, start=start)
        for sym in have:
            merged, refresh = merge_history(old[sym], fresh.get(sym, pd.DataFrame()))
            if refresh:
                missing.append(sym)
            else:
                hists[sym] = merged
    if missing:
        log.info("prices: full %d-year history for %d symbols", HISTORY_YEARS, len(missing))
        hists.update(_download(yf, missing, period=f"{HISTORY_YEARS}y"))
    log.info("prices: %d symbols cached, %d downloaded in full", len(have), len(missing))

    done = 0
    for sym, (cid, market) in by_sym.items():
        hist = hists.get(sym)
        if hist is None or hist.empty:
            continue
        hist.to_pickle(cache / f"{sym}.pkl")
        m = meta.setdefault(sym, {})
        shares = m.get("shares")
        tk = None
        if not shares or (today - pd.Timestamp(m.get("shares_at", "2000-01-01"))).days > SHARES_MAX_AGE_DAYS:
            tk = yf.Ticker(sym)
            try:
                shares = float(tk.fast_info.get("shares") or 0) or None
                m.update(shares=shares, shares_at=today.date().isoformat())
            except Exception:  # fast_info raises on some delisted symbols
                pass
            time.sleep(pause)
        gaps = market == "US" and conn.execute(
            "SELECT 1 FROM fundamentals WHERE company_id = ? AND period_end IS NOT NULL AND "
            "(gross_profit IS NULL OR cogs IS NULL OR total_debt IS NULL) LIMIT 1", (cid,)).fetchone()
        if gaps:
            # The SEC step rewrites fundamentals each run, so Yahoo's statements are cached and reapplied;
            # they are downloaded again only every 90 days.
            stmt_file = cache / f"{sym}.statements.pkl"
            try:
                if stmt_file.exists() and (today - pd.Timestamp(m.get("gaps_at", "2000-01-01"))).days <= GAPS_RETRY_DAYS:
                    stmts = pd.read_pickle(stmt_file)
                else:
                    t = tk or yf.Ticker(sym)
                    stmts = {"income_stmt": t.income_stmt, "balance_sheet": t.balance_sheet}
                    pd.to_pickle(stmts, stmt_file)
                    m["gaps_at"] = today.date().isoformat()
                from types import SimpleNamespace
                fill_gaps_from_yahoo(conn, cid, SimpleNamespace(**stmts))
            except Exception as exc:
                log.warning("gaps %s: %s", sym, exc)
        snap = market_snapshot(hist, shares)
        if snap:
            db.upsert_market(conn, company_id=cid, as_of=today.date().isoformat(), **snap)
            conn.executemany("INSERT OR REPLACE INTO prices_yearly VALUES (?, ?, ?)",
                             [(cid, y, c) for y, c in yearly_closes(hist).items()])
            conn.executemany("INSERT OR REPLACE INTO prices_monthly VALUES (?, ?, ?)",
                             [(cid, mo, c) for mo, c in monthly_closes(hist).items()])
            done += 1
        if done % 200 == 0:
            conn.commit()
            meta_path.write_text(json.dumps(meta))
    conn.commit()
    meta_path.write_text(json.dumps(meta))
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
