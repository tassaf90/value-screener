"""SQLite storage. One row per company and fiscal year, same fields for US and Brazil."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from . import config

# Yearly fields every source must map into. Values are in the filing currency,
# in units (not thousands). Flows are for the fiscal year, stocks at year end.
FIELDS = [
    "revenue",
    "cogs",
    "gross_profit",
    "ebit",
    "interest_expense",  # positive number
    "pretax_income",
    "income_tax",
    "net_income",
    "eps_diluted",
    "dividends_paid",  # positive number
    "depreciation",
    "ocf",
    "capex",  # positive number
    "debt_repaid",  # positive: gross repayments of loans, bonds and debentures
    "debt_raised",  # positive: gross new borrowing
    "fin_outflows",  # positive: all financing outflows except payments to shareholders
                     # (interest paid outside OCF, debt repaid, leases, other)
    "total_assets",
    "current_assets",
    "current_liabilities",
    "total_liabilities",
    "equity",
    "retained_earnings",
    "cash",
    "total_debt",
    "shares_diluted",
]

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS companies (
    company_id TEXT PRIMARY KEY,   -- 'US:<CIK>' or 'BR:<CD_CVM>'
    market TEXT NOT NULL,          -- 'US' or 'BR'
    name TEXT,
    ticker TEXT,
    sector TEXT,
    sic INTEGER,
    is_financial INTEGER DEFAULT 0,
    state_controlled INTEGER DEFAULT 0,
    listing_segment TEXT
);
CREATE TABLE IF NOT EXISTS fundamentals (
    company_id TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,
    period_end TEXT,
    currency TEXT,
    {", ".join(f"{f} REAL" for f in FIELDS)},
    PRIMARY KEY (company_id, fiscal_year)
);
-- Latest figures newer than the last annual report: income statement and cash flow over the last twelve
-- months (annual + year-to-date - prior year-to-date) and the balance sheet at the latest quarter end.
CREATE TABLE IF NOT EXISTS fundamentals_ltm (
    company_id TEXT PRIMARY KEY,
    period_end TEXT,          -- latest quarter end
    annual_end TEXT,          -- end of the annual report the twelve months build on
    currency TEXT,
    {", ".join(f"{f} REAL" for f in FIELDS)}
);
CREATE TABLE IF NOT EXISTS market (
    company_id TEXT PRIMARY KEY,
    as_of TEXT,
    price REAL,
    shares_outstanding REAL,
    high_52w REAL,
    avg_daily_value REAL,     -- average daily traded value, local currency
    dividend_yield REAL
);
CREATE TABLE IF NOT EXISTS prices_yearly (
    company_id TEXT NOT NULL,
    year INTEGER NOT NULL,
    close REAL,                -- last split-adjusted close of the calendar year
    PRIMARY KEY (company_id, year)
);
CREATE TABLE IF NOT EXISTS prices_monthly (
    company_id TEXT NOT NULL,
    month TEXT NOT NULL,       -- YYYY-MM
    close REAL,                -- last split-adjusted close of the month
    PRIMARY KEY (company_id, month)
);
CREATE TABLE IF NOT EXISTS macro (
    key TEXT PRIMARY KEY,
    value REAL,
    as_of TEXT
);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    have = {r[1] for r in conn.execute("PRAGMA table_info(fundamentals)")}
    for f in FIELDS:  # databases from older versions get new columns added
        if f not in have:
            conn.execute(f"ALTER TABLE fundamentals ADD COLUMN {f} REAL")
    return conn


def upsert_company(conn: sqlite3.Connection, **row) -> None:
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    updates = ", ".join(f"{k}=COALESCE(excluded.{k}, companies.{k})" for k in row if k != "company_id")
    conn.execute(
        f"INSERT INTO companies ({cols}) VALUES ({marks}) "
        f"ON CONFLICT(company_id) DO UPDATE SET {updates}",
        list(row.values()),
    )


def replace_fundamentals(conn: sqlite3.Connection, company_id: str, df: pd.DataFrame) -> None:
    """Replace all yearly rows of one company. `df` has fiscal_year, period_end, currency + FIELDS."""
    conn.execute("DELETE FROM fundamentals WHERE company_id = ?", (company_id,))
    if df.empty:
        return
    cols = ["fiscal_year", "period_end", "currency", *FIELDS]
    out = df.reindex(columns=cols).copy()
    out.insert(0, "company_id", company_id)
    out = out.astype(object).where(pd.notna(out), None)
    marks = ", ".join("?" for _ in out.columns)
    conn.executemany(
        f"INSERT INTO fundamentals ({', '.join(out.columns)}) VALUES ({marks})",
        out.itertuples(index=False, name=None),
    )


def replace_ltm(conn: sqlite3.Connection, company_id: str, row: dict | None) -> None:
    """Store (or clear) one company's last-twelve-months row."""
    conn.execute("DELETE FROM fundamentals_ltm WHERE company_id = ?", (company_id,))
    if not row:
        return
    cols = ["period_end", "annual_end", "currency", *FIELDS]
    vals = [row.get(c) for c in cols]
    vals = [None if (isinstance(v, float) and v != v) else v for v in vals]
    conn.execute(f"INSERT INTO fundamentals_ltm (company_id, {', '.join(cols)}) VALUES ({', '.join('?' * (len(cols) + 1))})",
                 [company_id, *vals])


def upsert_market(conn: sqlite3.Connection, **row) -> None:
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    conn.execute(f"INSERT OR REPLACE INTO market ({cols}) VALUES ({marks})", list(row.values()))


def set_macro(conn: sqlite3.Connection, key: str, value: float, as_of: str) -> None:
    conn.execute("INSERT OR REPLACE INTO macro VALUES (?, ?, ?)", (key, value, as_of))


def get_macro(conn: sqlite3.Connection, key: str) -> float | None:
    row = conn.execute("SELECT value FROM macro WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None
