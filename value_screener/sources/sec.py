"""SEC EDGAR: XBRL companyfacts -> yearly fundamentals for US filers.

Two ways in:
  * per company:  https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json
  * bulk (nightly): https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip
SIC codes (to skip banks, insurers and REITs) come from the submissions API.
"""
from __future__ import annotations

import json
import logging
import time
import zipfile
from datetime import date
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd
import requests

from .. import config, db

log = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
BULK_FACTS_URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"

ANNUAL_FORMS = {"10-K", "10-K/A", "10-KT", "20-F", "20-F/A", "40-F"}

# field -> candidate us-gaap tags, in order of preference.
DURATION_TAGS = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices"],
    "gross_profit": ["GrossProfit"],
    "ebit": ["OperatingIncomeLoss"],
    "interest_expense": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestPaidNet"],
    "pretax_income": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic",
    ],
    "income_tax": ["IncomeTaxExpenseBenefit"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "dividends_paid": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
    "depreciation": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "Depreciation",
    ],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "shares_diluted": ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"],
    "eps_diluted": ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"],
}
INSTANT_TAGS = {
    "total_assets": ["Assets"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "total_liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "retained_earnings": ["RetainedEarningsAccumulatedDeficit"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
}
# Financing outflows other than payments to shareholders. Under US GAAP interest paid is
# already inside operating cash flow, so it is not subtracted again.
REPAYMENT_TAGS = [["RepaymentsOfLongTermDebt", "RepaymentsOfDebt", "RepaymentsOfSeniorDebt",
                   "RepaymentsOfLongTermDebtAndCapitalSecurities", "RepaymentsOfDebtMaturingInMoreThanThreeMonths"],
                  ["RepaymentsOfShortTermDebt", "RepaymentsOfCommercialPaper"],
                  ["RepaymentsOfNotesPayable"], ["RepaymentsOfLinesOfCredit"]]
BORROWING_TAGS = [["ProceedsFromIssuanceOfLongTermDebt", "ProceedsFromIssuanceOfDebt", "ProceedsFromIssuanceOfSeniorLongTermDebt",
                   "ProceedsFromDebtMaturingInMoreThanThreeMonths"],
                  ["ProceedsFromShortTermDebt", "ProceedsFromIssuanceOfCommercialPaper"],
                  ["ProceedsFromNotesPayable"], ["ProceedsFromLinesOfCredit"]]
# Net short-term borrowing is reported as one signed number.
NET_SHORT_TERM_TAG = ["ProceedsFromRepaymentsOfShortTermDebtMaturingInThreeMonthsOrLess",
                      "ProceedsFromRepaymentsOfCommercialPaper", "ProceedsFromRepaymentsOfShortTermDebt"]
OTHER_FIN_OUT_TAGS = [["FinanceLeasePrincipalPayments", "RepaymentsOfLongTermCapitalLeaseObligations"],
                      ["PaymentsOfDebtIssuanceCosts"], ["PaymentsOfDebtExtinguishmentCosts"]]
# Debt is a sum of parts; each part takes the first tag that has a value.
DEBT_PARTS = [
    ["LongTermDebt", "LongTermDebtAndCapitalLeaseObligations", "SeniorNotes", "DebtInstrumentCarryingAmount",
     "NotesPayable"],  # total long-term, incl. current part
    ["ShortTermBorrowings", "CommercialPaper", "DebtCurrent"],
]
DEBT_SPLIT = [["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligationsNoncurrent"],
              ["LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"]]

UNIT_FOR = {"eps_diluted": "USD/shares", "shares_diluted": "shares"}


def is_financial_sic(sic: int | None) -> bool:
    """Banks, credit, brokers, insurers, real estate and REITs (SIC 6000-6799)."""
    return sic is not None and 6000 <= sic <= 6799


class SecClient:
    def __init__(self, user_agent: str | None = None, cache_dir: Path | None = None):
        # Collapse newlines and extra spaces: a secret pasted on two lines breaks the header.
        ua = " ".join((user_agent or config.SEC_USER_AGENT).split())
        if not ua or "@" not in ua:
            raise SystemExit(
                "Set SEC_USER_AGENT to a name and email, e.g. 'Jane Doe jane@example.com'. "
                "The SEC refuses requests without one."
            )
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
        self.cache_dir = Path(cache_dir or config.DATA_DIR / "sec")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last = 0.0

    def get_json(self, url: str, cache_name: str | None = None, max_age_days: float = 30) -> dict:
        if cache_name:
            path = self.cache_dir / cache_name
            if path.exists() and (time.time() - path.stat().st_mtime) < max_age_days * 86400:
                return json.loads(path.read_text())
        wait = 1 / config.SEC_MAX_RPS - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        resp = self.session.get(url, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        if cache_name:
            (self.cache_dir / cache_name).write_text(json.dumps(data))
        return data

    def tickers(self) -> pd.DataFrame:
        raw = self.get_json(TICKERS_URL, "company_tickers_exchange.json", max_age_days=7)
        df = pd.DataFrame(raw["data"], columns=raw["fields"])
        # Keep one ticker per company (the first listed is usually the main line).
        return df.drop_duplicates("cik").reset_index(drop=True)

    def companyfacts(self, cik: int) -> dict:
        return self.get_json(FACTS_URL.format(cik=cik), f"facts_{cik}.json", max_age_days=14)  # fresh enough for new quarterly reports

    def sic(self, cik: int) -> int | None:
        sub = self.get_json(SUBMISSIONS_URL.format(cik=cik), f"sub_{cik}.json", max_age_days=180)
        try:
            return int(sub.get("sic") or 0) or None
        except ValueError:
            return None

    def download_bulk(self) -> Path:
        path = self.cache_dir / "companyfacts.zip"
        with self.session.get(BULK_FACTS_URL, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            with open(path, "wb") as fh:
                for chunk in resp.iter_content(1 << 20):
                    fh.write(chunk)
        return path


def iter_bulk_facts(zip_path: Path) -> Iterator[dict]:
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if name.endswith(".json"):
                yield json.loads(zf.read(name))


# ---------------------------------------------------------------- parsing

def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def _annual_points(facts: dict, tag: str, unit: str, duration: bool) -> dict[str, float]:
    """Map period end date -> value for annual-form facts of one tag (latest filing wins)."""
    node = facts.get("us-gaap", {}).get(tag) or facts.get("ifrs-full", {}).get(tag)
    if not node:
        return {}
    points: dict[str, tuple[str, float]] = {}
    for f in node.get("units", {}).get(unit, []):
        if f.get("form") not in ANNUAL_FORMS:
            continue
        if duration:
            if "start" not in f or not 330 <= _days(f["start"], f["end"]) <= 400:
                continue
        elif "start" in f:
            continue
        end, filed = f["end"], f.get("filed", "")
        if end not in points or filed > points[end][0]:
            points[end] = (filed, float(f["val"]))
    return {end: v for end, (_, v) in points.items()}


def _first_available(cache: dict, facts: dict, tags: list[str], unit: str, duration: bool, end: str) -> float | None:
    for tag in tags:
        key = (tag, unit, duration)
        if key not in cache:
            cache[key] = _annual_points(facts, tag, unit, duration)
        val = cache[key].get(end)
        if val is not None:
            return val
    return None


def parse_companyfacts(facts_json: dict) -> pd.DataFrame:
    """Turn one companyfacts JSON into one row per fiscal year."""
    facts = facts_json.get("facts", {})
    cache: dict = {}
    # Fiscal year ends = period ends of annual revenue / net income / OCF durations.
    ends: set[str] = set()
    for field in ("revenue", "net_income", "ocf"):
        for tag in DURATION_TAGS[field]:
            ends |= set(_annual_points(facts, tag, "USD", True))
    if not ends:
        return pd.DataFrame()

    rows = []
    for end in sorted(ends):
        row: dict = {"period_end": end, "fiscal_year": int(end[:4]), "currency": "USD"}
        for field, tags in DURATION_TAGS.items():
            row[field] = _first_available(cache, facts, tags, UNIT_FOR.get(field, "USD"), True, end)
        for field, tags in INSTANT_TAGS.items():
            row[field] = _first_available(cache, facts, tags, "USD", False, end)

        long_term = _first_available(cache, facts, DEBT_PARTS[0], "USD", False, end)
        if long_term is None:
            parts = [_first_available(cache, facts, t, "USD", False, end) for t in DEBT_SPLIT]
            long_term = sum(p for p in parts if p is not None) if any(p is not None for p in parts) else None
        short_term = _first_available(cache, facts, DEBT_PARTS[1], "USD", False, end)
        row["total_debt"] = (
            None if long_term is None and short_term is None else (long_term or 0.0) + (short_term or 0.0)
        )

        def sum_parts(groups):
            vals = [_first_available(cache, facts, g, "USD", True, end) for g in groups]
            vals = [abs(v) for v in vals if v is not None]
            return sum(vals) if vals else None
        row["debt_repaid"] = sum_parts(REPAYMENT_TAGS)
        row["debt_raised"] = sum_parts(BORROWING_TAGS)
        net_st = _first_available(cache, facts, NET_SHORT_TERM_TAG, "USD", True, end)
        if net_st is not None:
            key = "debt_raised" if net_st > 0 else "debt_repaid"
            row[key] = (row[key] or 0.0) + abs(net_st)
        other = sum_parts(OTHER_FIN_OUT_TAGS)
        row["fin_outflows"] = (None if row["debt_repaid"] is None and other is None
                               else (row["debt_repaid"] or 0.0) + (other or 0.0))

        if row["gross_profit"] is None and row["revenue"] is not None and row["cogs"] is not None:
            row["gross_profit"] = row["revenue"] - row["cogs"]
        for pos in ("interest_expense", "capex", "dividends_paid"):
            if row[pos] is not None:
                row[pos] = abs(row[pos])
        # Some filers (e.g. homebuilders) do not tag operating income: rebuild it from pre-tax income.
        if row["ebit"] is None and row["pretax_income"] is not None:
            row["ebit"] = row["pretax_income"] + (row["interest_expense"] or 0.0)
        if row["total_liabilities"] is None and row["total_assets"] is not None and row["equity"] is not None:
            row["total_liabilities"] = row["total_assets"] - row["equity"]
        rows.append(row)

    df = pd.DataFrame(rows)
    # Several period ends in one calendar year (fiscal year change): keep the latest.
    df = df.sort_values("period_end").drop_duplicates("fiscal_year", keep="last")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- last twelve months

def _all_points(facts: dict, tag: str, unit: str, duration: bool) -> dict:
    """Facts of one tag from any form (10-K and 10-Q). Durations keyed (start, end), instants keyed end;
    the latest filing wins."""
    node = facts.get("us-gaap", {}).get(tag) or facts.get("ifrs-full", {}).get(tag)
    if not node:
        return {}
    points: dict = {}
    for f in node.get("units", {}).get(unit, []):
        if duration != ("start" in f):
            continue
        key = (f["start"], f["end"]) if duration else f["end"]
        filed = f.get("filed", "")
        if key not in points or filed > points[key][0]:
            points[key] = (filed, float(f["val"]))
    return {k: v for k, (_, v) in points.items()}


def _near(a: str, b: str, days: int = 7) -> bool:
    return abs(_days(a, b)) <= days


def _shift_year(d: str) -> str:
    x = date.fromisoformat(d)
    try:
        return x.replace(year=x.year - 1).isoformat()
    except ValueError:  # 29 February
        return x.replace(year=x.year - 1, day=28).isoformat()


def _ytd(points: dict, start_after: str, end: str) -> float | None:
    """Value of the duration that starts just after `start_after` and ends at `end` (both within a week)."""
    for (s, e), v in points.items():
        if _near(e, end, 8) and 1 <= _days(start_after, s) <= 8:
            return v
    return None


def _fy(points: dict, end: str) -> float | None:
    for (s, e), v in points.items():
        if e == end and 330 <= _days(s, e) <= 400:
            return v
    return None


def parse_ltm(facts_json: dict, annual: pd.DataFrame) -> dict | None:
    """Last twelve months = last annual + year-to-date - same period a year earlier, each from the same tag;
    balance sheet items at the latest quarter end. None when no quarter is newer than the last annual report."""
    if annual is None or annual.empty:
        return None
    facts = facts_json.get("facts", {})
    ends = sorted(str(e) for e in annual["period_end"].dropna())
    fy_end = ends[-1]
    # 52/53-week years move the year end by a few days, so use the real previous year end when there is one.
    prior_fy_end = ends[-2] if len(ends) > 1 and 350 <= _days(ends[-2], fy_end) <= 380 else _shift_year(fy_end)
    cache: dict = {}

    def pts(tag, unit, duration):
        key = (tag, unit, duration)
        if key not in cache:
            cache[key] = _all_points(facts, tag, unit, duration)
        return cache[key]

    # Latest quarter end: a year-to-date duration of an anchor field that starts right after the fiscal year end.
    q_end = None
    for field in ("revenue", "net_income", "ocf"):
        for tag in DURATION_TAGS[field]:
            for (s, e) in pts(tag, "USD", True):
                if 1 <= _days(fy_end, s) <= 8 and 80 <= _days(s, e) <= 300 and (q_end is None or e > q_end):
                    q_end = e
    if q_end is None:
        return None
    prior_q_end = _shift_year(q_end)

    def dur(tags, unit="USD"):
        for tag in tags:
            p = pts(tag, unit, True)
            fy, cur = _fy(p, fy_end), _ytd(p, fy_end, q_end)
            prev = _ytd(p, prior_fy_end, prior_q_end)
            if fy is not None and cur is not None and prev is not None:
                return fy + cur - prev
        return None

    def inst(tags):
        for tag in tags:
            v = pts(tag, "USD", False).get(q_end)
            if v is not None:
                return v
        return None

    row: dict = {"period_end": q_end, "annual_end": fy_end, "currency": "USD"}
    for field, tags in DURATION_TAGS.items():
        if field not in ("shares_diluted", "eps_diluted"):
            row[field] = dur(tags)
    for field, tags in INSTANT_TAGS.items():
        row[field] = inst(tags)
    long_term = inst(DEBT_PARTS[0])
    if long_term is None:
        parts = [inst(t) for t in DEBT_SPLIT]
        long_term = sum(p for p in parts if p is not None) if any(p is not None for p in parts) else None
    short_term = inst(DEBT_PARTS[1])
    row["total_debt"] = None if long_term is None and short_term is None else (long_term or 0.0) + (short_term or 0.0)

    def sum_parts(groups):
        vals = [dur(g) for g in groups]
        vals = [abs(v) for v in vals if v is not None]
        return sum(vals) if vals else None
    row["debt_repaid"] = sum_parts(REPAYMENT_TAGS)
    row["debt_raised"] = sum_parts(BORROWING_TAGS)
    net_st = dur(NET_SHORT_TERM_TAG)
    if net_st is not None:
        key = "debt_raised" if net_st > 0 else "debt_repaid"
        row[key] = (row[key] or 0.0) + abs(net_st)
    other = sum_parts(OTHER_FIN_OUT_TAGS)
    row["fin_outflows"] = (None if row["debt_repaid"] is None and other is None
                           else (row["debt_repaid"] or 0.0) + (other or 0.0))
    if row["gross_profit"] is None and row["revenue"] is not None and row["cogs"] is not None:
        row["gross_profit"] = row["revenue"] - row["cogs"]
    for pos in ("interest_expense", "capex", "dividends_paid"):
        if row[pos] is not None:
            row[pos] = abs(row[pos])
    if row["ebit"] is None and row["pretax_income"] is not None:
        row["ebit"] = row["pretax_income"] + (row["interest_expense"] or 0.0)
    if row["total_liabilities"] is None and row["total_assets"] is not None and row["equity"] is not None:
        row["total_liabilities"] = row["total_assets"] - row["equity"]
    return row


# ---------------------------------------------------------------- ingestion

def ingest(conn, client: SecClient, limit: int | None = None, tickers: Iterable[str] | None = None,
           bulk_zip: Path | None = None) -> int:
    """Load US companies into the database. Returns the number of companies stored."""
    universe = client.tickers()
    universe = universe[universe["exchange"].isin(["NYSE", "Nasdaq", "NYSE American", "CBOE", "OTC"])]
    if tickers:
        wanted = {t.upper() for t in tickers}
        universe = universe[universe["ticker"].str.upper().isin(wanted)]
    if limit:
        universe = universe.head(limit)
    by_cik = {int(r.cik): r for r in universe.itertuples()}

    if bulk_zip:
        source = ((int(fj.get("cik", 0)), fj) for fj in iter_bulk_facts(bulk_zip))
    else:
        source = ((cik, None) for cik in by_cik)

    stored = 0
    for cik, facts_json in source:
        meta = by_cik.get(cik)
        if meta is None:
            continue
        try:
            sic = client.sic(cik)
            facts_json = facts_json or client.companyfacts(cik)
            df = parse_companyfacts(facts_json)
        except requests.HTTPError as exc:
            log.warning("SEC %s (%s): %s", meta.ticker, cik, exc)
            continue
        cid = f"US:{cik}"
        db.upsert_company(conn, company_id=cid, market="US", name=meta.name, ticker=meta.ticker,
                          sic=sic, is_financial=int(is_financial_sic(sic)))
        db.replace_fundamentals(conn, cid, df)
        try:
            db.replace_ltm(conn, cid, parse_ltm(facts_json, df))
        except Exception as exc:  # the twelve-month figures are a bonus; never lose the company over them
            log.warning("SEC LTM %s: %s", meta.ticker, exc)
            db.replace_ltm(conn, cid, None)
        stored += 1
        if stored % 100 == 0:
            conn.commit()
            log.info("SEC: %d companies stored", stored)
    conn.commit()
    return stored
