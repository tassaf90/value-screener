"""Metric computation from yearly fundamentals plus a market snapshot.

Every function returns None when the data is not there, so the scorer can
skip the metric instead of counting it as a failure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

WINDOW = 10  # years of history used


@dataclass
class Context:
    market: str                      # 'US' or 'BR'
    price: float | None = None
    shares_outstanding: float | None = None
    high_52w: float | None = None
    dividend_yield: float | None = None
    discount_rate: float = config.US_DISCOUNT_RATE
    inflation: dict[int, float] = field(default_factory=dict)   # year -> rate (Brazil)
    yearly_close: dict[int, float] = field(default_factory=dict)


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _div(a, b):
    if not _ok(a) or not _ok(b) or b == 0:
        return None
    return a / b


def _mean(values) -> float | None:
    vals = [v for v in values if _ok(v)]
    return float(np.mean(vals)) if vals else None


def _cagr(first, last, years) -> float | None:
    if not _ok(first) or not _ok(last) or first <= 0 or last <= 0 or years <= 0:
        return None
    return (last / first) ** (1 / years) - 1


def _tax_rate(row) -> float:
    rate = _div(row.get("income_tax"), row.get("pretax_income"))
    if rate is None or not 0 <= rate <= 0.45:
        return 0.25
    return rate


def roic_series(df: pd.DataFrame) -> list[float | None]:
    out = []
    for _, r in df.iterrows():
        ic = None
        if _ok(r.get("equity")):
            ic = r["equity"] + (r["total_debt"] if _ok(r.get("total_debt")) else 0) - (r["cash"] if _ok(r.get("cash")) else 0)
        if not _ok(r.get("ebit")) or ic is None or ic <= 0:
            out.append(None)
            continue
        out.append(r["ebit"] * (1 - _tax_rate(r)) / ic)
    return out


def _fcf(r) -> float | None:
    if not _ok(r.get("ocf")):
        return None
    return r["ocf"] - (r["capex"] if _ok(r.get("capex")) else 0.0)


def piotroski(cur, prev) -> float | None:
    """Piotroski F-score (0-9) from the last two fiscal years."""
    if cur is None or prev is None:
        return None
    checks = []

    def add(cond):
        if cond is not None:
            checks.append(bool(cond))

    roa_c, roa_p = _div(cur.get("net_income"), cur.get("total_assets")), _div(prev.get("net_income"), prev.get("total_assets"))
    add(None if roa_c is None else roa_c > 0)
    add(None if not _ok(cur.get("ocf")) else cur["ocf"] > 0)
    add(None if roa_c is None or roa_p is None else roa_c > roa_p)
    add(None if not (_ok(cur.get("ocf")) and _ok(cur.get("net_income"))) else cur["ocf"] > cur["net_income"])
    lev_c, lev_p = _div(cur.get("total_debt"), cur.get("total_assets")), _div(prev.get("total_debt"), prev.get("total_assets"))
    add(None if lev_c is None or lev_p is None else lev_c <= lev_p)
    cr_c, cr_p = _div(cur.get("current_assets"), cur.get("current_liabilities")), _div(prev.get("current_assets"), prev.get("current_liabilities"))
    add(None if cr_c is None or cr_p is None else cr_c > cr_p)
    sh_c, sh_p = cur.get("shares_diluted"), prev.get("shares_diluted")
    add(None if not (_ok(sh_c) and _ok(sh_p)) else sh_c <= sh_p * 1.005)
    gm_c, gm_p = _div(cur.get("gross_profit"), cur.get("revenue")), _div(prev.get("gross_profit"), prev.get("revenue"))
    add(None if gm_c is None or gm_p is None else gm_c > gm_p)
    at_c, at_p = _div(cur.get("revenue"), cur.get("total_assets")), _div(prev.get("revenue"), prev.get("total_assets"))
    add(None if at_c is None or at_p is None else at_c > at_p)
    if len(checks) < 6:
        return None
    return sum(checks) * 9 / len(checks)  # scale to 0-9 when a few checks are missing


def altman_z(r, market_cap) -> float | None:
    ta, tl = r.get("total_assets"), r.get("total_liabilities")
    if not _ok(ta) or ta <= 0 or not _ok(tl) or tl <= 0 or not _ok(market_cap):
        return None
    parts = [
        (1.2, _div((r.get("current_assets") or 0) - (r.get("current_liabilities") or 0), ta)),
        (1.4, _div(r.get("retained_earnings"), ta)),
        (3.3, _div(r.get("ebit"), ta)),
        (0.6, market_cap / tl),
        (1.0, _div(r.get("revenue"), ta)),
    ]
    if any(v is None for _, v in parts):
        return None
    return sum(w * v for w, v in parts)


def dcf_equity_value(base_fcf, growth, rate, net_debt) -> float | None:
    if not _ok(base_fcf) or base_fcf <= 0 or rate <= config.DCF_TERMINAL_GROWTH:
        return None
    value, cf = 0.0, base_fcf
    for t in range(1, config.DCF_YEARS + 1):
        cf *= 1 + growth
        value += cf / (1 + rate) ** t
    terminal = cf * (1 + config.DCF_TERMINAL_GROWTH) / (rate - config.DCF_TERMINAL_GROWTH)
    value += terminal / (1 + rate) ** config.DCF_YEARS
    return value - (net_debt or 0.0)


def fcfe_year(r) -> float | None:
    """Standard free cash flow to equity: FCF minus interest paid outside OCF, leases and other
    financing outflows, plus net borrowing (new debt minus debt repaid)."""
    fcf = _fcf(r)
    if fcf is None:
        return None
    repaid = r.get("debt_repaid") if _ok(r.get("debt_repaid")) else 0.0
    raised = r.get("debt_raised") if _ok(r.get("debt_raised")) else 0.0
    outflows = r.get("fin_outflows") if _ok(r.get("fin_outflows")) else repaid
    other = max(0.0, outflows - repaid)
    return fcf - other + (raised - repaid)


LTM_FIELDS = ["revenue", "cogs", "gross_profit", "ebit", "interest_expense", "pretax_income", "income_tax",
              "net_income", "ocf", "capex", "depreciation", "dividends_paid", "debt_repaid", "debt_raised",
              "fin_outflows", "total_assets", "current_assets", "current_liabilities", "total_liabilities", "equity",
              "retained_earnings", "cash", "total_debt"]


def compute(df: pd.DataFrame, ctx: Context, ltm: dict | None = None) -> dict:
    """All metrics for one company. `df` = yearly fundamentals, any order.

    `ltm` (optional): last-twelve-months income and cash flow plus the latest balance sheet. When it is newer
    than the last annual report it replaces that year's figures in the current-level metrics (debt, coverage,
    price ratios). Averages, growth rates and year-on-year checks (Piotroski) stay on full fiscal years."""
    df = df.sort_values("fiscal_year").tail(WINDOW).reset_index(drop=True)
    m: dict = {"years": len(df)}
    if df.empty:
        return m
    rows = [r.to_dict() for _, r in df.iterrows()]
    last = rows[-1]
    prev = rows[-2] if len(rows) > 1 else None
    m["annual_end"] = str(last.get("period_end") or "") or None
    cur = dict(last)  # latest figures: the annual report, updated by the last twelve months when newer
    if ltm and str(ltm.get("period_end") or "") > str(last.get("period_end") or ""):
        for k in LTM_FIELDS:
            if _ok(ltm.get(k)):
                cur[k] = ltm[k]
        m["ltm_end"] = str(ltm["period_end"])
    years_span = int(df["fiscal_year"].iloc[-1] - df["fiscal_year"].iloc[0])

    # ---- Business quality
    roic = [x for x in roic_series(df) if _ok(x)]
    m["roic_avg"] = _mean(roic)
    m["roic_hit_rate"] = (sum(x > 0.10 for x in roic) / len(roic)) if len(roic) >= 3 else None
    roe = [_div(r.get("net_income"), r.get("equity")) for r in rows if _ok(r.get("equity")) and r["equity"] > 0]
    m["roe_avg"] = _mean(roe)
    gms = [_div(r.get("gross_profit"), r.get("revenue")) for r in rows]
    gms = [g for g in gms if g is not None]
    m["gross_margin_std"] = float(np.std(gms)) if len(gms) >= 3 else None
    fcfs = [_fcf(r) for r in rows]
    fcf_known = [f for f in fcfs if f is not None]
    m["fcf_positive_rate"] = (sum(f > 0 for f in fcf_known) / len(fcf_known)) if len(fcf_known) >= 3 else None
    ni_sum = sum(r["net_income"] for r in rows if _ok(r.get("net_income")) and _fcf(r) is not None)
    m["fcf_conversion"] = (min(sum(fcf_known) / ni_sum, 2.0) if ni_sum > 0 and fcf_known else None)

    inflation = _mean([ctx.inflation.get(int(y)) for y in df["fiscal_year"].iloc[1:]]) if ctx.market == "BR" else None

    def growth(col):
        s = df[col]
        if s.notna().sum() < 4 or years_span < 3:
            return None
        k = 2 if len(df) >= 6 else 1  # average the end points to dampen one-off years
        g = _cagr(s.iloc[:k].mean(), s.iloc[-k:].mean(), years_span - (k - 1))
        if g is not None and inflation is not None:
            g = (1 + g) / (1 + inflation) - 1
        return g

    m["revenue_cagr"] = growth("revenue")
    m["eps_cagr"] = growth("eps_diluted")

    # ---- Financial safety
    ebitda = (cur["ebit"] + (cur.get("depreciation") or 0)) if _ok(cur.get("ebit")) else None
    debt = cur.get("total_debt") if _ok(cur.get("total_debt")) else 0.0
    cash = cur.get("cash") if _ok(cur.get("cash")) else 0.0
    net_debt = debt - cash
    if net_debt <= 0:
        m["net_debt_ebitda"] = 0.0
    elif ebitda and ebitda > 0:
        m["net_debt_ebitda"] = net_debt / ebitda
    else:
        m["net_debt_ebitda"] = 99.0
    fcf3 = _mean(fcfs[-3:])
    if debt <= 0:
        m["debt_payback_years"] = 0.0
    elif fcf3 and fcf3 > 0:
        m["debt_payback_years"] = debt / fcf3
    else:
        m["debt_payback_years"] = 99.0
    interest = cur.get("interest_expense")
    if _ok(interest) and interest > 0 and _ok(cur.get("ebit")):
        m["interest_coverage"] = cur["ebit"] / interest
    elif debt <= 0 and _ok(cur.get("ebit")) and cur["ebit"] > 0:
        m["interest_coverage"] = 100.0
    else:
        m["interest_coverage"] = None
    m["piotroski"] = piotroski(last, prev)

    # ---- Capital allocation
    sh = df["shares_diluted"].dropna()
    sh5 = sh[df.loc[sh.index, "fiscal_year"] >= df["fiscal_year"].iloc[-1] - 5]
    if len(sh5) >= 3:
        span = int(df.loc[sh5.index[-1], "fiscal_year"] - df.loc[sh5.index[0], "fiscal_year"])
        m["share_change"] = _cagr(sh5.iloc[0], sh5.iloc[-1], span)
    else:
        m["share_change"] = None
    recent = rows[-5:]
    ocf5 = sum(r["ocf"] for r in recent if _ok(r.get("ocf")))
    capex5 = sum(r["capex"] for r in recent if _ok(r.get("capex")))
    m["capex_to_ocf"] = capex5 / ocf5 if ocf5 > 0 and any(_ok(r.get("capex")) for r in recent) else None

    # ---- Price
    shares = ctx.shares_outstanding or last.get("shares_diluted")
    mcap = ctx.price * shares if _ok(ctx.price) and _ok(shares) else None
    m["market_cap"] = mcap
    m["altman_z"] = altman_z(cur, mcap)
    if mcap:
        ev = mcap + net_debt
        ebit = cur.get("ebit")
        if _ok(ebit):
            m["earnings_yield"] = ebit / ev if ev > 0 else (1.0 if ebit > 0 else None)
        # FCF to the whole firm, against enterprise value (market cap + net debt)
        if fcf3 is not None:
            m["fcf_yield"] = fcf3 / ev if ev > 0 else (1.0 if fcf3 > 0 else None)
        fcfe = [fcfe_year(r) for r in rows[-3:]]
        fcfe3 = _mean(fcfe)
        m["fcfe_yield"] = fcfe3 / mcap if fcfe3 is not None else None
        base = _mean(fcfs[-5:])
        nominal_growth = growth("revenue") if ctx.market == "US" else None
        if ctx.market == "BR":  # use nominal growth against a nominal discount rate
            s = df["revenue"]
            nominal_growth = _cagr(s.iloc[0], s.iloc[-1], years_span) if s.notna().sum() >= 4 else None
        g = min(max(nominal_growth or 0.0, 0.0), config.DCF_MAX_GROWTH)
        equity_value = dcf_equity_value(base, g, ctx.discount_rate, net_debt)
        m["intrinsic_value"] = equity_value
        if base is not None:
            m["dcf_discount"] = (1 - mcap / equity_value) if equity_value and equity_value > 0 else -1.0
        # Price-to-book, shown for information only. Negative or zero book equity gets 99 ("n/m").
        eq = cur.get("equity")
        if _ok(eq):
            m["pb"] = mcap / eq if eq > 0 else 99.0
        # P/E now vs its own history. Past market caps are rebuilt from split-adjusted
        # year-end closes, so buybacks and issuance are ignored (good enough for a screen).
        ni = cur.get("net_income")
        if _ok(ni):
            # Loss-makers get a P/E of 99, which scores zero.
            m["pe"] = mcap / ni if ni > 0 else 99.0
            g_eps = m.get("eps_cagr")
            if g_eps is None:
                g_eps = growth("net_income")
            if ni > 0 and g_eps is not None:
                m["peg"] = m["pe"] / (g_eps * 100) if g_eps > 0 else 99.0
        if _ok(ni) and ni > 0 and ctx.yearly_close:
            pe_now = mcap / ni
            close_now = ctx.price
            past = []
            for r in rows[:-1]:
                c = ctx.yearly_close.get(int(r["fiscal_year"]))
                if c and _ok(r.get("net_income")) and r["net_income"] > 0:
                    past.append(mcap * c / close_now / r["net_income"])
            if len(past) >= 3:
                m["pe_vs_history"] = pe_now / float(np.median(past)) - 1
    m["dividend_yield"] = ctx.dividend_yield  # scored in Brazil only, shown for information in the US

    # ---- Pabrai
    if _ok(ctx.price) and _ok(ctx.high_52w) and ctx.high_52w > 0:
        m["drawdown_52w"] = max(0.0, 1 - ctx.price / ctx.high_52w)
    return m
