"""All tunable settings: thresholds, weights and data locations.

Each metric scores 0 to 100 on a straight line between `zero` (0 points)
and `full` (100 points). `zero` may be above `full` when lower is better.
"""
from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("VS_DATA_DIR", "data"))
DB_PATH = DATA_DIR / "screener.db"

# The SEC requires a contact in the User-Agent of every request.
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "")
SEC_MAX_RPS = 8  # SEC limit is 10 per second; stay under it.

# Minimal liquidity floor (no market cap filter, by design).
MIN_AVG_DAILY_VOLUME_USD = 50_000
MIN_AVG_DAILY_VOLUME_BRL = 250_000

MIN_YEARS_HISTORY = 5
MIN_METRIC_COVERAGE = 0.6
TOP_N = 20

# Discount rates for the DCF.
US_DISCOUNT_RATE = 0.10
BR_EQUITY_PREMIUM = 0.05  # added on top of the current Selic
BR_FALLBACK_SELIC = 0.15
DCF_YEARS = 10
DCF_MAX_GROWTH = 0.06
DCF_TERMINAL_GROWTH = 0.025

STATE_CONTROLLED_PENALTY = 10.0

STAGE_WEIGHTS = {  # set after the 2015-2025 rolling backtest (Brazil): cheapness predicted returns best
    "quality": 0.25,
    "price": 0.40,
    "safety": 0.15,
    "capital": 0.10,
    "pabrai": 0.10,
}

# metric name -> (stage, zero, full)
THRESHOLDS: dict[str, tuple[str, float, float]] = {
    # Business quality
    "roic_avg": ("quality", 0.05, 0.20),
    "roic_hit_rate": ("quality", 0.30, 1.00),
    "roe_avg": ("quality", 0.05, 0.20),
    "gross_margin_std": ("quality", 0.10, 0.02),
    "fcf_positive_rate": ("quality", 0.50, 1.00),
    "fcf_conversion": ("quality", 0.40, 1.00),
    "revenue_cagr": ("quality", 0.00, 0.10),
    "eps_cagr": ("quality", 0.00, 0.12),
    # Financial safety
    "net_debt_ebitda": ("safety", 4.0, 0.0),
    "debt_payback_years": ("safety", 8.0, 3.0),
    "interest_coverage": ("safety", 2.0, 10.0),
    "piotroski": ("safety", 3.0, 8.0),
    "altman_z": ("safety", 1.8, 3.0),
    # Capital allocation
    "share_change": ("capital", 0.03, -0.02),
    "capex_to_ocf": ("capital", 0.80, 0.30),
    # Price and margin of safety
    "earnings_yield": ("price", 0.03, 0.10),
    "fcf_yield": ("price", 0.02, 0.08),        # FCF / (market cap + net debt)
    "fcfe_yield": ("price", 0.00, 0.08),       # (FCF - financing outflows) / market cap
    "dcf_discount": ("price", 0.00, 0.40),
    "pe_vs_history": ("price", 0.20, -0.30),
    "pe": ("price", 25.0, 10.0),            # price / last year's earnings
    "peg": ("price", 2.0, 0.8),             # P/E / EPS growth in % (real growth in Brazil)
    "dividend_yield": ("price", 0.02, 0.08),  # Brazil only
    # Pabrai: cheap after bad news
    "drawdown_52w": ("pabrai", 0.10, 0.40),
}

BRAZIL_ONLY_METRICS = {"dividend_yield"}
# Shown on the company page but not scored. Altman Z: no link to next-year returns in the 2013-2025 backtests
# (US -0.05, Brazil +0.01) and it penalises capital-heavy firms (oil, utilities) whatever their debt.
INFO_ONLY_METRICS = {"altman_z"}
PABRAI_MIN_QUALITY = 60.0
