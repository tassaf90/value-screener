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

STAGE_WEIGHTS = {  # set after the 2015-2025 rolling backtest (Brazil): cheapness predicted returns best.
    # The Pabrai stage (reward for a drop from the 52-week high) was removed in December 2026: it predicted worse
    # 1-, 3- and 5-year returns in both markets. Its 10% was spread pro rata over the other four stages.
    "quality": 0.28,
    "price": 0.44,
    "safety": 0.17,
    "capital": 0.11,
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
    "pb": ("price", 3.0, 1.0),              # price / book equity; shown for information only
    # Shown for information only (see INFO_ONLY_METRICS)
    "drawdown_52w": ("price", 0.10, 0.40),
}

BRAZIL_ONLY_METRICS = {"dividend_yield"}
# Shown on the company page but not scored. Backtests 2013-2025 (US) and 2015-2025 (Brazil), rank correlation with
# the 1-, 3- and 5-year forward total return:
# - altman_z: no link to returns (negative over 5 years) and it penalises capital-heavy firms whatever their debt.
# - drawdown_52w: a bigger drop from the 52-week high came before worse returns at every horizon in both markets.
# - revenue_cagr (10-year revenue growth) and peg: about zero at every horizon in both markets.
# - pb (price-to-book): kept out of the score by choice (Dec 2026 backtest: helped Brazil's top picks, hurt the US).
INFO_ONLY_METRICS = {"altman_z", "drawdown_52w", "revenue_cagr", "peg", "pb"}

# B3 tickers for companies whose CVM filing (FCA) gives no usable trading code (they file their CVM code or zeros).
# Keyed by CVM code.
BR_TICKER_OVERRIDES = {
    "4030": "CSNA3",    # Cia Siderurgica Nacional
    "25585": "CMIN3",   # CSN Mineracao
    "22616": "BPAC11",  # Banco BTG Pactual (units)
}

# Use last-twelve-months income/cash flow and the latest quarterly balance sheet for current-level metrics.
# Turned on 2026-12-31 after reviewing the comparison (`compare-ltm` still compares both).
USE_LTM = True
