# Value screener

Ranks US and Brazilian stocks by how well they fit the value investing framework of
Warren Buffett, Charlie Munger and Mohnish Pabrai. It uses free official data only:
SEC EDGAR for US companies, CVM open data for Brazilian companies, Yahoo Finance for
prices and the Central Bank (BCB) for the Selic rate and IPCA.

Every company gets a 0 to 100 score in four stages, then a weighted total:

| Stage | Weight | What it checks |
| --- | --- | --- |
| Business quality | 28% | ROIC, ROE, margin stability, free cash flow, EPS growth |
| Price | 44% | EBIT/EV, FCF and FCFE yield, P/E, discount to a conservative DCF, P/E vs history (and dividend yield in Brazil) |
| Financial safety | 17% | Net debt/EBITDA, debt payback, interest coverage, Piotroski |
| Capital allocation | 11% | Share count trend, capex intensity |

Shown for information only, not scored, because they did not predict 1-, 3- or 5-year returns in the backtests:
Altman Z, 10-year revenue growth, PEG and the drop from the 52-week high (the former Pabrai stage, removed in December 2026).
Current-level metrics (EBIT/EV, P/E, P/B, net debt/EBITDA, interest coverage, DCF net debt) use the last twelve months
of income and cash flow (annual + year to date - prior year to date, from 10-Q / ITR filings) and the latest quarterly
balance sheet. Averages, growth rates, FCF yields and Piotroski use full fiscal years. Each company page shows both dates.
Price-to-book is also shown in the Price section for information only (negative book equity shows as n/m).

There is no market cap filter. Only a small liquidity floor removes stocks you cannot buy.
Banks, insurers and REITs are flagged and left out of the ranking for now.
Companies with implausible values (likely data errors) are listed in a separate "Flagged for a data check" section instead of the main ranking.
All thresholds and weights live in `value_screener/config.py`. The weights were set from a 2015-2025 rolling backtest (see the `backtest` branch).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your@email.com"   # the SEC requires a contact
```

## Run

```bash
# Quick test on a few names first
python -m value_screener ingest-sec --tickers AAPL KO MSFT
python -m value_screener ingest-cvm --first-year 2015
python -m value_screener prices
python -m value_screener rank --top 20

# Full run (US alone takes about 30 minutes at the SEC rate limit)
python -m value_screener all
```

`rank` writes `output/ranking_<date>.csv` (every company, every metric) and
`output/top_<date>.md` (the top ideas). Use `--market BR` or `--market US` for one market.
For the whole US universe, `ingest-sec --bulk` downloads the nightly `companyfacts.zip`
(about 1 GB) instead of one request per company.

## Run it on GitHub (no computer needed)

The workflow in `.github/workflows/screen.yml` runs the screen on GitHub's servers.

1. Add the SEC contact once: in the repo go to **Settings → Secrets and variables → Actions →
   New repository secret**. Name it `SEC_USER_AGENT`, and set the value to your name and email,
   for example `Jane Doe jane@example.com`.
2. Go to **Actions → Run value screen → Run workflow**. Pick `quick` for a test on a few names
   or `full` for every company.
3. When it finishes, the top 20 tables (combined, Brazil, US) are on the run's summary page,
   and the full CSV and database are under **Artifacts**.

It also runs a full screen every Monday at about 05:30 Brasília time, which keeps the download cache warm.
Downloads are cached between runs: SEC company files for up to 80 days, CVM yearly files, and daily prices
(each run fetches only the days since the last one, in batches of 100 tickers). A full run can also be started
by pushing to the `run-full` branch; a quick run by pushing to `run-quick`.

## Layout

```
value_screener/
  config.py        thresholds, weights, rates
  db.py            SQLite schema (data/screener.db)
  sources/sec.py   EDGAR companyfacts -> yearly rows
  sources/cvm.py   CVM DFP zips, register and FCA tickers -> yearly rows; ITR zips -> last twelve months
  sources/market.py  Yahoo prices, BCB Selic and IPCA
  metrics.py       all metrics
  scoring.py       0-100 scores, weights, ranking
  report.py        CSV and Markdown output
tests/             offline tests with synthetic filings
```

## Known limits

- Free XBRL data is messy. Some companies tag items differently, so a few metrics may be
  missing. The `coverage` column shows how much of the checklist each company had data for.
- P/E history uses year-end prices and today's share count, so buybacks are ignored there.
- Brazilian share counts come from the DFP capital composition file. Prices for companies with
  ON and PN classes use the ON ticker.
- This is a screen, not advice.
