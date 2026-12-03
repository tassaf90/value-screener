"""Write the full ranking to CSV and the top ideas to a short Markdown report."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from . import config


def _pct(x):
    return "" if pd.isna(x) else f"{x:.0%}"


def _num(x, fmt="{:.0f}"):
    if pd.isna(x):
        return ""
    return "n/m" if x >= 99 else fmt.format(x)


def write(df: pd.DataFrame, out_dir: Path, top_n: int = config.TOP_N, market: str | None = None) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()
    csv_path = out_dir / f"ranking_{stamp}.csv"
    df.to_csv(csv_path, index=False)

    view = df[df["eligible"]]
    if market:
        view = view[view["market"] == market]
    top = view.head(top_n)
    lines = [
        f"# Value screen, {stamp}",
        "",
        f"{len(view)} companies passed the data and liquidity checks"
        f" ({len(df) - int(df['eligible'].sum())} skipped). Scores run 0 to 100.",
        "",
        "| # | Ticker | Company | Mkt | Total | Quality | Price | Safety | Capital | Pabrai "
        "| ROIC avg | P/E | PEG | FCF/EV | FCFE yield | EBIT/EV | DCF discount | Off 52w high | Flags |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(top.itertuples(), 1):
        lines.append(
            f"| {i} | {r.ticker} | {str(r.name)[:32]} | {r.market} | {_num(r.total)} | {_num(r.score_quality)} "
            f"| {_num(r.score_price)} | {_num(r.score_safety)} | {_num(r.score_capital)} | {_num(r.score_pabrai)} "
            f"| {_pct(r.roic_avg)} | {_num(getattr(r, 'pe', None), '{:.1f}')} | {_num(getattr(r, 'peg', None), '{:.2f}')} "
            f"| {_pct(getattr(r, 'fcf_yield', None))} | {_pct(getattr(r, 'fcfe_yield', None))} | {_pct(getattr(r, 'earnings_yield', None))} "
            f"| {_pct(getattr(r, 'dcf_discount', None))} | {_pct(getattr(r, 'drawdown_52w', None))} | {r.flags} |"
        )
    review = df[df.get("review", False) == True] if "review" in df else df.iloc[0:0]  # noqa: E712
    if market:
        review = review[review["market"] == market]
    review = review.sort_values("total", ascending=False).head(top_n)
    if len(review):
        lines += ["", "## Flagged for a data check (not in the ranking above)", "",
                  "Scores look strong, but some values are implausible and may be data errors. Check the filings first.", "",
                  "| # | Ticker | Company | Mkt | Total | Flags |", "|---|---|---|---|---|---|"]
        for i, r in enumerate(review.itertuples(), 1):
            lines.append(f"| {i} | {r.ticker} | {str(r.name)[:32]} | {r.market} | {_num(r.total)} | {r.flags} |")
    lines += ["", "This is a screen, not advice. Read the filings before acting on any name."]
    md_path = out_dir / f"top_{stamp}.md"
    md_path.write_text("\n".join(lines) + "\n")
    return csv_path, md_path
