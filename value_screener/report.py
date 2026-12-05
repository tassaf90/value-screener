"""Write the full ranking to CSV and the top ideas to a short Markdown report."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from . import config


def _pct(x):
    return "" if pd.isna(x) else f"{x:.0%}"


def _score(x):
    return "" if pd.isna(x) else f"{x:.0f}"


def _num(x, fmt="{:.0f}"):
    if pd.isna(x):
        return ""
    return "n/m" if x >= 99 else fmt.format(x)


def write(df: pd.DataFrame, out_dir: Path, top_n: int = config.TOP_N, market: str | None = None) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()
    csv_path = out_dir / f"ranking_{stamp}.csv"
    df.to_csv(csv_path, index=False)

    markets = [market] if market else [m for m in ("US", "BR") if (df["market"] == m).any()]
    names = {"US": "US", "BR": "Brazil"}
    lines = [f"# Value screen, {stamp}", "",
             f"{int(df['eligible'].sum())} companies passed the data and liquidity checks"
             f" ({len(df) - int(df['eligible'].sum())} skipped). Scores run 0 to 100. Each market is ranked on its own."]
    for mk in markets:
        view = df[df["eligible"] & (df["market"] == mk)]
        top = view.head(top_n)
        lines += [
            "", f"## {names.get(mk, mk)}: top {top_n} of {len(view)}", "",
            "| # | Ticker | Company | Total | Quality | Price | Safety | Capital | Pabrai "
            "| ROIC avg | P/E | PEG | FCF/EV | FCFE yield | EBIT/EV | DCF discount | Off 52w high | Flags |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for i, r in enumerate(top.itertuples(), 1):
            lines.append(
                f"| {i} | {r.ticker} | {str(r.name)[:32]} | {_score(r.total)} | {_score(r.score_quality)} "
                f"| {_score(r.score_price)} | {_score(r.score_safety)} | {_score(r.score_capital)} | {_score(r.score_pabrai)} "
                f"| {_pct(r.roic_avg)} | {_num(getattr(r, 'pe', None), '{:.1f}')} | {_num(getattr(r, 'peg', None), '{:.2f}')} "
                f"| {_pct(getattr(r, 'fcf_yield', None))} | {_pct(getattr(r, 'fcfe_yield', None))} | {_pct(getattr(r, 'earnings_yield', None))} "
                f"| {_pct(getattr(r, 'dcf_discount', None))} | {_pct(getattr(r, 'drawdown_52w', None))} | {r.flags} |"
            )
        review = df[(df["review"] == True) & (df["market"] == mk)] if "review" in df else df.iloc[0:0]  # noqa: E712
        review = review.sort_values("total", ascending=False).head(top_n)
        if len(review):
            lines += ["", f"### {names.get(mk, mk)}: flagged for a data check (not in the ranking above)", "",
                      "Scores look strong, but some values are implausible and may be data errors. Check the filings first.", "",
                      "| # | Ticker | Company | Total | Flags |", "|---|---|---|---|---|"]
            for i, r in enumerate(review.itertuples(), 1):
                lines.append(f"| {i} | {r.ticker} | {str(r.name)[:32]} | {_score(r.total)} | {r.flags} |")
    lines += ["", "This is a screen, not advice. Read the filings before acting on any name."]
    md_path = out_dir / f"top_{stamp}.md"
    md_path.write_text("\n".join(lines) + "\n")
    return csv_path, md_path
