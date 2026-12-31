"""Compare the ranking built on full-year figures with one built on last-twelve-months figures."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import dashboard, scoring

CHANGED = ["earnings_yield", "pe", "pb", "net_debt_ebitda", "interest_coverage", "debt_payback_years", "dcf_discount",
           "pe_vs_history", "peg"]


def _market_ranks(df: pd.DataFrame, mk: str) -> pd.DataFrame:
    d = df[(df["market"] == mk) & df["eligible"] & df["total"].notna()].sort_values("total", ascending=False).copy()
    d["mrank"] = range(1, len(d) + 1)
    return d.set_index("company_id")


def run(conn, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    old = scoring.build_ranking(conn, use_ltm=False)
    new = scoring.build_ranking(conn, use_ltm=True)
    res: dict = {}
    lines = ["# Full-year figures vs last twelve months", ""]
    for mk in ("US", "BR"):
        a, b = _market_ranks(old, mk), _market_ranks(new, mk)
        nb = new[new["market"] == mk]
        with_ltm = nb["ltm_end"].notna().sum() if "ltm_end" in nb else 0
        ends = nb["ltm_end"].value_counts().head(6).to_dict() if "ltm_end" in nb else {}
        both = a.index.intersection(b.index)
        moves = (a.loc[both, "mrank"] - b.loc[both, "mrank"])
        score_diff = (b.loc[both, "total"] - a.loc[both, "total"])
        top_a, top_b = list(a.index[:20]), list(b.index[:20])
        rows = []
        for cid in dict.fromkeys(top_b + top_a):
            ra = a.loc[cid] if cid in a.index else None
            rb = b.loc[cid] if cid in b.index else None
            src = rb if rb is not None else ra
            rows.append({
                "ticker": src["ticker"], "name": src["name"],
                "rank_full_year": None if ra is None else int(ra["mrank"]), "rank_ltm": None if rb is None else int(rb["mrank"]),
                "score_full_year": None if ra is None else round(float(ra["total"]), 1),
                "score_ltm": None if rb is None else round(float(rb["total"]), 1),
                "ltm_end": None if rb is None else rb.get("ltm_end"), "annual_end": src.get("annual_end"),
                "metrics": {k: {"full_year": None if ra is None else _r(ra.get(k)), "ltm": None if rb is None else _r(rb.get(k))}
                            for k in CHANGED},
            })
        res[mk] = {
            "companies": int(len(nb)), "with_newer_quarter": int(with_ltm), "ltm_end_dates": {str(k): int(v) for k, v in ends.items()},
            "ranked_full_year": int(len(a)), "ranked_ltm": int(len(b)),
            "top20_kept": len(set(top_a) & set(top_b)),
            "entered_top20": [b.loc[c, "ticker"] for c in top_b if c not in top_a],
            "left_top20": [a.loc[c, "ticker"] for c in top_a if c not in top_b],
            "median_abs_rank_move": float(moves.abs().median()) if len(moves) else None,
            "median_abs_score_change": round(float(score_diff.abs().median()), 2) if len(score_diff) else None,
            "rank_correlation": round(float(a.loc[both, "mrank"].corr(b.loc[both, "mrank"])), 3) if len(both) > 2 else None,
            "biggest_risers": _movers(a, b, moves.sort_values(ascending=False).head(10)),
            "biggest_fallers": _movers(a, b, moves.sort_values().head(10)),
            "top": rows,
        }
        r = res[mk]
        lines += [f"## {mk}", f"{r['with_newer_quarter']} of {r['companies']} companies have a quarter newer than their annual report.",
                  f"Top 20 kept: {r['top20_kept']}. Entered: {', '.join(r['entered_top20']) or 'none'}. Left: {', '.join(r['left_top20']) or 'none'}.",
                  f"Median rank move {r['median_abs_rank_move']}, median score change {r['median_abs_score_change']}, rank correlation {r['rank_correlation']}.", "",
                  "| Company | Rank full year | Rank LTM | Score full year | Score LTM | LTM to |", "|---|---|---|---|---|---|"]
        lines += [f"| {x['ticker']} | {x['rank_full_year']} | {x['rank_ltm']} | {x['score_full_year']} | {x['score_ltm']} | {x['ltm_end'] or '-'} |" for x in rows]
        lines.append("")
    (out / "ltm_compare.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "ltm_compare.md").write_text("\n".join(lines))
    dashboard.export(conn, new, out / "dashboard_ltm.json")
    return out / "ltm_compare.md"


def _r(v):
    try:
        f = float(v)
        return None if f != f else round(f, 4)
    except (TypeError, ValueError):
        return None


def _movers(a, b, s):
    return [{"ticker": b.loc[c, "ticker"], "rank_full_year": int(a.loc[c, "mrank"]), "rank_ltm": int(b.loc[c, "mrank"]),
             "ltm_end": b.loc[c].get("ltm_end")} for c in s.index]
