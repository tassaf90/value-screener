"""Command line entry point: `python -m value_screener <command>`."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from . import config, db, report, scoring


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="value_screener", description="Buffett / Munger / Pabrai style stock screen")
    p.add_argument("--db", type=Path, default=config.DB_PATH)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest-sec", help="download US fundamentals from SEC EDGAR")
    s.add_argument("--limit", type=int, help="only the first N companies (for a quick test)")
    s.add_argument("--tickers", nargs="*", help="only these tickers")
    s.add_argument("--bulk", action="store_true", help="use the nightly companyfacts.zip (about 1 GB)")

    c = sub.add_parser("ingest-cvm", help="download Brazilian fundamentals from CVM")
    c.add_argument("--first-year", type=int, default=2010)

    sub.add_parser("prices", help="fetch prices from Yahoo Finance and rates from the Central Bank")

    r = sub.add_parser("rank", help="compute metrics, score and write the report")
    r.add_argument("--out", type=Path, default=Path("output"))
    r.add_argument("--top", type=int, default=config.TOP_N)
    r.add_argument("--market", choices=["US", "BR"])
    r.add_argument("--dashboard", type=Path, help="also write the dashboard JSON here")
    r.add_argument("--previous", type=Path, help="last run's dashboard JSON, for 'what changed'")

    d = sub.add_parser("debug-cvm", help="dump raw CVM lines for some companies")
    d.add_argument("--year", type=int, default=2025)
    d.add_argument("cd_cvm", nargs="+")

    mq = sub.add_parser("merge-qual", help="add research/qualitative.json to a dashboard data file")
    mq.add_argument("file", type=Path)
    ds = sub.add_parser("debug-sec", help="list the XBRL tags a US filer reports, with their latest annual value")
    ds.add_argument("ciks", nargs="+", type=int)
    cl = sub.add_parser("compare-ltm", help="rank with full-year figures and with last-twelve-months figures, and compare")
    cl.add_argument("--out", type=Path, default=Path("output/ltm_compare"))
    sub.add_parser("all", help="ingest-sec, ingest-cvm, prices and rank in one go")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose or args.cmd == "all" else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    if args.cmd == "debug-sec":
        from .sources import sec
        client = sec.SecClient()
        for cik in args.ciks:
            facts = client.companyfacts(cik).get("facts", {})
            print(f"=== SEC tags for CIK {cik}")
            for ns, tags in facts.items():
                for tag, body in sorted(tags.items()):
                    for unit, vals in body.get("units", {}).items():
                        annual = [v for v in vals if v.get("form", "").startswith("10-K") and v.get("fy")]
                        if annual:
                            last = max(annual, key=lambda v: v["end"])
                            print(f"{ns}:{tag} [{unit}] {last['end']} {last['val']}")
        return
    if args.cmd == "merge-qual":
        from . import dashboard
        print(f"Qualitative data added for {dashboard.merge_qualitative(args.file)} companies")
        return
    conn = db.connect(args.db)

    if args.cmd in ("ingest-sec", "all"):
        from .sources import sec
        client = sec.SecClient()
        zip_path = client.download_bulk() if getattr(args, "bulk", False) else None
        n = sec.ingest(conn, client, limit=getattr(args, "limit", None), tickers=getattr(args, "tickers", None),
                       bulk_zip=zip_path)
        print(f"SEC: stored {n} companies")
    if args.cmd in ("ingest-cvm", "all"):
        from .sources import cvm
        n = cvm.ingest(conn, cvm.CvmClient(), first_year=getattr(args, "first_year", 2010))
        print(f"CVM: stored {n} companies")
    if args.cmd in ("prices", "all"):
        from .sources import market
        rates = market.update_rates(conn)
        print(f"Selic {rates['selic']:.2%}" if "selic" in rates else "Selic unavailable, using the fallback rate")
        print(f"Prices: updated {market.update_prices(conn)} companies")
    if args.cmd == "debug-cvm":
        from . import debug
        debug.dump(args.year, args.cd_cvm, Path("output/debug"))
        return
    if args.cmd == "compare-ltm":
        from . import compare_ltm
        print(compare_ltm.run(conn, args.out))
        return
    if args.cmd in ("rank", "all"):
        df = scoring.build_ranking(conn)
        if df.empty:
            print("Nothing to rank yet. Run the ingest commands first.")
            return
        csv_path, md_path = report.write(df, getattr(args, "out", Path("output")), getattr(args, "top", config.TOP_N),
                                         getattr(args, "market", None))
        print(f"Ranked {int(df['eligible'].sum())} companies. Wrote {csv_path} and {md_path}")
        if getattr(args, "dashboard", None):
            from . import dashboard
            print(f"Dashboard data: {dashboard.export(conn, df, args.dashboard, getattr(args, 'previous', None))}")


if __name__ == "__main__":
    main()
