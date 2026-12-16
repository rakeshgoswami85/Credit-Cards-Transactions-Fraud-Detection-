"""Command line entry point: `fraudplatform simulate|phase1|report`."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import pipeline, report
from .simulator import SimConfig, generate


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fraudplatform")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="write the synthetic authorization stream to Parquet")
    s.add_argument("--out", type=Path, default=Path("data/authorizations.parquet"))
    s.add_argument("--cards", type=int, default=SimConfig.n_cards)
    s.add_argument("--days", type=int, default=SimConfig.days)
    s.add_argument("--seed", type=int, default=SimConfig.seed)
    sub.add_parser("phase1", help="run the full Phase 1 pipeline", add_help=False)
    sub.add_parser("report", help="re-render docs/RESULTS.md from results.json", add_help=False)
    args, rest = ap.parse_known_args(argv)
    if args.cmd == "simulate":
        df = generate(SimConfig(n_cards=args.cards, days=args.days, seed=args.seed))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(args.out, index=False)
        print(f"wrote {len(df):,} authorizations ({int(df['is_fraud'].sum()):,} fraud) to {args.out}")
    elif args.cmd == "phase1":
        pipeline.main(rest)
    else:
        report.main(rest)


if __name__ == "__main__":
    main()
