#!/usr/bin/env python
"""Phase 6.2 evidence sufficiency. The GPU gets the previously frozen input and no references."""

from __future__ import annotations

import argparse
from pathlib import Path

from eval_phase62a_verifier import load_plan
from phase62a import evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "report"))
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--output", type=Path, default=evidence.OUT)
    parser.add_argument("--only", nargs="+", help="Allowlisted video IDs for resuming a partial GPU run")
    args = parser.parse_args(argv)
    plan = load_plan()
    if args.action == "run":
        if not args.videos:
            parser.error("run requires --videos")
        evidence.run(plan, args.videos, args.output, only=args.only)
    else:
        from phase62a.evidence_report import report

        report(plan, args.output)


if __name__ == "__main__":
    main()
