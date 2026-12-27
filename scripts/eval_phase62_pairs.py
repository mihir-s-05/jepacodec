#!/usr/bin/env python
"""Freeze locally, stage and score on Prime, then join labels only in the local report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_phase62a_verifier import load_plan
from phase62a import pairs, protocol, video


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "audit", "stage", "run", "report"))
    cli.add_argument("--videos", type=Path)
    cli.add_argument("--output", type=Path, default=pairs.OUT)
    args = cli.parse_args(argv)
    if args.action in ("stage", "run"):
        if not args.videos:
            cli.error("GPU actions require --videos")
        spec = pairs.load()
        if args.action == "stage":
            video.stage(spec, args.videos)
        else:
            pairs.run(spec, args.videos, args.output)
        return

    plan = load_plan()
    _, truth = protocol.dev_rows()
    spec, cohorts = pairs.construct(plan, truth)
    if protocol.digest(spec) != pairs.PIN:
        raise ValueError("Reconstructed pairs differ from frozen protocol")
    audit = pairs.audit(spec, cohorts, plan, truth)
    if args.action == "freeze":
        protocol.write_json(pairs.INPUT, spec)
    if spec != pairs.load():
        raise ValueError("Frozen inputs differ")
    if args.action == "report":
        from phase62a.pairs_report import report

        report(spec, cohorts, plan, truth, args.output)
    else:
        print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
