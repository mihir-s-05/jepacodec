"""Construct a label-free replay plan. Only the oracle may consult time annotations."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from phase62a import protocol as p

DIR = p.RESULTS / "phase63_prime_rtx6000"
PLAN = DIR / "plan.json"
INDEX = DIR / "index_costs.json"
LAYOUTS = ("F1", "F2", "F4", "Hybrid")
RECT = ("U8", *LAYOUTS, "Oracle")
ARMS = ("P8", *RECT, *(k + "_shuffled" for k in LAYOUTS))
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
ENCODERS = ("google/siglip-base-patch16-224", "google/siglip2-so400m-patch14-384")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def inputs():
    dev = p.read_lines(p.DEV)
    data = {r["example_id"]: r for r in dev}
    if (
        len(dev) != 190
        or len(data) != 190
        or any(r["split"] != "dev" or r["dataset"] != "lvbench" for r in dev)
    ):
        raise ValueError("Expected the 190 development questions")
    return data, read(p.FROZEN)


def layouts(centers, duration):
    """Even bin midpoints in each 20-second interval. Preserve chronological order."""

    def bins(start, length, n):
        return [start + (j + 0.5) * length / n for j in range(n)]

    def top(k, n):
        return sorted(t for c in centers[:k] for t in bins(c - 10, 20, n))

    return {
        "U8": bins(0, duration, 8),
        "F1": top(1, 8),
        "F2": top(2, 4),
        "F4": top(4, 2),
        "Hybrid": sorted(bins(0, duration, 4) + top(2, 2)),
    }


def oracle(record, duration):
    # Match the fixed-width 5B oracle even for boundary events and point annotations.
    m = record["metadata"]
    mid = (float(m["ref_start_sec"]) + float(m["ref_end_sec"])) / 2
    start = min(max(0.0, mid - 10), duration - 20)
    return [start + (j + 0.5) * 2.5 for j in range(8)]


def donors(questions, frozen):
    # Preserve the previous experiment's exact within-video shuffle on all 123 primary items.
    result = dict(frozen["shuffled"])
    for vid, ids in p.grouped(questions).items():
        extra = [e for e in ids if e not in result]
        if not extra:
            continue
        if len(extra) == 1:
            # One video has only one non-primary item. Use a different question from that video.
            result[extra[0]] = next(e for e in ids if e != extra[0])
        else:
            random.Random(f"phase63/42/{vid}").shuffle(extra)
            result.update(zip(extra, extra[1:] + extra[:1]))
    return result


def validate(plan):
    if set(plan) != {"questions"}:
        raise ValueError("Unexpected top-level data")
    qs = plan["questions"]
    for eid, q in qs.items():
        if set(q) != {"question", "choices", "video_id", "file_bytes", "duration", "times", "shuffled_id"}:
            raise ValueError(f"Unexpected fields for {eid}")
        donor = q["shuffled_id"]
        if eid == donor or donor not in qs or qs[donor]["video_id"] != q["video_id"]:
            raise ValueError(f"Wrong donor for {eid}")
        if len(q["choices"]) != 4 or set(q["times"]) != set(RECT) or not q["question"]:
            raise ValueError(f"Invalid options or layouts for {eid}")
        for arm, ts in q["times"].items():
            if len(ts) != 8 or sorted(ts) != ts or not all(0 <= t < q["duration"] for t in ts):
                raise ValueError(f"Bad timestamps for {eid} {arm}")
    return plan


def audit(plan):
    qs = validate(plan)["questions"]
    dev, frozen = inputs()
    if qs.keys() != dev.keys() or len(p.grouped(qs)) != 13:
        raise ValueError("Wrong development set")
    mapping = donors(qs, frozen)
    for eid, q in qs.items():
        raw = dev[eid]
        meta = raw["metadata"]
        if (
            any(q[k] != raw[k] for k in ("question", "choices", "video_id"))
            or q["file_bytes"] != meta["file_bytes"]
            or q["shuffled_id"] != mapping[eid]
            or not math.isclose(meta["duration_sec"], q["duration"], abs_tol=0.25)
            or q["times"]["Oracle"] != oracle(raw, q["duration"])
        ):
            raise ValueError(f"Drift in {eid}")
        if eid in frozen["questions"]:
            prior = frozen["questions"][eid]
            for arm, ts in layouts(prior["centers"], prior["duration"]).items():
                if q["times"][arm] != ts:
                    raise ValueError(f"Frozen timestamps changed for {eid} {arm}")

    def covers(eid, arm):
        meta = dev[eid]["metadata"]
        return any(meta["ref_start_sec"] - 5 <= t <= meta["ref_end_sec"] + 5 for t in qs[eid]["times"][arm])

    return {
        "plan_digest": p.digest(plan),
        "n": len(qs),
        "videos": len(p.grouped(qs)),
        "scores": len(qs) * len(ARMS),
        "strict_planned_hits": {a: sum(covers(e, a) for e in frozen["questions"]) for a in RECT},
    }


def freeze():
    import torch

    torch.set_num_threads(1)
    dev, frozen = inputs()
    rows = {
        e: {
            "question": r["question"],
            "choices": r["choices"],
            "video_id": r["video_id"],
            "file_bytes": r["metadata"]["file_bytes"],
        }
        for e, r in dev.items()
    }
    timings = {}
    ranked = p.rank(rows, p.EMBEDDINGS, timings=timings)
    if any(ranked[e]["centers"] != prior["centers"] for e, prior in frozen["questions"].items()):
        raise ValueError("Fusion failed to reproduce the frozen top ten")
    mapping = donors(rows, frozen)
    questions = {}
    for e, r in ranked.items():
        times = layouts(r["centers"], r["duration"])
        times["Oracle"] = oracle(dev[e], r["duration"])
        questions[e] = dict(rows[e], duration=r["duration"], shuffled_id=mapping[e], times=times)
    plan = {"questions": questions}
    summary = audit(plan)
    if PLAN.exists() and read(PLAN) != plan:
        raise ValueError("Existing plan differs. Refusing to overwrite a frozen comparison.")
    p.write_json(PLAN, plan)
    if not INDEX.exists():
        p.write_json(INDEX, {"plan_digest": p.digest(plan), "videos": timings})
    return summary
