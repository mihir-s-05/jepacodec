"""Freeze reference-blind Fusion_qc_both candidates. Evaluation labels stay local."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DEV = RESULTS / "phase5a_prime_rtx6000/data/lvbench/manifest_lvbench_dev.jsonl"
HISTORY = RESULTS / "phase61b_prime_rtx6000/out/phase61b_detail/phase61b_per_question.jsonl"
EMBEDDINGS = RESULTS / "phase6_diag_prime_rtx6000/out/phase6_diag/embeddings"
FROZEN = RESULTS / "phase62a_local/candidates.json"
DEPTHS = (1, 3, 5, 10)
EXPECTED = {
    "all": [39, 59, 66, 81],
    "no_ocr": [24, 40, 44, 57],
    "recoverable": [6, 11, 14, 20],
    "existing": [25, 30, 30, 30],
}
POINT = "Qwen_pointwise"
FIVE = "Qwen_listwise_5"
TEN = "Qwen_listwise_10"
BLIND = FIVE + "_no_query"
SHUFFLE = FIVE + "_shuffled_query"
SWAP = FIVE + "_swap"
LISTS = (FIVE, TEN, BLIND, SHUFFLE)
SEEDS = (42, 2026)


def canonical(data) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data) -> str:
    # Independent of checkout line endings.
    return hashlib.sha256(canonical(data).encode()).hexdigest()


def read_lines(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def grouped(questions):
    groups = defaultdict(list)
    for eid, q in sorted(questions.items()):
        groups[q["video_id"]].append(eid)
    return dict(groups)


def slot_order(eid, depth, permutation):
    # Never encode retrieval order in slot or label. All controls share this mapping.
    order = list(range(depth))
    random.Random(f"phase62a/{SEEDS[permutation]}/{eid}/{depth}").shuffle(order)
    return order


def hit_indices(centers, ref, frames=8):
    """Phase 6.1A frame_5s on 8 bin midpoints. Use 2 only for preview visibility."""
    lo, hi = ref
    return {
        i
        for i, center in enumerate(centers)
        if any(lo - 5 <= center - 10 + (j + 0.5) * 20 / frames <= hi + 5 for j in range(frames))
    }


def preview_times(centers):
    return [c + delta for c in centers for delta in (-5.0, 5.0)]


def dev_rows():
    # Membership in the diagnostic cohort was fixed in 6.1. Ignore injected windows and QA answers.
    history = {r["example_id"]: r for r in read_lines(HISTORY)}
    dev = {r["example_id"]: r for r in read_lines(DEV)}
    if len(history) != 123 or len(dev) != 190 or any(r["split"] != "dev" for r in dev.values()):
        raise ValueError("Unexpected development cohort")
    rows, truth = {}, {}
    for eid, tag in sorted(history.items()):
        item = dev[eid]
        meta = item["metadata"]
        if item["video_id"] != tag["video_id"]:
            raise ValueError(f"Video mismatch for {eid}")
        rows[eid] = {k: item[k] for k in ("question", "choices", "video_id")}
        rows[eid]["file_bytes"] = meta["file_bytes"]
        truth[eid] = {
            "ref": (meta["ref_start_sec"], meta["ref_end_sec"]),
            "all": True,
            "no_ocr": not tag["has_ocr_cue"],
            "recoverable": tag["is_recoverable_37"],
            "existing": tag["is_existing_hit_30"],
        }
    return rows, truth


def rank(rows, directory, *, timings=None):
    """Accept only IDs, text, and video metadata here. No reference or historical score participates."""
    from time import perf_counter

    import torch
    import torch.nn.functional as F
    from eval_phase61a_occurrence_cpu import (
        _full_nms_windows,
        _make_query_probe_matrix,
        _z_norm_tensor,
    )

    query = torch.load(directory / "queries.pt", map_location="cpu", weights_only=True)
    questions = {}
    for vid, ids in grouped(rows).items():
        data = torch.load(directory / f"{vid}.pt", map_location="cpu", weights_only=True)
        if data["video_id"] != vid:
            raise ValueError(f"Wrong embedding file for {vid}")
        start = perf_counter()
        times = list(map(float, data["timestamps_sec"]))
        order = sorted(range(len(times)), key=times.__getitem__)
        features = {
            m: F.normalize(data[m + "_embs"][order].float(), dim=-1, eps=1e-6) for m in ("base", "strong")
        }
        duration = float(data["duration_sec"])
        if timings is not None:
            timings[vid] = {
                "prepare_ms": (perf_counter() - start) * 1000,
                "decode_ms": data["decode_stats"]["decode_ms"],
                "base_ms": data["base_encode_ms"],
                "strong_ms": data["strong_encode_ms"],
                "index_frames": len(times),
                "decoded_frames": data["decode_stats"]["n_decoded_frames"],
                "rank_ms": {},
            }
        for eid in ids:
            start = perf_counter()
            curves = []
            for m, z in features.items():
                probes = _make_query_probe_matrix(query[m + "_q_embs"][eid], query[m + "_choice_embs"][eid])
                curves.append(_z_norm_tensor((z @ probes.T).mean(-1)))
            windows = _full_nms_windows(sorted(times), sum(curves), duration, window_sec=20, min_sep_sec=20)[
                :10
            ]
            if timings is not None:
                timings[vid]["rank_ms"][eid] = (perf_counter() - start) * 1000
            questions[eid] = dict(
                rows[eid],
                duration=duration,
                centers=[w["center_sec"] for w in windows],
                scores=[w["score"] for w in windows],
            )
    return questions


def controls(questions, truth):
    """Post-ranking interventions. Only IDs needed on the GPU, never the target occurrence."""
    shuffled, swaps = {}, {}
    for vid, ids in grouped(questions).items():
        if len(ids) < 2:
            raise ValueError(f"Cannot derange questions in {vid}")
        cycle = ids.copy()
        random.Random(f"phase62a/shuffle/{SEEDS[0]}/{vid}").shuffle(cycle)
        shuffled.update(zip(cycle, cycle[1:] + cycle[:1]))
        for eid in ids:
            centers = questions[eid]["centers"][:5]
            ref = truth[eid]["ref"]
            targets = hit_indices(centers, ref)
            swaps[eid] = []
            if targets:
                for other in ids:
                    ref2 = truth[other]["ref"]
                    if max(ref[0] - ref2[1], ref2[0] - ref[1]) <= 20:
                        continue
                    alt = hit_indices(centers, ref2)
                    if alt and targets.isdisjoint(alt):
                        swaps[eid].append(other)
    return shuffled, swaps


def audit(plan, truth):
    questions = plan["questions"]
    if len(questions) != 123 or len(grouped(questions)) != 13 or questions.keys() != truth.keys():
        raise ValueError("Wrong development set")
    for eid, q in questions.items():
        centers = sorted(q["centers"])
        scores = q["scores"]
        if (
            len(centers) != 10
            or len(scores) != 10
            or len(q["choices"]) != 4
            or not all(map(math.isfinite, centers + scores))
            or sorted(scores, reverse=True) != scores
            or centers[0] < 10
            or centers[-1] > q["duration"] - 10 + 1e-6
            or any(b - a < 20 for a, b in itertools.pairwise(centers))
        ):
            raise ValueError(f"Invalid natural list for {eid}")
    if (plan["shuffled"], plan["swaps"]) != controls(questions, truth):
        raise ValueError("Unexpected control pairings")
    hits = {e: hit_indices(q["centers"], truth[e]["ref"]) for e, q in questions.items()}
    coverage = {
        key: [sum(bool(h & set(range(k))) for e, h in hits.items() if truth[e][key]) for k in DEPTHS]
        for key in EXPECTED
    }
    sizes = {key: sum(t[key] for t in truth.values()) for key in EXPECTED}
    swaps = [(e, t) for e, ts in plan["swaps"].items() for t in ts]
    if (
        coverage != EXPECTED
        or list(sizes.values()) != [123, 89, 37, 30]
        or len(swaps) != 43
        or len({e for e, _ in swaps}) != 31
    ):
        raise ValueError(f"Frozen cohort failed reconstruction: {coverage}, {sizes}, swaps={len(swaps)}")

    def visible(e, t, k=5):
        return bool(hit_indices(questions[e]["centers"][:k], truth[t]["ref"], 2))

    return {
        "sha256": digest(plan),
        "sizes": sizes,
        "depths": DEPTHS,
        "coverage": coverage,
        "preview_coverage": [sum(visible(e, e, k) for e in questions) for k in DEPTHS],
        "directed_swaps": len(swaps),
        "swap_sources": len({e for e, _ in swaps}),
        "both_previews_covered": sum(visible(e, e) and visible(e, t) for e, t in swaps),
    }


def freeze(directory=EMBEDDINGS):
    import torch

    torch.set_num_threads(1)
    rows, truth = dev_rows()
    questions = rank(rows, directory)
    shuffled, swaps = controls(questions, truth)
    plan = {"questions": questions, "shuffled": shuffled, "swaps": swaps}
    summary = audit(plan, truth)
    write_json(FROZEN, plan)
    write_json(FROZEN.with_name("audit.json"), summary)
    print(json.dumps(summary, indent=2))
