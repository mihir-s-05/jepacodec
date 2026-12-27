"""Join the blinded answers locally, check decode fidelity and resample whole videos."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np
from phase62a import protocol as p

from . import plan as spec

RUN5A = p.RESULTS / "phase5a_prime_rtx6000/out/phase5a_lvbench_dev/phase5a_records.jsonl"
RUN5B = p.RESULTS / "phase5b_prime_rtx6000/out/phase5b_lvbench_dev/phase5b2_records.jsonl"
ORDER = ("P8", "U8", *spec.LAYOUTS, *(k + "_shuffled" for k in spec.LAYOUTS), "Oracle")
UNIFORM = ("P8", "U8")
HISTORICAL = (("F1", "Index8"), ("F1", "Index8_choices"), ("F2", "Index8"), ("Hybrid", "Index4+2+2"))


def prior_controls():
    result = {}
    for source, arms in ((RUN5A, {"U8": "U8"}), (RUN5B, {"P8": "P8", "Oracle_fixed20s": "Oracle"})):
        for r in p.read_lines(source):
            if r["arm"] in arms:
                result[r["example_id"], arms[r["arm"]]] = r
    return result


def earlier_answers(dev):
    """Secondary context only. No historical prediction participates in ranking."""
    indexed = {b: {} for _, b in HISTORICAL}
    for r in p.read_lines(RUN5B):
        arm, eid = r["arm"], r["example_id"]
        if arm not in indexed:
            continue
        item = dev[eid]
        if eid in indexed[arm] or r["video_id"] != item["video_id"] or r["answer_idx"] != item["answer_idx"]:
            raise ValueError(f"Invalid historical record for {eid} {arm}")
        prediction = score(r, item)
        if prediction["correct"] != r["correct"]:
            raise ValueError(f"Historical scoring drift for {eid} {arm}")
        indexed[arm][eid] = prediction
    if any(data.keys() != dev.keys() for data in indexed.values()):
        raise ValueError("Incomplete historical QA")
    return indexed


def score(row, item):
    values = row["cand_logprobs"]
    if len(values) != 4 or not all(map(math.isfinite, values)):
        raise ValueError("Expected four finite option scores")
    best = max(values)
    predicted = values.index(best)
    ties = values.count(best)
    answer = item["answer_idx"]
    t0, t1 = (item["metadata"][key] for key in ("ref_start_sec", "ref_end_sec"))
    ts = row["actual_timestamps_sec"]
    distance = min(max(0, t0 - t, t - t1) for t in ts)
    return {
        "prediction": predicted,
        "correct": int(predicted == answer),
        "tied": ties > 1,
        "fractional": (values[answer] == best) / ties,
        "hit": int(distance <= 5),
        "exact": int(distance == 0),
        "distance": distance,
    }


def validate_row(r, questions, prior):
    eid, arm = r["example_id"], r["arm"]
    q = questions[eid]
    donor = q["shuffled_id"] if arm.endswith("_shuffled") else eid
    layout = arm.removesuffix("_shuffled")
    if r["source_id"] != donor or r["video_id"] != q["video_id"]:
        raise ValueError(f"Wrong source for {eid} {arm}")
    requested = r["requested_timestamps_sec"]
    expected = (
        prior[eid, "P8"]["requested_timestamps_sec"] if layout == "P8" else questions[donor]["times"][layout]
    )
    if (
        requested != expected
        or r["final_visual_tokens"] != prior[eid, "P8" if layout == "P8" else "U8"]["final_visual_tokens"]
    ):
        raise ValueError(f"Changed input or budget for {eid} {arm}")
    actual = r["actual_timestamps_sec"]
    if (
        len(actual) != len(expected)
        or r["n_fallback_frames"] != 0
        or r["n_distinct_actual_frames"] != len(expected)
        or len(set(actual)) != len(expected)
        or any(not math.isfinite(t) or abs(t - u) > 0.1 for t, u in zip(actual, expected))
    ):
        raise ValueError(f"Frame fidelity failed for {eid} {arm}")
    for key in ("acquire_ms", "llm_ms", "gop_ms", "vision_ms", "decode_ms", "n_decoded_frames", "n_seeks"):
        if not math.isfinite(r[key]) or r[key] < 0:
            raise ValueError(f"Invalid cost {key}")


def validate(plan, dev, rows, meta, prior):
    qs = plan["questions"]
    if (
        meta["dry_run_stub"]
        or meta["model"] != spec.MODEL
        or meta["scoring_protocol"] != "answer_colon_space"
        or meta["plan_digest"] != p.digest(plan)
    ):
        raise ValueError("Wrong run, plan or answer protocol")
    expected = {(e, a) for e in qs for a in spec.ARMS}
    keys = {(r["example_id"], r["arm"]) for r in rows}
    if len(rows) != len(expected) or keys != expected:
        raise ValueError("Duplicate, missing or unexpected question/arm")
    if {k: v["rows"] for k, v in meta["videos"].items()} != {
        v: len(g) * len(spec.ARMS) for v, g in p.grouped(qs).items()
    }:
        raise ValueError("Video count mismatch")
    bykey = {(r["example_id"], r["arm"]): r for r in rows}
    scores = {arm: {} for arm in spec.ARMS}
    replay = defaultdict(list)
    for key, r in bykey.items():
        eid, arm = key
        validate_row(r, qs, prior)
        if arm.endswith("_shuffled"):
            base = bykey[r["source_id"], arm.removesuffix("_shuffled")]
            for field in (
                "actual_timestamps_sec",
                "acquire_ms",
                "vision_ms",
                "decode_ms",
                "final_visual_tokens",
            ):
                if base[field] != r[field]:
                    raise ValueError(f"Shuffle did not reuse donor bundle for {eid} {arm}")
        scored = score(r, dev[eid])
        scores[arm][eid] = scored
        if key in prior:
            old = prior[key]
            if (
                old["answer_idx"] != dev[eid]["answer_idx"]
                or old["requested_timestamps_sec"] != r["requested_timestamps_sec"]
            ):
                raise ValueError(f"Reference run drift for {eid} {arm}")
            error = max(abs(i - j) for i, j in zip(r["cand_logprobs"], old["cand_logprobs"]))
            replay[arm].append((old["pred_idx"] == scored["prediction"], error))
    checks = {
        a: {
            "n": len(v),
            "same_choice": sum(x for x, _ in v),
            "exact_scores": sum(x == 0 for _, x in v),
            "max_error": max(x for _, x in v),
        }
        for a, v in replay.items()
    }
    return scores, checks


def compare(scores, ids, qs, draws=10000, seed=42):
    """Paired video resampling, retaining the original number of questions for each drawn video."""
    vids = sorted({qs[e]["video_id"] for e in ids})
    sizes = Counter(qs[e]["video_id"] for e in ids)
    group = {v: i for i, v in enumerate(vids)}
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(vids), (draws, len(vids)))
    denom = np.array([sizes[v] for v in vids])[ix].sum(1)
    out = {}
    centered = []

    def contrast(a, b):
        diffs = np.array([scores[a][e]["correct"] - scores[b][e]["correct"] for e in ids])
        byvideo = np.bincount([group[qs[e]["video_id"]] for e in ids], weights=diffs, minlength=len(vids))
        samples = 100 * byvideo[ix].sum(1) / denom
        delta = float(100 * diffs.mean())
        if b == "P8" and a in spec.LAYOUTS:
            centered.append(samples - delta)
        n = np.array([sizes[v] for v in vids])
        loo = 100 * (diffs.sum() - byvideo) / (len(ids) - n)
        out[a + " vs " + b] = {
            "delta_pp": delta,
            "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
            "wins": int((diffs > 0).sum()),
            "losses": int((diffs < 0).sum()),
            "better_videos": int((byvideo > 0).sum()),
            "worse_videos": int((byvideo < 0).sum()),
            "leave_one_video_out": [float(loo.min()), float(loo.max())],
            "net_by_video": {v: int(x) for v, x in zip(vids, byvideo)},
        }

    for a in spec.LAYOUTS:
        for b in ("P8", "U8", a + "_shuffled"):
            contrast(a, b)
        if a != "F1":
            contrast(a, "F1")
    for a, b in (("Oracle", "P8"), ("Oracle", "U8"), ("U8", "P8"), ("F4", "F2"), ("Hybrid", "F2")):
        contrast(a, b)
    for a, b in HISTORICAL:
        if b in scores:
            contrast(a, b)
    width = float(np.quantile(np.abs(centered).max(axis=0), 0.95))
    for a in spec.LAYOUTS:
        rec = out[a + " vs P8"]
        rec["joint95"] = [rec["delta_pp"] - width, rec["delta_pp"] + width]
    return out


def cohort(scores, ids, qs):
    ids = sorted(ids)
    outcomes = {}
    for arm in ORDER:
        s = [scores[arm][e] for e in ids]
        outcomes[arm] = {
            "correct": sum(x["correct"] for x in s),
            "accuracy": mean(x["correct"] for x in s),
            "ties": sum(x["tied"] for x in s),
            "fractional_accuracy": mean(x["fractional"] for x in s),
            "hits": sum(x["hit"] for x in s),
            "exact_hits": sum(x["exact"] for x in s),
            "answers_on_hits": sum(x["correct"] * x["hit"] for x in s),
            "answers_on_misses": sum(x["correct"] * (1 - x["hit"]) for x in s),
        }
    changes = {}
    for a in spec.LAYOUTS:
        for b in ("P8", "F1", "F2") if a in ("F4", "Hybrid") else ("P8", "F1"):
            if b == a:
                continue
            pairs = [(scores[b][e], scores[a][e]) for e in ids]
            strata = {}
            for x, y, label in ((0, 0, "neither"), (1, 0, "lost"), (0, 1, "gained"), (1, 1, "both")):
                d = [j["correct"] - i["correct"] for i, j in pairs if (i["hit"], j["hit"]) == (x, y)]
                strata[label] = {"n": len(d), "wins": d.count(1), "losses": d.count(-1)}
            changes[a + " vs " + b] = strata
    paired = compare(scores, ids, qs)
    earlier = {}
    for a, b in HISTORICAL:
        if b in scores:
            key = a + " vs " + b
            earlier[key] = {"old_correct": sum(scores[b][e]["correct"] for e in ids), **paired.pop(key)}
    return {
        "n": len(ids),
        "videos": len({qs[e]["video_id"] for e in ids}),
        "scores": outcomes,
        "paired": paired,
        "historical": earlier,
        "changes_by_coverage": changes,
    }


def cost_report(plan, rows, idx, query):
    """Compute cost for a stand-alone policy. Never count the time of a shared substage twice."""
    qs = plan["questions"]
    if idx["plan_digest"] != p.digest(plan) or query["plan_digest"] != p.digest(plan):
        raise ValueError("Timing data and plan do not match")
    if set(query["query_ms"]) != set(spec.ENCODERS):
        raise ValueError("Need both text encoders")
    groups = p.grouped(qs)
    if set(idx["videos"]) != set(groups):
        raise ValueError("Unexpected video index")
    for enc in query["query_ms"].values():
        if enc.keys() != qs.keys() or not all(math.isfinite(ms) and ms > 0 for ms in enc.values()):
            raise ValueError("Missing query timings")
    build = {}
    rank = {}
    for v, ids in groups.items():
        entry = idx["videos"][v]
        if set(entry["rank_ms"]) != set(ids):
            raise ValueError(f"Wrong retrieval cache for {v}")
        build[v] = sum(entry[k] for k in ("prepare_ms", "decode_ms", "base_ms", "strong_ms"))
        rank.update(entry["rank_ms"])
    if any(not math.isfinite(t) or t < 0 for t in [*build.values(), *rank.values()]):
        raise ValueError("Invalid index timing")
    text = {e: sum(enc[e] for enc in query["query_ms"].values()) for e in qs}
    costs = {}
    for arm in ORDER:
        records = [r for r in rows if r["arm"] == arm]
        if arm in UNIFORM:
            setup = {r["video_id"]: r["acquire_ms"] + r["gop_ms"] for r in records}
        elif arm == "Oracle":
            setup = dict.fromkeys(groups, 0.0)
        else:
            setup = build
        # Model each question independently after video setup. A shuffle has the donor's lookup cost.
        increments = []
        for r in records:
            ms = r["llm_ms"]
            if arm not in UNIFORM:
                ms += r["acquire_ms"]
            if arm not in (*UNIFORM, "Oracle"):
                ms += rank[r["source_id"]] + text[r["source_id"]]
            increments.append(ms)
        costs[arm] = {
            **{
                k: mean(r[k] for r in records)
                for k in (
                    "n_decoded_frames",
                    "n_seeks",
                    "decode_ms",
                    "vision_ms",
                    "llm_ms",
                    "acquire_ms",
                    "final_visual_tokens",
                )
            },
            "setup_ms_per_video": mean(setup.values()),
            "warm_ms_per_query": mean(increments),
            "median_warm_ms_per_query": median(increments),
            "mean_ms_by_reuse": {str(n): mean(setup.values()) / n + mean(increments) for n in (1, 4, 16)},
            "actual_mix_ms_per_query": (sum(setup.values()) + sum(increments)) / len(records),
        }
    return {
        "arms": costs,
        "index_mean_ms_per_video": mean(build.values()),
        "index_mean_frames_per_video": mean(t["index_frames"] for t in idx["videos"].values()),
        "index_mean_decoded_per_video": mean(t["decoded_frames"] for t in idx["videos"].values()),
        "mean_text_ms": mean(text.values()),
        "mean_rank_ms": mean(rank.values()),
    }


def analyze(plan, output):
    checks = spec.audit(plan)
    dev, frozen = spec.inputs()
    meta = spec.read(output / "meta.json")
    rows = p.read_lines(output / "records.jsonl")
    scores, replay = validate(plan, dev, rows, meta, prior_controls())
    scores.update(earlier_answers(dev))
    costs = cost_report(plan, rows, spec.read(spec.INDEX), spec.read(output / "query_costs.json"))
    primary = frozen["questions"].keys()
    qs = plan["questions"]
    rec = [r["example_id"] for r in p.read_lines(p.HISTORY) if r["is_recoverable_37"]]
    if len(rec) != 37 or not set(rec) <= set(primary):
        raise ValueError("Unexpected historical failure cohort")
    return {
        "audit": {
            **checks,
            "replay": replay,
            "max_frame_error_s": max(
                max(abs(i - j) for i, j in zip(r["actual_timestamps_sec"], r["requested_timestamps_sec"]))
                for r in rows
            ),
            "fallbacks": sum(r["n_fallback_frames"] for r in rows),
            "query_encoders": list(spec.ENCODERS),
        },
        "primary": cohort(scores, primary, qs),
        "all_dev": cohort(scores, qs, qs),
        "recoverable_37": {
            arm: {
                "correct": sum(scores[arm][e]["correct"] for e in rec),
                "hits": sum(scores[arm][e]["hit"] for e in rec),
            }
            for arm in ORDER
        },
        "cost": costs,
    }


def fmt_bounds(bounds):
    return f"[{bounds[0]:+.1f}, {bounds[1]:+.1f}]"


def markdown(results):
    audit = results["audit"]
    lines = [
        "# Phase 6.3 · Fusion and downstream answer accuracy",
        "",
        (
            "Every condition answers the original four-choice question with frozen Qwen3-VL-4B. "
            "The primary questions are a subset of the full development set. Both use the same 13 videos. "
            "Only the oracle uses reference times for selection. See the [frozen protocol](../protocol.md)."
        ),
        "",
    ]
    for name, title in (
        ("primary", "Short references without explicit timestamps"),
        ("all_dev", "All development questions"),
    ):
        part = results[name]
        n = part["n"]
        lines.extend(
            [
                f"## {title} ({n} questions)",
                "",
                (
                    "A hit requires a decoded frame within five seconds of the reference. Correct counts use the first "
                    "maximum score. The fractional column splits credit equally among tied maxima."
                ),
                "",
                "| Layout | Correct | Accuracy | Ties | Fractional | Hits | Correct on hits | Correct on misses |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in ORDER:
            row = part["scores"][arm]
            lines.append(
                f"| {arm} | {row['correct']} | {row['accuracy']:.1%} | {row['ties']} | "
                f"{row['fractional_accuracy']:.1%} | {row['hits']} | {row['answers_on_hits']} | {row['answers_on_misses']} |"
            )
        lines.extend(
            [
                "",
                "### Paired answer differences",
                "",
                (
                    "All differences are in percentage points. Intervals use 10,000 resamples of whole videos. "
                    "The joint band covers the four comparisons against P8 together. The last column omits each video in turn."
                ),
                "",
                "| Comparison | Gain | 95% interval | Joint 95% | Fixed / lost | Videos up / down | Leave one out |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key, row in part["paired"].items():
            joint = fmt_bounds(row["joint95"]) if "joint95" in row else "—"
            lines.append(
                f"| {key} | {row['delta_pp']:+.1f} | {fmt_bounds(row['ci95'])} | {joint} | "
                f"{row['wins']} / {row['losses']} | {row['better_videos']} / {row['worse_videos']} | "
                f"{fmt_bounds(row['leave_one_video_out'])} |"
            )
        lines.extend(
            [
                "",
                "### Additional comparisons with Phase 5B",
                "",
                (
                    "These exploratory comparisons use archived predictions on the same questions. Index8 used "
                    "one encoder with the question alone. Index8_choices also saw the options. Both used a "
                    "20-second window. Index4+2+2 used two 12-second windows, so the Hybrid comparison also "
                    "changes window length."
                ),
                "",
                "| Comparison | Earlier correct | Gain | 95% interval | Fixed / lost |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for key, row in part["historical"].items():
            lines.append(
                f"| {key} | {row['old_correct']} | {row['delta_pp']:+.1f} | "
                f"{fmt_bounds(row['ci95'])} | {row['wins']} / {row['losses']} |"
            )
        lines.extend(
            [
                "",
                "### When clip coverage changed",
                "",
                (
                    "Each cell gives the number of questions followed by answers fixed and answers lost. "
                    "Coverage compares actual frames in the first layout with the second. This is descriptive."
                ),
                "",
                "| Comparison | Gained a hit | Lost a hit | Both hit | Neither hit |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for key, strata in part["changes_by_coverage"].items():
            cells = [
                f"{s['n']} (+{s['wins']}/−{s['losses']})"
                for s in (strata[k] for k in ("gained", "lost", "both", "neither"))
            ]
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
        lines.append("")
    costs = results["cost"]
    lines.extend(
        [
            "## Time and compute on the development workload",
            "",
            (
                "The measurement combines actual recorded index creation on Prime, single-thread CPU search "
                "over saved embeddings, a separate timed GPU pass for both text encoders, and the new QA run. "
                "Setup is averaged per video. Warm times are means per question after setup. The Q columns "
                "model equal reuse of each video. Times exclude download, model load and persistence."
            ),
            "",
            (
                f"Fusion indexes {costs['index_mean_frames_per_video']:.0f} frames per video on average after "
                f"decoding {costs['index_mean_decoded_per_video']:,.0f} frames. The average text encoding takes "
                f"{costs['mean_text_ms']:.1f} ms and the CPU search takes {costs['mean_rank_ms']:.1f} ms."
            ),
            "",
            "| Layout | Tokens | Setup s | Warm ms | Q=1 ms | Q=4 ms | Q=16 ms | Actual mix ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a in ("P8", *spec.RECT):
        c = costs["arms"][a]
        times = " | ".join(f"{c['mean_ms_by_reuse'][str(n)]:,.0f}" for n in (1, 4, 16))
        lines.append(
            f"| {a} | {c['final_visual_tokens']:,.1f} | {c['setup_ms_per_video'] / 1000:.2f} | "
            f"{c['warm_ms_per_query']:.0f} | {times} | {c['actual_mix_ms_per_query']:,.0f} |"
        )
    lines.extend(
        [
            "",
            (
                "Acquisition includes decoding, resizing and vision encoding. Uniform acquisition is reusable "
                "across questions and charged during setup. Retrieved inputs are charged once per question. "
                "The oracle has free reference times. All stage timings below are in milliseconds."
            ),
            "",
            "| Layout | Frames decoded | Seeks | Decode | Vision | Acquisition | Answer |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a in ("P8", *spec.RECT):
        c = costs["arms"][a]
        cells = " | ".join(
            f"{c[k]:.1f}"
            for k in ("n_decoded_frames", "n_seeks", "decode_ms", "vision_ms", "acquire_ms", "llm_ms")
        )
        lines.append(f"| {a} | {cells} |")
    lines.extend(
        [
            "",
            "## Checks against the earlier QA runs",
            "",
            (
                f"All {audit['scores']:,} predictions were present. Maximum absolute timing error was "
                f"{audit['max_frame_error_s']:.4f} s. There were {audit['fallbacks']} fallback frames."
            ),
            "",
            "| Control | Matching choices | Identical four-score vectors | Largest absolute score difference |",
            "|---|---:|---:|---:|",
        ]
    )
    for arm in ("P8", "U8", "Oracle"):
        v = audit["replay"][arm]
        lines.append(
            f"| {arm} | {v['same_choice']}/{v['n']} | {v['exact_scores']}/{v['n']} | {v['max_error']:.6g} |"
        )
    return "\n".join(lines) + "\n"


def write_report(plan, output):
    results = analyze(plan, output)
    p.write_json(output / "summary.json", results)
    (output / "summary.md").write_text(markdown(results), encoding="utf8", newline="\n")
    print("Verified", results["audit"]["scores"], "predictions")
    print("Primary F2 vs P8", results["primary"]["paired"]["F2 vs P8"])
