"""Join references after inference. Never pool slot permutations or inject missed references."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from statistics import median

from jepacodec.benchmarks import paired_video_bootstrap_ci

from . import protocol as p
from .prompts import candidate_mass, trials
from .qwen import MODEL, REVISION

BASE = "Fusion_qc_both"


def name(arm, perm):
    return f"{arm}_p{perm}" if arm not in (p.POINT, BASE) else arm


def check_scores(plan, scores, meta):
    if (meta["sha256"], meta["model"], meta["revision"]) != (p.digest(plan), MODEL, REVISION):
        raise ValueError("Wrong model or frozen-list version")
    groups = p.grouped(plan["questions"])
    if groups.keys() != meta["videos"].keys():
        raise ValueError("Wrong set of videos")
    if {r["arm"] for r in meta["parity"]} != {p.POINT, p.FIVE, p.TEN} or any(
        not 0 <= r["max_abs_logp_diff"] <= 0.25 for r in meta["parity"]
    ):
        raise ValueError("Invalid parity check")
    expected = {t.key(): t.record() for t in trials(plan, plan["questions"])}
    for row in scores:
        key = row["source"], row["query"], row["arm"], row["perm"], tuple(row["order"])
        trial = expected.pop(key, None)
        if not trial or any(row[k] != v for k, v in trial.items()):
            raise ValueError(f"Unexpected, duplicate, or mislabeled trial {key}")
        tokens = meta["videos"][plan["questions"][row["source"]]["video_id"]]["tokens_per_frame"]
        if (
            len(row["labels"]) != len(row["logp"])
            or not math.isclose(row["mass"], candidate_mass(row["logp"]))
            or row["visual_tokens"] != 2 * len(row["order"]) * tokens
            or not 0 < row["visual_tokens"] < row["tokens"] <= row["padded_tokens"]
            or not all(math.isfinite(row[k]) and row[k] > 0 for k in ("prefill_ms", "prepare_ms"))
        ):
            raise ValueError(f"Corrupt score or cost for {key}")
    if expected:
        raise ValueError(f"Missing {len(expected)} trial(s)")


def select(scores):
    """Return zero-based retrieval indices. Break ties by displayed order, never fusion rank."""
    picks, batches, point = defaultdict(dict), defaultdict(list), defaultdict(dict)
    swaps = {}
    for r in scores:
        eid, arm, perm = r["source"], r["arm"], r["perm"]
        group = name(arm, perm)
        batches[group].append(r)
        if arm == p.POINT:
            point[eid][r["order"][0]] = r["logp"][0] - r["logp"][1]
            continue
        slot = max(range(len(r["logp"])), key=r["logp"].__getitem__)
        idx = r["order"][slot]
        if arm == p.SWAP:
            swaps[eid, r["query"], perm] = idx
        else:
            picks[group][eid] = idx
    for eid, odds in point.items():
        picks[p.POINT][eid] = max(p.slot_order(eid, 5, 0), key=odds.__getitem__)
        picks[BASE][eid] = 0
    costs = {}
    for group, rows in batches.items():
        n = len(rows) // (5 if group == p.POINT else 1)
        cost = {
            key: sum(r[key] for r in rows) / n
            for key in ("prefill_ms", "prepare_ms", "visual_tokens", "tokens", "padded_tokens")
        }
        mass = [r["mass"] for r in rows]
        cost.update(
            prefills=len(rows),
            queries=n,
            mass_min=min(mass),
            mass_median=median(mass),
            mass_below_01=sum(x < 0.1 for x in mass),
        )
        if group != p.POINT:
            slots = [r["logp"].index(max(r["logp"])) for r in rows]
            cost["winning_slots"] = dict(Counter(i + 1 for i in slots))
            cost["winning_labels"] = dict(Counter(r["labels"][i] for r, i in zip(rows, slots)))
        costs[group] = cost
    return dict(picks), swaps, costs


def arm_metrics(questions, truth, choices):
    hits = {e: p.hit_indices(questions[e]["centers"], t["ref"]) for e, t in truth.items()}
    previews = {e: p.hit_indices(questions[e]["centers"], t["ref"], frames=2) for e, t in truth.items()}
    correct = {e for e, i in choices.items() if i in hits[e]}
    base = {e for e, h in hits.items() if 0 in h}
    by_video = {
        v: len(correct.intersection(ids)) - len(base.intersection(ids))
        for v, ids in p.grouped(questions).items()
    }
    delta = len(correct) - len(base)

    def records(success):
        return [
            {"example_id": e, "video_id": q["video_id"], "correct": e in success} for e, q in questions.items()
        ]

    ci = paired_video_bootstrap_ci(records(correct), records(base), n_boot=10000, seed=42)
    return {
        "hits": len(correct),
        "retained": len(correct & base),
        "fixed": sorted(correct - base),
        "broken": sorted(base - correct),
        "delta": delta,
        "delta_ci95_pp": [100 * ci["ci95_lo"], 100 * ci["ci95_hi"]],
        "preview_hits": sum(i in previews[e] for e, i in choices.items()),
        "by_video": by_video,
        "videos_improved": sum(x > 0 for x in by_video.values()),
        "min_leave_one_out": delta - max(by_video.values()),
        **{key: sum(truth[e][key] for e in correct) for key in ("recoverable", "no_ocr", "existing")},
    }


def swap_metrics(plan, truth, picks, swaps, perm):
    q = plan["questions"]
    pairs = []
    for eid, others in plan["swaps"].items():
        centers = q[eid]["centers"][:5]
        source = picks[name(p.FIVE, perm)][eid]
        for other in others:
            dest = swaps[eid, other, perm]
            first, second = (p.hit_indices(centers, truth[e]["ref"]) for e in (eid, other))
            if not first or not second or first & second:
                raise ValueError("Invalid target sets")
            pairs.append(
                {
                    "source": eid,
                    "query": other,
                    "source_pick": source,
                    "swapped_pick": dest,
                    "original_correct": source in first,
                    "swapped_correct": dest in second,
                    "both_correct": source in first and dest in second,
                    "opposite_both": source in second and dest in first,
                    "changed": source != dest,
                    "chance_both": len(first) * len(second) / 25,
                    "both_previews_covered": all(
                        p.hit_indices(centers, truth[e]["ref"], 2) for e in (eid, other)
                    ),
                }
            )
    keys = (
        "changed",
        "original_correct",
        "swapped_correct",
        "both_correct",
        "opposite_both",
        "chance_both",
        "both_previews_covered",
    )
    return {
        "pairs": pairs,
        "n_sources": len({r["source"] for r in pairs}),
        "both_correct_visible": sum(r["both_correct"] and r["both_previews_covered"] for r in pairs),
        **{key: sum(r[key] for r in pairs) for key in keys},
    }


def gates(metrics, costs):
    """Clip selection is a development diagnostic. Matched controls use five clips only."""
    five = name(p.FIVE, 0)
    diff = metrics[five]["hits"] - metrics[p.POINT]["hits"]
    checks = {
        "matched_controls": all(
            metrics[five]["hits"] >= metrics[name(arm, 0)]["hits"] + 3 for arm in (p.BLIND, p.SHUFFLE)
        ),
        "comparison": diff >= 3
        or (diff >= -1 and costs[five]["prefill_ms"] <= 0.8 * costs[p.POINT]["prefill_ms"]),
    }
    for arm, depth, total, recovered in ((p.FIVE, 5, 46, 11), (p.TEN, 10, 49, 13)):
        primary, repeat = (metrics[name(arm, j)] for j in (0, 1))
        checks.update(
            {
                f"k{depth}_{key}": value
                for key, value in {
                    "hits": primary["hits"] >= total,
                    "retained": primary["retained"] >= 35,
                    "recoverable": primary["recoverable"] >= recovered,
                    "no_ocr": primary["no_ocr"] >= 29,
                    "videos": primary["videos_improved"] >= 5,
                    "leave_one_out": primary["min_leave_one_out"] > 0,
                    "permutations": min(primary["hits"], repeat["hits"]) > 39
                    and abs(primary["hits"] - repeat["hits"]) <= 5,
                    "no_dominant_slot_or_label": all(
                        max(costs[name(arm, j)][field].values()) < 123 / 2
                        for j in (0, 1)
                        for field in ("winning_slots", "winning_labels")
                    ),
                }.items()
            }
        )
    return {"advance": all(checks.values()), "checks": checks}


def render(summary):
    rows = summary["metrics"]
    costs = summary["costs"]
    run = summary["run"]
    decision = "GO" if summary["decision"]["advance"] else "NO-GO"
    sensitivity = summary.get("format_check")
    title = "Post hoc response-format sensitivity" if sensitivity else "Natural occurrence verification"
    headline = (
        f"**{decision} under the same criteria.** This sensitivity check uses `Answer: Candidate` "
        "for listwise scoring. The primary result remains the original run."
        if sensitivity
        else f"**{decision} for QA replay.**"
    )
    lines = [
        f"# Phase 6.2A · {title}",
        "",
        (
            f"{headline} The frozen development set contains 123 questions from 13 videos. "
            "A hit measures whether the selected window covers the reference. This run does not score answers."
        ),
        "",
        "## Selection on all questions",
        "",
        (
            "The same 20-second window rule applies to all arms. A hit requires at least one of eight "
            "evenly spaced bin midpoints within five seconds of the annotation. Preview hits use the two "
            "requested timestamps instead. The natural lists cover 66 references at five and 81 at ten."
        ),
        "",
        (
            "| Arm | Hits | Fixed / broken | Kept /39 | Recovered /37 | No OCR /89 | Old hits /30 | Preview | "
            "Videos up | Min net excluding one video | 95% CI vs fusion (pp) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order = [BASE, p.POINT, *[name(a, j) for j in (0, 1) for a in p.LISTS]]
    for arm in order:
        r = rows[arm]
        lo, hi = r["delta_ci95_pp"]
        lines.append(
            f"| {arm} | {r['hits']} | {len(r['fixed'])} / {len(r['broken'])} | {r['retained']} | "
            f"{r['recoverable']} | {r['no_ocr']} | {r['existing']} | {r['preview_hits']} | "
            f"{r['videos_improved']} | {r['min_leave_one_out']:+} | [{lo:+.1f}, {hi:+.1f}] |"
        )
    lines += [
        "",
        (
            "p0 is primary. p1 is a separate sensitivity check. The two permutations are never averaged. "
            "Intervals use 10,000 paired video bootstrap draws. Historical OCR and failure groups are retrospective."
        ),
        "",
        "## Same pixels and labels, different question",
        "",
        (
            "43 directed pairs share 31 source lists. Some targets occupy multiple valid windows. "
            "Only 39 pairs have both references covered by the two preview timestamps. "
            "Counts are descriptive because sources and videos repeat."
        ),
        "",
        (
            "| Permutation | Changed | Original correct | Swapped correct | Both | Both among 39 | "
            "Both with targets reversed | Independent uniform expected both |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for j, s in enumerate(summary["swaps"]):
        lines.append(
            f"| p{j} | {s['changed']} | {s['original_correct']} | {s['swapped_correct']} | "
            f"{s['both_correct']} | {s['both_correct_visible']} | {s['opposite_both']} | "
            f"{s['chance_both']:.2f} |"
        )
    lines += ["", "## Slot sensitivity and scoring cost", ""]
    for arm, value in summary["same_selection"].items():
        lines.append(f"- {arm} chose the same window in {value}/123 cases across permutations.")
    lines += [
        "",
        (
            "| Arm | Prefills | Mean tokens / question | Padded | Visual | Prepare ms | Prefill ms | "
            "Median label mass | Mass below 0.1 |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in [*order[1:], name(p.SWAP, 0), name(p.SWAP, 1)]:
        c = costs[arm]
        lines.append(
            f"| {arm} | {c['prefills']} | {c['tokens']:.1f} | {c['padded_tokens']:.1f} | "
            f"{c['visual_tokens']:.1f} | {c['prepare_ms']:.2f} | {c['prefill_ms']:.2f} | "
            f"{c['mass_median']:.4f} | {c['mass_below_01']} |"
        )
    if sensitivity:
        lines += [
            "",
            "## Original response boundary",
            "",
            (
                "At the original assistant prefix, read the next-token distribution before forcing the word "
                "Candidate. This diagnostic never changes selection. Its extra head projection is outside the "
                "prefill timer."
            ),
            "",
            "| Arm | Candidate is most likely | Median P(Candidate) | Median direct label mass |",
            "|---|---:|---:|---:|",
        ]
        for key, row in sensitivity.items():
            lines.append(
                f"| {key} | {row['word_top']}/{row['n']} | {row['median_word_prob']:.4f} | "
                f"{row['median_direct_mass']:.4f} |"
            )
    lines += [
        "",
        (
            "Prefill time includes cached state assembly, language model and full-vocabulary scoring. "
            "Times are synchronized, batch-amortized per question. Pointwise sums five independent judgments. "
            "These numbers exclude the shared preview decode and vision pass and do not measure online latency."
        ),
        "",
        (
            f"The run used {run['gpu']} and took {run['elapsed_s']:.1f} s including model loading. "
            f"Peak allocated memory was {run['peak_bytes'] / 2**30:.2f} GiB. "
            f"Decoding {run['frames']} unique timestamp requests took {run['decode_s']:.1f} s and "
            f"{run['seeks']} seeks across videos. Shared vision encoding took {run['vision_s']:.1f} s. "
            f"Audio tracks were present in {run['audio_videos']}/13 videos and activity was detected in "
            f"{run['active_audio_videos']}/13. No audio reached the model."
        ),
        "",
        "## Development gates",
        "",
        *[f"- {'Pass' if ok else 'Fail'} — {key}" for key, ok in summary["decision"]["checks"].items()],
        "",
        f"Frozen candidate SHA-256 is `{summary['audit']['sha256']}`.",
        "",
    ]
    return "\n".join(lines)


def report(plan, directory):
    import torch

    torch.set_num_threads(1)
    _, truth = p.dev_rows()
    audit = p.audit(plan, truth)
    scores = p.read_lines(directory / "scores.jsonl")
    meta = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    check_scores(plan, scores, meta)
    picks, swaps, costs = select(scores)
    questions = plan["questions"]
    metrics = {a: arm_metrics(questions, truth, choices) for a, choices in picks.items()}
    matches = {a: sum(picks[name(a, 0)][e] == picks[name(a, 1)][e] for e in questions) for a in p.LISTS}
    videos = list(meta["videos"].values())
    run = {key: meta[key] for key in ("gpu", "elapsed_s", "peak_bytes", "model", "revision", "parity")}
    run.update(
        frames=sum(len(v["times"]) for v in videos),
        seeks=sum(v["stats"]["n_seeks"] for v in videos),
        decode_s=sum(v["stats"]["decode_ms"] for v in videos) / 1000,
        vision_s=sum(v["vision_s"] for v in videos),
        audio_videos=sum(bool(v["audio"]) for v in videos),
        active_audio_videos=sum(any(t["activity_detected"] for t in v["audio"]) for v in videos),
    )
    summary = {
        "decision": gates(metrics, costs),
        "metrics": metrics,
        "costs": costs,
        "same_selection": matches,
        "swaps": [swap_metrics(plan, truth, picks, swaps, j) for j in (0, 1)],
        "run": run,
        "audit": audit,
        "selections_zero_based": picks,
    }
    if meta.get("candidate_prefix"):
        summary["format_check"] = {}
        for arm in p.LISTS:
            for j in (0, 1):
                rows = [r for r in scores if r["arm"] == arm and r["perm"] == j]
                summary["format_check"][name(arm, j)] = {
                    "n": len(rows),
                    "word_top": sum(r["direct_top"] == " Candidate" for r in rows),
                    "median_word_prob": median(r["candidate_word_prob"] for r in rows),
                    "median_direct_mass": median(candidate_mass(r["direct_logp"]) for r in rows),
                    "most_common_tokens": Counter(r["direct_top"] for r in rows).most_common(5),
                }
    p.write_json(directory / "phase62a_summary.json", summary)
    md = render(summary)
    (directory / "phase62a_summary.md").write_text(md, encoding="utf-8")
    print(md)
