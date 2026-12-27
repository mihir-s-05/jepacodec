"""Join blinded two-clip scores with local references and resample source videos."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from statistics import mean, median

import torch

from . import pairs as pair
from . import protocol as p
from . import qwen, video
from .prompts import candidate_mass

BOUNDARIES = {"candidate": "logp", "direct": "direct_logp"}
ARMS = ("eight", "two", "blind", "shuffled")


def validate(spec, meta, rows):
    """Check the full design, including all controls, before evaluating selections."""
    if (
        meta["sha256"] != p.digest(spec)
        or meta["sha256"] != pair.PIN
        or (meta["model"], meta["revision"]) != (qwen.MODEL, qwen.REVISION)
        or meta["candidate_prefix"] is not True
        or meta["offsets"] != {str(n): list(d) for n, d in pair.OFFSETS.items()}
        or meta["token_ids"] != {"A": 362, "B": 425}
    ):
        raise ValueError("Unexpected model, pairs, offsets or tokens")
    checks = meta["parity"]
    if (
        len(checks) != 2
        or {x["arm"] for x in checks} != {"eight", "two"}
        or any(
            x["n"] != 4 or x["argmax_agree"] != 4 or not 0 <= x["max_abs_logp_diff"] <= 0.25 for x in checks
        )
    ):
        raise ValueError("Native parity failed")
    groups = pair.grouped_pairs(spec)
    if meta["videos"].keys() != groups.keys():
        raise ValueError("Incomplete video set")
    for vid, keys in groups.items():
        info = meta["videos"][vid]
        if (
            info["times"] != pair.timestamps(spec, keys)
            or info["low_size"] != list(video.preview_size(*info["source_size"]))
            or len(info["times"]) != len(info["actual"])
            or info["actual"] != sorted(info["actual"])
            or any(not abs(a - b) <= 0.15 for a, b in zip(info["times"], info["actual"]))
            or info["rows"] != dict(Counter(t.arm for t in pair.trials(spec, keys)))
        ):
            raise ValueError(f"Invalid decode or coverage for {vid}")
    jobs = {t.key(): t.record() for t in pair.trials(spec, spec["pairs"])}
    runs = defaultdict(list)
    for r in rows:
        key = r["source"], r["query"], r["arm"], r["perm"], tuple(r["order"])
        expected = jobs.pop(key, None)
        if not expected or any(r[k] != v for k, v in expected.items()):
            raise ValueError(f"Unexpected or repeated presentation {key}")
        q = spec["pairs"][r["source"]]["question"]
        w, h = meta["videos"][spec["questions"][q]["video_id"]]["low_size"]
        tokens = w * h // 1024 * 2 * pair.FRAMES[r["arm"]]
        if (
            tokens != r["visual_tokens"]
            or not tokens < r["tokens"] <= r["padded_tokens"]
            or not all(math.isfinite(r[k]) and r[k] > 0 for k in ("prepare_ms", "prefill_ms"))
        ):
            raise ValueError("Incorrect grid, token or time accounting")
        if (
            any(len(r[k]) != 2 for k in BOUNDARIES.values())
            or not math.isclose(r["mass"], candidate_mass(r["logp"]))
            or not 0 <= r["candidate_word_prob"] <= 1
            or candidate_mass(r["direct_logp"]) + r["candidate_word_prob"] > 1.00001
        ):
            raise ValueError("Invalid scores or response mass")
        runs[key[:3]].append(r)
    if jobs:
        raise ValueError(f"Missing {len(jobs)} presentations")
    for group in runs.values():
        group.sort(key=lambda row: row["perm"])
        if [r["perm"] for r in group] != list(range(4)):
            raise ValueError("Incomplete order and letter crossing")
    return runs


def pick(row, field):
    """Return the chronological clip index. A tie goes to the left slot."""
    lp = row[field]
    return row["order"][int(lp[1] > lp[0])]


def changes(outcomes, base):
    return {
        "hits": sum(outcomes.values()),
        "kept": sum(ok and base[e] for e, ok in outcomes.items()),
        "rescued": sum(ok and not base[e] for e, ok in outcomes.items()),
        "lost": sum(not ok and base[e] for e, ok in outcomes.items()),
    }


def paired_delta(values, videos):
    """Bootstrap question-level differences, including fractional correctness, as video clusters."""
    vids = sorted({videos[e] for e in values})
    sizes = Counter(videos[e] for e in values)
    delta = {v: sum(x for e, x in values.items() if videos[e] == v) for v in vids}
    gen = torch.Generator().manual_seed(42)
    draw = torch.randint(0, len(vids), (10000, len(vids)), generator=gen)
    sums = torch.tensor([delta[v] for v in vids], dtype=torch.float64)
    counts = torch.tensor([sizes[v] for v in vids], dtype=torch.float64)
    samples = 100 * sums[draw].sum(1) / counts[draw].sum(1)
    ci = torch.quantile(samples, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return {
        "delta_pp": 100 * mean(values.values()),
        "ci95_pp": ci,
        "net_by_video": delta,
        "improved_videos": sum(d > 0 for d in delta.values()),
        "worse_videos": sum(d < 0 for d in delta.values()),
    }


def evaluate(records, field):
    """Summarize each question before computing differences so repeats do not inflate n."""
    n = len(records)
    base = {e: r["index"] in r["valid"] for e, r in records.items()}
    picks, correct, consensus = {}, {}, {}
    left, letter_a, ties = 0, 0, 0
    masses, costs, tokens = [], [], []
    for e, r in records.items():
        group = r["rows"]
        seq = picks[e] = [pick(row, field) for row in group]
        correct[e] = [i in r["valid"] for i in seq]
        unanimous = all(i != r["index"] for i in seq) and all(z[field][0] != z[field][1] for z in group)
        consensus[e] = 1 - r["index"] if unanimous else r["index"]
        for row, choice in zip(group, seq):
            slot = row["order"].index(choice)
            left += slot == 0
            letter_a += row["labels"][slot] == "A"
            ties += row[field][0] == row[field][1]
            masses.append(candidate_mass(row[field]))
            costs.append(row["prefill_ms"])
            tokens.append(row["visual_tokens"])
    per = [changes({e: v[i] for e, v in correct.items()}, base) for i in range(4)]
    scores = {e: sum(v) / 4 for e, v in correct.items()}
    final = {e: c in records[e]["valid"] for e, c in consensus.items()}
    result = {
        "n": n,
        "per_presentation": per,
        "mean_counts": {k: mean(x[k] for x in per) for k in per[0]},
        "accuracy": mean(scores.values()),
        "both_ab_correct": sum(a and b for a, b, _, _ in correct.values()),
        "all_correct": sum(all(v) for v in correct.values()),
        "never_correct": sum(not any(v) for v in correct.values()),
        "same_after_reorder": sum((a == b) + (c == d) for a, b, c, d in picks.values()),
        "same_after_relabel": sum((a == c) + (b == d) for a, b, c, d in picks.values()),
        "same_all": sum(len(set(v)) == 1 for v in picks.values()),
        "left": left,
        "letter_a": letter_a,
        "ties": ties,
        "mass_median": median(masses),
        "mean_prefill_ms": mean(costs),
        "mean_visual_tokens": mean(tokens),
        "unanimous_override": {
            **changes(final, base),
            "changed": sum(c != records[e]["index"] for e, c in consensus.items()),
            "rescued_ids": sorted(e for e in final if final[e] and not base[e]),
            "lost_ids": sorted(e for e in final if not final[e] and base[e]),
        },
        "picks_in_time_order": picks,
    }
    return result, scores, {e: int(final[e]) - int(base[e]) for e in base}


def compare(spec, subset, plan, truth, runs, field):
    examples, baseline, vids = {}, {}, {}
    for e, key in subset.items():
        centers = spec["pairs"][key]["centers"]
        valid = p.hit_indices(centers, truth[e]["ref"])
        first = centers.index(plan["questions"][e]["centers"][0])
        examples[e] = {"valid": valid, "index": first}
        baseline[e] = int(first in valid)
        vids[e] = spec["questions"][e]["video_id"]
    summaries, scores = (
        {},
        {"fusion": baseline, "chance": {e: len(r["valid"]) / 2 for e, r in examples.items()}},
    )
    for arm in ARMS:
        records = {}
        for e, key in subset.items():
            query = {"blind": None, "shuffled": spec["shuffled"][e]}.get(arm, e)
            records[e] = {**examples[e], "rows": runs[key, query, arm]}
        summaries[arm], scores[arm], override = evaluate(records, field)
        if arm == "eight":
            decision = paired_delta(override, vids)
    contrasts = {
        name: paired_delta({e: scores["eight"][e] - x for e, x in values.items()}, vids)
        for name, values in scores.items()
        if name != "eight"
    }
    contrasts["override_vs_fusion"] = decision
    return {"n": len(subset), "fusion": sum(baseline.values()), "arms": summaries, "contrasts": contrasts}


def swap_check(spec, truth, runs, field):
    cases = []
    for key, t in spec["pairs"].items():
        q = t["question"]
        for other in t["swaps"]:
            first, second = [p.hit_indices(t["centers"], truth[e]["ref"]) for e in (q, other)]
            if len(first) != 1 or second != {0, 1} - first:
                raise ValueError("Invalid swap targets")
            a = [pick(r, field) for r in runs[key, q, "eight"]]
            b = [pick(r, field) for r in runs[key, other, "swap"]]
            cases.append(
                {
                    "pair": key,
                    "other": other,
                    "both": [x in first and y in second for x, y in zip(a, b)],
                    "changed": [x != y for x, y in zip(a, b)],
                }
            )
    return {
        "n": len(cases),
        "both": [sum(c["both"][i] for c in cases) for i in range(4)],
        "changed": [sum(c["changed"][i] for c in cases) for i in range(4)],
        "stable": sum(all(c["both"]) for c in cases),
        "cases": cases,
    }


def coverage(spec, cohorts, truth, meta):
    times = {v: dict(zip(z["times"], z["actual"], strict=True)) for v, z in meta["videos"].items()}
    summary = {}
    for name, ids in cohorts.items():
        by_count = summary[name] = {}
        for count, deltas in pair.OFFSETS.items():
            any_hit, different = 0, 0
            for e, key in ids.items():
                actual = times[spec["questions"][e]["video_id"]]
                lo, hi = truth[e]["ref"]
                centers = spec["pairs"][key]["centers"]
                available = {
                    i for i, t in enumerate(centers) if any(lo - 5 <= actual[t + d] <= hi + 5 for d in deltas)
                }
                any_hit += bool(available)
                different += available != p.hit_indices(centers, (lo, hi))
            by_count[str(count)] = {"pairs_near_reference": any_hit, "changed_hit_sets": different}
    return summary


def retrieval_breakdown(spec, cohorts, plan, truth, result):
    """Descriptive follow-up. Explain the change in available competitors without refitting a rule."""
    diag = result["diagnostic"]["arms"]["eight"]
    natural = result["natural"]["arms"]["eight"]
    ranks = {}
    shared = []
    for e, key in cohorts["diagnostic"].items():
        ranked = plan["questions"][e]["centers"]
        valid = p.hit_indices(ranked, truth[e]["ref"])
        if e in diag["unanimous_override"]["rescued_ids"]:
            ranks[e] = min(valid) + 1
        if key == cohorts["natural"][e]:
            centers = spec["pairs"][key]["centers"]
            hits = p.hit_indices(centers, truth[e]["ref"])
            picks = diag["picks_in_time_order"][e]
            if len(hits) != 1 or picks != natural["picks_in_time_order"][e]:
                raise ValueError("Shared pair lost its unique target or matched selections")
            shared.append((0 in valid, sum(i in hits for i in picks)))
    return {
        "shared_n": len(shared),
        "shared_fusion_hits": sum(first for first, _ in shared),
        "shared_correct_presentations": sum(count for _, count in shared),
        "diagnostic_rescue_ranks": ranks,
    }


def compute(spec, cohorts, plan, truth, meta, rows):
    torch.set_num_threads(1)
    runs = validate(spec, meta, rows)
    audit = pair.audit(spec, cohorts, plan, truth)
    values = meta["videos"].values()
    run = {k: meta[k] for k in ("model", "revision", "gpu", "elapsed_s", "peak_bytes", "parity")}
    run.update(
        decoded=sum(v["frames_decoded"] for v in values),
        seeks=sum(v["seeks"] for v in values),
        max_error_s=max(abs(a - b) for v in values for a, b in zip(v["times"], v["actual"])),
        visual_tokens=sum(row["visual_tokens"] for row in rows),
    )
    result = {"audit": audit, "run": run, "preview_coverage": coverage(spec, cohorts, truth, meta)}
    for b, field in BOUNDARIES.items():
        result[b] = {name: compare(spec, ids, plan, truth, runs, field) for name, ids in cohorts.items()}
        result[b]["swaps"] = swap_check(spec, truth, runs, field)
    result["descriptive"] = retrieval_breakdown(spec, cohorts, plan, truth, result["candidate"])
    return result


def render(s):
    lines = [
        "# Phase 6.2 · Can Qwen choose between two clips?",
        "",
        (
            "Correctness means selecting a 20-second clip near the reference event. The diagnostic includes 81 "
            "questions with exactly one valid choice. The natural test uses the first two retrieval results on all "
            "123 questions. The [protocol](../protocol.md) defines the cohorts, controls and prespecified rule."
        ),
        "",
        (
            "Each column P0 through P3 counts hits on the same questions. P0 and P1 show labels A then B with "
            "the two clips reversed. P2 and P3 repeat those orders with labels B then A. The primary score "
            "averages correctness over the four presentations of each question before averaging over questions."
        ),
    ]
    labels = {
        "eight": "8 frames",
        "two": "2 frames",
        "blind": "No question",
        "shuffled": "Different question",
    }
    for b, title in (
        ("candidate", "Primary scoring after `Answer: Candidate`"),
        ("direct", "Sensitivity after `Answer:`"),
    ):
        lines.extend(["", "## " + title])
        for name, caption in (("diagnostic", "One valid clip per pair"), ("natural", "Top two from Fusion")):
            c = s[b][name]
            n = c["n"]
            lines.extend(
                [
                    "",
                    f"### {caption} · {n} questions",
                    "",
                    "| Setting | P0 | P1 | P2 | P3 | Mean hits | Accuracy | Both AB right | All four right | All four wrong | Same clip all four |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for k, v in c["arms"].items():
                hits = " | ".join(str(d["hits"]) for d in v["per_presentation"])
                lines.append(
                    f"| {labels[k]} | {hits} | {v['mean_counts']['hits']:.2f} | {v['accuracy']:.1%} | "
                    f"{v['both_ab_correct']} | {v['all_correct']} | {v['never_correct']} | {v['same_all']} |"
                )
            a = c["arms"]["eight"]
            lines.extend(
                [
                    "",
                    f"Fusion starts with {c['fusion']} hits. The following changes use eight frames with the correct question.",
                    "",
                    "| Decision | Hits | Original hits kept | Rescues | Losses |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            names = [f"P{i}" for i in range(4)] + ["Four-presentation mean", "Override only if unanimous"]
            for label, count in zip(
                names, [*a["per_presentation"], a["mean_counts"], a["unanimous_override"]]
            ):
                cells = " | ".join(f"{count[k]:g}" for k in ("hits", "kept", "rescued", "lost"))
                lines.append(f"| {label} | {cells} |")
            lines.extend(
                [
                    "",
                    (
                        f"Holding the letters fixed and reversing the order kept the same clip in {a['same_after_reorder']}/{2 * n} "
                        f"comparisons. Changing the letters alone kept it in {a['same_after_relabel']}/{2 * n}. "
                        f"Of {4 * n} selections, {a['left']} used the left slot, {a['letter_a']} used A and {a['ties']} tied. "
                        f"Median probability mass on the two letters was {a['mass_median']:.4f}."
                    ),
                    "",
                    "| Paired comparison | Difference (percentage points) | 95% interval | Videos up / down |",
                    "|---|---:|---:|---:|",
                ]
            )
            contrasts = {
                "chance": "Eight vs random choice",
                "fusion": "Eight vs Fusion",
                "two": "Eight vs two",
                "blind": "Eight vs no question",
                "shuffled": "Eight vs different question",
                "override_vs_fusion": "Unanimous rule vs Fusion",
            }
            for key, label in contrasts.items():
                x = c["contrasts"][key]
                lo, hi = x["ci95_pp"]
                lines.append(
                    f"| {label} | {x['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                    f"{x['improved_videos']} / {x['worse_videos']} |"
                )
        swap = s[b]["swaps"]
        changed = " | ".join(map(str, swap["changed"]))
        both = " | ".join(map(str, swap["both"]))
        lines.extend(
            [
                "",
                "### Same clips with opposite target questions",
                "",
                f"| Outcome across {swap['n']} pairs | P0 | P1 | P2 | P3 |",
                "|---|---:|---:|---:|---:|",
                f"| Changed choice | {changed} |",
                f"| Both choices correct | {both} |",
                "",
                f"Qwen got both questions right in all four presentations for {swap['stable']} of {swap['n']} pairs.",
            ]
        )
    r = s["run"]
    coverage = s["preview_coverage"]["diagnostic"]
    d = s["descriptive"]
    ranks = sorted(d["diagnostic_rescue_ranks"].values())
    lines.extend(
        [
            "",
            "## Where the comparisons overlap",
            "",
            (
                f"This descriptive follow-up uses the primary eight-frame scores. In {d['shared_n']} pairs, "
                "Fusion’s actual top two already had exactly one valid clip. On these identical pairs, "
                f"Fusion’s first choice was right {d['shared_fusion_hits']} times. Qwen averaged "
                f"{d['shared_correct_presentations'] / 4:g} hits across the four presentations."
            ),
            "",
            (
                f"The unanimous rule rescued {len(ranks)} diagnostic misses. Of those, "
                f"{ranks.count(2)} had their first valid clip at rank two. "
                f"The rest needed a deeper candidate. The sorted ranks were {', '.join(map(str, ranks))}."
            ),
            "",
            "## Checks and scope",
            "",
            (
                "Paired intervals resample 13 whole videos 10,000 times. For random choice, each pair contributes its "
                "number of valid clips divided by two. The comparisons overlap. All controls use the original target "
                "except the deliberate opposite-target question swaps."
            ),
            "",
            (
                f"Among the diagnostic pairs, {coverage['8']['pairs_near_reference']} "
                f"had a decoded timestamp within the reference tolerance at eight frames and "
                f"{coverage['2']['pairs_near_reference']} at two. Timing alone does not establish visibility of a cue."
            ),
            "",
            (
                f"The run used {s['audit']['unique_pairs']} distinct pairs, {s['audit']['jobs']:,} trials, "
                f"{r['visual_tokens']:,} visual tokens and {s['audit']['times']:,} timestamp requests. "
                f"The decoder read {r['decoded']:,} frames with {r['seeks']:,} seeks. Maximum timestamp error was "
                f"{r['max_error_s'] * 1000:.2f} ms. All eight native parity selections agreed with the cached path. "
                f"Maximum log probability difference was {max(z['max_abs_logp_diff'] for z in r['parity']):.6g}."
            ),
            "",
            (
                f"{r['gpu']}. Model loading and evaluation took {r['elapsed_s']:.1f} seconds and used "
                f"{r['peak_bytes'] / 2**30:.2f} GiB peak allocated GPU memory."
            ),
            "",
            (
                "The [JSON report](summary.json) includes trial-level choices by chronological clip index, "
                "per-video differences, swap details, costs and preview coverage."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def report(spec, cohorts, plan, truth, output):
    rows = p.read_lines(output / "scores.jsonl")
    meta = json.loads((output / "run.json").read_text(encoding="utf-8"))
    summary = compute(spec, cohorts, plan, truth, meta, rows)
    doc = render(summary)
    p.write_json(output / "summary.json", summary)
    (output / "summary.md").write_text(doc, encoding="utf-8")
    print(doc)
