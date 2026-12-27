"""Local evaluation of the 2 × 2 evidence experiment. No model, downloaded videos or GPU required."""

from __future__ import annotations

import json
import math
from collections import Counter

import torch

from jepacodec.benchmarks import paired_video_bootstrap_ci

from . import evidence as ev
from . import protocol as p
from . import qwen, video
from .prompts import candidate_mass
from .report import arm_metrics, name, select

BOUNDARIES = {"direct": "direct_logp", "candidate": "logp"}
DEPTHS = {p.FIVE: 5, p.TEN: 10}
COMPARISONS = (
    ("8_low", "2_low"),
    ("2_high", "2_low"),
    ("8_high", "2_low"),
    ("8_low", "2_high"),
    ("8_high", "2_high"),
    ("8_high", "8_low"),
)
ARCHIVE = p.RESULTS / "phase62a_prime_rtx6000"


def trial_key(row):
    return row["source"], row["query"], row["arm"], row["perm"], tuple(row["order"])


def validate(plan, meta, rows):
    """Require the full Cartesian product including the swap trials before reading labels."""
    questions = plan["questions"]
    groups = p.grouped(questions)
    if (meta["sha256"], meta["model"], meta["revision"]) != (p.digest(plan), qwen.MODEL, qwen.REVISION):
        raise ValueError("Wrong model or frozen inputs")
    if (
        meta["views"] != {v: list(pair) for v, pair in ev.VIEWS.items()}
        or meta["offsets"] != {str(n): list(times) for n, times in ev.OFFSETS.items()}
        or meta["candidate_prefix"] is not True
    ):
        raise ValueError("Wrong sampling or scoring protocol")
    if meta["videos"].keys() != groups.keys():
        raise ValueError("Incomplete video coverage")
    checks = meta["parity"]
    expected = {(view, arm) for view in ev.VIEWS for arm in DEPTHS}
    if (
        len(checks) != len(expected)
        or {(r["view"], r["arm"]) for r in checks} != expected
        or any(
            r["n"] != 1 or r["argmax_agree"] != r["n"] or not 0 <= r["max_abs_logp_diff"] <= 0.25
            for r in checks
        )
    ):
        raise ValueError("Invalid parity checks")
    for vid, ids in groups.items():
        info = meta["videos"][vid]
        times = ev.requested_times(plan, ids)
        if (
            info["times"] != times
            or len(info["actual"]) != len(times)
            or any(not abs(t - u) <= 0.15 for t, u in zip(times, info["actual"]))
            or info["actual"] != sorted(info["actual"])
            or info["low_size"] != list(video.preview_size(*info["source_size"]))
        ):
            raise ValueError(f"Bad timestamps or grid in {vid}")
        if info["rows"] != dict.fromkeys(ev.VIEWS, len(ev.evidence_trials(plan, ids))):
            raise ValueError(f"Missing view in {vid}")

    templates = {t.key(): t.record() for t in ev.evidence_trials(plan, questions)}
    by_view = {view: {} for view in ev.VIEWS}
    for r in rows:
        view, key = r["view"], trial_key(r)
        trial = templates.get(key)
        if (
            view not in ev.VIEWS
            or not trial
            or key in by_view[view]
            or any(r[k] != v for k, v in trial.items())
        ):
            raise ValueError(f"Duplicate or unplanned trial in {view}: {key}")
        count, scale = ev.VIEWS[view]
        w, h = meta["videos"][questions[r["source"]]["video_id"]]["low_size"]
        total = count * len(r["order"]) * scale**2 * (w // 32) * (h // 32)
        if (
            r["visual_tokens"] != total
            or not total < r["tokens"] <= r["padded_tokens"]
            or not all(math.isfinite(r[k]) and r[k] > 0 for k in ("prepare_ms", "prefill_ms"))
        ):
            raise ValueError(f"Bad token or timing accounting in {view}: {key}")
        for field in BOUNDARIES.values():
            if len(r[field]) != len(r["labels"]):
                raise ValueError("Wrong number of label scores")
            mass = candidate_mass(r[field])
            if field == "logp" and not math.isclose(mass, r["mass"]):
                raise ValueError("Corrupt label mass")
        if (
            not 0 <= r["candidate_word_prob"] <= 1
            or candidate_mass(r["direct_logp"]) + r["candidate_word_prob"] > 1.00001
        ):
            raise ValueError("Invalid response boundary probabilities")
        by_view[view][key] = r
    if any(batch.keys() != templates.keys() for batch in by_view.values()):
        raise ValueError("Missing trials")
    for key in templates:
        if by_view["8_low"][key]["visual_tokens"] != by_view["2_high"][key]["visual_tokens"]:
            raise ValueError("Mismatched equal-token comparison")
    return by_view


def replay_check(meta, rows):
    """Compare the baseline at both causal positions with both archived runs."""
    result = {}
    # Token IDs are recorded on use. Only the old pointwise arm scored Y and N.
    labels = {label for row in rows.values() for label in row["labels"]}
    for boundary, sub in (("direct", "out"), ("candidate", "format_check")):
        root = ARCHIVE / sub
        old = json.loads((root / "run.json").read_text(encoding="utf-8"))
        for k in ("sha256", "model", "revision"):
            if meta[k] != old[k]:
                raise ValueError(f"Reference run differs in {k}")
        if meta["token_ids"] != {label: old["token_ids"][label] for label in labels}:
            raise ValueError("Reference run differs in listwise token IDs")
        prev = {trial_key(r): r for r in p.read_lines(root / "scores.jsonl") if r["arm"] in ev.ARMS}
        if prev.keys() != rows.keys():
            raise ValueError("Different archived trial set")
        deltas, changed = [], Counter()
        for key, row in rows.items():
            a, b = prev[key], row[BOUNDARIES[boundary]]
            if a["labels"] != row["labels"] or a["visual_tokens"] != row["visual_tokens"]:
                raise ValueError("Archived baseline uses other labels or inputs")
            deltas.append(max(abs(l - r) for l, r in zip(a["logp"], b, strict=True)))
            if a["logp"].index(max(a["logp"])) != b.index(max(b)):
                changed[name(row["arm"], row["perm"])] += 1
        result[boundary] = {
            "trials": len(rows),
            "exact": deltas.count(0),
            "max_abs_delta": max(deltas),
            "different_picks": dict(changed),
        }
    deltas = []
    for vid, info in old["videos"].items():
        new = meta["videos"][vid]
        actual = dict(zip(new["times"], new["actual"], strict=True))
        deltas.extend(
            abs(actual[t] - u)
            for t, u in zip(info["times"], info["stats"]["actual_timestamps_sec"], strict=True)
        )
    result["timestamps"] = {
        "n": len(deltas),
        "different": sum(d > 1e-9 for d in deltas),
        "max_abs_s": max(deltas),
    }
    return result


def hits(questions, truth, choices):
    return {
        eid
        for eid, idx in choices.items()
        if idx in p.hit_indices(questions[eid]["centers"], truth[eid]["ref"])
    }


def paired(groups, a, b):
    """Paired localization changes for a vs b on the same questions."""

    def records(correct):
        return [
            {"video_id": vid, "example_id": eid, "correct": eid in correct}
            for vid, ids in groups.items()
            for eid in ids
        ]

    ci = paired_video_bootstrap_ci(records(a), records(b), n_boot=10000, seed=42)
    video_deltas = {vid: len(a.intersection(ids)) - len(b.intersection(ids)) for vid, ids in groups.items()}
    net = len(a) - len(b)
    return {
        "fixed": sorted(a - b),
        "broken": sorted(b - a),
        "net": net,
        "delta_pp": 100 * ci["diff"],
        "ci95_pp": [100 * ci["ci95_lo"], 100 * ci["ci95_hi"]],
        "videos": video_deltas,
        "gains": sum(d > 0 for d in video_deltas.values()),
        "losses": sum(d < 0 for d in video_deltas.values()),
        "min_leave_one_out": net - max(video_deltas.values()),
    }


def preview_targets(questions, truth, meta, n_frames):
    """Preview coverage uses the actual decoded presentation times for this view."""
    actual = {
        vid: dict(zip(info["times"], info["actual"], strict=True)) for vid, info in meta["videos"].items()
    }

    def targets(eid, query):
        lo, hi = truth[query]["ref"]
        q = questions[eid]
        timing = actual[q["video_id"]]
        return {
            i
            for i, c in enumerate(q["centers"])
            if any(lo - 5 <= timing[c + dt] <= hi + 5 for dt in ev.OFFSETS[n_frames])
        }

    return targets


def swaps_by_order(plan, truth, choices, swaps, targets):
    rows = []
    for order in (0, 1):
        cases = []
        for eid, other, perm in swaps:
            if perm != order:
                continue
            centers = plan["questions"][eid]["centers"][:5]
            x = choices[name(p.FIVE, perm)][eid]
            y = swaps[eid, other, perm]
            a, b = (p.hit_indices(centers, truth[q]["ref"]) for q in (eid, other))
            shown = all(bool(targets(eid, q) & set(range(5))) for q in (eid, other))
            cases.append(
                {
                    "source": eid,
                    "query": other,
                    "original": x,
                    "swapped": y,
                    "changed": x != y,
                    "both": x in a and y in b,
                    "reversed": x in b and y in a,
                    "preview_covered": shown,
                }
            )
        rows.append(
            {
                "n": len(cases),
                **{k: sum(r[k] for r in cases) for k in ("changed", "both", "reversed", "preview_covered")},
                "both_visible": sum(r["both"] and r["preview_covered"] for r in cases),
                "pairs": cases,
            }
        )
    correct = [{(r["source"], r["query"]) for r in s["pairs"] if r["both"]} for s in rows]
    return {"orders": rows, "stable": sorted(correct[0] & correct[1])}


def compute(plan, meta, rows):
    torch.set_num_threads(1)
    by_view = validate(plan, meta, rows)
    questions = plan["questions"]
    groups = p.grouped(questions)
    _, truth = p.dev_rows()
    audit = p.audit(plan, truth)
    replay = replay_check(meta, by_view["2_low"])
    large = {e for vid, ids in groups.items() if meta["videos"][vid]["source_size"][1] >= 720 for e in ids}
    base = {e: 0 for e in questions}
    fusion = hits(questions, truth, base)
    result = {
        "audit": audit,
        "replay": replay,
        "n_large": len(large),
        "fusion": arm_metrics(questions, truth, base),
        "views": {},
        "contrasts": {},
    }
    correct = {}
    for view, raw in by_view.items():
        targets = preview_targets(questions, truth, meta, ev.VIEWS[view][0])
        shown = {e: targets(e, e) for e in questions}
        table = result["views"][view] = {
            "preview_coverage": {
                k: sum(bool(s & set(range(k))) for s in shown.values()) for k in DEPTHS.values()
            }
        }
        for boundary, field in BOUNDARIES.items():
            values = [{**r, "logp": r[field], "mass": candidate_mass(r[field])} for r in raw.values()]
            choices, swaps, costs = select(values)
            metrics = {}
            for arm, picks in choices.items():
                good = correct[view, boundary, arm] = hits(questions, truth, picks)
                m = arm_metrics(questions, truth, picks)
                m.update(
                    preview_hits=sum(i in shown[e] for e, i in picks.items()),
                    large_source_hits=len(good & large),
                    small_source_hits=len(good - large),
                    fallback_upper=len(good | fusion),
                )
                metrics[arm] = m
            agreement = {
                a: sum(choices[name(a, 0)][e] == choices[name(a, 1)][e] for e in questions) for a in DEPTHS
            }
            table[boundary] = {
                "metrics": metrics,
                "agreement": agreement,
                "costs": costs,
                "swaps": swaps_by_order(plan, truth, choices, swaps, targets),
                "selections_zero_based": choices,
            }
    for boundary in BOUNDARIES:
        comparisons = result["contrasts"][boundary] = {}
        for arm in DEPTHS:
            for order in (0, 1):
                k = name(arm, order)
                comparisons[k] = {
                    f"{a}_vs_{b}": paired(groups, correct[a, boundary, k], correct[b, boundary, k])
                    for a, b in COMPARISONS
                }
    videos = meta["videos"].values()
    result["run"] = {
        key: meta[key] for key in ("gpu", "elapsed_s", "peak_bytes", "model", "revision", "parity")
    }
    result["run"].update(
        frames=sum(len(v["times"]) for v in videos),
        max_error_s=max(abs(t - u) for v in videos for t, u in zip(v["times"], v["actual"])),
        decoded=sum(v["frames_decoded"] for v in videos),
        seeks=sum(v["seeks"] for v in videos),
        decode_resize_s=sum(v["decode_resize_s"] for v in videos),
        vision_s={k: sum(v["vision_s"][k] for v in videos) for k in ("1", "2")},
        rows=len(rows),
        visual_tokens=sum(r["visual_tokens"] for r in rows),
    )
    return result


def render(summary):
    r, base = summary["run"], summary["fusion"]["hits"]
    lines = [
        "# Phase 6.2 · Can richer previews identify the correct occurrence?",
        "",
        (
            "This development experiment measures reference localization on the same 123 questions from 13 videos. "
            f"The fused index gets {base} hits at rank one. Five and ten candidates cover 66 and 81 references. "
            "Each 20-second window is judged with the same eight-midpoint rule in every condition. "
            "The verifier saw two or eight frames per window. No answer generation was evaluated."
        ),
        "",
        (
            "The main comparison uses ten candidates, the first slot ordering (p0), and the original "
            "`Answer:` boundary. The second ordering (p1) and `Answer: Candidate` boundary are reported separately. "
            "Eight smaller frames and two larger frames require the same visual token count."
        ),
    ]
    for boundary, title in (("direct", "Original scoring"), ("candidate", "Response-format sensitivity")):
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                (
                    "| Choices | View | Hits p0 | Hits p1 | Same pick | Fusion hits kept | Fixed / lost vs Fusion | "
                    "Recovered / 37 | No OCR / 89 | Shown hits | Label mass |"
                ),
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, depth in DEPTHS.items():
            for view, entry in summary["views"].items():
                run = entry[boundary]
                m, repeat = (run["metrics"][name(arm, j)] for j in (0, 1))
                mass = run["costs"][name(arm, 0)]["mass_median"]
                lines.append(
                    f"| {depth} | {view} | {m['hits']} | {repeat['hits']} | {run['agreement'][arm]} | "
                    f"{m['retained']} | {len(m['fixed'])} / {len(m['broken'])} | {m['recoverable']} | "
                    f"{m['no_ocr']} | {m['preview_hits']} | {mass:.3f} |"
                )
        lines.extend(
            [
                "",
                (
                    "All counts use the first order unless marked. Shown hits require a decoded preview "
                    "timestamp inside the reference tolerance. Label mass is the median sum of allowed "
                    "letter probabilities over the full vocabulary. The historical no-OCR and recoverable subsets overlap."
                ),
                "",
                "### Paired changes at ten candidates",
                "",
                (
                    "| First view vs second | Gained / lost | Net hits p0 | Net hits p1 | Change p0 (pp) | "
                    "95% interval (pp) | Videos up / down | Worst net omitting one video |"
                ),
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a, b in COMPARISONS:
            c, d = (summary["contrasts"][boundary][name(p.TEN, j)][f"{a}_vs_{b}"] for j in (0, 1))
            lo, hi = c["ci95_pp"]
            lines.append(
                f"| {a} vs {b} | {len(c['fixed'])} / {len(c['broken'])} | {c['net']:+} | {d['net']:+} | "
                f"{c['delta_pp']:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {c['gains']} / {c['losses']} | "
                f"{c['min_leave_one_out']:+} |"
            )
        lines.extend(
            [
                "",
                (
                    "Intervals use 10,000 paired bootstrap draws over videos. The contrasts share questions "
                    "and are exploratory. Per-video differences and all five-candidate contrasts are in the JSON file."
                ),
                "",
                "### Swapping the question while holding the five clips fixed",
                "",
                "| View | Both previews covered | Changed p0 | Both right p0 | Changed p1 | Both right p1 | Both right in both orders |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for view, entry in summary["views"].items():
            swaps = entry[boundary]["swaps"]
            x, y = swaps["orders"]
            lines.append(
                f"| {view} | {x['preview_covered']} | {x['changed']} | {x['both']} | "
                f"{y['changed']} | {y['both']} | {len(swaps['stable'])} |"
            )
        lines.extend(
            [
                "",
                (
                    "There are 43 directed pairs with disjoint reference windows. They share 31 source lists. "
                    "Joint success means that the original and swapped questions both led to a correct selection."
                ),
            ]
        )
    large = summary["n_large"]
    lines.extend(
        [
            "",
            "## Image detail and cost",
            "",
            (
                "Each large preview doubles both dimensions. Four videos have 360-pixel source height, "
                "so scaling them up cannot recover absent information. Nine videos have source height of at least 720 pixels. "
                "The following rows use the primary ten-candidate comparison."
            ),
            "",
            (
                f"| View | Source ≥720p / {large} | Source 360p / {123 - large} | Lists with a preview hit | "
                "Mean visual tokens | Prepare ms | Prefill ms |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for view, entry in summary["views"].items():
        key = name(p.TEN, 0)
        m = entry["direct"]["metrics"][key]
        cost = entry["direct"]["costs"][key]
        lines.append(
            f"| {view} | {m['large_source_hits']} | {m['small_source_hits']} | {entry['preview_coverage'][10]} | "
            f"{cost['visual_tokens']:.0f} | {cost['prepare_ms']:.1f} | {cost['prefill_ms']:.1f} |"
        )
    lines.extend(
        [
            "",
            (
                "The two scoring boundaries share a forward pass. Synchronized prefill timings omit "
                "shared decode, vision processing, and the diagnostic extra output projection. Batch size "
                "varies with prompt length. Timing is an amortized measurement per question."
            ),
            "",
            "## Replay and integrity",
            "",
        ]
    )
    for boundary in BOUNDARIES:
        check = summary["replay"][boundary]
        lines.append(
            f"- {boundary} baseline vs archive — exact scores for {check['exact']}/{check['trials']} trials, "
            f"{sum(check['different_picks'].values())} changed picks, "
            f"maximum absolute log probability difference {check['max_abs_delta']:.6g}."
        )
    ts = summary["replay"]["timestamps"]
    lines.extend(
        [
            (
                f"- Baseline decoded times vs archive — {ts['different']} of {ts['n']} changed, "
                f"maximum shift {1000 * ts['max_abs_s']:.3f} ms."
            ),
            (
                f"- Native vs cached scoring — {len(r['parity'])} checks with matching selections, "
                f"maximum absolute log probability difference {max(t['max_abs_logp_diff'] for t in r['parity']):.6g}."
            ),
            (
                f"- {r['rows']:,} trials with {r['visual_tokens']:,} visual tokens from {r['frames']:,} timestamp requests. "
                f"Maximum frame error was {1000 * r['max_error_s']:.2f} ms across {r['decoded']:,} decoded frames and {r['seeks']:,} seeks."
            ),
            (
                f"- {r['gpu']}, {r['elapsed_s']:.1f} s including model load, "
                f"peak allocation {r['peak_bytes'] / 2**30:.2f} GiB."
            ),
            "",
            "See the [frozen protocol](../protocol.md) for the planned contrasts and scope.",
            "",
        ]
    )
    return "\n".join(lines)


def report(plan, directory):
    rows = p.read_lines(directory / "scores.jsonl")
    meta = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    summary = compute(plan, meta, rows)
    md = render(summary)
    p.write_json(directory / "summary.json", summary)
    (directory / "summary.md").write_text(md, encoding="utf-8")
    print(md)
