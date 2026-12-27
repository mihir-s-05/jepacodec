"""Offline protocol, presentation and scoring tests for the two-clip diagnostic."""

from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_phase62a_verifier import load_plan
from phase62a import pairs, qwen
from phase62a import protocol as p
from phase62a.evidence import OFFSETS


@pytest.fixture(scope="module")
def frozen():
    plan = load_plan()
    _, truth = p.dev_rows()
    spec, cohorts = pairs.construct(plan, truth)
    assert spec == pairs.load()
    return spec, cohorts, plan, truth


def test_one_positive_uses_first_opposite_rank_and_natural_pairs_are_unmodified(frozen):
    spec, cohorts, plan, truth = frozen
    summary = pairs.audit(*frozen)
    assert (summary["unique_pairs"], summary["times"], summary["jobs"]) == (156, 2028, 2532)
    assert summary["by_arm"] == {"eight": 624, "two": 624, "shuffled": 624, "blind": 624, "swap": 36}
    diag, natural = cohorts["diagnostic"], cohorts["natural"]
    assert len(diag) == 81 and len(natural) == 123
    assert sum(natural[e] == key for e, key in diag.items()) == 48
    assert set(spec) == {"questions", "pairs", "shuffled"}
    for e, q in spec["questions"].items():
        assert set(q) == {"question", "choices", "file_bytes", "video_id"}
        centers = plan["questions"][e]["centers"]
        assert spec["pairs"][natural[e]]["centers"] == sorted(centers[:2])
        good = p.hit_indices(centers, truth[e]["ref"])
        assert (e in diag) == bool(good)
        if not good:
            continue
        pair = spec["pairs"][diag[e]]
        assert set(pair) == {"centers", "question", "swaps"}
        alt = (set(range(10)) - good) if 0 in good else good
        assert pair["centers"] == sorted((centers[0], centers[min(alt)]))
        own = p.hit_indices(pair["centers"], truth[e]["ref"])
        assert len(own) == 1
        for other in pair["swaps"]:
            assert spec["questions"][other]["video_id"] == q["video_id"]
            assert p.hit_indices(pair["centers"], truth[other]["ref"]) == {0, 1} - own


def test_trials_reverse_clips_not_frames_and_do_not_disclose_rank(frozen):
    spec = frozen[0]
    lookup = {**spec["questions"], **spec["pairs"]}
    for keys in pairs.grouped_pairs(spec).values():
        times = pairs.timestamps(spec, keys)
        index = {t: i for i, t in enumerate(times)}
        seen = Counter()
        for t in pairs.trials(spec, keys):
            pair = spec["pairs"][t.source]
            source = pair["question"]
            qid = {"blind": None, "shuffled": spec["shuffled"][source]}.get(t.arm, source)
            if t.arm == "swap":
                assert t.query in pair["swaps"]
            else:
                assert qid == t.query
            n = pairs.FRAMES[t.arm]
            parts = t.content(lookup, n_frames=n)[0]["content"]
            assert sum(z["type"] == "image" for z in parts) == 2 * n
            plain = "".join(z.get("text", "") for z in parts)
            assert t.source not in plain and source not in plain
            assert ("Possible answers:" in plain) == (t.query is not None)
            assert [z["text"].strip() for z in parts if z.get("text", "").startswith("\nCandidate")] == [
                f"Candidate {letter}:" for letter in t.labels
            ]
            frames = qwen.Frames(None, None, [], index, OFFSETS[n])
            displayed = [times[j] for j in frames.select(t, lookup)]
            assert displayed == [pair["centers"][j] + dt for j in t.order for dt in OFFSETS[n]]
            seen[t.source, t.arm, t.query, t.order, t.labels] += 1
        for src, arm, query, _, _ in seen:
            assert all(
                seen[src, arm, query, order, labels] == 1
                for order, labels in product(((0, 1), (1, 0)), ("AB", "BA"))
            )


def test_input_digest_and_missing_video_rejected_before_loading_model(frozen, tmp_path, monkeypatch):
    monkeypatch.setattr(pairs, "INPUT", tmp_path / "tampered.json")
    p.write_json(pairs.INPUT, {**frozen[0], "pairs": {}})
    with pytest.raises(ValueError, match="Unrecognized"):
        pairs.load()
    monkeypatch.setattr(qwen.Verifier, "load", lambda **kw: pytest.fail("model load"))
    with pytest.raises(FileNotFoundError):
        pairs.run(frozen[0], tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_single_scale_decoding_is_the_same_as_the_previous_low_view(tmp_path):
    av = pytest.importorskip("av")
    import numpy as np

    clip = tmp_path / "bars.mp4"
    with av.open(str(clip), "w") as file:
        stream = file.add_stream("mpeg4", rate=8)
        stream.width, stream.height = 640, 360
        for i in range(32):
            a = np.full((360, 640, 3), 3 * i, dtype=np.uint8)
            a[:, ::5, 1] = 192
            for packet in stream.encode(av.VideoFrame.from_ndarray(a, format="rgb24")):
                file.mux(packet)
        for packet in stream.encode():
            file.mux(packet)
    times = [0.125, 0.25, 0.75, 1.5, 3.5]
    dual, info = pairs.decode_views(clip, times)
    low, other = pairs.decode_views(clip, times, include_high=False)
    assert list(low) == [1]
    assert other["actual"] == info["actual"] == times
    for a, b in zip(dual[1], low[1], strict=True):
        assert np.array_equal(a, b)


def test_runner_emits_every_presentation_once_and_stops_on_parity_mismatch(frozen, monkeypatch, tmp_path):
    import torch

    spec = frozen[0]
    monkeypatch.setattr(pairs.video, "check_files", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1)
    monkeypatch.setattr(
        pairs,
        "decode_views",
        lambda path, times, include_high: (
            {1: [None] * len(times)},
            {"times": times, "low_size": [384, 224]},
        ),
    )
    verifier = SimpleNamespace(
        clock=pairs.time.perf_counter,
        token_ids={"A": 362, "B": 425},
        encode=lambda pics, ix, **kw: qwen.Frames(torch.empty(1), torch.empty((1, 84)), [], ix),
        parity=lambda jobs, *_: {"argmax_agree": len(jobs)},
    )

    def score(jobs, _, frames):
        assert len(jobs) == 4 and len({t.source for t in jobs}) == 1
        assert [t.perm for t in jobs] == list(range(4))
        assert frames.offsets == OFFSETS[pairs.FRAMES[jobs[0].arm]]
        return [t.record() for t in jobs]

    verifier.score = score
    monkeypatch.setattr(qwen.Verifier, "load", lambda **kw: verifier)
    pairs.run(spec, tmp_path, tmp_path / "out")
    rows = p.read_lines(tmp_path / "out/scores.jsonl")
    assert len(rows) == len(set(map(p.canonical, rows))) == 2532
    meta = json.loads((tmp_path / "out/run.json").read_text(encoding="utf8"))
    assert len(meta["videos"]) == 13 and len(meta["parity"]) == 2
    verifier.parity = lambda *a: {"argmax_agree": 3}
    with pytest.raises(ValueError, match="parity"):
        pairs.run(spec, tmp_path, tmp_path / "bad")
    assert not (tmp_path / "bad/run.json").exists()


@pytest.fixture(scope="module")
def oracle_run(frozen):
    """Use known perfect choices and fixed letter/slot biases with the real pair geometry."""
    from phase62a.prompts import candidate_mass

    spec, _, _, truth = frozen
    meta = {
        "model": qwen.MODEL,
        "revision": qwen.REVISION,
        "sha256": pairs.PIN,
        "gpu": "fixture",
        "elapsed_s": 10,
        "peak_bytes": 2048,
        "candidate_prefix": True,
        "token_ids": {"A": 362, "B": 425},
        "offsets": {str(n): list(d) for n, d in OFFSETS.items()},
        "parity": [{"arm": a, "n": 4, "argmax_agree": 4, "max_abs_logp_diff": 0} for a in ("eight", "two")],
        "videos": {},
    }
    rows = []
    for vid, keys in pairs.grouped_pairs(spec).items():
        ts = pairs.timestamps(spec, keys)
        jobs = list(pairs.trials(spec, keys))
        meta["videos"][vid] = {
            "source_size": [1280, 720],
            "low_size": [384, 224],
            "times": ts,
            "actual": ts,
            "seeks": len(ts),
            "frames_decoded": len(ts),
            "rows": dict(Counter(t.arm for t in jobs)),
        }
        for t in jobs:
            pair = spec["pairs"][t.source]
            query = t.query if t.arm == "swap" else pair["question"]
            valid = p.hit_indices(pair["centers"], truth[query]["ref"])
            choice = int(t.order[1] in valid and t.order[0] not in valid)
            if t.arm == "blind":
                choice = 0
            elif t.arm == "two":
                choice = t.labels.index("A")
            elif t.arm == "shuffled":
                choice = 1 - choice
            lp = [-1.0 if i == choice else -2.0 for i in [0, 1]]
            visual = 2 * pairs.FRAMES[t.arm] * 84
            rows.append(
                dict(
                    **t.record(),
                    logp=lp,
                    mass=candidate_mass(lp),
                    direct_logp=[-4.0, -5.0],
                    candidate_word_prob=0.8,
                    tokens=visual + 50,
                    padded_tokens=visual + 50,
                    visual_tokens=visual,
                    prefill_ms=10.0,
                    prepare_ms=1.0,
                )
            )
    return meta, rows


def test_perfect_reversal_and_constant_letter_and_slot_controls(frozen, oracle_run):
    from phase62a import pairs_report as report

    meta, rows = oracle_run
    s = report.compute(*frozen, meta, list(reversed(rows)))
    diag = s["candidate"]["diagnostic"]
    natural = s["candidate"]["natural"]
    assert diag["fusion"] == natural["fusion"] == 39
    assert diag["arms"]["eight"]["mean_counts"] == {"hits": 81, "kept": 39, "rescued": 42, "lost": 0}
    assert diag["arms"]["eight"]["unanimous_override"]["hits"] == 81
    assert natural["arms"]["eight"]["mean_counts"] == {"hits": 54, "kept": 39, "rescued": 15, "lost": 0}
    assert natural["arms"]["eight"]["unanimous_override"]["hits"] == 54
    assert diag["arms"]["eight"]["all_correct"] == 81
    assert diag["arms"]["two"]["accuracy"] == diag["arms"]["blind"]["accuracy"] == 0.5
    assert diag["arms"]["blind"]["same_after_reorder"] == 0
    assert diag["arms"]["blind"]["same_after_relabel"] == 162
    assert diag["arms"]["two"]["same_after_relabel"] == 0
    assert diag["arms"]["shuffled"]["never_correct"] == 81
    assert diag["contrasts"]["chance"]["ci95_pp"] == [50.0, 50.0]
    assert s["direct"]["diagnostic"]["arms"]["eight"]["accuracy"] == 0.5
    assert s["candidate"]["swaps"]["stable"] == 9
    assert s["direct"]["swaps"]["stable"] == 0
    assert s["descriptive"]["shared_n"] == 48
    assert s["descriptive"]["shared_fusion_hits"] == 33
    assert s["descriptive"]["shared_correct_presentations"] == 48 * 4
    ranks = s["descriptive"]["diagnostic_rescue_ranks"]
    assert len(ranks) == 42 and list(ranks.values()).count(2) == 15
    assert "Unanimous rule" in report.render(s)


def test_tie_never_overrides_first_rank():
    from phase62a import pairs_report as report

    t = {"order": [1, 0], "labels": "AB", "logp": [-1.0, -1.0], "prefill_ms": 1.0, "visual_tokens": 32}
    table = {"e": {"index": 0, "valid": {1}, "rows": [t, *[{**t, "logp": [-1.0, -2.0]}] * 3]}}
    summary, scores, delta = report.evaluate(table, "logp")
    assert summary["ties"] == 1 and scores == {"e": 1}
    assert delta == {"e": 0} and summary["unanimous_override"]["changed"] == 0


def test_report_rejects_missing_duplicate_or_misaligned_inputs(frozen, oracle_run):
    from phase62a import pairs_report as report

    spec = frozen[0]
    meta, rows = oracle_run
    for change in ({"token_ids": {"A": 362}}, {"sha256": "no"}, {"parity": []}, {"videos": {}}):
        with pytest.raises(ValueError):
            report.validate(spec, {**meta, **change}, rows)
    for broken in (
        rows[1:],
        [rows[0], *rows],
        [{**rows[0], "order": [0, 0]}, *rows[1:]],
        [{**rows[0], "logp": [float("nan"), -2]}, *rows[1:]],
        [{**rows[0], "visual_tokens": 0}, *rows[1:]],
        [{**rows[0], "labels": "BA"}, *rows[1:]],
    ):
        with pytest.raises(ValueError):
            report.validate(spec, meta, broken)
