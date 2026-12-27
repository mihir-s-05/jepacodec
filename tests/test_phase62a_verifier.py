"""Offline 6.2A protocol checks. No network, credentials, model weights, or sealed manifest."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_phase62a_verifier as cli
from phase62a import prompts, qwen, report, video
from phase62a import protocol as p


@pytest.fixture()
def plan():
    return cli.load_plan()


def test_frozen_reconstruction_and_strata(plan):
    _, truth = p.dev_rows()
    summary = p.audit(plan, truth)
    assert summary["coverage"] == p.EXPECTED
    assert summary["preview_coverage"] == [37, 58, 65, 80]
    assert summary["both_previews_covered"] == 39
    assert summary["sha256"] == cli.PIN
    assert all(
        set(q) == {"video_id", "file_bytes", "question", "choices", "duration", "centers", "scores"}
        for q in plan["questions"].values()
    )
    for eid, other in plan["shuffled"].items():
        assert eid != other
        assert plan["questions"][eid]["video_id"] == plan["questions"][other]["video_id"]
    assert Counter(plan["shuffled"].values()) == Counter(plan["questions"].keys())


def test_tampered_lists_rejected(plan, tmp_path, monkeypatch):
    path = tmp_path / "bad.json"
    first = next(iter(plan["questions"].values()))
    first["centers"][0] = first["centers"][1]
    p.write_json(path, plan)
    monkeypatch.setattr(p, "FROZEN", path)
    with pytest.raises(ValueError, match="Frozen"):
        cli.load_plan()
    with pytest.raises(ValueError, match="Invalid natural"):
        p.audit(plan, p.dev_rows()[1])


def test_preview_and_localization_are_distinct():
    assert p.preview_times([20, 80]) == [15, 25, 75, 85]
    assert p.hit_indices([20], (33.75, 33.75)) == {0}
    assert p.hit_indices([20], (33.75, 33.75), 2) == set()
    assert p.hit_indices([20], (33.76, 33.76)) == set()
    assert p.hit_indices([20, 40], (28, 35)) == {0, 1}


def test_every_control_shares_mapping_and_pixels(plan):
    questions = plan["questions"]
    jobs = list(prompts.trials(plan, questions))
    assert Counter(t.arm for t in jobs) == {
        p.POINT: 615,
        p.FIVE: 246,
        p.TEN: 246,
        p.BLIND: 246,
        p.SHUFFLE: 246,
        p.SWAP: 86,
    }
    assert len({t.key() for t in jobs}) == 1685
    five = {(t.source, t.perm): t for t in jobs if t.arm == p.FIVE}
    times = {v for q in questions.values() for v in p.preview_times(q["centers"])}
    frames = qwen.Frames(None, None, [], {t: i for i, t in enumerate(times)})
    for t in jobs:
        if t.arm == p.POINT:
            assert t.labels == "YN" and len(t.order) == 1
        elif t.arm == p.TEN:
            assert sorted(t.order) == list(range(10))
            assert set(t.labels) == set("ABCDEFGHIJ")
        else:
            normal = five[t.source, t.perm]
            assert t.order == normal.order and t.labels == normal.labels
            assert sorted(t.order) == list(range(5))
            assert frames.select(t, questions) == frames.select(normal, questions)
            if t.arm == p.SWAP:
                assert t.query != t.source and questions[t.query]["video_id"] == questions[t.source]["video_id"]
                assert t.content(questions)[0]["content"][2:] == normal.content(questions)[0]["content"][2:]
        if t.arm == p.BLIND:
            assert t.content({}) == t.content(questions)
        elif t.query:
            safe = {t.query: {key: questions[t.query][key] for key in ("question", "choices")}}
            assert t.content(safe) == t.content(questions)
        blocks = t.content(questions)[0]["content"]
        assert sum(b["type"] == "image" for b in blocks) == 2 * len(t.order)


def test_correct_tokenization_and_mass():
    def toy(s, **_):
        table = {
            "Answer:": [1],
            " A": [2],
            " B": [3],
            "Answer: A": [1, 2],
            "Answer: B": [1, 3],
            "Answer: ": [1, 4],
            "A": [5],
            " AA": [2, 5],
            "Answer: AA": [1, 2, 5],
        }
        return {"input_ids": table[s]}

    assert prompts.label_ids(toy, "Answer:", [" A", " B"]) == [2, 3]
    for prefix, choices in [("Answer: ", ["A"]), ("Answer:", [" A", " A"]), ("Answer:", [" AA"])]:
        with pytest.raises(ValueError, match="single-token"):
            prompts.label_ids(toy, prefix, choices)
    obj = SimpleNamespace(head=torch.eye(3), device="cpu")
    logp = qwen.Verifier._score(obj, torch.zeros((1, 3)), [[0, 2]])
    assert prompts.candidate_mass(logp[0].tolist()) == pytest.approx(2 / 3)
    for invalid in ([0, 0], [math.nan], [-math.inf], [1]):
        with pytest.raises(ValueError):
            prompts.candidate_mass(invalid)


def test_missing_or_corrupt_video_fails_before_model(plan, tmp_path, monkeypatch):
    monkeypatch.setattr(qwen.Verifier, "load", lambda: pytest.fail("Weights must never be loaded here"))
    with pytest.raises(FileNotFoundError):
        cli.run(plan, tmp_path, tmp_path / "out")
    q = next(iter(plan["questions"].values()))
    (tmp_path / (q["video_id"] + ".mp4")).touch()
    with pytest.raises(ValueError, match="byte count"):
        cli.run(plan, tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_video_and_activity_probe(tmp_path):
    av = pytest.importorskip("av")
    import numpy as np

    path = tmp_path / "tiny.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=2)
        stream.width, stream.height = 160, 90
        for i in range(46):
            frame = av.VideoFrame.from_ndarray(np.full((90, 160, 3), i * 5, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    plan = {"questions": {"q": {"centers": [10], "video_id": "tiny"}}}
    images, lookup, meta = video.decode_video(plan, ["q"], tmp_path)
    assert lookup == {5: 0, 15: 1}
    assert meta["audio"] == []
    assert images[0].size == (384, 224)
    assert np.mean(images[0]) < np.mean(images[1])
    assert meta["stats"]["actual_timestamps_sec"] == pytest.approx([5, 15])
    # Synthetic PCM probes exercise track detection without loading a speech model.
    import wave

    for level in (0, 1200):
        wav = tmp_path / f"probe-{level}.wav"
        with wave.open(str(wav), "wb") as f:
            f.setparams((1, 2, 8000, 8000, "NONE", ""))
            f.writeframes(np.full(8000, level, dtype="<i2").tobytes())
        [track] = video.audio_probe(wav)
        assert track["activity_detected"] == bool(level)


def synthetic_run(plan):
    # An intentionally omniscient fixture for validating the *evaluator* at both natural ceilings.
    _, truth = p.dev_rows()
    qs = plan["questions"]
    meta = {
        "sha256": p.digest(plan),
        "model": qwen.MODEL,
        "revision": qwen.REVISION,
        "videos": {
            v: {
                "tokens_per_frame": 80,
                "times": [],
                "audio": [],
                "vision_s": 1,
                "stats": {"n_seeks": 1, "decode_ms": 100},
            }
            for v in p.grouped(qs)
        },
        "gpu": "fixture",
        "elapsed_s": 1,
        "peak_bytes": 0,
        "parity": [{"arm": a, "max_abs_logp_diff": 0} for a in (p.POINT, p.FIVE, p.TEN)],
    }
    scores = []
    for trial in prompts.trials(plan, qs):
        centers = qs[trial.source]["centers"]
        targets = p.hit_indices(centers, truth[trial.query or trial.source]["ref"])
        if trial.arm == p.POINT:
            logp = [-1.0, -4.0] if trial.order[0] in targets else [-4.0, -1.0]
        else:
            logp = [-2.5 if i in targets else -5.0 for i in trial.order]
        vis = 160 * len(trial.order)
        scores.append(
            {
                **trial.record(),
                "logp": logp,
                "mass": prompts.candidate_mass(logp),
                "visual_tokens": vis,
                "tokens": vis + 50,
                "padded_tokens": vis + 60,
                "prefill_ms": 5.0,
                "prepare_ms": 1.0,
            }
        )
    return scores, meta


def test_complete_offline_report_and_rejections(plan, tmp_path, capsys):
    scores, meta = synthetic_run(plan)
    p.write_json(tmp_path / "run.json", meta)
    (tmp_path / "scores.jsonl").write_text("".join(p.canonical(r) + "\n" for r in scores), encoding="utf-8")
    report.report(plan, tmp_path)
    result = json.loads((tmp_path / "phase62a_summary.json").read_text(encoding="utf-8"))
    assert "NO-GO" in capsys.readouterr().out  # The blind fixture also has privileged visibility.
    assert result["metrics"][report.BASE]["hits"] == 39
    assert result["metrics"][p.POINT]["hits"] == 66
    for j in (0, 1):
        five = result["metrics"][report.name(p.FIVE, j)]
        ten = result["metrics"][report.name(p.TEN, j)]
        assert (five["hits"], ten["hits"]) == (66, 81)
        assert (len(ten["fixed"]), ten["broken"], ten["retained"]) == (42, [], 39)
        assert (five["no_ocr"], ten["no_ocr"]) == (44, 57)
        assert (five["recoverable"], ten["recoverable"]) == (14, 20)
        assert result["swaps"][j]["both_correct"] == 43
        assert result["swaps"][j]["changed"] == 43
        assert result["swaps"][j]["opposite_both"] == 0
    assert result["costs"][p.POINT]["prefill_ms"] == 25
    assert result["costs"][p.POINT]["visual_tokens"] == result["costs"][report.name(p.FIVE, 0)]["visual_tokens"]
    for bad in (
        scores[:-1],
        scores + scores[:1],
        [{**scores[0], "labels": "NY"}, *scores[1:]],
        [{**scores[0], "mass": 0.12}, *scores[1:]],
    ):
        with pytest.raises(ValueError):
            report.check_scores(plan, bad, meta)


def test_thresholds_and_retention():
    obj = {
        "hits": 46,
        "retained": 35,
        "recoverable": 11,
        "videos_improved": 5,
        "min_leave_one_out": 1,
        "no_ocr": 29,
    }
    metrics = {report.name(p.FIVE, j): obj.copy() for j in (0, 1)}
    metrics.update({report.name(p.TEN, j): {**obj, "hits": 49, "recoverable": 13} for j in (0, 1)})
    metrics.update(
        {p.POINT: {"hits": 43}, report.name(p.BLIND, 0): {"hits": 39}, report.name(p.SHUFFLE, 0): {"hits": 42}}
    )
    costs = {k: {"winning_slots": {1: 40}, "winning_labels": {"B": 33}, "prefill_ms": 7.0} for k in metrics}
    assert report.gates(metrics, costs)["advance"]
    metrics[p.POINT]["hits"] = 46
    assert not report.gates(metrics, costs)["advance"]
    costs[p.POINT]["prefill_ms"] = 10.0
    assert report.gates(metrics, costs)["advance"]
    for field in obj:
        metrics[report.name(p.FIVE, 0)][field] -= 1
        assert not report.gates(metrics, costs)["advance"]
        metrics[report.name(p.FIVE, 0)][field] += 1
    metrics[report.name(p.TEN, 1)]["hits"] = 39
    assert not report.gates(metrics, costs)["advance"]


def test_suffix_diagnostic_only_changes_listwise_prefix(plan):
    def tokenize(s, **_):
        return {"input_ids": {"dialogAnswer:": [1], " Candidate": [2], "dialogAnswer: Candidate": [1, 2]}[s]}

    processor = SimpleNamespace(apply_chat_template=lambda *_, **kw: "dialog", tokenizer=tokenize)
    qs = plan["questions"]
    for task in prompts.trials(plan, [next(iter(qs))]):
        initial, labels = prompts.prompt(processor, task, qs)
        alt, alt_labels = prompts.prompt(processor, task, qs, candidate_prefix=True)
        assert initial == "dialogAnswer:"
        assert alt == initial + ("" if task.arm == p.POINT else " Candidate")
        assert labels == alt_labels == [" " + label for label in task.labels]


def test_separate_format_report(plan, tmp_path):
    scores, meta = synthetic_run(plan)
    meta["candidate_prefix"] = True
    for r in scores:
        if r["arm"] != p.POINT:
            r.update(direct_top=" Candidate", candidate_word_prob=0.75, direct_logp=[-5.0] * len(r["labels"]))
    p.write_json(tmp_path / "run.json", meta)
    (tmp_path / "scores.jsonl").write_text("".join(p.canonical(r) + "\n" for r in scores), encoding="utf-8")
    report.report(plan, tmp_path)
    result = json.loads((tmp_path / "phase62a_summary.json").read_text(encoding="utf-8"))
    assert result["format_check"][report.name(p.TEN, 1)]["word_top"] == 123
    assert result["format_check"][report.name(p.FIVE, 0)]["median_word_prob"] == 0.75
    assert "Post hoc" in (tmp_path / "phase62a_summary.md").read_text(encoding="utf-8")


def test_recorded_format_check_reproduces_the_original_boundary(plan):
    """The two archived Prime runs differ by one forced listwise token. Replay without weights."""
    root = p.RESULTS / "phase62a_prime_rtx6000"
    runs = []
    for directory, suffix in (("out", False), ("format_check", True)):
        path = root / directory
        meta = json.loads((path / "run.json").read_text(encoding="utf-8"))
        rows = p.read_lines(path / "scores.jsonl")
        saved = json.loads((path / "phase62a_summary.json").read_text(encoding="utf-8"))
        report.check_scores(plan, rows, meta)
        assert meta.get("candidate_prefix", False) is suffix
        assert all(r["n"] == r["argmax_agree"] == 2 and r["max_abs_logp_diff"] == 0 for r in meta["parity"])
        picks, swaps, costs = report.select(rows)
        assert picks == saved["selections_zero_based"]
        assert report.gates(saved["metrics"], costs) == saved["decision"]
        for perm, group in enumerate(saved["swaps"]):
            for pair in group["pairs"]:
                assert swaps[pair["source"], pair["query"], perm] == pair["swapped_pick"]
        runs.append((meta, rows))

    (primary, original), (followup, extended) = runs
    assert primary["token_ids"] == followup["token_ids"]
    for vid, first in primary["videos"].items():
        other = followup["videos"][vid]
        for field in ("times", "size", "tokens_per_frame"):
            assert first[field] == other[field]
        assert first["stats"]["actual_timestamps_sec"] == other["stats"]["actual_timestamps_sec"]
    for before, after in zip(original, extended, strict=True):
        for field in ("arm", "source", "query", "perm", "order", "labels", "visual_tokens"):
            assert before[field] == after[field]
        independent = before["arm"] == p.POINT
        assert after["tokens"] == before["tokens"] + (0 if independent else 1)
        assert before["logp"] == after["logp" if independent else "direct_logp"]
