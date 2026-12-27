"""Offline checks for the paired Phase 6.2 evidence experiment."""

from __future__ import annotations

import itertools
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_phase62a_verifier import load_plan
from phase62a import evidence as ev
from phase62a import prompts, qwen, video
from phase62a import protocol as p


def test_every_view_keeps_the_same_slots_labels_and_original_frames():
    plan = load_plan()
    qs = plan["questions"]
    jobs = ev.evidence_trials(plan, qs)
    assert Counter(t.arm for t in jobs) == {p.FIVE: 246, p.TEN: 246, p.SWAP: 86}
    assert len({t.key() for t in jobs}) == len(jobs) == 578
    assert len(ev.VIEWS) * len(jobs) == 2312
    assert sorted(ev.OFFSETS[8]) == list(ev.OFFSETS[8])
    assert len(set(ev.OFFSETS[8])) == 8
    assert set(ev.OFFSETS[2]) < set(ev.OFFSETS[8])
    assert all(abs(o) < 10 for o in ev.OFFSETS[8])
    for vid, ids in p.grouped(qs).items():
        times = ev.requested_times(plan, ids)
        lookup = {t: i for i, t in enumerate(times)}
        frames = qwen.Frames(None, None, [], lookup)
        for trial in ev.evidence_trials(plan, ids):
            assert qs[trial.source]["video_id"] == vid
            centers = [qs[trial.source]["centers"][i] for i in trial.order]
            assert [times[i] for i in frames.select(trial, qs)] == p.preview_times(centers)
            content = trial.content(qs, n_frames=2)[0]["content"]
            assert content == trial.content(qs)[0]["content"]
            assert content[0]["text"] == prompts.GOAL
            full = trial.content(qs, n_frames=8)[0]["content"]
            assert full[0]["text"] == prompts.GOAL.replace("Two frames", "Eight frames")
            assert content[1] == full[1] and content[-1] == full[-1]
            for i, label in enumerate(trial.labels):
                assert (
                    full[2 + 9 * i] == content[2 + 3 * i] == {"type": "text", "text": f"\nCandidate {label}:\n"}
                )
                assert full[3 + 9 * i : 11 + 9 * i] == [{"type": "image"}] * 8
            ix = replace(frames, offsets=ev.OFFSETS[8]).select(trial, qs)
            assert [times[i] for i in ix] == [c + dt for c in centers for dt in ev.OFFSETS[8]]
    assert {n * s**2 for n, s in (ev.VIEWS["8_low"], ev.VIEWS["2_high"])} == {8}


def test_paired_decode_retains_baseline_and_renders_both_scales(tmp_path):
    av = pytest.importorskip("av")
    import numpy as np

    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as output:
        stream = output.add_stream("mpeg4", rate=12)
        stream.width, stream.height = 800, 450
        for j in range(242):
            pixels = np.zeros((450, 800, 3), dtype=np.uint8)
            pixels[:, :, 0] = j
            pixels[:, ::4, 1] = 180
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    plan = {"questions": {"a": {"video_id": "clip", "centers": [10]}}}
    times = ev.requested_times(plan, ["a"])
    views, info = ev.decode_views(path, times)
    baseline, _, _ = video.decode_video(plan, ["a"], tmp_path)
    assert info["actual"] == pytest.approx(times)
    assert info["source_size"] == [800, 450]
    assert info["frames_decoded"] >= 8 and info["packet_bytes"] > 0
    assert len(views[1]) == len(views[2]) == 8
    assert all(im.size == (384, 224) for im in views[1])
    assert all(im.size == (768, 448) for im in views[2])
    for i, t in enumerate([5, 15]):
        assert np.array_equal(baseline[i], views[1][times.index(t)])
    for scale in (1, 2):
        colors = [float(np.array(img)[:, :, 0].mean()) for img in views[scale]]
        assert all(a < b for a, b in itertools.pairwise(colors))
    with pytest.raises(ValueError):
        ev.decode_views(path, [0, 1, 22])
    with pytest.raises(ValueError):
        ev.decode_views(path, [1, 0])


def test_fails_before_model_or_output_on_missing_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen.Verifier, "load", lambda **kw: pytest.fail("attempted pretrained download"))
    with pytest.raises(FileNotFoundError):
        ev.run(load_plan(), tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_score_view_batching_and_parity_guard(tmp_path):
    from io import StringIO
    from types import SimpleNamespace

    plan = load_plan()
    qs = plan["questions"]
    groups = defaultdict(list)
    for job in ev.evidence_trials(plan, list(qs)[:16]):
        groups[job.arm, job.perm].append(job)
    frames = qwen.Frames(None, None, [], {})
    for key, (n, scale) in ev.VIEWS.items():
        seen = []

        def predict(group, qs, cache, n=n, scale=scale, seen=seen):
            assert cache.offsets == ev.OFFSETS[n]
            assert len(group) <= ev.batch_limit(group[0].arm, n, scale)
            seen.extend(group)
            return [t.record() for t in group]

        fake = SimpleNamespace(score=predict, parity=lambda *args: {"argmax_agree": 1})
        stream = StringIO()
        parity = []
        count = ev.score_view(fake, plan, groups, frames, [], key, parity, stream)
        assert {t.key() for t in seen} == {t.key() for batch in groups.values() for t in batch}
        assert count == len(seen) == len(stream.getvalue().splitlines())
        assert len(parity) == 2
        fake.parity = lambda *args: {"argmax_agree": 0}
        with pytest.raises(ValueError, match="parity"):
            ev.score_view(fake, plan, groups, frames, [], key, [], stream)


@pytest.fixture(scope="module")
def replay_fixture():
    """Clone the archived two-frame scores for testing. Give only one fixture privileged labels."""
    import json

    from phase62a import evidence_report as er

    plan = load_plan()
    root = er.ARCHIVE / "format_check"
    meta = json.loads((root / "run.json").read_text(encoding="utf-8"))
    old = [row for row in p.read_lines(root / "scores.jsonl") if row["arm"] in ev.ARMS]
    meta.update(
        token_ids={label: meta["token_ids"][label] for row in old for label in row["labels"]},
        views={key: list(pair) for key, pair in ev.VIEWS.items()},
        offsets={str(n): list(times) for n, times in ev.OFFSETS.items()},
        parity=[
            {"view": v, "arm": arm, "argmax_agree": 1, "n": 1, "max_abs_logp_diff": 0}
            for v in ev.VIEWS
            for arm in er.DEPTHS
        ],
    )
    qs = plan["questions"]
    _, truth = p.dev_rows()
    for vid, ids in p.grouped(qs).items():
        info = meta["videos"][vid]
        actual = dict(zip(info["times"], info["stats"]["actual_timestamps_sec"], strict=True))
        times = ev.requested_times(plan, ids)
        info.update(
            times=times,
            actual=[actual.get(t, t) for t in times],
            low_size=info["size"],
            source_size=[info["stats"]["orig_w"], info["stats"]["orig_h"]],
            rows=dict.fromkeys(ev.VIEWS, len(ev.evidence_trials(plan, ids))),
            frames_decoded=1,
            seeks=1,
            decode_resize_s=1.0,
            vision_s={"1": 1.0, "2": 2.0},
        )
    scores = []
    for view, (n, scale) in ev.VIEWS.items():
        for orig in old:
            factor = n // 2 * scale**2
            extra = orig["visual_tokens"] * (factor - 1)
            row = {
                **orig,
                "view": view,
                "visual_tokens": orig["visual_tokens"] + extra,
                "tokens": orig["tokens"] + extra,
                "padded_tokens": orig["padded_tokens"] + extra,
            }
            if view == "8_low":
                valid = p.hit_indices(qs[row["source"]]["centers"], truth[row["query"]]["ref"])
                row["direct_logp"] = [-3.0 if j in valid else -7.0 for j in row["order"]]
                row["candidate_word_prob"] = 0.75
            scores.append(row)
    return plan, meta, scores


def test_report_recovers_the_known_ceiling_and_keeps_both_readouts_separate(replay_fixture):
    from phase62a import evidence_report as er

    summary = er.compute(*replay_fixture)
    assert summary["fusion"]["hits"] == 39
    assert summary["n_large"] == 84
    assert summary["run"]["visual_tokens"] == 17_168_000
    assert summary["run"]["frames"] == 7558
    for boundary in er.BOUNDARIES:
        assert summary["replay"][boundary]["exact"] == 578
    original = summary["views"]["2_low"]
    assert original["direct"]["metrics"][er.name(p.TEN, 0)]["hits"] == 32
    assert original["candidate"]["metrics"][er.name(p.TEN, 0)]["hits"] == 27
    assert original["direct"]["swaps"]["orders"][0]["both"] == 4
    perfect = summary["views"]["8_low"]["direct"]
    assert len(perfect["swaps"]["stable"]) == 43
    for j in (0, 1):
        key = er.name(p.TEN, j)
        assert perfect["metrics"][er.name(p.FIVE, j)]["hits"] == 66
        assert perfect["metrics"][key]["hits"] == 81
        assert perfect["metrics"][key]["retained"] == 39
        contrast = summary["contrasts"]["direct"][key]["8_low_vs_2_high"]
        assert contrast["broken"] == []
        assert contrast["net"] == 81 - original["direct"]["metrics"][key]["hits"]
        assert summary["contrasts"]["candidate"][key]["8_low_vs_2_high"]["ci95_pp"] == [0, 0]
    assert "Response-format sensitivity" in er.render(summary)


def test_replay_checks_every_used_token_id_but_does_not_require_pointwise_tokens(replay_fixture):
    from phase62a import evidence_report as er

    _, meta, rows = replay_fixture
    baseline = {er.trial_key(row): row for row in rows if row["view"] == "2_low"}
    ids = meta["token_ids"]
    assert set(ids) == set("ABCDEFGHIJ")
    assert er.replay_check(meta, baseline)["direct"]["exact"] == len(baseline)
    for bad in ({**ids, "A": ids["B"]}, {k: v for k, v in ids.items() if k != "J"}):
        with pytest.raises(ValueError, match="token IDs"):
            er.replay_check({**meta, "token_ids": bad}, baseline)


def test_report_refuses_an_incomplete_or_mismatched_comparison(replay_fixture):
    from phase62a import evidence_report as er

    plan, meta, rows = replay_fixture
    for bad in (
        rows[:-1],
        rows + [rows[0]],
        [{**rows[0], "view": "8_low"}, *rows[1:]],
        [{**rows[0], "visual_tokens": 5}, *rows[1:]],
        [{**rows[0], "direct_logp": [-5.0]}, *rows[1:]],
        [{**rows[0], "logp": [float("nan")] * len(rows[0]["labels"])}, *rows[1:]],
    ):
        with pytest.raises(ValueError):
            er.validate(plan, meta, bad)
    for change in (
        {"parity": meta["parity"][1:]},
        {"videos": {}},
        {"candidate_prefix": False},
        {"offsets": {}},
    ):
        with pytest.raises(ValueError):
            er.validate(plan, {**meta, **change}, rows)
