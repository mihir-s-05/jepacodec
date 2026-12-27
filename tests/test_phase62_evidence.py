"""Offline checks for the paired Phase 6.2 evidence experiment."""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import itertools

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
