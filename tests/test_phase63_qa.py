"""Verify frozen retrieval, donor routing and the model-free Prime pipeline."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_phase63_qa as runner
from phase62a import protocol as p
from phase63 import plan as spec


def test_frozen_cohort_and_controls():
    plan = spec.read(spec.PLAN)
    info = spec.audit(plan)
    assert (info["scores"], info["n"], info["videos"]) == (2090, 190, 13)
    assert info["plan_digest"] == "2c81a0cb6477a374aee984d68c7c6f7a1d58dfbad5b337253f282abe4415171a"
    assert info["strict_planned_hits"] == {
        "U8": 11,
        "F1": 39,
        "F2": 54,
        "F4": 63,
        "Hybrid": 54,
        "Oracle": 123,
    }
    qs = plan["questions"]
    keys = []
    for ids in p.grouped(qs).values():
        jobs = list(runner.jobs(qs, ids))
        assert len(jobs) == 2 + 5 * len(ids)
        for layout, source, targets in jobs:
            for eid, arm in targets:
                keys.append((eid, arm))
                if arm.endswith("_shuffled"):
                    assert arm == layout + "_shuffled" and layout in spec.LAYOUTS
                    assert source == qs[eid]["shuffled_id"] and source != eid
                elif layout not in ("U8", "P8"):
                    assert source == eid
    assert Counter(keys) == Counter((e, a) for e in qs for a in spec.ARMS)


def test_layouts_are_time_sorted_and_spend_eight_frames():
    arms = spec.layouts([60, 10, 85, 35], 100)
    assert arms["F1"] == [51.25, 53.75, 56.25, 58.75, 61.25, 63.75, 66.25, 68.75]
    assert arms["F2"] == [2.5, 7.5, 12.5, 17.5, 52.5, 57.5, 62.5, 67.5]
    assert arms["F4"] == [5, 15, 30, 40, 55, 65, 80, 90]
    assert arms["Hybrid"] == [5, 12.5, 15, 37.5, 55, 62.5, 65, 87.5]
    assert arms["U8"] == [6.25 + i * 12.5 for i in range(8)]
    for endpoint, start in ((0, 0), (10, 0), (50, 40), (100, 80)):
        q = {"metadata": {"ref_start_sec": endpoint, "ref_end_sec": endpoint}}
        assert spec.oracle(q, 100) == [start + 1.25 + i * 2.5 for i in range(8)]


@pytest.mark.parametrize("bad", ["self", "cross_video", "label", "time", "drift"])
def test_reject_corrupt_inputs(bad):
    plan = spec.read(spec.PLAN)
    qs = plan["questions"]
    e = next(iter(qs))
    q = qs[e]
    if bad == "self":
        q["shuffled_id"] = e
    elif bad == "cross_video":
        q["shuffled_id"] = next(i for i, v in qs.items() if v["video_id"] != q["video_id"])
    elif bad == "label":
        q["answer_idx"] = 1
    elif bad == "time":
        q["times"]["F2"][0] = -1
    else:
        q["times"]["Oracle"][0] += 0.5
    with pytest.raises(ValueError):
        spec.audit(plan)


def test_video_smoke_keeps_recipient_question(tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    import eval_phase5b_retrieval as b
    import numpy as np

    path = tmp_path / "mini.mp4"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=4)
        stream.width, stream.height, stream.pix_fmt = 160, 90, "yuv420p"
        for i in range(400):
            frame = av.VideoFrame.from_ndarray(np.full((90, 160, 3), i % 250, dtype=np.uint8), format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    qs = {}
    for eid, other, centers in (("a", "b", [10, 40, 65, 90]), ("b", "a", [65, 10, 90, 40])):
        times = spec.layouts(centers, 100)
        qs[eid] = {
            "question": eid,
            "choices": ["A", "B", "C", "D"],
            "video_id": "mini",
            "duration": 100,
            "file_bytes": path.stat().st_size,
            "shuffled_id": other,
            "times": {**times, "Oracle": times["U8"]},
        }
    calls = []
    original = b.p5a.StubLongVideoBackend.score_mcq

    def observe(self, item, *args):
        calls.append(item.question)
        return original(self, item, *args)

    monkeypatch.setattr(b.p5a.StubLongVideoBackend, "score_mcq", observe)
    plan = spec.validate({"questions": qs})
    runner.run(plan, tmp_path, tmp_path, True)
    rows = p.read_lines(tmp_path / "records.jsonl")
    assert len(rows) == 22 and calls[2:] == [r["example_id"] for r in rows]
    assert all(len(r["cand_logprobs"]) == 4 and r["n_fallback_frames"] == 0 for r in rows)
    assert {r["final_visual_tokens"] for r in rows if r["arm"] != "P8"} == {960}
    for r in rows:
        if r["arm"] == "P8":
            assert r["final_visual_tokens"] == 1024
            continue
        donor = qs[r["source_id"]]
        assert r["requested_timestamps_sec"] == donor["times"][r["arm"].removesuffix("_shuffled")]
