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


def test_reference_tolerance_and_ties():
    from phase63 import report

    x = {"cand_logprobs": [-2.0, -1.0, -1.0, -3.0], "actual_timestamps_sec": [2.0, 15.0]}
    label = {"answer_idx": 2, "metadata": {"ref_start_sec": 10.0, "ref_end_sec": 10.0}}
    s = report.score(x, label)
    assert (s["correct"], s["prediction"], s["fractional"], s["tied"]) == (0, 1, 0.5, True)
    assert s["hit"] and not s["exact"]
    x["actual_timestamps_sec"] = [4.99]
    assert not report.score(x, label)["hit"]
    x["cand_logprobs"][1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        report.score(x, label)


def test_video_bootstrap_is_paired_and_question_weighted():
    from phase63 import report

    q = {e: {"video_id": "x" if e < 3 else "y"} for e in range(4)}
    scores = {k: {e: {"correct": int(e == 3)} for e in q} for k in spec.ARMS}
    scores["F2"] = {e: {"correct": int(e < 3)} for e in q}
    table = report.compare(scores, list(q), q)
    r = table["F2 vs P8"]
    assert r["delta_pp"] == 50 and r["ci95"] == [-100, 100]
    assert r["net_by_video"] == {"x": 3, "y": -1}
    assert (r["wins"], r["losses"]) == (3, 1)
    assert r["leave_one_video_out"] == [-100, 100]
    assert table["F4 vs P8"]["ci95"] == [0, 0]
    assert table["F2 vs F2_shuffled"]["ci95"] == r["ci95"]
    assert table["F1 vs P8"]["joint95"][1] > 0


def test_cached_uniform_and_independent_retrieval_costs():
    from phase63 import report

    qs = {e: {"video_id": "v"} for e in ("a", "b")}
    plan = {"questions": qs}
    index = {
        "plan_digest": p.digest(plan),
        "videos": {
            "v": {
                "decode_ms": 100,
                "prepare_ms": 10,
                "base_ms": 20,
                "strong_ms": 30,
                "rank_ms": {"a": 6, "b": 4},
                "index_frames": 10,
                "decoded_frames": 1000,
            }
        },
    }
    times = {"plan_digest": p.digest(plan), "query_ms": {m: {"a": 1, "b": 3} for m in spec.ENCODERS}}
    rows = [
        {
            "arm": arm,
            "video_id": "v",
            "example_id": e,
            "source_id": e,
            "decode_ms": 5,
            "vision_ms": 10,
            "acquire_ms": 18,
            "gop_ms": 10 if arm == "P8" else 0,
            "llm_ms": 8,
            "n_decoded_frames": 80,
            "n_seeks": 4,
            "final_visual_tokens": 960,
        }
        for arm in spec.ARMS
        for e in qs
    ]
    table = report.cost_report(plan, rows, index, times)["arms"]
    assert table["P8"]["actual_mix_ms_per_query"] == 22
    assert table["P8"]["mean_ms_by_reuse"]["4"] == 15
    assert table["U8"]["actual_mix_ms_per_query"] == 17
    assert table["F2"]["actual_mix_ms_per_query"] == 115
    assert table["F2"]["warm_ms_per_query"] == 35
    assert table["Oracle"]["warm_ms_per_query"] == 26
    times["query_ms"].pop(spec.ENCODERS[0])
    with pytest.raises(ValueError, match="both text encoders"):
        report.cost_report(plan, rows, index, times)


def test_report_rejects_wrong_donor_budget_and_decode_errors():
    from phase63 import report

    q = spec.read(spec.PLAN)["questions"]
    e = next(iter(q))
    donor = q[e]["shuffled_id"]
    expected = q[donor]["times"]["F2"]
    prior = {(e, "U8"): {"final_visual_tokens": 960}}
    r = {
        "example_id": e,
        "arm": "F2_shuffled",
        "video_id": q[e]["video_id"],
        "source_id": donor,
        "requested_timestamps_sec": expected,
        "actual_timestamps_sec": list(expected),
        "final_visual_tokens": 960,
        "n_distinct_actual_frames": 8,
        "n_fallback_frames": 0,
        "llm_ms": 1,
        "acquire_ms": 1,
        "decode_ms": 1,
        "vision_ms": 1,
        "gop_ms": 0,
        "n_seeks": 2,
        "n_decoded_frames": 100,
    }
    report.validate_row(r, q, prior)
    for update in (
        {"source_id": e},
        {"final_visual_tokens": 1024},
        {"n_fallback_frames": 1},
        {"actual_timestamps_sec": [t + 0.25 for t in expected]},
        {"vision_ms": float("inf")},
    ):
        with pytest.raises(ValueError):
            report.validate_row({**r, **update}, q, prior)


def test_reports_never_accept_cpu_stub_or_incomplete_scores():
    from phase63 import report

    small = {"questions": {"e": {}}}
    meta = {
        "model": spec.MODEL,
        "scoring_protocol": "answer_colon_space",
        "plan_digest": p.digest(small),
        "dry_run_stub": True,
    }
    with pytest.raises(ValueError, match="Wrong run"):
        report.validate(small, {}, [], meta, {})
    meta["dry_run_stub"] = False
    with pytest.raises(ValueError, match="missing"):
        report.validate(small, {}, [], meta, {})
