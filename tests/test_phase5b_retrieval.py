"""Offline unit & integration tests for Phase 5B (GOP index, peripheral index, 5B.0/5B.1/5B.2)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jepacodec.sensors.peripheral_index import (  # noqa: E402
    StubPeripheralEncoder,
    VideoPeripheralIndex,
    build_video_peripheral_index,
    parse_explicit_timestamps,
    retrieve_candidate_intervals,
)
from jepacodec.sensors.targeted_decode import (  # noqa: E402
    DecodeStats,
    GOPIndex,
    build_gop_index,
    decode_sequential_sampled_with_stats,
    decode_timestamps_with_stats,
    estimate_access_cost,
    plan_optimal_decode_runs,
    snap_timestamps_to_raps,
)

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _write_multi_gop_mp4(
    mp4_path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 15,
    n_frames: int = 300,
    gop_size: int = 60,
    seed: int = 1234,
) -> None:
    """Create a deterministic multi-GOP MPEG4 .mp4 (keyframe every ``gop_size`` frames)."""
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(seed)

    with av.open(str(mp4_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        cc = stream.codec_context
        cc.width = width
        cc.height = height
        cc.pix_fmt = "yuv420p"
        cc.gop_size = gop_size
        cc.options = {"g": str(gop_size), "bf": "0", "sc_threshold": "1000000000"}
        for i in range(n_frames):
            base = int((i * 5) % 256)
            img = np.full((height, width, 3), base, dtype=np.uint8)
            x0 = (i * 7) % max(1, width - 24)
            img[:, x0 : x0 + 24, 0] = 255
            img[:, x0 : x0 + 24, 2] = int(rng.integers(0, 64))
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------------------
# 1. GOPIndex, DP run planner, RAP snapping, sequential decode, enhanced DecodeStats
# --------------------------------------------------------------------------------------


def test_gop_index_planner_snap_and_sequential_decode(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("numpy")

    mp4 = tmp_path / "multi_gop_20s.mp4"
    # 300 frames @ 15 fps = 20.0s; GOP = 60 frames = 4.0s (keyframes at 0, 4, 8, 12, 16s)
    _write_multi_gop_mp4(mp4, fps=15, n_frames=300, gop_size=60)

    gop = build_gop_index(mp4)
    assert isinstance(gop, GOPIndex)
    assert gop.duration_sec == pytest.approx(20.0, abs=0.2)
    assert gop.n_packets == 300
    assert len(gop.rap_times_sec) >= 5
    assert gop.rap_times_sec == sorted(gop.rap_times_sec)
    assert gop.pkt_times_sec == sorted(gop.pkt_times_sec)
    assert gop.pkt_cum_bytes[-1] > 0
    assert gop.median_gop_sec == pytest.approx(4.0, abs=0.25)
    assert gop.p95_gop_sec >= gop.median_gop_sec
    assert gop.parse_ms >= 0.0

    # Close timestamps inside one GOP share a single decode run; far timestamps split into separate seeks
    runs = plan_optimal_decode_runs(gop, [4.2, 4.5, 4.9, 16.2, 16.5], seek_penalty_frames=12.0)
    assert len(runs) == 2
    assert runs[0] == [4.2, 4.5, 4.9]
    assert runs[1] == [16.2, 16.5]

    cost_close = estimate_access_cost(gop, [4.0, 4.2, 4.4], seek_penalty_frames=12.0)
    cost_far = estimate_access_cost(gop, [3.8, 11.8, 19.5], seek_penalty_frames=12.0)
    assert cost_close["n_seeks"] == 1
    assert cost_far["n_seeks"] == 3
    assert cost_far["est_decoded_frames"] > cost_close["est_decoded_frames"]
    assert cost_far["est_payload_bytes"] > cost_close["est_payload_bytes"]

    # Decode using GOP DP planner matches planned seeks and fills enhanced DecodeStats
    fr_dp, st_dp = decode_timestamps_with_stats(mp4, [4.2, 4.5, 4.9, 16.2, 16.5], gop_index=gop)
    assert isinstance(st_dp, DecodeStats)
    assert fr_dp.shape == (5, 3, 180, 320)
    assert st_dp.n_seeks == 2
    assert st_dp.video_packet_payload_bytes == st_dp.bytes_read > 0
    assert st_dp.n_distinct_actual_frames == 5
    assert st_dp.max_ts_error_sec < 0.15
    assert st_dp.n_fallback_frames == 0

    # Very close requests mapping to the same frame PTS report n_distinct_actual_frames < n_unique_decoded_frames
    _fr_dup, st_dup = decode_timestamps_with_stats(mp4, [4.000, 4.0005])
    assert st_dup.n_unique_decoded_frames == 2
    assert st_dup.n_distinct_actual_frames == 1
    assert st_dup.video_packet_payload_bytes == st_dup.bytes_read

    # snap_timestamps_to_raps respects max_disp_sec and prefers preceding RAP on exact ties
    snapped_tight, s_stats_tight = snap_timestamps_to_raps(gop, [0.5, 2.0, 5.9, 10.0], max_disp_sec=0.6)
    # 0.5 -> 0.0 (snapped), 2.0 -> 2.0 (unsnapped, dist 2.0 > 0.6), 5.9 -> 5.9 (dist 1.9 > 0.6), 10.0 -> 10.0
    assert snapped_tight[0] == pytest.approx(gop.rap_times_sec[0], abs=0.05)
    assert snapped_tight[1] == pytest.approx(2.0, abs=1e-6)
    assert s_stats_tight["snapped_frac"] == pytest.approx(0.25, abs=0.01)

    snapped_tie, _ = snap_timestamps_to_raps(gop, [2.0], max_disp_sec=2.5)
    assert snapped_tie[0] == pytest.approx(0.0, abs=0.05)  # prefers preceding RAP on tie (0 vs 4)

    # Sequential 0.2-fps sampled decode uses ZERO seeks and visits all packets
    fr_seq, st_seq = decode_sequential_sampled_with_stats(mp4, sample_fps=0.2, max_side=160)
    assert st_seq.n_seeks == 0
    assert fr_seq.shape[0] == 4  # 0, 5, 10, 15s for 20s video
    assert max(fr_seq.shape[-2], fr_seq.shape[-1]) <= 160
    assert st_seq.n_decoded_frames == 300
    assert st_seq.video_packet_payload_bytes == st_seq.bytes_read > 0
    assert st_seq.n_distinct_actual_frames == 4
    assert st_seq.max_ts_error_sec < 0.2

    # Pre-passed gop_index still includes gop.parse_ms in total_build_ms
    enc = StubPeripheralEncoder(dim=32, seed=7)
    v_idx = build_video_peripheral_index("v_gop", mp4, enc, ingestion_mode="rap_snapped", gop_index=gop)
    assert v_idx.total_build_ms == pytest.approx(gop.parse_ms + v_idx.decode_stats.decode_ms + v_idx.encode_ms, rel=1e-6)


# --------------------------------------------------------------------------------------
# 2. Explicit timestamp parser
# --------------------------------------------------------------------------------------


def test_parse_explicit_timestamps() -> None:
    dur = 3000.0
    # Standalone MM:SS and HH:MM:SS -> expanded symmetrically ±4s
    assert parse_explicit_timestamps("What happens at 01:31?", dur) == [(87.0, 95.0)]
    assert parse_explicit_timestamps("Describe her face at 18:55.", dur) == [(1131.0, 1139.0)]
    assert parse_explicit_timestamps("At 00:01:02 what appears?", dur) == [(58.0, 66.0)]
    assert parse_explicit_timestamps("Check 01:02:03 carefully", 4000.0) == [(3719.0, 3727.0)]

    # Ranges
    assert parse_explicit_timestamps("In the clip 02:10-02:40 what occurs?", dur) == [(130.0, 160.0)]
    assert parse_explicit_timestamps("What happens from 1:05 to 1:25?", dur) == [(65.0, 85.0)]
    assert parse_explicit_timestamps("Between 00:10 and 00:30 who speaks?", dur) == [(10.0, 30.0)]

    # Clamping near boundaries
    assert parse_explicit_timestamps("Right at 00:01 in the intro", 100.0) == [(0.0, 5.0)]
    assert parse_explicit_timestamps("At 02:00", 100.0) == [(96.0, 100.0)]

    # Negative cases (ratios, years, plain numbers)
    assert parse_explicit_timestamps("Is the video in 4:3 aspect ratio?", dur) == []
    assert parse_explicit_timestamps("Shot in 16:9 widescreen in 1995 with 1200 viewers.", dur) == []
    assert parse_explicit_timestamps("Using aspect ratio 16:09 or 100 frames?", dur) == []
    assert parse_explicit_timestamps("Does this video focus on sports or news?", dur) == []


# --------------------------------------------------------------------------------------
# 3. Peripheral index retrieval: NMS, question_plus_choices, cost-aware reranking
# --------------------------------------------------------------------------------------


def test_retrieve_candidate_intervals_nms_choices_and_cost() -> None:
    # Build synthetic GOPIndex with LOW decode cost near t=20s (RAP right at 20s)
    # and HIGH decode cost near t=80s (far from previous RAP at 40s).
    n_pkts = 120
    pkt_ts = [float(i) for i in range(n_pkts)]
    pkt_cb = [1000 * (i + 1) for i in range(n_pkts)]
    gop = GOPIndex(
        video_path="<mem>",
        duration_sec=120.0,
        start_sec=0.0,
        time_base=1.0,
        fps=1.0,
        codec="h264",
        width=320,
        height=180,
        file_bytes=120000,
        n_packets=n_pkts,
        rap_times_sec=[0.0, 20.0, 40.0],
        rap_packet_indices=[0, 20, 40],
        rap_byte_offsets=[0, 20000, 40000],
        pkt_times_sec=pkt_ts,
        pkt_cum_bytes=pkt_cb,
        median_gop_sec=40.0,
        p95_gop_sec=80.0,
        parse_ms=0.1,
    )

    dim = 16
    ts = [10.0, 20.0, 25.0, 50.0, 70.0, 80.0, 85.0, 100.0]
    embs = torch.zeros((len(ts), dim), dtype=torch.float32)
    # Equal similarity target along dim 0 at both t=20s (cheap RAP) and t=80s (expensive mid-GOP),
    # each with identical 2 background neighbors inside its 20s window -> exact raw_score tie!
    embs[1, 0] = 1.0  # t=20s
    embs[5, 0] = 1.0  # t=80s
    # Choice signal along dim 1 specifically at t=100s
    embs[7, 1] = 1.0
    # Background vectors along dim 2
    for bi in (0, 2, 3, 4, 6):
        embs[bi, 2] = 1.0
    embs = F.normalize(embs, dim=-1).to(torch.float16)

    dummy_stats = DecodeStats(
        decode_ms=1.0, n_requested_frames=len(ts), n_unique_decoded_frames=len(ts), n_seeks=1,
        n_decoded_packets=len(ts), n_decoded_frames=len(ts), bytes_read=len(ts) * 1000,
        actual_timestamps_sec=ts, video_duration_sec=120.0, orig_h=180, orig_w=320,
    )
    v_idx = VideoPeripheralIndex(
        video_id="v_synth", video_path="<mem>", duration_sec=120.0, ingestion_mode="rap_snapped",
        sample_fps=0.2, embeddings=embs, timestamps_sec=ts, requested_timestamps_sec=ts,
        gop_index=gop, decode_stats=dummy_stats, encode_ms=0.1, total_build_ms=1.2,
        storage_bytes=int(embs.numel() * 2 + len(ts) * 4), storage_mib_per_hr=0.1,
    )

    q = torch.zeros(dim, dtype=torch.float32)
    q[0] = 1.0

    # Without cost penalty: t=20s and t=80s tie on raw_score; NMS keeps them separated by >= min_sep_sec
    cands_nocost, diag = retrieve_candidate_intervals(
        v_idx, q, window_sec=20.0, top_k=3, min_sep_sec=25.0, cost_lambda=0.0
    )
    assert len(cands_nocost) >= 2
    assert abs(cands_nocost[0].center_sec - cands_nocost[1].center_sec) >= 25.0
    assert diag["top1_sim"] >= diag["top2_sim"]
    assert "sim_zscore_top1" in diag and "n_high_sim_intervals" in diag

    # With cost_lambda > 0: cheap RAP-aligned window near t=20s strictly beats expensive mid-GOP window near t=80s
    cands_cost, _ = retrieve_candidate_intervals(
        v_idx, q, window_sec=20.0, top_k=3, min_sep_sec=25.0, cost_lambda=0.2
    )
    assert cands_cost[0].center_sec < 40.0
    assert cands_cost[0].est_decoded_frames < max(c.est_decoded_frames for c in cands_cost)

    # Symmetric question_plus_choices boosts t=100s when choices align with dim 1
    choices = torch.zeros((2, dim), dtype=torch.float32)
    choices[0, 1] = 1.0
    choices[1, 1] = 1.0
    cands_q_only, _ = retrieve_candidate_intervals(v_idx, q, window_sec=10.0, top_k=3, min_sep_sec=15.0)
    cands_qc, _ = retrieve_candidate_intervals(v_idx, q, choice_embs=choices, window_sec=10.0, top_k=3, min_sep_sec=15.0)
    score_100_q = max((c.raw_score for c in cands_q_only if abs(c.center_sec - 100.0) <= 10.0), default=-1.0)
    score_100_qc = max((c.raw_score for c in cands_qc if abs(c.center_sec - 100.0) <= 10.0), default=-1.0)
    assert score_100_qc > score_100_q


# --------------------------------------------------------------------------------------
# 4. End-to-end eval_phase5b_retrieval.py (5B.0 + 5B.1 + 5B.2 + resume + fail-closed + no leak)
# --------------------------------------------------------------------------------------


def _make_5b_manifest(
    path: Path,
    vids_dir: Path,
    video_ids: list[str],
    *,
    ref_start: float = 1.0,
    ref_end: float = 4.0,
) -> Path:
    rows = []
    for vi, vid in enumerate(video_ids):
        vp = str(vids_dir / f"{vid}.mp4")
        for qi in range(2):
            # Question 0 has an explicit timestamp; Question 1 does not
            q_text = (
                f"What happens at 00:08 in {vid}?"
                if qi == 0
                else f"What is the main object shown in {vid}?"
            )
            rs = ref_start + qi * 0.5
            re_ = ref_end + qi * 0.5
            rows.append(
                {
                    "example_id": f"lvbench_{vid}_{qi}",
                    "dataset": "lvbench",
                    "video_id": vid,
                    "video_path": vp,
                    "question": q_text,
                    "choices": ["alpha", "beta", "gamma", "delta"],
                    "answer_idx": (vi + qi) % 4,
                    "answer_letter": "ABCD"[(vi + qi) % 4],
                    "direct": False,
                    "eval_method": "multiple_choice",
                    "task": "event understanding",
                    "metadata": {
                        "category": "tv" if vi % 2 == 0 else "sport",
                        "duration_sec": 20.0,
                        "orig_h": 180,
                        "orig_w": 320,
                        "ref_start_sec": rs,
                        "ref_end_sec": re_,
                        "ref_duration_sec": re_ - rs,
                        "ref_frac": (re_ - rs) / 20.0,
                        "short_ref": True,
                    },
                }
            )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_eval_phase5b_end_to_end_stub_resume_fail_closed_and_no_leak(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("numpy")

    p5b = _load_script("eval_phase5b_retrieval")

    vids_dir = tmp_path / "videos"
    vids_dir.mkdir()
    vid_ids = ["v0", "v1"]
    for i, vid in enumerate(vid_ids):
        _write_multi_gop_mp4(vids_dir / f"{vid}.mp4", fps=15, n_frames=450, gop_size=60, seed=100 + i)

    man_a = _make_5b_manifest(tmp_path / "man_a.jsonl", vids_dir, vid_ids, ref_start=1.0, ref_end=4.0)
    out_a = tmp_path / "out_a"

    p5b.main(
        [
            "--manifest", str(man_a),
            "--out-dir", str(out_a),
            "--stages", "5b0,5b1,5b2",
            "--dry-run-stub",
            "--stub-dim", "32",
            "--bootstrap-draws", "200",
            "--seed", "42",
        ]
    )

    # Verify 5B.0 records & counterfactual matrix
    r5b0 = _read_jsonl(out_a / "phase5b0_records.jsonl")
    assert len(r5b0) == 4
    for r in r5b0:
        assert len(r["action_correct"]) == 8
        assert len(r["u8_attn_contrastive"]) == 8
        assert len(r["p8_attn_contrastive"]) == len(r["p8_timestamps_sec"])
        assert 0 <= r["p8_peak_bin"] < 8

    # Verify 5B.1 ingestion & retrieval outputs
    ing = json.loads((out_a / "phase5b1_ingestion.json").read_text(encoding="utf-8"))
    ret = json.loads((out_a / "phase5b1_retrieval.json").read_text(encoding="utf-8"))
    assert set(ing["modes"].keys()) == {"fixed_5s", "rap_snapped", "sequential"}
    assert ing["primary_mode"] in {"fixed_5s", "rap_snapped", "sequential"}
    assert "question_only" in ret and "question_plus_choices" in ret
    assert "GO_5B1" in ret["verdict"]
    assert ret["question_only"]["explicit_ts"]["n"] == 2
    assert ret["question_only"]["strict_short_no_ts"]["n"] == 2

    # Verify 5B.2 all 13 arms + actual hit + Phase 5C features
    r5b2 = _read_jsonl(out_a / "phase5b2_records.jsonl")
    assert len(r5b2) == 4 * 13
    by_key = {(r["example_id"], r["arm"]): r for r in r5b2}
    req_5b2_fields = {
        "cand_logprobs", "margin", "entropy", "top1_prob", "final_visual_tokens",
        "decode_ms", "n_seeks", "n_decoded_packets", "n_decoded_frames",
        "video_packet_payload_bytes", "actual_timestamps_sec", "max_ts_error_sec",
        "n_distinct_actual_frames", "n_fallback_frames",
        "vision_ms", "llm_ms", "query_encode_ms", "retrieve_ms",
        "ref_hit_actual", "ref_hit_requested", "ref_min_dist_actual_sec",
        "strict_short_ref", "has_explicit_ts",
        "top1_sim", "sim_margin_1_2", "sim_zscore_top1",
        "sim_vs_p8_anchors", "dist_to_nearest_p8_anchor_sec", "gop_est_decoded_frames",
    }
    assert req_5b2_fields.issubset(r5b2[0].keys())
    # Timestamp_seek picks around 00:08 (8s) for explicit-ts Q0
    ts_seek_q0 = by_key[("lvbench_v0_0", "Timestamp_seek")]
    assert ts_seek_q0["has_explicit_ts"] is True
    assert 4.0 <= ts_seek_q0["requested_timestamps_sec"][0] <= 12.0
    # Non-explicit-ts Q1 falls back to Index8
    ts_seek_q1 = by_key[("lvbench_v0_1", "Timestamp_seek")]
    idx8_q1 = by_key[("lvbench_v0_1", "Index8")]
    assert ts_seek_q1["has_explicit_ts"] is False
    assert ts_seek_q1["requested_timestamps_sec"] == idx8_q1["requested_timestamps_sec"]
    # Index_shuffled never shuffles from itself; non-index arms report index_build_ms == 0; mixed arms log local hit
    for r in r5b2:
        if r["arm"] == "Index_shuffled":
            assert r["shuffled_from_example_id"] != r["example_id"]
        if r["arm"] in ("P8", "Index_random", "Oracle_fixed8s", "Oracle_fixed20s"):
            assert r["index_build_ms"] == 0.0
        elif r["arm"] == "Index8":
            assert r["index_build_ms"] > 0.0
        if r["arm"] == "Index4+4":
            assert "local_decode_ms" in r
            assert "local_ref_hit_actual" in r
            assert "local_ref_min_dist_actual_sec" in r

    # Summary JSON & MD contain 5B.0, 5B.1, 5B.2, Gate B, Gate D
    summary = json.loads((out_a / "phase5b_summary.json").read_text(encoding="utf-8"))["summary"]
    md = (out_a / "phase5b_summary.md").read_text(encoding="utf-8")
    assert "stage_5b0" in summary and "PASS_5B0" in summary["stage_5b0"]["verdict"]
    assert "stage_5b2" in summary and len(summary["stage_5b2"]["gate_d_amortized"]) == 13
    assert "## Batch 5B.0: 8-Action Counterfactual Audit" in md
    assert "## Gate B: Paired Video-Clustered Comparisons" in md
    assert "## Gate D: Amortized Multi-Query Cost (ms/query)" in md

    # Resume idempotency: zero duplicate rows
    p5b.main(
        [
            "--manifest", str(man_a),
            "--out-dir", str(out_a),
            "--stages", "5b0,5b1,5b2",
            "--dry-run-stub",
            "--stub-dim", "32",
            "--bootstrap-draws", "200",
            "--seed", "42",
            "--resume",
        ]
    )
    assert len(_read_jsonl(out_a / "phase5b0_records.jsonl")) == 4
    assert len(_read_jsonl(out_a / "phase5b2_records.jsonl")) == 4 * 13

    # Zero-leakage test: mutating ref_start_sec / ref_end_sec moves ONLY Oracle_fixed8s & Oracle_fixed20s
    man_b = _make_5b_manifest(tmp_path / "man_b.jsonl", vids_dir, vid_ids, ref_start=20.0, ref_end=23.0)
    out_b = tmp_path / "out_b"
    p5b.main(
        [
            "--manifest", str(man_b),
            "--out-dir", str(out_b),
            "--stages", "5b2",
            "--dry-run-stub",
            "--stub-dim", "32",
            "--bootstrap-draws", "100",
            "--seed", "42",
        ]
    )
    by_key_b = {(r["example_id"], r["arm"]): r for r in _read_jsonl(out_b / "phase5b2_records.jsonl")}
    for o_arm in ("Oracle_fixed8s", "Oracle_fixed20s"):
        assert by_key[("lvbench_v0_1", o_arm)]["requested_timestamps_sec"] != by_key_b[("lvbench_v0_1", o_arm)]["requested_timestamps_sec"]
    for arm in p5b.PHASE5B2_ARMS:
        if arm in p5b.ORACLE_5B2_ARMS:
            continue
        ra = by_key[("lvbench_v0_1", arm)]
        rb = by_key_b[("lvbench_v0_1", arm)]
        assert ra["requested_timestamps_sec"] == rb["requested_timestamps_sec"], f"leak in {arm} timestamps"
        assert ra["cand_logprobs"] == rb["cand_logprobs"], f"leak in {arm} logprobs"

    # Fail-closed check: missing video with --dry-run-stub=False raises FileNotFoundError
    man_miss = tmp_path / "man_miss.jsonl"
    man_miss.write_text(
        json.dumps(
            {
                "example_id": "miss_0",
                "dataset": "lvbench",
                "video_id": "no_such_vid",
                "video_path": str(tmp_path / "does_not_exist.mp4"),
                "question": "What happens?",
                "choices": ["a", "b", "c", "d"],
                "answer_idx": 0,
                "answer_letter": "A",
                "direct": False,
                "eval_method": "multiple_choice",
                "task": "event understanding",
                "metadata": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        p5b.main(["--manifest", str(man_miss), "--out-dir", str(tmp_path / "out_miss"), "--stages", "5b1"])
