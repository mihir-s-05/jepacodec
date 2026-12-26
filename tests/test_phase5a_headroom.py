"""Offline unit & integration tests for Phase 5A (targeted decode, LVBench staging, headroom eval)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jepacodec.benchmarks.real_video import LetterboxMeta  # noqa: E402
from jepacodec.sensors.targeted_decode import (  # noqa: E402
    DecodeStats,
    decode_timestamps_with_stats,
    probe_video_meta,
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
    n_frames: int = 150,
    gop_size: int = 30,
    noisy_second_half: bool = False,
) -> None:
    """Create a deterministic multi-GOP MPEG4 .mp4 (keyframe every ``gop_size`` frames)."""
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(1234)
    half = n_frames // 2

    with av.open(str(mp4_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        cc = stream.codec_context
        cc.width = width
        cc.height = height
        cc.pix_fmt = "yuv420p"
        cc.gop_size = gop_size
        cc.options = {"g": str(gop_size), "bf": "0"}
        for i in range(n_frames):
            if noisy_second_half and i >= half:
                img = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            else:
                val = int((i * 7) % 256)
                img = np.full((height, width, 3), val, dtype=np.uint8)
                # Moving bar so frames are genuinely distinct
                x0 = (i * 5) % max(1, width - 20)
                img[:, x0 : x0 + 20, 0] = 255
                img[:, x0 : x0 + 20, 1] = 0
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


# --------------------------------------------------------------------------------------
# 1. Targeted physical seek-and-decode profiling
# --------------------------------------------------------------------------------------


def test_probe_and_decode_timestamps_with_stats(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("numpy")

    mp4_path = tmp_path / "multi_gop.mp4"
    # 150 frames @ 15 fps = 10.0s; GOP = 30 frames = 2.0s (keyframes at 0, 2, 4, 6, 8s)
    _write_multi_gop_mp4(mp4_path, width=320, height=180, fps=15, n_frames=150, gop_size=30)

    meta = probe_video_meta(mp4_path)
    assert meta["width"] == 320
    assert meta["height"] == 180
    assert meta["fps"] == pytest.approx(15.0, rel=0.05)
    assert meta["duration_sec"] == pytest.approx(10.0, abs=0.2)
    assert isinstance(meta["codec"], str) and len(meta["codec"]) > 0
    assert meta["file_bytes"] > 0

    # Keyframe-aligned timestamp (t=4.0s) vs mid-GOP timestamp (t=5.5s -> walks from t=4.0s keyframe)
    kf_frames, kf_stats = decode_timestamps_with_stats(mp4_path, [4.0])
    mid_frames, mid_stats = decode_timestamps_with_stats(mp4_path, [5.5])
    assert isinstance(kf_stats, DecodeStats)
    assert kf_frames.shape == (1, 3, 180, 320)
    assert mid_frames.shape == (1, 3, 180, 320)
    assert kf_frames.dtype == torch.float32
    assert 0.0 <= float(kf_frames.min()) and float(kf_frames.max()) <= 1.0
    assert kf_stats.n_seeks >= 1
    assert mid_stats.n_seeks >= 1
    assert kf_stats.bytes_read > 0 and mid_stats.bytes_read > 0
    assert kf_stats.n_decoded_packets >= 1
    assert mid_stats.n_decoded_frames > kf_stats.n_decoded_frames, (
        f"expected mid-GOP decode ({mid_stats.n_decoded_frames}) > keyframe decode ({kf_stats.n_decoded_frames})"
    )

    # Unsorted + duplicate + out-of-range timestamps preserve input order & avoid duplicate decoding
    req = [12.0, 2.0, -1.0, 2.0, 7.2]
    frames, stats = decode_timestamps_with_stats(mp4_path, req)
    assert frames.shape == (len(req), 3, 180, 320)
    assert stats.n_requested_frames == len(req)
    assert stats.n_unique_decoded_frames == 4  # 2.0 deduplicated
    assert len(stats.actual_timestamps_sec) == len(req)
    assert torch.allclose(frames[1], frames[3])  # duplicate timestamp maps to identical tensor
    assert stats.n_seeks >= 2  # separated timestamps trigger multiple seeks
    assert stats.n_decoded_frames >= stats.n_unique_decoded_frames
    assert stats.bytes_read > 0
    assert stats.video_duration_sec == pytest.approx(10.0, abs=0.2)
    assert stats.orig_h == 180 and stats.orig_w == 320

    # Chronological request yields monotonically non-decreasing actual timestamps
    chrono_ts = [0.2, 2.5, 5.0, 8.5]
    c_frames, c_stats = decode_timestamps_with_stats(mp4_path, chrono_ts)
    assert c_frames.shape[0] == len(chrono_ts)
    assert all(
        c_stats.actual_timestamps_sec[i] <= c_stats.actual_timestamps_sec[i + 1]
        for i in range(len(chrono_ts) - 1)
    )


# --------------------------------------------------------------------------------------
# 2. LVBench staging & stratified video-disjoint split
# --------------------------------------------------------------------------------------


def test_stage_lvbench_parsing_and_split(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("numpy")

    stager = _load_script("stage_lvbench")

    # time_reference parsing
    assert stager.parse_time_reference("01:23-01:45") == (83.0, 105.0)
    assert stager.parse_time_reference("00:01:02-01:02:03") == (62.0, 3723.0)
    assert stager.parse_time_reference("02:10 - 02:40") == (130.0, 160.0)
    assert stager.parse_time_reference("00:10-None") is None
    assert stager.parse_time_reference("None-01:00") is None
    assert stager.parse_time_reference(None) is None
    assert stager.parse_time_reference("bad_ts") is None
    assert stager.parse_time_reference("05:00-02:00") is None

    # question + (A)..(D) parsing (with CRLF and multi-line choice)
    raw_q = "What happens next?\r\n(A) Alpha\r\n(B) Beta\ncontinued\r\n(C) Gamma\r\n(D) Delta"
    parsed_q = stager.parse_question_and_choices(raw_q)
    assert parsed_q is not None
    q_text, choices = parsed_q
    assert q_text == "What happens next?"
    assert choices == ["Alpha", "Beta\ncontinued", "Gamma", "Delta"]
    assert stager.parse_answer_letter("B") == 1
    assert stager.parse_answer_letter("(d)") == 3
    assert stager.parse_answer_letter("Z") is None

    # Offline end-to-end staging with 4 videos across 2 categories
    vids_dir = tmp_path / "videos"
    vids_dir.mkdir()
    vid_specs = [
        ("vid_c1", "cartoon"),
        ("vid_c2", "cartoon"),
        ("vid_s1", "sport"),
        ("vid_s2", "sport"),
    ]
    meta_lines = []
    for vid, cat in vid_specs:
        _write_multi_gop_mp4(vids_dir / f"{vid}.mp4", width=320, height=180, fps=15, n_frames=150, gop_size=30)
        meta_lines.append(
            json.dumps(
                {
                    "key": vid,
                    "type": cat,
                    "qa": [
                        {
                            "uid": 1,
                            "question": "First Q?\n(A) one\n(B) two\n(C) three\n(D) four",
                            "answer": "A",
                            "time_reference": "00:01-00:04",
                            "question_type": ["event understanding"],
                        },
                        {
                            "uid": 2,
                            "question": "Bad time ref Q?\n(A) one\n(B) two\n(C) three\n(D) four",
                            "answer": "C",
                            "time_reference": "00:02-None",
                            "question_type": ["temporal grounding"],
                        },
                        {
                            "uid": 3,
                            "question": "HH:MM:SS Q?\n(A) x\n(B) y\n(C) z\n(D) w",
                            "answer": "D",
                            "time_reference": "00:00:05-00:00:09",
                            "question_type": ["key information retrieval"],
                        },
                    ],
                }
            )
        )
    meta_path = tmp_path / "video_info.meta.jsonl"
    meta_path.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    out_root = tmp_path / "staged"
    stager.main(
        [
            "--data-root", str(out_root),
            "--local-meta", str(meta_path),
            "--local-videos-dir", str(vids_dir),
            "--dev-video-frac", "0.5",
            "--seed", "42",
        ]
    )

    report = json.loads((out_root / "lvbench_staging_report.json").read_text(encoding="utf-8"))
    assert report["n_staged_videos"] == 4
    assert report["n_dev_videos"] == 2
    assert report["n_confirm_videos"] == 2
    assert report["n_questions_all"] == 8  # 2 valid Qs x 4 videos
    assert report["skipped_bad_time_ref"] == 4  # 1 None ref x 4 videos
    assert report["video_id_overlap"] == 0

    dev_rows = [json.loads(l) for l in (out_root / "manifest_lvbench_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    conf_rows = [json.loads(l) for l in (out_root / "manifest_lvbench_confirm.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_vids = {r["video_id"] for r in dev_rows}
    conf_vids = {r["video_id"] for r in conf_rows}
    assert dev_vids and conf_vids
    assert dev_vids.isdisjoint(conf_vids)
    # Stratified: 1 cartoon + 1 sport in each split
    assert {r["metadata"]["category"] for r in dev_rows} == {"cartoon", "sport"}
    assert {r["metadata"]["category"] for r in conf_rows} == {"cartoon", "sport"}
    assert dev_rows[0]["dataset"] == "lvbench"
    assert dev_rows[0]["direct"] is False
    assert dev_rows[0]["example_id"].startswith("lvbench_")
    assert dev_rows[0]["metadata"]["duration_sec"] == pytest.approx(10.0, abs=0.2)


# --------------------------------------------------------------------------------------
# 3. Packing geometry: P8 vs P8_boundary vs U8_same_crop on 16:9
# --------------------------------------------------------------------------------------


def test_packed_geometry_p8_vs_boundary_vs_same_crop() -> None:
    p5a = _load_script("eval_phase5a_headroom")

    # 16:9 (180x320) letterboxed into 512x512 -> 8x8 macro-grid
    p8_ts, p8_mask, p8_uniq, p8_rpf, p8_meta = p5a.build_packed_uniform_plan(
        orig_h=180, orig_w=320, native_size=512, grid=8, min_valid_frac=0.5, duration_sec=80.0
    )
    assert p8_rpf == 32
    assert p8_uniq == 8
    assert len(p8_ts) == 8
    assert int(p8_mask.sum().item()) == 256

    pb_ts, pb_mask, pb_uniq, pb_rpf, _pb_meta = p5a.build_packed_uniform_plan(
        orig_h=180, orig_w=320, native_size=512, grid=8, min_valid_frac=0.01, duration_sec=80.0
    )
    assert pb_rpf == 48
    assert pb_uniq == 6  # 5 full (240) + 1 partial (16) = 256
    assert len(pb_ts) == 6
    assert int(pb_mask.sum().item()) == 256

    # U8_same_crop covers the exact 4 central rows of 16:9 (canvas [128, 384) x [0, 512))
    v50 = p8_meta.valid_region_mask(8, 8, min_valid_frac=0.5)
    raw_box, canvas_box = p5a.valid_crop_box_for_mask(p8_meta, v50, grid=8)
    assert canvas_box == (128, 384, 0, 512)
    # In 180x320 raw space, nh=288, y0=112 -> [128-112, 384-112] * (180/288) = [10, 170]
    assert raw_box == (10, 170, 0, 320)

    # Confirm boundary mask retains strictly more vertical image height (no subtitle cropping)
    vb = p8_meta.valid_region_mask(8, 8, min_valid_frac=0.01)
    b_raw_box, b_canvas_box = p5a.valid_crop_box_for_mask(p8_meta, vb, grid=8)
    assert b_canvas_box == (64, 448, 0, 512)
    assert b_raw_box == (0, 180, 0, 320)


# --------------------------------------------------------------------------------------
# 4. End-to-end dry-run-stub on LVBench-like and LongVideoBench-like manifests
# --------------------------------------------------------------------------------------


def _make_manifest(
    path: Path,
    vids_dir: Path,
    video_ids: list[str],
    *,
    dataset: str,
    with_ref: bool,
    ref_start: float = 1.0,
    ref_end: float = 3.0,
) -> Path:
    rows = []
    for vi, vid in enumerate(video_ids):
        vp = str(vids_dir / f"{vid}.mp4")
        for qi in range(2):
            meta: dict = {
                "category": "cartoon" if vi % 2 == 0 else "sport",
                "duration_sec": 10.0,
                "orig_h": 180,
                "orig_w": 320,
            }
            if with_ref:
                meta["ref_start_sec"] = ref_start + qi * 0.5
                meta["ref_end_sec"] = ref_end + qi * 0.5
                meta["ref_duration_sec"] = meta["ref_end_sec"] - meta["ref_start_sec"]
                meta["ref_frac"] = meta["ref_duration_sec"] / 10.0
                meta["short_ref"] = True
            rows.append(
                {
                    "example_id": f"{dataset}_{vid}_{qi}",
                    "dataset": dataset,
                    "video_id": vid,
                    "video_path": vp,
                    "question": f"Question {qi} on {vid}?",
                    "choices": ["alpha", "beta", "gamma", "delta"],
                    "answer_idx": (vi + qi) % 4,
                    "answer_letter": "ABCD"[(vi + qi) % 4],
                    "direct": False,
                    "eval_method": "multiple_choice",
                    "task": "event understanding",
                    "metadata": meta,
                }
            )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_eval_phase5a_dry_run_stub_lvbench_lvb_leakage_and_resume(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("numpy")

    p5a = _load_script("eval_phase5a_headroom")

    vids_dir = tmp_path / "videos"
    vids_dir.mkdir()
    vid_ids = ["v0", "v1"]
    for vid in vid_ids:
        _write_multi_gop_mp4(
            vids_dir / f"{vid}.mp4",
            width=320,
            height=180,
            fps=15,
            n_frames=150,
            gop_size=30,
            noisy_second_half=True,
        )

    # A. Full 16-arm run on LVBench-like manifest (with ref timestamps)
    man_a = _make_manifest(tmp_path / "lvb_ref.jsonl", vids_dir, vid_ids, dataset="lvbench", with_ref=True, ref_start=0.5, ref_end=2.5)
    out_a = tmp_path / "out_a"
    p5a.main(
        [
            "--manifest", str(man_a),
            "--out-dir", str(out_a),
            "--dry-run-stub",
            "--stub-dim", "32",
            "--bootstrap-draws", "200",
            "--seed", "42",
        ]
    )

    recs_a = _read_jsonl(out_a / "phase5a_records.jsonl")
    assert len(recs_a) == 4 * 16  # 4 items x 16 arms

    by_arm_item = {(r["example_id"], r["arm"]): r for r in recs_a}
    required_fields = {
        "example_id", "video_id", "dataset", "category", "task", "arm", "answer_idx", "pred_idx",
        "correct", "cand_logprobs", "margin", "entropy", "top1_prob",
        "final_visual_tokens", "total_visual_tokens_all_passes",
        "decode_ms", "total_decode_ms_all_passes",
        "vision_ms", "total_vision_ms_all_passes",
        "attn_hook_ms", "llm_ms", "total_llm_ms_all_passes",
        "bitstream_index_ms", "n_seeks", "n_decoded_packets", "n_decoded_frames", "bytes_read",
        "requested_timestamps_sec", "burst_timestamps_sec", "unique_frames", "regions_per_frame",
        "ref_start_sec", "ref_end_sec", "ref_duration_sec", "duration_sec", "ref_frac",
        "short_ref", "ref_hit", "ref_min_dist_sec",
    }
    assert required_fields.issubset(recs_a[0].keys())

    # Chronological sorting for burst/combo arms
    for arm in ("O4+4", "R4+4", "S4+4", "S4+4_raw", "B4+4"):
        r = by_arm_item[("lvbench_v0_0", arm)]
        ts = r["requested_timestamps_sec"]
        assert len(ts) == 8
        assert all(ts[i] <= ts[i + 1] for i in range(len(ts) - 1)), f"{arm} timestamps not sorted: {ts}"

    # Two-pass accounting: total_visual_tokens_all_passes > final_visual_tokens,
    # and S4+4 reuses actual Pass-1 U8 anchor frames (0, 2, 5, 7) with merged decode stats.
    u8_rec = by_arm_item[("lvbench_v0_0", "U8")]
    u8_anchors = {u8_rec["requested_timestamps_sec"][i] for i in (0, 2, 5, 7)}
    for arm in ("S4+4", "S4+4_raw"):
        r = by_arm_item[("lvbench_v0_0", arm)]
        assert r["total_visual_tokens_all_passes"] > r["final_visual_tokens"]
        assert r["total_decode_ms_all_passes"] >= r["decode_ms"]
        assert r["total_vision_ms_all_passes"] >= r["vision_ms"]
        assert r["total_llm_ms_all_passes"] >= r["llm_ms"]
        assert u8_anchors.issubset(set(r["requested_timestamps_sec"]))
        assert r["n_decoded_frames"] >= u8_rec["n_decoded_frames"]

    # Summary files contain Gate A/B/C sections, and Gate C does not double-count U8 -> S4+4 tokens
    summary = json.loads((out_a / "phase5a_summary.json").read_text(encoding="utf-8"))["summary"]
    md = (out_a / "phase5a_summary.md").read_text(encoding="utf-8")
    assert "gate_a_verdict" in summary and "gate_a_checks" in summary
    assert "packing_controls" in summary
    assert "gate_b_checks" in summary and "gate_b_metrics" in summary
    assert "gate_c_cascade" in summary and len(summary["gate_c_cascade"]) > 0
    u8_s44_50 = [
        row for row in summary["gate_c_cascade"]
        if row["base_arm"] == "U8" and row["fallback_arm"] == "S4+4"
        and row["signal"] == "margin" and row["escalation_rate"] == pytest.approx(0.5)
    ][0]
    u8_tok = u8_rec["final_visual_tokens"]
    s44_final = by_arm_item[("lvbench_v0_0", "S4+4")]["final_visual_tokens"]
    assert u8_s44_50["avg_total_tokens"] == pytest.approx(u8_tok + 0.5 * s44_final, rel=0.05)
    assert "## Gate A: Oracle Headroom" in md
    assert "## Gate B: Conditional Temporal Acquisition" in md
    assert "## Gate C Preview: Offline Uncertainty-Gate Cascade" in md

    # B. Resume idempotency: running again skips all 64 existing records with zero duplicates
    p5a.main(
        [
            "--manifest", str(man_a),
            "--out-dir", str(out_a),
            "--dry-run-stub",
            "--stub-dim", "32",
            "--bootstrap-draws", "200",
            "--seed", "42",
            "--resume",
        ]
    )
    recs_a_resumed = _read_jsonl(out_a / "phase5a_records.jsonl")
    assert len(recs_a_resumed) == len(recs_a)

    # C. Zero-leakage test: mutating ref_start_sec/ref_end_sec changes O8/O4+4 ONLY
    man_b = _make_manifest(tmp_path / "lvb_ref_mut.jsonl", vids_dir, vid_ids, dataset="lvbench", with_ref=True, ref_start=6.5, ref_end=8.5)
    out_b = tmp_path / "out_b"
    p5a.main(
        [
            "--manifest", str(man_b),
            "--out-dir", str(out_b),
            "--arms", "U8,O8,O4+4,R4+4,S4+4,B4+4",
            "--dry-run-stub",
            "--stub-dim", "32",
            "--bootstrap-draws", "100",
            "--seed", "42",
        ]
    )
    by_arm_item_b = {(r["example_id"], r["arm"]): r for r in _read_jsonl(out_b / "phase5a_records.jsonl")}
    # Oracles MUST move
    assert by_arm_item[("lvbench_v0_0", "O8")]["requested_timestamps_sec"] != by_arm_item_b[("lvbench_v0_0", "O8")]["requested_timestamps_sec"]
    assert by_arm_item[("lvbench_v0_0", "O4+4")]["burst_timestamps_sec"] != by_arm_item_b[("lvbench_v0_0", "O4+4")]["burst_timestamps_sec"]
    # Non-oracles MUST remain bit-exact identical
    for arm in ("U8", "R4+4", "S4+4", "B4+4"):
        ra = by_arm_item[("lvbench_v0_0", arm)]
        rb = by_arm_item_b[("lvbench_v0_0", arm)]
        assert ra["requested_timestamps_sec"] == rb["requested_timestamps_sec"], f"leak in {arm} timestamps"
        assert ra["burst_timestamps_sec"] == rb["burst_timestamps_sec"], f"leak in {arm} burst timestamps"
        assert ra["cand_logprobs"] == rb["cand_logprobs"], f"leak in {arm} logprobs"

    # D. LongVideoBench-like manifest (no time_reference): O8 and O4+4 skip gracefully
    man_c = _make_manifest(tmp_path / "lvb_noref.jsonl", vids_dir, vid_ids, dataset="longvideobench", with_ref=False)
    out_c = tmp_path / "out_c"
    p5a.main(
        [
            "--manifest", str(man_c),
            "--out-dir", str(out_c),
            "--arms", "text_only,U8,P8,O8,O4+4,S4+4",
            "--dry-run-stub",
            "--stub-dim", "32",
            "--bootstrap-draws", "100",
            "--seed", "42",
        ]
    )
    recs_c = _read_jsonl(out_c / "phase5a_records.jsonl")
    arms_c = {r["arm"] for r in recs_c}
    assert "O8" not in arms_c and "O4+4" not in arms_c
    assert arms_c == {"text_only", "U8", "P8", "S4+4"}
    assert len(recs_c) == 4 * 4
