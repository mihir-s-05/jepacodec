"""Unit & integration tests for Path A zero-decode bitstream routing and DAFS raw-attention ablations."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

from jepacodec.sensors import (
    BitstreamProfile,
    parse_bitstream_profile,
    select_bitstream_timestamps,
)

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _write_static_then_noise_mp4(mp4_path: Path, *, width: int = 320, height: int = 180, fps: int = 16, n_frames: int = 160) -> None:
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    half = n_frames // 2

    with av.open(str(mp4_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        cc = stream.codec_context
        cc.width = width
        cc.height = height
        cc.pix_fmt = "yuv420p"
        cc.options = {"g": "40", "bf": "0"}
        solid = np.full((height, width, 3), 120, dtype=np.uint8)
        for i in range(n_frames):
            if i < half:
                img = solid
            else:
                img = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_parse_bitstream_profile_and_select_timestamps(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("numpy")

    mp4_path = tmp_path / "static_noise.mp4"
    _write_static_then_noise_mp4(mp4_path, width=320, height=180, fps=16, n_frames=160)

    profile = parse_bitstream_profile(mp4_path, num_bins=64)
    assert isinstance(profile, BitstreamProfile)
    assert profile.num_packets > 0
    assert profile.num_keyframes >= 1
    assert profile.duration_sec > 0.0
    assert profile.parse_ms < 500.0
    assert len(profile.bin_times) == 64
    assert profile.delta_bitrate.shape == (64,)
    assert profile.keyframe_energy.shape == (64,)
    assert profile.composite_score.shape == (64,)
    assert profile.delta_bitrate.dtype == torch.float32
    assert profile.keyframe_energy.dtype == torch.float32
    assert profile.composite_score.dtype == torch.float32
    assert float(profile.composite_score.min()) >= 0.0
    assert float(profile.composite_score.max()) <= 1.0 + 1e-6

    total_activity = profile.delta_bitrate + profile.keyframe_energy
    first_half = float(total_activity[:32].sum().item())
    second_half = float(total_activity[32:].sum().item())
    assert second_half > first_half
    assert float(profile.composite_score[32:].mean()) > float(profile.composite_score[:32].mean())

    num_frames = 16
    timestamps, sel_profile = select_bitstream_timestamps(
        mp4_path, num_frames, num_bins=64, uniform_frac=0.35, min_gap_bins=2
    )
    assert sel_profile.num_packets == profile.num_packets
    assert len(timestamps) == num_frames
    assert all(timestamps[i] <= timestamps[i + 1] for i in range(len(timestamps) - 1))
    assert all(0.0 <= t <= sel_profile.duration_sec for t in timestamps)

    mid = sel_profile.duration_sec * 0.5
    n_first = sum(1 for t in timestamps if t < mid)
    n_second = sum(1 for t in timestamps if t >= mid)
    assert n_first >= 2, f"expected uniform first-half anchors, got {timestamps}"
    assert n_second > n_first, f"expected dense second-half high-entropy samples, got {timestamps}"

    # Verify _decode_raw_at_times decodes cleanly at the selected bitstream timestamps
    mod = _load_script("eval_long_video_foveation")
    frames, dec_times = mod._decode_raw_at_times(mp4_path, timestamps, max_side=256)
    assert frames.shape[0] == num_frames and frames.shape[1] == 3
    assert len(dec_times) == num_frames
    assert all(dec_times[i] <= dec_times[i + 1] for i in range(len(dec_times) - 1))


def test_eval_long_video_path_a_arms_dry_run_t32(tmp_path: Path) -> None:
    mod = _load_script("eval_long_video_foveation")
    assert "dafs_raw_attn_kf" in mod.DEFAULT_ARMS and "dafs_raw_attn_kf" in mod.SCOUT_ARMS
    assert "scout_unified_kf_nosink" in mod.DEFAULT_ARMS and "scout_unified_kf_nosink" in mod.SCOUT_ARMS
    assert "bitstream_unified_kf" in mod.DEFAULT_ARMS
    assert "bitstream_unified_kf" not in mod.SCOUT_ARMS
    assert "bitstream_unified_kf" not in mod.PERIPH_ARMS

    arms = "dafs_raw_attn_kf,scout_unified_kf_nosink,scout_unified_kf,bitstream_unified_kf,dense_t16"
    out_dir = tmp_path / "path_a_t32"
    mod.main([
        "--dry-run-stub",
        "--out-dir", str(out_dir),
        "--arms", arms,
        "--max-examples", "2",
        "--num-frames", "32",
        "--bitstream-frames", "16",
        "--k-regions", "64",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--scout-tpf", "8",
        "--n-boot", "20",
    ])

    recs = [
        json.loads(line)
        for line in (out_dir / "long_video_records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    arm_list = arms.split(",")
    assert len(recs) == 2 * len(arm_list)

    for arm in ("dafs_raw_attn_kf", "scout_unified_kf_nosink", "scout_unified_kf", "bitstream_unified_kf"):
        ar = [r for r in recs if r["arm"] == arm]
        assert len(ar) == 2
        assert all(r["n_visual_tokens"] == 64 * 4 for r in ar)
        assert all(r["periph_ms"] == 0.0 for r in ar)
        assert all(abs(r["e2e_with_decode_ms"] - (r["decode_ms"] + r["wall_clock_ms"])) < 1e-6 for r in ar)

    bs = [r for r in recs if r["arm"] == "bitstream_unified_kf"]
    assert all(r["bs_num_frames"] == 16 for r in bs)

    dense = [r for r in recs if r["arm"] == "dense_t16"]
    assert len(dense) == 2
    assert all(r["n_visual_tokens"] == 16 * 64 * 4 for r in dense)

    summary_json = json.loads((out_dir / "long_video_summary.json").read_text(encoding="utf-8"))
    comp_pairs = {(c["a"], c["b"]) for c in summary_json["summary"]["comparisons"]}
    assert ("scout_unified_kf", "dafs_raw_attn_kf") in comp_pairs
    assert ("scout_unified_kf", "scout_unified_kf_nosink") in comp_pairs
    assert ("bitstream_unified_kf", "dense_t16") in comp_pairs
    assert ("bitstream_unified_kf", "scout_unified_kf") in comp_pairs
    assert ("bitstream_unified_kf", "dafs_raw_attn_kf") in comp_pairs

    md = (out_dir / "long_video_summary.md").read_text(encoding="utf-8")
    assert "decode ms" in md
    assert "dafs_raw_attn_kf" in md
    assert "scout_unified_kf_nosink" in md
    assert "bitstream_unified_kf" in md


def test_eval_long_video_bitstream_standalone_real_mp4(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("numpy")
    mod = _load_script("eval_long_video_foveation")

    mp4_path = tmp_path / "real_bs.mp4"
    _write_static_then_noise_mp4(mp4_path, width=256, height=144, fps=16, n_frames=128)
    manifest = tmp_path / "manifest.jsonl"
    row = {
        "example_id": "bs:q1",
        "video_id": "bs:v1",
        "dataset": "synth_mp4",
        "task": "test",
        "video_path": str(mp4_path),
        "question": "Which half has noise?",
        "choices": ["First", "Second", "Neither", "Both"],
        "answer_idx": 1,
        "eval_method": "multiple_choice",
    }
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")

    out_dir = tmp_path / "bs_real_out"
    mod.main([
        "--dry-run-stub",
        "--manifest", str(manifest),
        "--out-dir", str(out_dir),
        "--arms", "bitstream_unified_kf",
        "--num-frames", "32",
        "--bitstream-frames", "16",
        "--k-regions", "64",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--scout-tpf", "8",
        "--n-boot", "10",
    ])
    recs = [
        json.loads(line)
        for line in (out_dir / "long_video_records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(recs) == 1
    r = recs[0]
    assert r["arm"] == "bitstream_unified_kf"
    assert r["bs_num_frames"] == 16
    assert r["n_visual_tokens"] == 64 * 4
    assert r["periph_ms"] == 0.0
    assert r["sensor_ms"] > 0.0
    assert r["decode_ms"] > 0.0
