"""Unit & integration tests for Phase 4 unified DINOv2-free routing, LongVideoBench stager, and eval updates."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import jepacodec.routing.long_video as lv
from jepacodec.routing.long_video import (
    build_adaptive_strip_zoom_mask,
    build_unified_scout_kf_mask,
    upsample_scout_attention_to_regions,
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


# --------------------------------------------------------------------------------------
# 1. Unified Scout Keyframe Mask (Zero-DINOv2 BU diversity + TD attention with joint NMS)
# --------------------------------------------------------------------------------------


def test_exports_in_all() -> None:
    assert "build_unified_scout_kf_mask" in lv.__all__
    assert "build_adaptive_strip_zoom_mask" in lv.__all__


def test_build_unified_scout_kf_mask_diversity_peak_and_nms() -> None:
    T, R, D = 64, 64, 16
    S = T // 2  # coarse scout slots [32, D]
    valid = torch.zeros(8, 8, dtype=torch.bool)
    valid[2:6, :] = True  # 16:9 letterbox (32 valid cells per frame)
    valid_flat = valid.flatten()

    # 3 distinct orthogonal scenes across the 32 coarse temporal slots
    basis = torch.eye(3, D)
    coarse_keys = torch.empty(S, D)
    for s in range(S):
        if s < 11:
            coarse_keys[s] = basis[0]
        elif s < 22:
            coarse_keys[s] = basis[1]
        else:
            coarse_keys[s] = basis[2]

    # Sharp TD query peaks at frames 14, 16 (too close for gap=4!), 30, 50
    scout = torch.zeros(S, 3, 5)
    scout[7, 1, 2] = 10.0   # frames 14-15
    scout[8, 1, 2] = 9.5    # frames 16-17 (NMS conflict with 14/15 at gap=4)
    scout[15, 1, 3] = 9.0   # frames 30-31
    scout[25, 1, 1] = 8.5   # frames 50-51
    reg_scores = upsample_scout_attention_to_regions(
        scout, T, grid_h=8, grid_w=8, valid_mask=valid_flat, temporal_stride=2, content_only=True
    )

    K = 256  # 8 intact frames x 32 valid cells
    mask, info = build_unified_scout_kf_mask(
        reg_scores, coarse_keys, valid_flat, K, bu_kf_frac=0.35, grid_h=8, grid_w=8, min_frame_gap=4
    )
    assert mask.shape == (T, R)
    assert int(mask.sum()) == K
    assert not bool(mask[:, ~valid_flat].any())  # strictly valid-only

    bu_kfs = info["bu_kf_frames"]
    td_kfs = info["td_kf_frames"]
    all_kfs = info["kf_frames"]
    assert len(bu_kfs) == 3  # round(0.35 * 8) == 3
    assert len(td_kfs) == 5
    assert set(bu_kfs).isdisjoint(set(td_kfs))
    assert all_kfs == sorted(bu_kfs + td_kfs)
    assert info["n_kf_regions"] == 256
    assert info["unique_frames"] == 8

    # BU novelty keyframes must cover all 3 orthogonal scenes.
    bu_scenes = {0 if f < 22 else (1 if f < 44 else 2) for f in bu_kfs}
    assert bu_scenes == {0, 1, 2}

    # Every chosen keyframe must be intact across all valid cells.
    assert all(bool(mask[f, valid_flat].all()) for f in all_kfs)

    # TD keyframes must include the strong scout peaks (or their stride pair) and satisfy NMS >= 4.
    assert any(f in (14, 15) for f in td_kfs) or any(abs(f - 14) <= 1 for f in bu_kfs)
    for i, a in enumerate(all_kfs):
        for b in all_kfs[i + 1 :]:
            assert abs(a - b) >= 4

    # Remainder (< v_per_frame) must still hit exact K with valid-only cells.
    K_rem = 256 + 7
    mask_rem, info_rem = build_unified_scout_kf_mask(
        reg_scores, coarse_keys, valid_flat, K_rem, bu_kf_frac=0.35, grid_h=8, grid_w=8, min_frame_gap=4
    )
    assert int(mask_rem.sum()) == K_rem
    assert not bool(mask_rem[:, ~valid_flat].any())
    assert info_rem["n_kf_regions"] == 256

    # Invalid coarse_scene_keys length (S > T) must raise.
    with pytest.raises(ValueError, match="coarse_scene_keys"):
        build_unified_scout_kf_mask(reg_scores, torch.randn(T + 1, D), valid_flat, K)


# --------------------------------------------------------------------------------------
# 2. Adaptive Full-Width Horizontal Strip Zoom Mask (T=128 multi-peak)
# --------------------------------------------------------------------------------------


def test_build_adaptive_strip_zoom_mask_full_width_and_multipeak_t128() -> None:
    T, R, D = 128, 64, 16
    S = T // 2  # 64 coarse temporal slots
    valid = torch.zeros(8, 8, dtype=torch.bool)
    valid[2:6, :] = True  # 16:9 letterbox (4 valid rows x 8 cols = 32 cells/frame)
    valid_flat = valid.flatten()

    basis = torch.eye(4, D)
    coarse_keys = torch.stack([basis[s // 16] for s in range(S)], dim=0)

    # Place 8 well-separated attention peaks across T=128 at alternating vertical bands.
    scout = torch.zeros(S, 4, 8)
    peak_slots = [4, 12, 20, 28, 36, 44, 52, 60]
    for i, sl in enumerate(peak_slots):
        row = 0 if i % 2 == 0 else 3
        scout[sl, row, 2 + (i % 4)] = 12.0 - 0.1 * i
    reg_scores = upsample_scout_attention_to_regions(
        scout, T, grid_h=8, grid_w=8, valid_mask=valid_flat, temporal_stride=2, content_only=True
    )

    K = 256  # 2 intact BU frames (64) + 12 intact 2x8 strips (192)
    mask, info = build_adaptive_strip_zoom_mask(
        reg_scores, coarse_keys, valid_flat, K, bu_kf_frac=0.25, strip_rows=2, grid_h=8, grid_w=8, min_frame_gap=2
    )
    assert mask.shape == (T, R)
    assert int(mask.sum()) == K
    assert not bool(mask[:, ~valid_flat].any())
    assert len(info["bu_kf_frames"]) == 2
    assert info["n_strips"] == 12
    assert info["unique_frames"] == int(mask.any(dim=1).sum().item())

    # Every non-BU frame with selected cells must consist strictly of intact full-width rows (0 or 8 cells per row).
    mask_2d = mask.view(T, 8, 8)
    bu_set = set(info["bu_kf_frames"])
    for t in range(T):
        if t in bu_set:
            assert bool(mask[t, valid_flat].all())
            continue
        row_counts = mask_2d[t].sum(dim=1).tolist()
        if sum(row_counts) == 0:
            continue
        assert all(c in (0, 8) for c in row_counts), f"partial row found on frame {t}: {row_counts}"
        # Contiguous horizontal strip(s) must have >= strip_rows selected rows
        assert sum(1 for c in row_counts if c == 8) >= 2

    # Must capture peaks across the full T=128 horizon (distinct frames >= 6 of the 8 planted slots).
    hit_frames = set(info["bu_kf_frames"]) | set(info["strip_frames"])
    hits = sum(1 for sl in peak_slots if (2 * sl in hit_frames or 2 * sl + 1 in hit_frames))
    assert hits >= 6


def test_build_adaptive_strip_zoom_mask_portrait_pillarbox() -> None:
    T, D = 32, 16
    valid = torch.zeros(8, 8, dtype=torch.bool)
    valid[:, 2:6] = True  # 9:16 pillarbox (8 rows x 4 valid cols = 32 cells/frame)
    valid_flat = valid.flatten()
    coarse_keys = F.normalize(torch.randn(16, D), dim=-1)
    scout = torch.zeros(16, 8, 4)
    scout[5, 2, 1] = 10.0
    scout[11, 5, 2] = 9.0
    reg_scores = upsample_scout_attention_to_regions(
        scout, T, grid_h=8, grid_w=8, valid_mask=valid_flat, temporal_stride=2, content_only=True
    )
    mask, info = build_adaptive_strip_zoom_mask(
        reg_scores, coarse_keys, valid_flat, 128, bu_kf_frac=0.25, strip_rows=2, grid_h=8, grid_w=8
    )
    assert int(mask.sum()) == 128
    assert not bool(mask[:, ~valid_flat].any())
    assert info["n_strips"] > 0


# --------------------------------------------------------------------------------------
# 3. LongVideoBench Stager (truncated multi-part tar + JSON/parquet parsing)
# --------------------------------------------------------------------------------------


def _build_synthetic_tar_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, content in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def test_stage_lvb_extract_tar_parts_prefix_truncated(tmp_path: Path) -> None:
    mod = _load_script("stage_longvideobench")
    assert mod.tar_part_names(3) == ["videos.tar.part.aa", "videos.tar.part.ab", "videos.tar.part.ac"]
    assert mod.tar_part_names(3, start_part=2) == ["videos.tar.part.ac", "videos.tar.part.ad", "videos.tar.part.ae"]

    f1 = b"A" * 4096
    f2 = b"B" * 8192
    f3 = b"C" * 16384  # unwanted file (spans boundary)
    f4 = b"D" * 32768  # truncated right in the middle!
    raw_tar = _build_synthetic_tar_bytes({
        "videos/want_1.mp4": f1,
        "videos/sub/want_2.mp4": f2,
        "videos/skip_me.mp4": f3,
        "videos/want_trunc.mp4": f4,
    })
    # Truncate mid-way through want_trunc.mp4 and split across 2 parts.
    trunc_len = len(raw_tar) - 20000
    assert trunc_len > 0
    truncated = raw_tar[:trunc_len]
    mid = 5000  # split right in the middle of want_1 / want_2 boundary
    p1 = tmp_path / "videos.tar.part.aa"
    p2 = tmp_path / "videos.tar.part.ab"
    p1.write_bytes(truncated[:mid])
    p2.write_bytes(truncated[mid:])

    out_dir = tmp_path / "videos"
    stats = mod.extract_tar_parts_prefix([p1, p2], out_dir, ["want_1.mp4", "want_2.mp4", "want_trunc.mp4"])

    assert (out_dir / "want_1.mp4").read_bytes() == f1
    assert (out_dir / "want_2.mp4").read_bytes() == f2
    assert not (out_dir / "skip_me.mp4").exists()
    assert not (out_dir / "want_trunc.mp4").exists()
    assert not (out_dir / "want_trunc.mp4.part").exists()  # incomplete .part removed cleanly!
    assert stats["truncated"] is True
    assert stats["skipped_unwanted"] == 1
    assert sorted(stats["extracted"]) == ["want_1.mp4", "want_2.mp4"]

    # Re-running skips already-extracted complete files.
    stats2 = mod.extract_tar_parts_prefix([p1, p2], out_dir, ["want_1.mp4", "want_2.mp4", "want_trunc.mp4"])
    assert sorted(stats2["skipped_existing"]) == ["want_1.mp4", "want_2.mp4"]
    assert stats2["extracted"] == []


def test_stage_lvb_ustar_resync_mid_archive_stream(tmp_path: Path) -> None:
    mod = _load_script("stage_longvideobench")

    f0 = b"0" * 10000  # truncated at the start of part.ab
    f1 = b"1" * 7777
    f2 = b"2" * 15000  # spans part.ab -> part.ac boundary
    f3 = b"3" * 3333
    raw_tar = _build_synthetic_tar_bytes({
        "videos/interrupted.mp4": f0,
        "videos/after_1.mp4": f1,
        "videos/after_2.mp4": f2,
        "videos/after_3.mp4": f3,
    })

    # Start part.ab at a 512-byte-aligned mid-file offset inside interrupted.mp4.
    part_ab_start = 4096
    # Split part.ab / part.ac inside after_2.mp4.
    part_ac_start = 512 + 10240 + 512 + 8192 + 4096
    assert part_ab_start < part_ac_start < len(raw_tar)
    part_ab = tmp_path / "videos.tar.part.ab"
    part_ac = tmp_path / "videos.tar.part.ac"
    part_ab.write_bytes(raw_tar[part_ab_start:part_ac_start])
    part_ac.write_bytes(raw_tar[part_ac_start:])

    out_dir = tmp_path / "videos"
    with mod._ChainedFileReader([part_ab, part_ac]) as raw_stream, mod._UstarResyncReader(raw_stream) as stream:
        stats = mod.extract_tar_stream(stream, out_dir, ["interrupted.mp4", "after_1.mp4", "after_2.mp4", "after_3.mp4"])

    assert not (out_dir / "interrupted.mp4").exists()
    assert (out_dir / "after_1.mp4").read_bytes() == f1
    assert (out_dir / "after_2.mp4").read_bytes() == f2
    assert (out_dir / "after_3.mp4").read_bytes() == f3
    assert stats["truncated"] is False
    assert sorted(stats["extracted"]) == ["after_1.mp4", "after_2.mp4", "after_3.mp4"]

    # Also verify non-512-aligned mid-file start resyncs cleanly via extract_tar_parts_prefix(start_part=1).
    part_ab_unaligned = tmp_path / "videos_u.tar.part.ab"
    part_ab_unaligned.write_bytes(raw_tar[4123:part_ac_start])
    out_dir_u = tmp_path / "videos_u"
    stats_u = mod.extract_tar_parts_prefix(
        [part_ab_unaligned, part_ac],
        out_dir_u,
        ["interrupted.mp4", "after_1.mp4", "after_2.mp4", "after_3.mp4"],
        start_part=1,
    )
    assert not (out_dir_u / "interrupted.mp4").exists()
    assert (out_dir_u / "after_1.mp4").read_bytes() == f1
    assert (out_dir_u / "after_2.mp4").read_bytes() == f2
    assert (out_dir_u / "after_3.mp4").read_bytes() == f3
    assert stats_u["truncated"] is False
    assert sorted(stats_u["extracted"]) == ["after_1.mp4", "after_2.mp4", "after_3.mp4"]


def test_stage_lvb_parse_json_and_parquet_and_visual_only(tmp_path: Path) -> None:
    mod = _load_script("stage_longvideobench")
    p2f = _load_script("eval_p2_downstream")
    vdir = tmp_path / "videos"
    vdir.mkdir()

    json_row = {
        "id": "q1",
        "video_id": "v100",
        "video_path": "v100.mp4",
        "question": "What color is the car?",
        "candidates": ["Red", "Blue", "Green", "Yellow"],
        "correct_choice": 1,
        "question_category": "S2E",
        "topic_category": "Vehicles",
        "duration": 120.5,
        "duration_group": 60,
    }
    parsed_json = mod.parse_lvb_row(json_row, vdir)
    assert parsed_json is not None
    assert parsed_json["example_id"] == "lvb:q1"
    assert parsed_json["video_id"] == "lvb:v100"
    assert parsed_json["dataset"] == "longvideobench"
    assert parsed_json["task"] == "S2E"
    assert parsed_json["choices"] == ["Red", "Blue", "Green", "Yellow"]
    assert parsed_json["answer_idx"] == 1
    assert parsed_json["eval_method"] == "multiple_choice"
    assert parsed_json["metadata"]["duration_group"] == 60
    assert parsed_json["metadata"]["is_visual_only"] is True

    # Parquet format with trailing "N/A" and empty options + subtitle question (not visual-only)
    parquet_row = {
        "id": "q2",
        "video_id": "v200",
        "question": "According to the subtitle, what did she say?",
        "option0": "Hello",
        "option1": "Goodbye",
        "option2": "Thanks",
        "option3": "N/A",
        "option4": "",
        "correct_choice": 2,
        "question_category": "O3O",
        "topic_category": "Drama",
        "duration": 580.0,
        "duration_group": 600,
    }
    parsed_pq = mod.parse_lvb_row(parquet_row, vdir)
    assert parsed_pq is not None
    assert parsed_pq["choices"] == ["Hello", "Goodbye", "Thanks"]
    assert parsed_pq["answer_idx"] == 2
    assert parsed_pq["video_path"].endswith("v200.mp4")
    assert parsed_pq["metadata"]["is_visual_only"] is False

    # TOS category must also be classified non-visual-only
    tos_row = {**json_row, "id": "q3", "question_category": "TOS", "question": "What happened first?"}
    parsed_tos = mod.parse_lvb_row(tos_row, vdir)
    assert parsed_tos is not None
    assert parsed_tos["metadata"]["is_visual_only"] is False

    # Out-of-range answer_idx must be rejected
    bad_row = {**parquet_row, "id": "q4", "correct_choice": 3}  # only 3 choices after N/A drop
    assert mod.parse_lvb_row(bad_row, vdir) is None

    # Verify manifest JSONL loads cleanly in eval_p2_downstream.load_manifest_items
    manifest = tmp_path / "manifest_lvb_val_visual.jsonl"
    manifest.write_text(json.dumps(parsed_json) + "\n", encoding="utf-8")
    loaded = p2f.load_manifest_items(manifest)
    assert len(loaded) == 1
    assert loaded[0].example_id == "lvb:q1"
    assert loaded[0].answer_idx == 1
    assert loaded[0].metadata["duration_group"] == 60
    assert loaded[0].direct is False


# --------------------------------------------------------------------------------------
# 4. eval_long_video_foveation.py Phase 4 arms, T=32 CPU dry-run, and per_duration_group
# --------------------------------------------------------------------------------------


def test_eval_long_video_phase4_arms_t32_and_duration_groups(tmp_path: Path) -> None:
    mod = _load_script("eval_long_video_foveation")
    arms = "text_only,rect_dense_t4,dense_t16,coarse_scout_t64,scout_kf_t64,coarse_bu_kf,scout_unified_kf,scout_strip_zoom"
    assert "coarse_bu_kf" in mod.DEFAULT_ARMS
    assert "coarse_bu_kf" not in mod.SCOUT_ARMS and "coarse_bu_kf" not in mod.PERIPH_ARMS
    assert "scout_unified_kf" in mod.SCOUT_ARMS and "scout_unified_kf" not in mod.PERIPH_ARMS
    assert "scout_strip_zoom" in mod.SCOUT_ARMS and "scout_strip_zoom" not in mod.PERIPH_ARMS
    assert "text_only" in mod.DEFAULT_ARMS

    out_dir = tmp_path / "p4_t32"
    mod.main([
        "--dry-run-stub",
        "--out-dir", str(out_dir),
        "--arms", arms,
        "--max-examples", "2",
        "--num-frames", "32",
        "--k-regions", "64",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--scout-tpf", "8",
        "--n-boot", "20",
    ])
    recs = [json.loads(line) for line in (out_dir / "long_video_records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    arm_list = arms.split(",")
    assert len(recs) == 2 * len(arm_list)

    bu = [r for r in recs if r["arm"] == "coarse_bu_kf"]
    assert len(bu) == 2
    assert all(r["scout_llm_ms"] == 0.0 and r["periph_ms"] == 0.0 and r["sensor_ms"] == 0.0 for r in bu)
    assert all(r["n_visual_tokens"] == 64 * 4 for r in bu)

    for a in ("scout_unified_kf", "scout_strip_zoom"):
        ar = [r for r in recs if r["arm"] == a]
        assert len(ar) == 2
        assert all(r["periph_ms"] == 0.0 and r["sensor_ms"] == 0.0 for r in ar)
        assert all(r["n_visual_tokens"] == 64 * 4 for r in ar)

    txt = [r for r in recs if r["arm"] == "text_only"]
    assert len(txt) == 2
    assert all(r["n_visual_tokens"] == 0 and r["frontend_ms"] == 0.0 for r in txt)

    # Verify per_duration_group summary & markdown rendering
    dg_recs = []
    for i, r in enumerate(recs):
        dg_recs.append({**r, "duration_group": 60 if i < len(arm_list) else 600})
    summary = mod.summarize(dg_recs, arm_list, direct=False, n_boot=20, seed=0)
    assert sorted(summary["per_duration_group"].keys()) == ["60", "600"]
    assert "scout_unified_kf" in summary["per_duration_group"]["60"]
    md = mod.format_markdown(
        summary,
        {"backend": "stub", "num_frames": 32, "k_regions": 64, "n_items": 2, "n_videos": 1, "direct": False, "wall_s": 0.1},
    )
    assert "## Per-duration-group (correct)" in md
    assert "| 60 |" in md and "| 600 |" in md
    assert "scout_unified_kf" in md and "scout_strip_zoom" in md


def test_decode_raw_fast_synthetic_mp4(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    mod = _load_script("eval_long_video_foveation")

    mp4_path = tmp_path / "synth_20s.mp4"
    width, height, fps, n_frames = 800, 450, 16, 320
    with av.open(str(mp4_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(n_frames):
            val = int((i * 255) // max(1, n_frames - 1))
            img = np.full((height, width, 3), val, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    frames, timestamps = mod._decode_raw_fast(mp4_path, num_frames=16, max_side=512)
    assert frames.ndim == 4
    assert frames.shape[0] == 16 and frames.shape[1] == 3
    h_out, w_out = int(frames.shape[2]), int(frames.shape[3])
    assert max(h_out, w_out) <= 512
    assert abs((w_out / h_out) - (width / height)) < 0.05
    assert float(frames.min().item()) >= 0.0 and float(frames.max().item()) <= 1.0
    assert len(timestamps) == 16
    assert all(timestamps[i] <= timestamps[i + 1] for i in range(len(timestamps) - 1))
