"""Offline unit & integration tests for Phase 6.0 retrieval failure-decomposition diagnostic."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jepacodec.sensors.peripheral_index import (  # noqa: E402
    StubPeripheralEncoder,
    _run_encoder_sanity_check,
    preprocess_siglip_texts,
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
    width: int = 160,
    height: int = 90,
    fps: int = 5,
    n_frames: int = 450,
    gop_size: int = 25,
    seed: int = 1234,
) -> None:
    """Create a deterministic multi-GOP MPEG4 .mp4 (90s @ 5fps by default)."""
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
            phase = (i // 75) % 3
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, phase] = int((40 + i * 3) % 256)
            x0 = (i * 5) % max(1, width - 20)
            img[:, x0 : x0 + 20, (phase + 1) % 3] = 220
            img[10:25, 10:25, 2] = int(rng.integers(0, 255))
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------------------
# 1. SigLIP 2 text preprocessing & encoder sanity_check
# --------------------------------------------------------------------------------------


def test_preprocess_siglip_texts() -> None:
    samples = ["Who Won The Match?", "Red Car At 01:23", "ABC"]
    assert preprocess_siglip_texts(samples, "google/siglip2-so400m-patch14-384") == [
        "who won the match?",
        "red car at 01:23",
        "abc",
    ]
    assert preprocess_siglip_texts(samples, "Google/SigLIP2-Base") == [
        "who won the match?",
        "red car at 01:23",
        "abc",
    ]
    assert preprocess_siglip_texts(samples, "google/siglip-base-patch16-224") == samples
    assert preprocess_siglip_texts([], "google/siglip2-so400m-patch14-384") == []


def test_sanity_check_valid_and_failure_modes() -> None:
    enc = StubPeripheralEncoder(dim=64, seed=7)
    frames = torch.rand(12, 3, 64, 64)
    sc = enc.sanity_check(frames)
    assert sc["model_id"] == "stub-d64-s7"
    assert sc["dim"] == 64
    assert sc["n_frames"] == 8  # capped at 8 sample frames
    assert abs(sc["mean_norm"] - 1.0) < 1e-2
    assert math.isfinite(sc["mean_interframe_cos"])
    assert math.isfinite(sc["img_text_cos_min"])
    assert math.isfinite(sc["img_text_cos_max"])
    assert sc["img_text_cos_min"] <= sc["img_text_cos_max"]

    with pytest.raises(RuntimeError, match="0 sample frames"):
        enc.sanity_check(torch.empty((0, 3, 64, 64)))

    class _NaNEncoder:
        def encode_images(self, x, batch_size=8):
            out = torch.ones((x.shape[0], 16), dtype=torch.float32)
            out[0, 0] = float("nan")
            return out

        def encode_text(self, texts, batch_size=2):
            return torch.nn.functional.normalize(torch.ones((len(texts), 16)), dim=-1)

    with pytest.raises(RuntimeError, match="non-finite"):
        _run_encoder_sanity_check(_NaNEncoder(), "nan-enc", frames[:2])

    class _ZeroDimEncoder:
        def encode_images(self, x, batch_size=8):
            return torch.empty((x.shape[0], 0), dtype=torch.float32)

        def encode_text(self, texts, batch_size=2):
            return torch.empty((len(texts), 0), dtype=torch.float32)

    with pytest.raises(RuntimeError, match="invalid/mismatched embedding dim"):
        _run_encoder_sanity_check(_ZeroDimEncoder(), "zero-enc", frames[:2])


# --------------------------------------------------------------------------------------
# 2. End-to-end eval_phase6_failure_decomp.py
# --------------------------------------------------------------------------------------


def test_eval_phase6_failure_decomp_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")

    p6 = _load_script("eval_phase6_failure_decomp")

    vids_dir = tmp_path / "videos"
    vids_dir.mkdir()
    vid_ids = ["v0", "v1"]
    for i, vid in enumerate(vid_ids):
        _write_multi_gop_mp4(vids_dir / f"{vid}.mp4", seed=100 + i)

    manifest_rows = [
        # v0: 1 recoverable failure (before/after), 1 existing hit (ordinal), 1 explicit ts
        {
            "example_id": "ex_v0_rec",
            "dataset": "lvbench",
            "video_id": "v0",
            "video_path": str(vids_dir / "v0.mp4"),
            "question": "What happens right after the blue flash appears?",
            "choices": ["alpha", "beta", "gamma", "delta"],
            "answer_idx": 1,
            "answer_letter": "B",
            "direct": False,
            "eval_method": "multiple_choice",
            "task": "event understanding",
            "metadata": {"category": "sport", "duration_sec": 90.0, "ref_start_sec": 5.0, "ref_end_sec": 10.0},
        },
        {
            "example_id": "ex_v0_hit",
            "dataset": "lvbench",
            "video_id": "v0",
            "video_path": str(vids_dir / "v0.mp4"),
            "question": "What is the first object shown in clip 12?",
            "choices": ["red", "green", "blue", "yellow"],
            "answer_idx": 0,
            "answer_letter": "A",
            "direct": False,
            "eval_method": "multiple_choice",
            "task": "object recognition",
            "metadata": {"category": "sport", "duration_sec": 90.0, "ref_start_sec": 70.0, "ref_end_sec": 75.0},
        },
        {
            "example_id": "ex_v0_exp",
            "dataset": "lvbench",
            "video_id": "v0",
            "video_path": str(vids_dir / "v0.mp4"),
            "question": "What color appears at 00:40?",
            "choices": ["red", "green", "blue", "yellow"],
            "answer_idx": 2,
            "answer_letter": "C",
            "direct": False,
            "eval_method": "multiple_choice",
            "task": "color",
            "metadata": {"category": "sport", "duration_sec": 90.0, "ref_start_sec": 38.0, "ref_end_sec": 42.0},
        },
        # v1: 1 recoverable failure (before), 1 existing hit
        {
            "example_id": "ex_v1_rec",
            "dataset": "lvbench",
            "video_id": "v1",
            "video_path": str(vids_dir / "v1.mp4"),
            "question": "What happened before the screen turned bright green?",
            "choices": ["one", "two", "three", "four"],
            "answer_idx": 3,
            "answer_letter": "D",
            "direct": False,
            "eval_method": "multiple_choice",
            "task": "temporal reasoning",
            "metadata": {"category": "tv", "duration_sec": 90.0, "ref_start_sec": 12.0, "ref_end_sec": 18.0},
        },
        {
            "example_id": "ex_v1_hit",
            "dataset": "lvbench",
            "video_id": "v1",
            "video_path": str(vids_dir / "v1.mp4"),
            "question": "Which logo stays visible near the end?",
            "choices": ["A1", "B2", "C3", "D4"],
            "answer_idx": 1,
            "answer_letter": "B",
            "direct": False,
            "eval_method": "multiple_choice",
            "task": "reasoning",
            "metadata": {"category": "tv", "duration_sec": 90.0, "ref_start_sec": 74.0, "ref_end_sec": 80.0},
        },
    ]
    man_path = tmp_path / "manifest.jsonl"
    man_path.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    # Synthetic phase5b2_records.jsonl tagging 2 recoverable failures and 2 existing hits
    rec_rows = [
        {"example_id": "ex_v0_rec", "arm": "Index8", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": False, "correct": 0},
        {"example_id": "ex_v0_rec", "arm": "Oracle_fixed20s", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 1},
        {"example_id": "ex_v0_hit", "arm": "Index8", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 1},
        {"example_id": "ex_v0_hit", "arm": "Oracle_fixed20s", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 1},
        {"example_id": "ex_v0_exp", "arm": "Index8", "strict_short_ref": True, "has_explicit_ts": True, "ref_hit_actual": False, "correct": 0},
        {"example_id": "ex_v0_exp", "arm": "Oracle_fixed20s", "strict_short_ref": True, "has_explicit_ts": True, "ref_hit_actual": True, "correct": 1},
        {"example_id": "ex_v1_rec", "arm": "Index8", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": False, "correct": 0},
        {"example_id": "ex_v1_rec", "arm": "Oracle_fixed20s", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 1},
        {"example_id": "ex_v1_hit", "arm": "Index8", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 0},
        {"example_id": "ex_v1_hit", "arm": "Oracle_fixed20s", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 1},
    ]
    rec_path = tmp_path / "phase5b2_records.jsonl"
    rec_path.write_text("\n".join(json.dumps(r) for r in rec_rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_phase6"
    p6.main(
        [
            "--manifest", str(man_path),
            "--phase5b2-records", str(rec_path),
            "--out-dir", str(out_dir),
            "--dry-run-stub",
            "--seed", "42",
        ]
    )

    # 1. Verify FP16 saved embeddings & queries.pt
    for vid in vid_ids:
        payload = torch.load(out_dir / "embeddings" / f"{vid}.pt", weights_only=False)
        assert payload["video_id"] == vid
        assert payload["base_embs"].dtype == torch.float16
        assert payload["strong_embs"].dtype == torch.float16
        assert payload["base_embs"].shape[1] == 64
        assert payload["strong_embs"].shape[1] == 96
        assert payload["base_embs"].shape[0] == len(payload["timestamps_sec"])
        assert payload["decode_stats"]["n_seeks"] == 0
        assert "compact_mib_per_hr" in payload["storage_stats"]["base"]
        assert "full_with_pkt_mib_per_hr" in payload["storage_stats"]["strong"]

    q_payload = torch.load(out_dir / "embeddings" / "queries.pt", weights_only=False)
    assert len(q_payload["base_q_embs"]) == 5
    assert q_payload["base_q_embs"]["ex_v0_rec"].dtype == torch.float16
    assert q_payload["strong_q_embs"]["ex_v0_rec"].shape == (96,)
    assert q_payload["base_choice_embs"]["ex_v0_rec"].shape == (4, 64)
    assert q_payload["strong_choice_embs"]["ex_v0_rec"].shape == (4, 96)

    # 2. Verify summary JSON & Markdown
    summary = json.loads((out_dir / "phase6_diag_summary.json").read_text(encoding="utf-8"))
    md = (out_dir / "phase6_diag_summary.md").read_text(encoding="utf-8")
    assert summary["meta"]["n_recoverable_37"] == 2
    assert summary["meta"]["n_existing_hit_30"] == 2
    assert summary["sanity_checks"]["base"]["dim"] == 64
    assert summary["sanity_checks"]["strong"]["dim"] == 96
    assert "upgrade_gates" in summary and "all_pass" in summary["upgrade_gates"]
    assert "## Astra §5 Retrieval Upgrade Gates" in md
    assert "## Retrieval Depth Buckets" in md
    assert "## Zero-Training Representation Probes" in md
    assert "## Visual-Twin Aliasing Summary" in md
    assert "## Recoverable Failure Table (2 cases)" in md

    # 3. Verify all probes present & finite, and recovered/lost counts match per-question rows
    per_q = _read_jsonl(out_dir / "phase6_per_question.jsonl")
    assert len(per_q) == 5
    for row in per_q:
        assert len(row["top32_nms_base"]) >= 1
        assert len(row["top32_nms_strong"]) >= 1
        vt_b = row["visual_twin"]["base"]
        assert vt_b["ref_vs_top1_vis_sim"] is not None
        if row["example_id"] == "ex_v0_exp":
            # Center 40s in 90s video has no frame with |ts - 40| > 60s
            assert vt_b["ref_max_distant_twin_sim"] is None
            assert vt_b["ref_distant_twin_ts"] is None
            assert vt_b["ref_vs_top1_vis_sim_pct"] is None
        else:
            assert vt_b["ref_max_distant_twin_sim"] is not None
            assert vt_b["ref_distant_twin_ts"] is not None
            assert 0.0 <= vt_b["ref_vs_top1_vis_sim_pct"] <= 100.0

    for ek in p6.ENCODER_KEYS:
        for qm in p6.QUERY_MODES:
            for pname in p6.PROBE_NAMES:
                pm = summary["probes"][ek][qm][pname]["strict_short_no_ts"]
                assert pm["n"] == 4
                for hk in ("hit1", "hit3", "hit5", "hit20", "mrr"):
                    assert pm[hk] is not None and math.isfinite(pm[hk])
                exp_rec = sum(
                    1 for r in per_q if r["is_recoverable_failure"] and r["probes"][ek][qm][pname]["hit1_frame5s"]
                )
                exp_lost = sum(
                    1 for r in per_q if r["is_existing_hit_30"] and not r["probes"][ek][qm][pname]["hit1_frame5s"]
                )
                assert pm["recovered_of_37"] == exp_rec
                assert pm["lost_of_30_hits"] == exp_lost

    # 4. Verify rank-depth disjoint buckets sum strictly to subset size n
    for ek in p6.ENCODER_KEYS:
        for sub in p6.SUBSET_NAMES:
            for mkey in ("win_rank_frame5s", "frame_rank_5s"):
                rd = summary["rank_depth"][ek][sub][mkey]
                assert sum(rd["buckets"].values()) == rd["n"]
                if rd["n"] > 0:
                    assert sum(rd["bucket_fracs"].values()) == pytest.approx(1.0, abs=1e-6)

    # 5. Verify contact sheets rendered and valid via PIL
    assert len(summary["contact_sheets"]) == 2
    for sp in summary["contact_sheets"]:
        p = Path(sp)
        assert p.exists() and p.suffix == ".jpg"
        with Image.open(p) as im:
            w, h = im.size
            assert w > 1200 and h > 800

    # 6. Fallback contact sheets when --phase5b2-records is omitted
    out_norec = tmp_path / "out_norec"
    p6.main(
        [
            "--manifest", str(man_path),
            "--out-dir", str(out_norec),
            "--dry-run-stub",
            "--no-save-embeddings",
            "--seed", "42",
        ]
    )
    sum_norec = json.loads((out_norec / "phase6_diag_summary.json").read_text(encoding="utf-8"))
    assert sum_norec["meta"]["n_recoverable_37"] == 0
    assert not (out_norec / "embeddings").exists()
    assert len(sum_norec["contact_sheets"]) >= 1

    # 7. Fail-closed FileNotFoundError when video missing and --dry-run-stub=False
    man_miss = tmp_path / "man_miss.jsonl"
    man_miss.write_text(
        json.dumps(
            {
                "example_id": "miss_0",
                "dataset": "lvbench",
                "video_id": "missing_vid",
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
        p6.main(["--manifest", str(man_miss), "--out-dir", str(tmp_path / "out_miss")])
