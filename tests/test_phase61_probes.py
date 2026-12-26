"""Offline unit & integration tests for Phase 6.1A and Phase 6.1B probes."""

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
    fps: int = 2,
    n_frames: int = 440,
    gop_size: int = 10,
    seed: int = 1234,
) -> None:
    """Create a deterministic multi-GOP MPEG4 .mp4 (220s @ 2fps by default)."""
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
            phase = (i // 40) % 3
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, phase] = int((40 + i * 5) % 256)
            x0 = (i * 7) % max(1, width - 24)
            img[:, x0 : x0 + 24, (phase + 1) % 3] = 220
            img[10:26, 10:26, 2] = int(rng.integers(0, 255))
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------------------
# 1. Unit tests for OCR scoring helper
# --------------------------------------------------------------------------------------


def test_ocr_match_score_unit() -> None:
    p61b = _load_script("eval_phase61b_pairwise_detail")

    # Empty OCR -> zero score
    res_empty = p61b.ocr_match_score([], "What is shown in room 403?", ["403", "404"])
    assert res_empty["score"] == 0.0
    assert res_empty["num_bonus"] == 0.0
    assert res_empty["matched_nums"] == []
    assert res_empty["matched_tokens"] == []

    # Exact numeric ID match ("403")
    res_num = p61b.ocr_match_score(["DOOR 403", "EXIT"], "What is behind door 403?")
    assert res_num["num_bonus"] == 1.0
    assert "403" in res_num["matched_nums"]
    assert res_num["score"] == pytest.approx(1.0)

    # Proper name match (no numeric ID)
    res_name = p61b.ocr_match_score(
        ["Dr. Winkelmann", "Lab Report"],
        "Who signed the report?",
        ["Winkelmann", "Smith", "Jones", "Lee"],
    )
    assert res_name["num_bonus"] == 0.0
    assert "winkelmann" in res_name["matched_tokens"]
    assert "report" in res_name["matched_tokens"]
    assert 0.0 < res_name["score"] <= 1.0

    # Unrelated OCR text -> zero score
    res_miss = p61b.ocr_match_score(["banana smoothie"], "What happens near the stadium gate?")
    assert res_miss["score"] == 0.0
    assert res_miss["matched_tokens"] == []


# --------------------------------------------------------------------------------------
# 2. End-to-end Phase 6.0 -> Phase 6.1A -> Phase 6.1B pipeline
# --------------------------------------------------------------------------------------


def test_phase61a_and_61b_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("numpy")

    p6 = _load_script("eval_phase6_failure_decomp")
    p61a = _load_script("eval_phase61a_occurrence_cpu")
    p61b = _load_script("eval_phase61b_pairwise_detail")

    vids_dir = tmp_path / "videos"
    vids_dir.mkdir()
    for i, vid in enumerate(("v0", "v1")):
        _write_multi_gop_mp4(vids_dir / f"{vid}.mp4", seed=200 + i)

    manifest_rows = [
        # v0: 1 recoverable (after), 1 existing hit (first), 1 point ref (before)
        {
            "example_id": "ex_v0_rec",
            "dataset": "lvbench",
            "video_id": "v0",
            "video_path": str(vids_dir / "v0.mp4"),
            "question": "What happens right after the bright flash appears?",
            "choices": ["alpha", "beta", "gamma", "delta"],
            "answer_idx": 1,
            "answer_letter": "B",
            "direct": False,
            "eval_method": "multiple_choice",
            "task": "event understanding",
            "metadata": {"category": "sport", "duration_sec": 220.0, "ref_start_sec": 10.0, "ref_end_sec": 24.0},
        },
        {
            "example_id": "ex_v0_hit",
            "dataset": "lvbench",
            "video_id": "v0",
            "video_path": str(vids_dir / "v0.mp4"),
            "question": "What is the first object shown in room 403?",
            "choices": ["red", "green", "blue", "yellow"],
            "answer_idx": 0,
            "answer_letter": "A",
            "direct": False,
            "eval_method": "multiple_choice",
            "task": "object recognition",
            "metadata": {"category": "sport", "duration_sec": 220.0, "ref_start_sec": 100.0, "ref_end_sec": 112.0},
        },
        {
            "example_id": "ex_v0_pt",
            "dataset": "lvbench",
            "video_id": "v0",
            "video_path": str(vids_dir / "v0.mp4"),
            "question": "What happened before the scoreboard switched?",
            "choices": ["goal", "foul", "timeout", "halftime"],
            "answer_idx": 2,
            "answer_letter": "C",
            "direct": False,
            "eval_method": "multiple_choice",
            "task": "temporal reasoning",
            "metadata": {"category": "sport", "duration_sec": 220.0, "ref_start_sec": 195.0, "ref_end_sec": 195.0},
        },
        # v1: 1 recoverable (last), 1 existing hit
        {
            "example_id": "ex_v1_rec",
            "dataset": "lvbench",
            "video_id": "v1",
            "video_path": str(vids_dir / "v1.mp4"),
            "question": "Which speaker appears last on stage?",
            "choices": ["one", "two", "three", "four"],
            "answer_idx": 3,
            "answer_letter": "D",
            "direct": False,
            "eval_method": "multiple_choice",
            "task": "temporal reasoning",
            "metadata": {"category": "tv", "duration_sec": 220.0, "ref_start_sec": 20.0, "ref_end_sec": 30.0},
        },
        {
            "example_id": "ex_v1_hit",
            "dataset": "lvbench",
            "video_id": "v1",
            "video_path": str(vids_dir / "v1.mp4"),
            "question": "Which logo stays visible in the studio?",
            "choices": ["A1", "B2", "C3", "D4"],
            "answer_idx": 1,
            "answer_letter": "B",
            "direct": False,
            "eval_method": "multiple_choice",
            "task": "reasoning",
            "metadata": {"category": "tv", "duration_sec": 220.0, "ref_start_sec": 180.0, "ref_end_sec": 192.0},
        },
    ]
    man_path = tmp_path / "manifest.jsonl"
    man_path.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    rec_rows = [
        {"example_id": "ex_v0_rec", "arm": "Index8", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": False, "correct": 0},
        {"example_id": "ex_v0_rec", "arm": "Oracle_fixed20s", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 1},
        {"example_id": "ex_v0_hit", "arm": "Index8", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 1},
        {"example_id": "ex_v0_hit", "arm": "Oracle_fixed20s", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 1},
        {"example_id": "ex_v0_pt", "arm": "Index8", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": False, "correct": 0},
        {"example_id": "ex_v0_pt", "arm": "Oracle_fixed20s", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 0},
        {"example_id": "ex_v1_rec", "arm": "Index8", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": False, "correct": 0},
        {"example_id": "ex_v1_rec", "arm": "Oracle_fixed20s", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 1},
        {"example_id": "ex_v1_hit", "arm": "Index8", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 0},
        {"example_id": "ex_v1_hit", "arm": "Oracle_fixed20s", "strict_short_ref": True, "has_explicit_ts": False, "ref_hit_actual": True, "correct": 1},
    ]
    rec_path = tmp_path / "phase5b2_records.jsonl"
    rec_path.write_text("\n".join(json.dumps(r) for r in rec_rows) + "\n", encoding="utf-8")

    # Step 0: Generate synthetic Phase 6.0 embeddings
    out_p6 = tmp_path / "out_p6"
    p6.main(
        [
            "--manifest", str(man_path),
            "--phase5b2-records", str(rec_path),
            "--out-dir", str(out_p6),
            "--dry-run-stub",
            "--no-make-contact-sheets",
            "--seed", "42",
        ]
    )
    emb_dir = out_p6 / "embeddings"
    assert (emb_dir / "queries.pt").exists()
    assert (emb_dir / "v0.pt").exists()
    assert (emb_dir / "v1.pt").exists()

    # Step 1: Phase 6.1A (CPU-only)
    out_61a = tmp_path / "out_61a"
    p61a.main(
        [
            "--manifest", str(man_path),
            "--embeddings-dir", str(emb_dir),
            "--phase5b2-records", str(rec_path),
            "--out-dir", str(out_61a),
            "--seed", "42",
        ]
    )
    sum_61a = json.loads((out_61a / "phase61a_summary.json").read_text(encoding="utf-8"))
    md_61a = (out_61a / "phase61a_summary.md").read_text(encoding="utf-8")
    assert "## 1. Corrected Depth & Within-Video Shuffled Expectation" in md_61a
    assert "## 2. Soft Occurrence Graph Storage Accounting" in md_61a
    assert "Astra §8A GO/NO-GO" in md_61a
    assert sum_61a["meta"]["n_strict_short_no_ts"] == 5
    assert sum_61a["meta"]["n_recoverable_37"] == 2
    assert sum_61a["meta"]["n_pairs_exported"] == 5

    # Verify all 3 tolerance criteria + point_refs / interval_refs + shuffled expectations
    for crit in ("frame_5s", "strict_overlap", "exact_frame_inside"):
        for rn in p61a.RANKING_NAMES:
            d = sum_61a["depth_audit"]["strict_short_no_ts"][crit][rn]
            assert d["n"] == 5
            for k in ("1", "3", "5", "10", "20"):
                tk = d["top_k"][k]
                assert tk["hit_rate"] is not None and 0.0 <= tk["hit_rate"] <= 1.0
                assert tk["shuf_rate"] is not None and 0.0 <= tk["shuf_rate"] <= 1.0
                assert math.isfinite(tk["excess_rate"])
    assert sum_61a["depth_audit"]["point_refs"]["exact_frame_inside"]["SO400M_q"]["n"] == 1
    assert sum_61a["depth_audit"]["interval_refs"]["exact_frame_inside"]["SO400M_q"]["n"] == 4

    # Verify equal-width visual-twin percentiles in [0, 100]
    for ek in ("base", "strong"):
        for sub in ("strict_short_no_ts", "recoverable_37"):
            vt = sum_61a["equal_window_twin_pct"][ek][sub]
            assert vt["med_pct_vs_all_distant_20s"] is not None
            assert 0.0 <= vt["med_pct_vs_all_distant_20s"] <= 100.0
            if vt["med_pct_vs_peer_distant_top1"] is not None:
                assert 0.0 <= vt["med_pct_vs_peer_distant_top1"] <= 100.0

    # Verify graph storage accounting
    for ek in ("base", "strong"):
        gs = sum_61a["graph_storage"][ek]
        assert gs["med_graph_packed_kib_per_hr"] > 0.0
        assert gs["med_graph_aligned_kib_per_hr"] >= gs["med_graph_packed_kib_per_hr"]
        assert gs["med_compact_mib_per_hr"] is not None

    # Verify all rerankers + reversed/shuffled controls on BOTH pools
    for pool in ("SO400M_q", "Fusion_qc_mixed"):
        pt = sum_61a["rerankers"][pool]
        for rn in p61a.RERANKER_NAMES:
            m = pt[rn]
            assert m["n_123"] == 5
            assert m["hit1"] is not None and math.isfinite(m["hit1"])
            assert m["hit3"] is not None and math.isfinite(m["hit3"])
            assert m["hit5"] is not None and math.isfinite(m["hit5"])
            assert math.isfinite(m["retention_frac"])
            assert m["lovo_total_folds"] == 2
        assert "any_go" in sum_61a["go_nogo"][pool]

    # Verify phase61b_pairs.json non-overlapping distractors (dist > 20s from ref_win)
    pairs_path = out_61a / "phase61b_pairs.json"
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    assert len(pairs) == 5
    for p in pairs:
        rlo, rhi = p["ref_win"]
        assert p["hard_distractor"] is not None
        assert len(p["distractors"]) >= 2
        for d in p["distractors"]:
            dist = p6._interval_distance(d["start_sec"], d["end_sec"], (rlo, rhi))
            assert dist is not None and dist > 20.0
            assert d["dist_from_ref_sec"] == pytest.approx(dist)

    # Step 2: Phase 6.1B with saved embeddings (--dry-run-stub)
    out_61b = tmp_path / "out_61b"
    p61b.main(
        [
            "--manifest", str(man_path),
            "--pairs-json", str(pairs_path),
            "--embeddings-dir", str(emb_dir),
            "--out-dir", str(out_61b),
            "--decode-max-side", "320",
            "--dry-run-stub",
            "--seed", "42",
        ]
    )
    sum_61b = json.loads((out_61b / "phase61b_summary.json").read_text(encoding="utf-8"))
    md_61b = (out_61b / "phase61b_summary.md").read_text(encoding="utf-8")
    assert sum_61b["meta"]["ctx_source"] == "saved_embeddings"
    assert sum_61b["meta"]["patch_alignment_cos"] is not None
    assert math.isfinite(sum_61b["meta"]["patch_alignment_cos"])
    assert "## Subset: `All_123`" in md_61b
    assert "## Subset: `recoverable_37`" in md_61b
    assert len(p61b.REPRESENTATIONS) == 13

    for qm in ("question_only", "question_plus_choices"):
        for rep in p61b.REPRESENTATIONS:
            m = sum_61b["metrics"]["All_123"][qm][rep]
            assert m["n"] == 5
            assert m["pair_acc"] is not None and 0.0 <= m["pair_acc"] <= 1.0
            assert m["way5_top1"] is not None and 0.0 <= m["way5_top1"] <= 1.0
            assert math.isfinite(m["mean_margin"])
            assert math.isfinite(m["pair_delta_vs_global"])
            assert isinstance(m["n_videos_improved"], int)
            assert isinstance(m["n_videos_worsened"], int)

    per_q_61b = _read_jsonl(out_61b / "phase61b_per_question.jsonl")
    assert len(per_q_61b) == 5
    for row in per_q_61b:
        assert "ocr_ref_texts" in row and "ocr_hard_dist_texts" in row

    # Step 3: Phase 6.1B fail-closed FileNotFoundError when video missing & dry-run=False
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
        p61b.main(
            [
                "--manifest", str(man_miss),
                "--pairs-json", str(pairs_path),
                "--out-dir", str(tmp_path / "out_61b_miss"),
            ]
        )

    # Step 4: Phase 6.1B on-the-fly context decode (without --embeddings-dir)
    out_61b_otf = tmp_path / "out_61b_otf"
    p61b.main(
        [
            "--manifest", str(man_path),
            "--pairs-json", str(pairs_path),
            "--out-dir", str(out_61b_otf),
            "--decode-max-side", "320",
            "--no-enable-ocr",
            "--max-items", "2",
            "--dry-run-stub",
            "--seed", "42",
        ]
    )
    sum_otf = json.loads((out_61b_otf / "phase61b_summary.json").read_text(encoding="utf-8"))
    assert sum_otf["meta"]["ctx_source"] == "decoded_on_the_fly"
    assert sum_otf["meta"]["n_items"] == 2
