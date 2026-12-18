"""Tests: exact sparse-attention FLOPs, decomposed S3 metrics, real-video manifests,
video-clustered bootstrap, staging helpers and the P0/P1 harness (offline, CPU)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import zipfile
from pathlib import Path

import pytest
import torch

from jepacodec.benchmarks import (
    MME_DEV_TASKS,
    MME_EVAL_TASKS,
    MVBENCH_EVAL_TASKS,
    MVBENCH_TASK_SOURCES,
    VideoQAExample,
    build_mme_videoocr_manifest,
    build_mvbench_manifest,
    compute_s3_decomposed_metrics,
    generate_recurring_cuts_clip,
    letterbox_frames,
    load_manifest,
    paired_video_bootstrap_ci,
    save_manifest,
)
from jepacodec.benchmarks.real_video import decode_video_frames, uniform_frame_indices
from jepacodec.profiling import (
    DINOV2_VITS14,
    PRESETS,
    compute_actual_sparse_attn_flops,
    compute_phase0_budget_table,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------
# Exact sparse attention FLOPs + presets
# --------------------------------------------------------------------------------------


def test_actual_attn_flops_balanced() -> None:
    f = compute_actual_sparse_attn_flops([16] * 8, patches_per_region=16, embed_dim=1024, depth=24)
    assert f["imbalance_factor"] == pytest.approx(1.0)
    assert f["actual_vs_crossframe_ratio"] == pytest.approx(0.125)
    assert f["actual_gflops"] == pytest.approx(f["balanced_gflops"])
    assert f["actual_gflops"] == pytest.approx(24 * 4.0 * 1024 * 8 * (16 * 16) ** 2 / 1e9)
    assert f["crossframe_gflops"] == pytest.approx(24 * 4.0 * 1024 * (128 * 16) ** 2 / 1e9)


def test_actual_attn_flops_skewed() -> None:
    counts = [64, 44, 0, 0, 0, 0, 0, 0]
    f = compute_actual_sparse_attn_flops(counts, patches_per_region=16, embed_dim=1024, depth=24)
    # (64^2 + 44^2) / 108^2 = 6032 / 11664
    assert f["actual_vs_crossframe_ratio"] == pytest.approx(6032 / 11664)
    assert f["actual_vs_crossframe_ratio"] == pytest.approx(0.519, abs=5e-3)
    assert f["imbalance_factor"] == pytest.approx(6032 / (11664 / 8)) and f["imbalance_factor"] > 1.0
    # Tensor input (incl. [B, T]) gives the same numbers.
    ft = compute_actual_sparse_attn_flops(torch.tensor(counts), 16, 1024, 24)
    assert ft["actual_gflops"] == pytest.approx(f["actual_gflops"])
    fb = compute_actual_sparse_attn_flops(torch.tensor([counts, counts]), 16, 1024, 24)
    assert fb["actual_gflops"] == pytest.approx(2 * f["actual_gflops"])
    empty = compute_actual_sparse_attn_flops([0] * 8, 16, 1024, 24)
    assert empty["actual_gflops"] == 0.0 and empty["imbalance_factor"] == 1.0
    with pytest.raises(ValueError):
        compute_actual_sparse_attn_flops([-1, 2], 16, 1024, 24)


def test_dinov2_presets() -> None:
    assert DINOV2_VITS14.patches_per_frame == 256 and DINOV2_VITS14.extra_tokens == 1
    for name in ("onevision_dinov2", "qwen3vl_dinov2_224", "qwen3vl_dinov2_25pct", "qwen3vl_vjepa21_192_25pct"):
        assert name in PRESETS
        rep = compute_phase0_budget_table(name)
        assert rep.overhead_gate_passed
    for name in ("qwen3vl_dinov2_25pct", "qwen3vl_vjepa21_192_25pct"):
        p = PRESETS[name]
        assert p.k == 128 and p.k / (p.chunk_frames * p.num_regions) == 0.25
        tok = p.k * p.tokens_per_region
        assert tok == 512
        assert tok == 2 * (p.foveal.image_size // p.foveal.patch_size) ** 2 // 4  # 2 full 512 px frames
        assert tok == 8 * (256 // p.foveal.patch_size) ** 2 // 4  # 8 full 256 px frames
    assert PRESETS["qwen3vl_vjepa21_192_25pct"].peripheral_is_video


# --------------------------------------------------------------------------------------
# Decomposed S3 + cut phase offset
# --------------------------------------------------------------------------------------


def test_cut_phase_offset_default_unchanged_and_shift() -> None:
    a = generate_recurring_cuts_clip(11, num_frames=32, image_size=128)
    b = generate_recurring_cuts_clip(11, num_frames=32, image_size=128, cut_phase_offset=0)
    assert torch.equal(a.frames, b.frames) and torch.equal(a.gt_mask, b.gt_mask)
    assert a.metadata["cut_frames"] == [8, 16, 24]
    c = generate_recurring_cuts_clip(11, num_frames=32, image_size=128, cut_phase_offset=3)
    assert c.metadata["cut_frames"] == [11, 19, 27]
    assert all(t % 8 != 0 for t in c.metadata["cut_frames"]), "cuts must not sit on chunk boundaries"
    assert c.familiar_cut_mask.nonzero().flatten().tolist() == [19, 27]
    assert c.gt_mask.all(dim=1).nonzero().flatten().tolist() == [0, 11]
    assert 27 <= c.metadata["change_t"] < 32
    # Pixels change exactly at the shifted cut.
    assert (c.frames[11] - c.frames[10]).abs().mean() > 5 * (c.frames[10] - c.frames[9]).abs().mean()


def test_s3_decomposed_metrics() -> None:
    clip = generate_recurring_cuts_clip(5, num_frames=32, image_size=128, cut_phase_offset=3)
    T, R = clip.gt_mask.shape
    perfect = compute_s3_decomposed_metrics(clip, clip.gt_mask)
    assert perfect["cold_start_coverage"] == 1.0 and perfect["novel_cut_coverage"] == 1.0
    assert perfect["familiar_return_coverage"] == 0.0 and perfect["redundant_budget_share"] == 0.0
    assert perfect["local_change_recall_exact"] == 1.0 and perfect["local_change_recall_tol2"] == 1.0

    everything = compute_s3_decomposed_metrics(clip, torch.ones(1, T, R, dtype=torch.bool))
    n_fam = int(clip.familiar_cut_mask.sum())
    assert everything["familiar_return_coverage"] == 1.0
    assert everything["redundant_budget_share"] == pytest.approx(n_fam * R / (T * R))

    # Late detection: change caught one frame after onset -> exact miss, tol2 hit.
    t_c, r_c = clip.metadata["change_t"], clip.metadata["change_region"]
    late = torch.zeros(T, R, dtype=torch.bool)
    late[min(T - 1, t_c + 1), r_c] = True
    m = compute_s3_decomposed_metrics(clip, late)
    assert m["local_change_recall_exact"] == 0.0 and m["local_change_recall_tol2"] == 1.0
    assert m["cold_start_coverage"] == 0.0 and m["redundant_budget_share"] == 0.0

    # Half of familiar frames selected: coverage 0.5, budget share = those / all selections.
    half = torch.zeros(T, R, dtype=torch.bool)
    for t in clip.familiar_cut_mask.nonzero().flatten().tolist():
        half[t, : R // 2] = True
    half[0] = True
    m = compute_s3_decomposed_metrics(clip, half)
    assert m["familiar_return_coverage"] == pytest.approx(0.5)
    assert m["redundant_budget_share"] == pytest.approx(n_fam * (R // 2) / (n_fam * (R // 2) + R))
    with pytest.raises(ValueError):
        compute_s3_decomposed_metrics(clip, torch.ones(T, R + 1, dtype=torch.bool))


# --------------------------------------------------------------------------------------
# Manifests
# --------------------------------------------------------------------------------------


def _mock_mme_records() -> list[dict]:
    recs = []
    idx = 0
    # Each eval task: videos 0..4; dev tasks reuse videos 3, 4 (must be dropped) + own videos.
    for ti, task in enumerate(MME_EVAL_TASKS):
        for v in range(5):
            idx += 1
            recs.append({"index": idx, "video_index": str(100 * ti + v), "question": f"q{idx}?", "answer": "B",
                         "eval_method": "multiple_choice", "option": ["w", "x", "y", "z"], "task": task,
                         "task_type": "T"})
    shared = ["3", "4"]  # task 0's videos 3, 4
    for task in MME_DEV_TASKS:
        for v in shared + [f"9{task[:2]}{k}" for k in range(3)]:
            idx += 1
            recs.append({"index": idx, "video_index": v, "question": f"q{idx}?", "answer": "C",
                         "eval_method": "multiple_choice", "option": ["a", "b", "c", "d"], "task": task})
    # Non-MCQ and out-of-scope items are skipped.
    recs.append({"index": 999, "video_index": "7", "question": "text?", "answer": "HELLO",
                 "eval_method": "containment_match", "option": [], "task": MME_EVAL_TASKS[0]})
    recs.append({"index": 998, "video_index": "8", "question": "x?", "answer": "A",
                 "eval_method": "multiple_choice", "option": ["a", "b"], "task": "text_recognition"})
    return recs


def test_mme_manifest_disjoint_and_deterministic(tmp_path: Path) -> None:
    ann = tmp_path / "dataset.json"
    recs = _mock_mme_records()
    ann.write_text(json.dumps(recs), encoding="utf-8")
    vids = tmp_path / "videos"
    vids.mkdir()
    (vids / "3.webm").write_bytes(b"")  # existing file with a non-mp4 extension is resolved
    splits = build_mme_videoocr_manifest(ann, vids)
    dev_v = {e.video_id for e in splits["dev"]}
    eval_v = {e.video_id for e in splits["eval"]}
    assert dev_v and eval_v and not (dev_v & eval_v)
    assert len(splits["eval"]) == 5 * len(MME_EVAL_TASKS)
    assert len(splits["dev"]) == 3 * len(MME_DEV_TASKS)  # shared videos dropped from dev only
    assert {e.task for e in splits["eval"]} == set(MME_EVAL_TASKS)
    assert all(e.answer_idx == 1 and e.answer_letter == "B" for e in splits["eval"])
    assert all(e.split == "dev" for e in splits["dev"]) and all(e.split == "eval" for e in splits["eval"])
    assert splits["eval"][3].video_path.endswith("3.webm")
    assert splits["dev"][0].metadata["manifest_stats"]["dev_dropped_for_video_overlap"] == 2 * len(MME_DEV_TASKS)
    # Order-independent and reproducible.
    again = build_mme_videoocr_manifest(list(reversed(recs)), vids)
    assert [e.example_id for e in again["eval"]] == [e.example_id for e in splits["eval"]]
    assert [e.example_id for e in again["dev"]] == [e.example_id for e in splits["dev"]]
    # JSONL round trip.
    p = save_manifest(splits["eval"], tmp_path / "m.jsonl")
    back = load_manifest(p)
    assert [e.to_dict() for e in back] == [e.to_dict() for e in splits["eval"]]
    with pytest.raises(ValueError):
        build_mme_videoocr_manifest(ann, vids, eval_tasks=("tracking",), dev_tasks=("tracking",))


def test_mvbench_manifest(tmp_path: Path) -> None:
    jdir = tmp_path / "json"
    jdir.mkdir()
    for task in MVBENCH_EVAL_TASKS:
        rows = [{"video": f"{task}_{i}.mp4", "question": "What?", "candidates": ["p", "q", "r"],
                 "answer": ["p", "q", "r"][i % 3]} for i in range(6)]
        rows.append({"video": "bad.mp4", "question": "?", "candidates": ["p", "q"], "answer": "zzz"})
        (jdir / MVBENCH_TASK_SOURCES[task][0]).write_text(json.dumps(rows), encoding="utf-8")
    # A dev task drawn from the same source as an eval task, with overlapping videos.
    dev_rows = [{"video": f"action_antonym_{i}.mp4", "question": "?", "candidates": ["a", "b"], "answer": "a"}
                for i in (0, 1)] + [{"video": "fresh.mp4", "question": "?", "candidates": ["a", "b"], "answer": "b"}]
    (jdir / "dev_src.json").write_text(json.dumps(dev_rows), encoding="utf-8")
    MVBENCH_TASK_SOURCES["_dev_mock"] = ("dev_src.json", "ssv2_video.zip", "ssv2_video")
    try:
        splits = build_mvbench_manifest(jdir, tmp_path / "videos", dev_tasks=("_dev_mock",))
    finally:
        del MVBENCH_TASK_SOURCES["_dev_mock"]
    assert len(splits["eval"]) == 6 * len(MVBENCH_EVAL_TASKS)
    assert [e.video_id for e in splits["dev"]] == ["mvbench:ssv2_video/fresh.mp4"]
    assert not ({e.video_id for e in splits["dev"]} & {e.video_id for e in splits["eval"]})
    e0 = splits["eval"][0]
    assert e0.task == MVBENCH_EVAL_TASKS[0] and e0.answer_idx == 0 and e0.answer_letter == "A"
    assert Path(e0.video_path).as_posix().endswith("videos/ssv2_video/action_antonym_0.mp4")
    assert splits["eval"][1].answer_idx == 1
    with pytest.raises(ValueError):
        build_mvbench_manifest(jdir, tmp_path / "videos", eval_tasks=("nope",))


def test_video_example_validation() -> None:
    kw = dict(example_id="x", dataset="mvbench", task="t", video_id="v", video_path="p", question="q",
              choices=["a", "b"], answer_idx=1, answer_letter="B", split="eval")
    VideoQAExample(**kw)
    with pytest.raises(ValueError):
        VideoQAExample(**{**kw, "answer_letter": "A"})
    with pytest.raises(ValueError):
        VideoQAExample(**{**kw, "split": "train"})
    with pytest.raises(ValueError):
        VideoQAExample(**{**kw, "answer_idx": 2})


# --------------------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------------------


def test_letterbox_preserves_aspect() -> None:
    frames = torch.ones(2, 3, 90, 160)
    out = letterbox_frames(frames, 64)
    assert out.shape == (2, 3, 64, 64)
    rows = out[0, 0].mean(dim=1)
    filled = (rows > 0.5).nonzero().flatten()
    assert int(filled.numel()) == 36  # 90 * 64 / 160
    assert float(out[0, :, 0].max()) == 0.0 and float(out[0, :, -1].max()) == 0.0
    assert uniform_frame_indices(10, 4) == [1, 3, 6, 8]
    assert uniform_frame_indices(2, 4) == [0, 0, 1, 1]


def test_decode_video_frames_pyav(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    path = tmp_path / "clip.mp4"
    with av.open(str(path), mode="w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(20):
            img = np.full((48, 64, 3), i * 12, dtype=np.uint8)
            for pkt in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)
    frames, times = decode_video_frames(path, num_frames=4, target_size=32, backends=("pyav",))
    assert frames.shape == (4, 3, 32, 32) and frames.dtype == torch.float32
    assert 0.0 <= float(frames.min()) and float(frames.max()) <= 1.0
    assert times == sorted(times) and len(times) == 4
    centre = frames[:, :, 16, 16].mean(dim=1)
    assert bool((centre[1:] > centre[:-1]).all()), "uniform sampling must follow the brightness ramp"
    assert float(frames[:, :, 0].max()) == 0.0  # 4:3 letterboxed into a square
    with pytest.raises(FileNotFoundError):
        decode_video_frames(tmp_path / "missing.mp4")


# --------------------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------------------


def _records(correct_by_video: dict[str, list[int]]) -> list[dict]:
    return [{"example_id": f"{v}:{i}", "video_id": v, "correct": c}
            for v, cs in correct_by_video.items() for i, c in enumerate(cs)]


def test_paired_video_bootstrap_ci() -> None:
    vids = [f"v{i}" for i in range(30)]
    a = _records({v: [1, 1, 1] if i % 5 else [1, 0, 1] for i, v in enumerate(vids)})
    b = _records({v: [0, 1, 0] if i % 3 else [1, 1, 0] for i, v in enumerate(vids)})
    r1 = paired_video_bootstrap_ci(a, b, n_boot=500, seed=3)
    r2 = paired_video_bootstrap_ci(list(reversed(a)), b, n_boot=500, seed=3)
    assert r1 == r2, "deterministic given the seed, independent of record order"
    assert r1["n_videos"] == 30 and r1["n_questions"] == 90
    assert r1["diff"] == pytest.approx(r1["acc_a"] - r1["acc_b"]) and r1["diff"] > 0
    assert 0 < r1["ci95_lo"] <= r1["diff"] <= r1["ci95_hi"]
    assert paired_video_bootstrap_ci(a, b, n_boot=500, seed=4) != r1

    # Clustering: one video holds all the signal. Question-level resampling would give a
    # tight CI; video-level resampling must give a wide one that crosses zero.
    clustered_a = _records({"big": [1] * 40, **{f"s{i}": [0] for i in range(9)}})
    clustered_b = _records({"big": [0] * 40, **{f"s{i}": [0] for i in range(9)}})
    c = paired_video_bootstrap_ci(clustered_a, clustered_b, n_boot=1000, seed=0)
    assert c["n_videos"] == 10 and c["ci95_lo"] <= 0.0 < c["diff"]

    with pytest.raises(ValueError):
        paired_video_bootstrap_ci(a, _records({"zzz": [1]}))


# --------------------------------------------------------------------------------------
# Staging helpers
# --------------------------------------------------------------------------------------


def test_staging_selective_extract(tmp_path: Path) -> None:
    mod = _load_script("stage_real_datasets")
    zpath = tmp_path / "a.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("scene_qa/video/Top1.mp4", b"x" * 10)
        zf.writestr("scene_qa/video/Top2.mp4", b"y" * 5)
        zf.writestr("Video/12.mp4", b"z" * 7)
        zf.writestr("__MACOSX/Video/._12.mp4", b"junk")
        zf.writestr("../evil.mp4", b"bad")
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
    by_suffix = mod.match_members_by_suffix(names, ["Top1.mp4", "missing.mp4"])
    assert by_suffix == {"Top1.mp4": "scene_qa/video/Top1.mp4"}
    by_stem = mod.match_members_by_stem(names, ["12", "13"])
    assert by_stem == {"12": "Video/12.mp4"}
    rep = mod.extract_members(zpath, by_suffix, tmp_path / "out", lambda rel, m: rel)
    assert rep["extracted"] == 1 and (tmp_path / "out" / "Top1.mp4").read_bytes() == b"x" * 10
    assert not (tmp_path / "out" / "Top2.mp4").exists(), "only needed videos are extracted"
    again = mod.extract_members(zpath, by_suffix, tmp_path / "out", lambda rel, m: rel)
    assert again["already_present"] == 1 and again["extracted"] == 0
    with pytest.raises(ValueError):
        mod.extract_members(zpath, {"evil": "../evil.mp4"}, tmp_path / "out", lambda k, m: m)


# --------------------------------------------------------------------------------------
# P0 / P1 harness
# --------------------------------------------------------------------------------------


def test_p1_dry_run_stub_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_script("run_p0_p1_real_eval")
    rc = mod.main(["--stage", "p1", "--dry-run-stub", "--device", "cpu", "--out-dir", str(tmp_path),
                   "--n-boot", "200"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Paired bootstrap (resampled by video_id)" in out and "| temporal_stride |" in out
    recs = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    arms = {r["arm"] for r in recs}
    assert arms == set(mod.P1_ARMS)
    n_ex = len({r["example_id"] for r in recs})
    assert n_ex == 4 and len(recs) == 4 * len(mod.P1_ARMS)
    required = {"example_id", "video_id", "arm", "pred_idx", "correct", "margin", "selected_tokens",
                "counts_per_frame", "actual_attn_gflops", "imbalance_factor", "wall_clock_ms", "peak_vram_mb"}
    by = {}
    for r in recs:
        assert required <= set(r)
        assert len(r["counts_per_frame"]) == 8 and r["imbalance_factor"] >= 1.0 - 1e-9
        by.setdefault(r["arm"], []).append(r)
    k = 128
    budget = by["temporal_stride"][0]["selected_tokens"]
    for arm in mod.P1_ARMS:
        if arm in ("text_only", "dense_full"):
            continue
        for r in by[arm]:
            assert r["selected_tokens"] == budget, f"{arm} breaks token parity"
            if arm.startswith(("dense_gather_", "sparse_encode_")):
                assert sum(r["counts_per_frame"]) == k
    assert by["dense_full"][0]["selected_tokens"] == 4 * budget and by["text_only"][0]["selected_tokens"] == 0
    assert by["temporal_stride"][0]["counts_per_frame"] == [64, 0, 0, 0, 64, 0, 0, 0]
    for r in by["dense_gather_uniform"]:
        assert r["counts_per_frame"] == [16] * 8 and r["imbalance_factor"] == pytest.approx(1.0)
    # Dense-gather and sparse-encode of a router share the selection mask (same counts).
    for router in mod.P1_ROUTERS:
        for g, s in zip(by[f"dense_gather_{router}"], by[f"sparse_encode_{router}"]):
            assert g["example_id"] == s["example_id"] and g["counts_per_frame"] == s["counts_per_frame"]
            assert g["actual_attn_gflops"] == pytest.approx(s["actual_attn_gflops"])
    summary = json.loads((tmp_path / "p1_summary.json").read_text(encoding="utf-8"))
    assert {r["arm"] for r in summary["rows"]} == set(mod.P1_ARMS)
    qs = {c["question"] for c in summary["comparisons"]}
    assert {"vs matched temporal stride", "sparse-encoding loss", "selection quality"} <= qs


def test_p0_dry_run_stub(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_script("run_p0_p1_real_eval")
    rc = mod.main(["--stage", "p0", "--dry-run-stub", "--device", "cpu", "--out-dir", str(tmp_path),
                   "--max-examples", "2", "--retention-clips", "1"])
    out = capsys.readouterr().out
    assert rc == 0 and "PARITY: PASS" in out
    rep = json.loads((tmp_path / "p0_report.json").read_text(encoding="utf-8"))
    assert rep["parity"]["cos_mean"] > 0.999 and rep["parity"]["top_answer_agreement"] == 1.0
    assert set(rep["retention"]) == {"1.0", "0.998", "0.5", "0.25", "0.21"}
    assert rep["retention"]["1.0"]["region_cos"] == pytest.approx(1.0, abs=1e-4)
    assert rep["retention"]["0.998"]["k"] == 511


def test_routers_exact_budget_and_reserve() -> None:
    mod = _load_script("run_p0_p1_real_eval")
    T, R, k = 8, 64, 128
    g = torch.Generator().manual_seed(0)
    sig = {"sobel": torch.rand(T, R, generator=g), "dinov2": torch.rand(T, R, generator=g),
           "vjepa": torch.rand(T, R, generator=g)}
    sig["sobel"][3, :] += 10.0  # a single hot frame
    for router in mod.P1_ROUTERS:
        m = mod.route_chunk(router, sig, k, (0, "vid", router, 0))
        assert m.shape == (T, R) and int(m.sum()) == k, router
        assert torch.equal(m, mod.route_chunk(router, sig, k, (0, "vid", router, 0))), "deterministic"
    b = mod.route_chunk("sobel_b", sig, k, (0, "v", "b", 0))
    assert int(b[3].sum()) == R, "arm B spends its budget on the hot frame"
    cov = mod.route_chunk("sobel_outlier_cov", sig, k, (0, "v", "c", 0))
    assert bool(cov.any(dim=1).all()), "the 25% coverage reserve touches every frame"


def test_manifest_driven_p1_with_real_video_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    exs = []
    for v in range(2):
        path = tmp_path / f"v{v}.mp4"
        with av.open(str(path), mode="w") as out:
            stream = out.add_stream("mpeg4", rate=8)
            stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
            for i in range(16):
                img = np.zeros((64, 96, 3), dtype=np.uint8)
                img[:, (i * 5 + v * 20) % 80 : (i * 5 + v * 20) % 80 + 16] = 255
                for pkt in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                    out.mux(pkt)
            for pkt in stream.encode():
                out.mux(pkt)
        for q in range(2):
            exs.append(VideoQAExample(f"mvbench:t{q}:{v}", "mvbench", f"task{q}", f"mvbench:v{v}", str(path),
                                      "Where does the bar move?", ["left", "right", "up"], q, "AB"[q], "dev"))
    man = save_manifest(exs, tmp_path / "manifest_dev.jsonl")
    mod = _load_script("run_p0_p1_real_eval")
    rc = mod.main(["--stage", "p1", "--dry-run-stub", "--manifest", str(man), "--device", "cpu",
                   "--out-dir", str(tmp_path / "out"), "--n-boot", "100",
                   "--arms", "text_only,temporal_stride,dense_gather_sobel_b,sparse_encode_sobel_b"])
    assert rc == 0
    recs = [json.loads(x) for x in (tmp_path / "out" / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 4 * 4 and {r["video_id"] for r in recs} == {"mvbench:v0", "mvbench:v1"}
    assert all(math.isfinite(r["margin"]) for r in recs)
