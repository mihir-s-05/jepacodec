"""Tests: P1.5 evaluation suite (``scripts/run_p15_suite.py --dry-run-stub``, sprints a/b/c/d/f)
and the Sprint E held-out stager (``scripts/stage_p15_holdout.py``), offline on CPU."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

from jepacodec.benchmarks.real_video import load_manifest

ROOT = Path(__file__).resolve().parents[1]
BUDGET_REGIONS = 256  # 25% of 16 frames x 64 regions (= 1,024 LLM tokens on Qwen3-VL, 256 on the stub)


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def suite():
    return _load_script("run_p15_suite")


@pytest.fixture(scope="module")
def stager():
    return _load_script("stage_p15_holdout")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


_RUNS: dict[str, Path] = {}


def _run(suite, sprint: str, tmp_root: Path, *extra: str) -> Path:
    if sprint not in _RUNS:
        out = tmp_root / f"sprint_{sprint}"
        rc = suite.main(["--sprint", sprint, "--dry-run-stub", "--device", "cpu", "--n-boot", "50",
                         "--out-dir", str(out), *extra])
        assert rc == 0
        _RUNS[sprint] = out
    return _RUNS[sprint]


@pytest.fixture(scope="module")
def tmp_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("p15")


def _by_arm(recs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        out.setdefault(r["arm"], []).append(r)
    return out


REQUIRED = {
    "example_id", "video_id", "dataset", "task", "arm", "pred_idx", "answer_idx", "correct", "margin", "choice_logits",
    "selected_regions", "selected_tokens", "actual_attn_gflops", "imbalance_factor", "counts_per_frame",
    "frame_entropy", "num_connected_components", "mean_selected_neighbors", "padding_fraction",
    "temporal_persistence", "even_frame_fraction", "packed_mask_hex", "sensor_ms", "vision_ms", "llm_ms",
    "wall_clock_ms", "peak_vram_mb",
}


# --------------------------------------------------------------------------------------
# Arm parsing / helpers
# --------------------------------------------------------------------------------------


def test_parse_arm_catalogue(suite) -> None:
    for arms in (suite.SPRINT_A_ARMS, suite.SPRINT_B_ARMS, suite.SPRINT_C_ARMS, suite.SPRINT_F_ARMS):
        for a in arms:
            assert suite.parse_arm(a).name == a
    p = suite.parse_arm
    assert p("sobel_outlier_r0").reserve == 0.0 and p("sobel_outlier_r0125").reserve == 0.125
    assert p("sobel_outlier_r025").reserve == 0.25 and p("sobel_outlier_r050").reserve == 0.5
    s = p("vjepa_fixed_lam025_cap24")
    assert (s.policy, s.semantic, s.lam, s.cap) == ("blended", "vjepa_fixed", 0.25, 24)
    assert p("dinov2_lam100").lam == 1.0 and p("dinov2_lam010").lam == 0.1
    f = p("sobel_fullclip_k256")
    assert f.fullclip and f.k_override == 256
    fd = p("dinov2_fullclip_k256")
    assert fd.fullclip and fd.semantic == "dinov2" and fd.k_override == 256
    st = p("dinov2_stateful_k128")
    assert st.signals == ("stateful_mc", "stateful_dinov2") and not st.fullclip
    assert p("uniform_s2").seed_idx == 2 and not p("uniform_s2").use_valid and p("uniform_valid").use_valid
    g = p("dense_gather_sobel_b")
    assert (g.encode, g.mask_key, g.signals) == ("gather", "sobel_b", ("mc",))
    assert p("temporal_stride_center").stride_phase == -1
    with pytest.raises(ValueError):
        p("nonsense_arm")


def test_stride_frames_and_containment(suite) -> None:
    geo = suite.Geometry(16, 8, 64, 8, 128, 256, 4, 16, 1024, 24)
    assert [suite.stride_frames(geo, ph, 0.25) for ph in range(4)] == [
        [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]
    assert suite.stride_frames(geo, -1, 0.25) == [2, 6, 10, 14]
    assert suite.containment_match("EXIT 12", "The sign says: exit 12.")
    assert not suite.containment_match("EXIT 13", "exit 12")
    assert not suite.containment_match("", "anything")


def test_cluster_bootstrap_fractional(suite) -> None:
    vals = {f"e{i}": (f"v{i // 2}", 0.25 if i % 2 else 0.75) for i in range(20)}
    r = suite.cluster_bootstrap(vals, n_boot=200, seed=0)
    assert r["diff"] == pytest.approx(0.5) and r["n_videos"] == 10 and r["n_questions"] == 20
    assert r["ci95_lo"] <= 0.5 <= r["ci95_hi"]


# --------------------------------------------------------------------------------------
# Sprint A
# --------------------------------------------------------------------------------------


def test_sprint_a_dry_run(suite, tmp_root: Path) -> None:
    out = _run(suite, "a", tmp_root)
    recs = _read_jsonl(out / "sprint_a_records.jsonl")
    summary = json.loads((out / "sprint_a_summary.json").read_text(encoding="utf-8"))
    assert (out / "sprint_a_summary.md").exists()
    by = _by_arm(recs)
    assert set(by) == set(suite.SPRINT_A_ARMS)
    assert len({r["example_id"] for r in recs}) == 4 and len(recs) == 4 * len(suite.SPRINT_A_ARMS)
    for r in recs:
        missing = REQUIRED - set(r)
        assert not missing, f"{r['arm']} lacks {missing}"
        assert len(r["choice_logits"]) >= 2 and r["imbalance_factor"] >= 1.0 - 1e-9
        assert r["wall_clock_ms"] == pytest.approx(
            r["sensor_ms"] + r["peripheral_ms"] + r["router_ms"] + r["select_pack_ms"] + r["vision_ms"] + r["llm_ms"])
    # exact token parity (stub: 1 token / region -> 256 tokens; Qwen3-VL: 1,024)
    for arm, rs in by.items():
        for r in rs:
            if arm == "spatial_downsample_rect":
                assert 0.9 * BUDGET_REGIONS <= r["selected_tokens"] <= BUDGET_REGIONS
                assert r["padding_fraction"] == 0.0
            else:
                assert r["selected_tokens"] == BUDGET_REGIONS, f"{arm} breaks token parity"
            if arm.startswith(("uniform", "regular", "contiguous", "static", "raw", "uncomp", "sobel")):
                assert r["counts_per_frame"] and sum(r["counts_per_frame"]) == BUDGET_REGIONS
    assert by["temporal_stride_p1"][0]["counts_per_frame"] == [0, 64, 0, 0] * 4
    assert by["temporal_stride_center"][0]["stride_frames"] == [2, 6, 10, 14]
    # valid-region policies never select padding; the full-canvas uniform does on letterboxed clips
    for arm in ("uniform_valid", "regular_lattice_valid", "contiguous_blocks_valid", "sobel_outlier_r025",
                "sobel_spatially_shuffled", "sobel_translated"):
        assert all(r["padding_fraction"] == 0.0 for r in by[arm]), arm
    letterboxed = [r for r in by["uniform_s0"] if "micro" in r["video_id"]]
    assert letterboxed and all(r["padding_fraction"] > 0.0 for r in letterboxed)
    # per-arm isolated timing: no sensor / peripheral cost charged to sensor-free arms
    for arm in ("uniform_s0", "uniform_valid", "temporal_stride_p0", "spatial_downsample", "spatial_downsample_rect"):
        assert all(r["sensor_ms"] == 0.0 and r["peripheral_ms"] == 0.0 for r in by[arm]), arm
    for arm in ("sobel_outlier_r025", "static_sobel_mag", "raw_frame_diff", "uncomp_sobel_diff"):
        assert all(r["sensor_ms"] > 0.0 and r["peripheral_ms"] == 0.0 for r in by[arm]), arm
    # count-preserving controls keep the per-frame counts of sobel_outlier_r025
    for a, b in zip(by["sobel_spatially_shuffled"], by["sobel_outlier_r025"]):
        assert a["counts_per_frame"] == b["counts_per_frame"]
    for a, b in zip(by["sobel_translated"], by["sobel_outlier_r025"]):
        assert a["counts_per_frame"] == b["counts_per_frame"]
    assert all(r["counts_per_frame"] == [16] * 16 for r in by["sobel_fixed_per_frame"])
    # summary: phase-averaged temporal stride comparisons
    assert any(row["arm"] == "temporal_stride_avg" for row in summary["rows"])
    vs_avg = [c for c in summary["comparisons"] if c["b"] == "temporal_stride_avg"]
    assert {c["a"] for c in vs_avg} >= {"uniform_valid", "sobel_outlier_r025", "spatial_downsample_rect"}
    assert all(c["n_videos"] == 2 and c["n_questions"] == 4 for c in vs_avg)
    for row in summary["rows"]:
        assert {"acc", "margin", "padding_fraction", "mean_neighbors", "imbalance", "attn_gflops", "wall_ms"} <= set(row)


# --------------------------------------------------------------------------------------
# Sprint B
# --------------------------------------------------------------------------------------


def test_sprint_b_dry_run(suite, tmp_root: Path) -> None:
    out = _run(suite, "b", tmp_root)
    recs = _read_jsonl(out / "sprint_b_records.jsonl")
    by = _by_arm(recs)
    assert set(by) == set(suite.SPRINT_B_ARMS)
    for rs in by.values():
        for r in rs:
            assert REQUIRED <= set(r)
            assert r["selected_tokens"] == BUDGET_REGIONS and sum(r["counts_per_frame"]) == BUDGET_REGIONS
            assert 0.0 <= r["even_frame_fraction"] <= 1.0 and r["padding_fraction"] == 0.0
    for arm in ("dinov2_lam025", "vjepa_fixed_lam050", "vjepa_legacy_lam050", "dinov2_stateful_k128"):
        assert all(r["peripheral_ms"] > 0 and r["sensor_ms"] > 0 for r in by[arm]), arm
    assert all(r["peripheral_ms"] == 0 for r in by["sobel_outlier_r025"])
    for arm in ("dinov2_lam025_cap24", "vjepa_fixed_lam025_cap24"):
        assert all(max(r["counts_per_frame"]) <= 24 for r in by[arm]), arm
    assert all(r["routing_scope"] == "fullclip" for r in by["sobel_fullclip_k256"])
    assert all(r["routing_scope"] == "chunk8" for r in by["dinov2_stateful_k128"])
    for r in by["dinov2_stateful_k128"]:  # K=128 in each of the two chunks
        assert sum(r["counts_per_frame"][:8]) == 128 and sum(r["counts_per_frame"][8:]) == 128
    summary = json.loads((out / "sprint_b_summary.json").read_text(encoding="utf-8"))
    anchored = {c["a"] for c in summary["comparisons"] if c["b"] == "sobel_outlier_r025"}
    assert anchored == set(suite.SPRINT_B_ARMS) - {"sobel_outlier_r025"}
    assert any(c["question"] == "V-JEPA tubelet fix" for c in summary["comparisons"])
    assert all("even_frame_fraction" in row and "imbalance" in row for row in summary["rows"])


# --------------------------------------------------------------------------------------
# Sprint C
# --------------------------------------------------------------------------------------


def test_sprint_c_dry_run(suite, tmp_root: Path) -> None:
    out = _run(suite, "c", tmp_root)
    recs = _read_jsonl(out / "sprint_c_records.jsonl")
    by = _by_arm(recs)
    assert set(by) == set(suite.SPRINT_C_ARMS)
    for p in suite.SPRINT_C_POLICIES:
        for g, s in zip(by[f"dense_gather_{p}"], by[f"sparse_encode_{p}"]):
            assert g["example_id"] == s["example_id"]
            assert g["packed_mask_hex"] == s["packed_mask_hex"], "same exact routed mask"
            assert g["selected_tokens"] == s["selected_tokens"] == BUDGET_REGIONS
        for s in by[f"sparse_encode_{p}"]:
            for key in ("region_cos", "region_cos_centered", "region_rel_l2", "region_norm_ratio"):
                assert isinstance(s[key], float), key
            assert "deepstack_cos" in s
            assert 0.5 < s["region_cos"] <= 1.0 + 1e-6 and s["region_rel_l2"] >= 0.0
    summary = json.loads((out / "sprint_c_summary.json").read_text(encoding="utf-8"))
    assert {c["question"] for c in summary["comparisons"]} == {"sparse-encoding loss"}
    did_pairs = {(d["policy"], d["base"]) for d in summary["did"]}
    assert ("sobel_outlier_r025", "uniform_s0") in did_pairs and ("sobel_outlier_r025", "uniform_valid") in did_pairs
    assert ("uniform_s0", "uniform_s0") not in did_pairs


# --------------------------------------------------------------------------------------
# Sprint D
# --------------------------------------------------------------------------------------


def test_sprint_d_dry_run(suite, tmp_root: Path) -> None:
    out = _run(suite, "d", tmp_root)
    recs = _read_jsonl(out / "sprint_d_records.jsonl")
    summary = json.loads((out / "sprint_d_summary.json").read_text(encoding="utf-8"))
    assert summary["frame_counts"] == [4, 8, 16]
    par = summary["parity"]
    assert par["n"] == 4
    assert "hf_native_video_acc" in par and "custom_image_dense" in par
    for path in ("custom_image_dense", "custom_dense", "native_dense"):
        assert "acc" in par[path] and "hf_acc" in par[path]
    for path in ("custom_dense", "native_dense"):
        assert par[path]["top_answer_agreement"] == 1.0 and par[path]["max_logit_diff"] < 1e-3
    assert {r["num_frames"] for r in recs} == {4, 8, 16}
    assert {r["arm"] for r in recs} == {f"{p}@T{T:02d}" for p in suite.SPRINT_D_POLICIES for T in (4, 8, 16)}
    for r in recs:
        assert r["selected_regions"] == min(BUDGET_REGIONS, r["region_capacity"])
        assert r["selected_tokens"] == r["selected_regions"] and len(r["counts_per_frame"]) == r["num_frames"]
        assert r["keep_ratio"] == pytest.approx(BUDGET_REGIONS / (r["num_frames"] * 64))
        assert r["padding_fraction"] == 0.0 and r["routing_scope"] == "fullclip"
        if "cuts" in r["video_id"]:  # full-canvas clip: the fixed 256-region budget always fits
            assert r["selected_regions"] == BUDGET_REGIONS and not r["budget_capped"]
    t4 = [r for r in recs if r["num_frames"] == 4 and "cuts" in r["video_id"]]
    assert t4 and all(r["counts_per_frame"] == [64] * 4 for r in t4), "T=4 at 256 regions is 100% keep"


# --------------------------------------------------------------------------------------
# Sprint F
# --------------------------------------------------------------------------------------


def test_sprint_f_dry_run(suite, tmp_root: Path) -> None:
    out = _run(suite, "f", tmp_root)
    eff = json.loads((out / "sprint_f_efficiency.json").read_text(encoding="utf-8"))
    assert (out / "sprint_f_efficiency.md").exists()
    assert eff["warmup"] == 3 and eff["iters"] == 4
    assert set(eff["arms"]) == set(suite.SPRINT_F_ARMS)
    for row in eff["arms"].values():
        for st in suite.F_STAGES:
            assert f"{st}_median" in row and f"{st}_p95" in row
            assert row[f"{st}_p95"] >= row[f"{st}_median"] - 1e-9
        assert row["total_ms_median"] > 0 and row["vision_ms_median"] > 0
    assert eff["arms"]["dense_full"]["selected_tokens"] == 4 * BUDGET_REGIONS
    assert eff["arms"]["temporal_stride_p0"]["sensor_ms_median"] == 0.0
    assert eff["arms"]["sobel_outlier_r025"]["sensor_ms_median"] > 0.0
    assert eff["arms"]["dinov2_lam025"]["peripheral_ms_median"] > 0.0
    recs = _read_jsonl(out / "sprint_f_records.jsonl")
    assert len(recs) == 4 * len(suite.SPRINT_F_ARMS)


# --------------------------------------------------------------------------------------
# Direct recognition (containment_match) items
# --------------------------------------------------------------------------------------


def test_direct_recognition_items(suite, tmp_path: Path) -> None:
    man = tmp_path / "direct.jsonl"
    rows = [{"example_id": "mme_videoocr:9", "dataset": "mme_videoocr", "task": "location_recognition",
             "video_id": "mme_videoocr:9", "video_path": "x.mp4", "question": "What does the sign read?",
             "answer_text": "EXIT", "eval_method": "containment_match"}]
    man.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    items = suite.load_manifest_items(man)
    assert len(items) == 1 and suite.is_direct(items[0]) and items[0].answer_text == "EXIT"

    args = suite.parse_args(["--sprint", "a", "--dry-run-stub", "--device", "cpu"])
    import torch

    backend = suite.build_backend(args, torch.device("cpu"))
    syn = suite.synthetic_items(2, 0)[0].src
    ex = suite.DirectExample("synthetic:direct:0", "synthetic", "direct", syn.video_id, "", "What does the sign read?",
                             "sign")
    out = tmp_path / "recs.jsonl"
    with out.open("w", encoding="utf-8") as f:
        recs = suite.evaluate_items("a", [suite.Item(ex, syn)], ["text_only", "uniform_valid"], backend, args,
                                    suite.Peripherals(backend, args), f)
    assert len(recs) == 2
    for r in recs:
        assert r["eval_method"] == "containment_match" and isinstance(r["pred_text"], str)
        assert r["pred_idx"] == -1 and r["margin"] is None and r["choice_logits"] == []
        assert r["correct"] == suite.containment_match("sign", r["pred_text"])


# --------------------------------------------------------------------------------------
# Sprint E held-out stager
# --------------------------------------------------------------------------------------


def _mme_record(idx: int, task: str, video: str, duration: Any, method: str = "multiple_choice",
                answer: Any = "B") -> dict[str, Any]:
    rec = {"index": idx, "task": task, "video_index": video, "question": f"Q{idx}?", "eval_method": method,
           "answer": answer, "task_type": "t"}
    if duration is not None:
        rec["duration"] = duration
    if method == "multiple_choice":
        rec["option"] = ["A. x", "B. y", "C. z"]
    return rec


MME_RECORDS = [
    _mme_record(1, "change_detection", "1", 30),          # preregistered eval -> bans video 1
    _mme_record(2, "counting", "2", 30),                  # preregistered dev  -> bans video 2
    _mme_record(3, "complex_reasoning", "3", 45),         # kept (MCQ)
    _mme_record(4, "complex_reasoning", "1", 20),         # video of eval -> dropped
    _mme_record(5, "scrolling_text", "4", 90),            # too long -> dropped
    _mme_record(6, "table_parsing", "5", None),           # unknown duration -> dropped
    _mme_record(7, "subtitle", "6", "00:59"),             # 59 s -> kept (MCQ)
    _mme_record(8, "location_recognition", "7", 10, "containment_match", "EXIT"),          # kept (direct)
    _mme_record(9, "attribute_recognition", "2", 10, "containment_match", "red"),          # dev video -> dropped
    _mme_record(10, "text_recognition", "9", 10, "containment_match", "abc"),              # not a direct task
    _mme_record(11, "math_formula", "8", 12),             # video in prior manifest_eval.jsonl -> dropped
    _mme_record(12, "handwriting_recognition", "10", 60.0, "containment_match", ["hello", "hi"]),  # kept (direct)
    _mme_record(13, "named_entity", "3", 40, answer="Z"),  # invalid letter -> dropped
]


def _write_mvbench_json(path: Path, prefix: str, n: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    recs = [{"video": f"{prefix}_{i}.mp4", "question": f"{prefix} q{i}?", "candidates": ["a", "b", "c"],
             "answer": "b"} for i in range(n)]
    recs.append({"video": f"{prefix}_bad.mp4", "question": "bad", "candidates": ["a"], "answer": "a"})
    path.write_text(json.dumps(recs), encoding="utf-8")


def _make_data_root(root: Path) -> None:
    mme = root / "mme_videoocr"
    mme.mkdir(parents=True)
    (mme / "dataset.json").write_text(json.dumps(MME_RECORDS), encoding="utf-8")
    prior = {"example_id": "mme_videoocr:x", "video_id": "mme_videoocr:8"}
    (root / "manifest_eval.jsonl").write_text(json.dumps(prior) + "\n", encoding="utf-8")
    (root / "manifest_dev.jsonl").write_text("", encoding="utf-8")
    _write_mvbench_json(root / "mvbench" / "json" / "object_shuffle.json", "os", 3)
    _write_mvbench_json(root / "mvbench" / "json" / "action_count.json", "ac", 2)


def test_build_mme_holdout_filters(stager, tmp_path: Path) -> None:
    banned, counts = stager.prior_video_ids([tmp_path / "missing.jsonl"])
    assert banned == set() and counts[str(tmp_path / "missing.jsonl")] == -1
    mcq, direct, stats = stager.build_mme_holdout(MME_RECORDS, tmp_path / "videos", {"mme_videoocr:8"}, 60.0)
    assert [e.example_id for e in mcq] == ["mme_videoocr:3", "mme_videoocr:7"]
    assert {e.task for e in mcq} == {"complex_reasoning", "subtitle"}
    assert all(e.metadata["duration"] <= 60.0 and e.split == "eval" and e.metadata["holdout"] for e in mcq)
    assert mcq[0].answer_idx == 1 and mcq[0].choices == ["A. x", "B. y", "C. z"]
    assert [d["example_id"] for d in direct] == ["mme_videoocr:12", "mme_videoocr:8"]
    d12 = direct[0]
    assert d12["answer_text"] == "hello" and d12["metadata"]["answer_alternatives"] == ["hi"]
    assert all(d["eval_method"] == "containment_match" for d in direct)
    used = {e.video_id for e in mcq} | {d["video_id"] for d in direct}
    assert not used & {"mme_videoocr:1", "mme_videoocr:2", "mme_videoocr:8"}, "strictly video-disjoint"
    assert stats["dropped_prior_video"] == 3 and stats["dropped_long_or_unknown"] == 2
    assert stats["dropped_other_task"] == 1 and stats["dropped_invalid"] == 1
    # explicit direct-task list overrides the default pattern
    _, direct2, _ = stager.build_mme_holdout(MME_RECORDS, tmp_path / "videos", set(), 60.0, ["text_recognition"])
    assert [d["task"] for d in direct2] == ["text_recognition"]
    # a tighter duration limit drops the 59 s and 60 s items
    mcq3, direct3, _ = stager.build_mme_holdout(MME_RECORDS, tmp_path / "videos", set(), 50.0)
    assert {e.example_id for e in mcq3} == {"mme_videoocr:3", "mme_videoocr:11"}
    assert [d["example_id"] for d in direct3] == ["mme_videoocr:8"]


def test_stage_holdout_skip_download_offline(stager, tmp_path: Path) -> None:
    root = tmp_path / "data"
    _make_data_root(root)
    rc = stager.main(["--data-root", str(root), "--skip-download", "--offline-annotations", "--min-free-gb", "0"])
    assert rc == 0
    mcq = load_manifest(root / stager.MCQ_OUT)
    direct = _read_jsonl(root / stager.DIRECT_OUT)
    mvb = load_manifest(root / stager.MVBENCH_OUT)
    assert [e.example_id for e in mcq] == ["mme_videoocr:3", "mme_videoocr:7"]
    assert {d["example_id"] for d in direct} == {"mme_videoocr:8", "mme_videoocr:12"}
    for d in direct:
        assert {"example_id", "dataset", "task", "video_id", "video_path", "question", "answer_text",
                "eval_method"} <= set(d) and d["eval_method"] == "containment_match"
    assert [e.task for e in mvb] == ["object_shuffle"] * 3 + ["action_count"] * 2
    assert all(e.video_id.startswith("mvbench:perception/videos/") for e in mvb)
    report = json.loads((root / stager.REPORT_OUT).read_text(encoding="utf-8"))
    assert report["banned_prior_videos"] == 1
    assert report["per_dataset"]["mvbench"]["build"]["skipped_invalid"] == 2
    # the suite reads the direct manifest as containment_match items
    suite = _load_script("run_p15_suite")
    items = suite.load_manifest_items(root / stager.DIRECT_OUT)
    assert all(suite.is_direct(i) for i in items) and len(items) == 2


def test_stage_holdout_selective_extract_and_delete(stager, tmp_path: Path) -> None:
    root = tmp_path / "data"
    _make_data_root(root)
    with zipfile.ZipFile(root / "mme_videoocr" / "Video.zip", "w") as zf:
        for stem in ("1", "3", "6", "7", "10"):
            zf.writestr(f"Video/{stem}.mp4", f"vid{stem}".encode())
    (root / "mvbench" / "video").mkdir(parents=True)
    with zipfile.ZipFile(root / "mvbench" / "video" / "perception.zip", "w") as zf:
        for name in ("os_0", "os_1", "ac_0", "ac_1", "unused"):
            zf.writestr(f"videos/{name}.mp4", f"mv{name}".encode())
    rc = stager.main(["--data-root", str(root), "--offline-annotations", "--min-free-gb", "0", "--delete-zips"])
    assert rc == 0
    assert not (root / "mme_videoocr" / "Video.zip").exists(), "--delete-zips removes the archive"
    assert not (root / "mvbench" / "video" / "perception.zip").exists()
    vids = root / "mme_videoocr" / "videos"
    assert sorted(p.name for p in vids.iterdir()) == ["10.mp4", "3.mp4", "6.mp4", "7.mp4"], "only needed videos"
    mv = root / "mvbench" / "videos" / "perception" / "videos"
    assert sorted(p.name for p in mv.iterdir()) == ["ac_0.mp4", "ac_1.mp4", "os_0.mp4", "os_1.mp4"]
    mcq = load_manifest(root / stager.MCQ_OUT)
    assert [e.example_id for e in mcq] == ["mme_videoocr:3", "mme_videoocr:7"]
    assert all(Path(e.video_path).exists() for e in mcq)
    mvb = load_manifest(root / stager.MVBENCH_OUT)
    # os_2 is not in the archive -> dropped as missing once downloads are on
    assert sorted(e.metadata["video_rel"] for e in mvb) == ["ac_0.mp4", "ac_1.mp4", "os_0.mp4", "os_1.mp4"]
    report = json.loads((root / stager.REPORT_OUT).read_text(encoding="utf-8"))
    arch = report["per_dataset"]["mvbench"]["archives"]["perception.zip"]
    assert arch["unmatched_in_archive"] == ["os_2.mp4"] and arch["zip_deleted"]
    assert report["per_dataset"]["mvbench"]["dropped_missing_video"] == 1
