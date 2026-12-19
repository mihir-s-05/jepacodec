"""Tests: P1.7 Sprint E (``scripts/run_p15_suite.py --sprint pre_e/e1/e2/e3/e4 --dry-run-stub``),
matched-quota spatial-coherence controls, temporal-pair aggregation, Unicode / boundary-aware
direct-recognition metrics and the holdout stager's cross-manifest overlap audit. Offline, CPU."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from jepacodec.routing import (
    MASK_POLICIES,
    aggregate_temporal_pairs,
    mask_disjoint_blocks,
    mask_matched_quota_disjoint_blocks,
    mask_sobel_b_blocks,
)
from jepacodec.routing import mask_policies as mp

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_p17_{name}", path)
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


@pytest.fixture(scope="module")
def tmp_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("p17")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _by_arm(recs: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in recs:
        out.setdefault(r["arm"], {})[str(r["example_id"])] = r
    return out


_RUNS: dict[str, Path] = {}


def _run(suite, sprint: str, tmp_root: Path, *extra: str, key: str | None = None) -> Path:
    key = key or sprint
    if key not in _RUNS:
        out = tmp_root / key
        rc = suite.main(["--sprint", sprint, "--dry-run-stub", "--device", "cpu", "--n-boot", "50",
                         "--out-dir", str(out), *extra])
        assert rc == 0
        _RUNS[key] = out
    return _RUNS[key]


def _band_valid(gh: int = 8, gw: int = 8, rows: tuple[int, int] = (2, 6)) -> torch.Tensor:
    v = torch.zeros(gh, gw, dtype=torch.bool)
    v[rows[0]:rows[1]] = True
    return v.flatten()


# --------------------------------------------------------------------------------------
# 1. mask_matched_quota_disjoint_blocks
# --------------------------------------------------------------------------------------


def _ref_with_counts(counts: list[int], R: int = 64, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    ref = torch.zeros(len(counts), R, dtype=torch.bool)
    for t, q in enumerate(counts):
        ref[t, torch.randperm(R, generator=g)[:q]] = True
    return ref


def test_matched_quota_exact_counts_and_flops(suite) -> None:
    counts = [0, 1, 5, 7, 13, 4, 16, 2]
    ref = _ref_with_counts(counts)
    valid = _band_valid()  # 32 valid cells per frame
    out = mask_matched_quota_disjoint_blocks(ref, grid_h=8, grid_w=8, seed=3, valid_mask=valid)
    assert out.dtype == torch.bool and out.shape == ref.shape
    assert out.sum(1).equal(ref.sum(1)) and int(out.sum()) == int(ref.sum())
    assert int((out.sum(1) > 0).sum()) == int((ref.sum(1) > 0).sum()), "same non-empty frame count"
    assert not bool((out & ~valid[None]).any()), "zero padding when q_t <= valid capacity"
    # identical per-frame counts -> identical (chunk-local) attention FLOPs
    args = suite.parse_args(["--sprint", "e3", "--dry-run-stub", "--device", "cpu"])
    geo = suite.make_geometry(args, suite.build_backend(args, torch.device("cpu")), len(counts))
    f_ref = suite.flop_fields(ref.sum(1).tolist(), geo)
    f_out = suite.flop_fields(out.sum(1).tolist(), geo)
    assert f_ref == f_out
    # whole fully-valid 2x2 tiles while >= 4 cells remain: frame with q=16 is 4 full tiles
    tiles = mp._disjoint_tiles(valid.tolist(), 8, 8, 2, 2)
    sel16 = set(out[6].nonzero().flatten().tolist())
    assert sum(set(t) <= sel16 for t in tiles) == 4


@pytest.mark.parametrize("q", [1, 5, 7, 13])
def test_matched_quota_non_multiple_counts(q: int) -> None:
    ref = _ref_with_counts([q, q])
    out = mask_matched_quota_disjoint_blocks(ref, seed=11, valid_mask=_band_valid())
    assert out.sum(1).tolist() == [q, q]
    tiles = mp._disjoint_tiles(_band_valid().tolist(), 8, 8, 2, 2)
    sel = set(out[0].nonzero().flatten().tolist())
    assert sum(set(t) <= sel for t in tiles) >= q // 4, "q // 4 whole tiles before the remainder"


def test_matched_quota_spills_only_past_capacity() -> None:
    valid = _band_valid(rows=(3, 5))  # 16 valid cells
    ref = _ref_with_counts([20, 16, 3])
    out = mask_matched_quota_disjoint_blocks(ref, seed=0, valid_mask=valid)
    assert out.sum(1).tolist() == [20, 16, 3]
    assert int((out[0] & valid).sum()) == 16 and int((out[0] & ~valid).sum()) == 4
    assert not bool((out[1:] & ~valid[None]).any())
    # [T, R] valid masks of uneven capacity are honoured per frame
    vtr = torch.stack([_band_valid(rows=(0, 8)), _band_valid(rows=(2, 4)), _band_valid(rows=(1, 7))])
    out2 = mask_matched_quota_disjoint_blocks(ref, seed=0, valid_mask=vtr)
    assert out2.sum(1).tolist() == [20, 16, 3] and not bool((out2 & ~vtr).any())


def test_matched_quota_deterministic_and_seeded() -> None:
    ref = _ref_with_counts([6, 9, 12, 3])
    a = mask_matched_quota_disjoint_blocks(ref, seed=5, valid_mask=_band_valid())
    b = mask_matched_quota_disjoint_blocks(ref, seed=5, valid_mask=_band_valid())
    c = mask_matched_quota_disjoint_blocks(ref, seed=6, valid_mask=_band_valid())
    assert torch.equal(a, b) and not torch.equal(a, c)
    # independent of the reference's spatial placement: only the counts matter
    ref2 = _ref_with_counts([6, 9, 12, 3], seed=99)
    assert torch.equal(a, mask_matched_quota_disjoint_blocks(ref2, seed=5, valid_mask=_band_valid()))
    assert "matched_quota_disjoint_blocks" in MASK_POLICIES and "mask_matched_quota_disjoint_blocks" in mp.__all__


def test_matched_quota_uniform_tile_marginals() -> None:
    valid = _band_valid()  # 4x8 band -> 8 disjoint 2x2 tiles
    tiles = mp._disjoint_tiles(valid.tolist(), 8, 8, 2, 2)
    assert len(tiles) == 8
    ref = _ref_with_counts([8])  # 2 whole tiles per draw
    hits = torch.zeros(len(tiles))
    cell_hits = torch.zeros(64)
    for s in range(100):
        out = mask_matched_quota_disjoint_blocks(ref, seed=s, valid_mask=valid)[0]
        cell_hits += out.float()
        sel = set(out.nonzero().flatten().tolist())
        for i, t in enumerate(tiles):
            hits[i] += float(set(t) <= sel)
    assert int(hits.sum()) == 200, "every draw = exactly 2 whole tiles"
    p = hits / 100.0  # expected 2 / 8 = 0.25 per tile
    assert float(p.min()) > 0.1 and float(p.max()) < 0.42
    assert float(cell_hits[~valid].sum()) == 0.0
    vc = cell_hits[valid] / 100.0
    assert abs(float(vc.mean()) - 0.25) < 1e-9 and float(vc.std()) < 0.1


def test_matched_quota_matches_sobel_b_blocks_counts() -> None:
    g = torch.Generator().manual_seed(0)
    sobel = torch.rand(8, 64, generator=g) * torch.linspace(0.2, 2.0, 8)[:, None]
    for k in (64, 66, 127):
        ref = mask_sobel_b_blocks(sobel, k, 2, 2, _band_valid(), grid_h=8, grid_w=8)
        out = mask_matched_quota_disjoint_blocks(ref, 8, 8, 2, 2, seed=1, valid_mask=_band_valid())
        assert out.sum(1).equal(ref.sum(1)) and int(out.sum()) == k
    # disjoint_blocks with the same total uses balanced quotas instead (the confound we control for)
    db = mask_disjoint_blocks(8, 8, 8, 64, seed=0, valid_mask=_band_valid())
    assert db.sum(1).tolist() == [8] * 8


# --------------------------------------------------------------------------------------
# 2. aggregate_temporal_pairs
# --------------------------------------------------------------------------------------


def test_aggregate_temporal_pairs_even_odd_and_modes() -> None:
    x = torch.tensor([[1.0, 5.0], [3.0, 2.0], [0.0, 4.0], [6.0, 1.0]])
    assert torch.equal(aggregate_temporal_pairs(x), torch.tensor([[3.0, 5.0], [6.0, 4.0]]))
    assert torch.equal(aggregate_temporal_pairs(x, "mean"), torch.tensor([[2.0, 3.5], [3.0, 2.5]]))
    odd = x[:3]  # last frame repeated -> group 1 = (frame 2, frame 2)
    assert torch.equal(aggregate_temporal_pairs(odd), torch.tensor([[3.0, 5.0], [0.0, 4.0]]))
    assert torch.equal(aggregate_temporal_pairs(odd, mode="mean"), torch.tensor([[2.0, 3.5], [0.0, 4.0]]))
    assert aggregate_temporal_pairs(torch.rand(1, 7)).shape == (1, 7)


def test_aggregate_temporal_pairs_batched_and_errors() -> None:
    x = torch.rand(3, 5, 4)
    out = aggregate_temporal_pairs(x)
    assert out.shape == (3, 3, 4)
    for b in range(3):
        assert torch.equal(out[b], aggregate_temporal_pairs(x[b]))
    assert torch.allclose(aggregate_temporal_pairs(x, "mean")[:, 0], x[:, :2].mean(1))
    assert aggregate_temporal_pairs(torch.ones(4, 6, dtype=torch.long), "mean").dtype == torch.float32
    with pytest.raises(ValueError):
        aggregate_temporal_pairs(x, mode="median")
    with pytest.raises(ValueError):
        aggregate_temporal_pairs(torch.rand(5))


# --------------------------------------------------------------------------------------
# 3. direct-recognition metrics
# --------------------------------------------------------------------------------------


def test_direct_metrics_ascii_boundaries(suite) -> None:
    assert suite.containment_match("12", "3124") is True
    assert suite.boundary_containment_match("12", "3124") is False
    assert suite.boundary_containment_match("12", "The answer is 12.") is True
    assert suite.boundary_containment_match("12", "12/24") is True
    assert suite.boundary_containment_match("A", "Apple") is False
    assert suite.boundary_containment_match("A", "Apple, a pear") is True, "a later bounded occurrence counts"
    assert suite.boundary_containment_match("exit", "EXIT 24") is True
    assert suite.boundary_containment_match("", "anything") is False
    assert suite.unicode_exact_match("STOP!", " stop ") is True
    assert suite.unicode_exact_match("", "") is False
    assert suite.normalize_answer("Café 3") == "caf 3", "legacy ASCII normaliser untouched"
    assert suite.unicode_normalize_answer("Café_3!!") == "café 3"
    assert suite.unicode_normalize_answer("ＡＢＣ１２") == "abc12", "NFKC folds full-width forms"


def test_direct_metrics_cjk(suite) -> None:
    assert suite.normalize_answer("东京") == "", "legacy normaliser drops CJK entirely"
    assert suite.unicode_normalize_answer("东京") == "东京"
    assert suite.unicode_exact_match("东京", "在东京塔") is False
    assert suite.boundary_containment_match("东京", "在东京塔") is True
    assert suite.unicode_exact_match("東京", "東京") is True
    assert suite.boundary_containment_match("12", "答案是12") is True, "digits next to CJK: no space needed"
    assert suite.boundary_containment_match("12", "第3124号") is False
    assert suite.char_edit_similarity("东京", "东京塔") == pytest.approx(1 - 1 / 3)


def test_char_edit_similarity(suite) -> None:
    assert suite.char_edit_similarity("kitten", "sitting") == pytest.approx(1 - 3 / 7)
    assert suite.char_edit_similarity("", "") == 1.0
    assert suite.char_edit_similarity("abc", "") == 0.0 and suite.char_edit_similarity("", "abc") == 0.0
    assert suite.char_edit_similarity("STOP", "stop.") == 1.0
    dm = suite.direct_metrics(["12", "twelve"], "it says 3124")
    sim = max(suite.char_edit_similarity(a, "it says 3124") for a in ("12", "twelve"))
    assert suite.char_edit_similarity("12", "it says 3124") == pytest.approx(1 - 10 / 12)
    assert dm == {"correct": True, "boundary_correct": False, "unicode_exact": False,
                  "char_edit_sim": pytest.approx(sim), "is_empty_pred": False}
    assert suite.direct_metrics(["x"], "...")["is_empty_pred"] is True


def test_make_record_direct_fields(suite) -> None:
    args = suite.parse_args(["--sprint", "e2", "--dry-run-stub", "--device", "cpu"])
    backend = suite.build_backend(args, torch.device("cpu"))
    geo = suite.make_geometry(args, backend)
    ex = suite.DirectExample("d:0", "mme", "ocr", "v", "", "q?", "12", metadata={"answer_alternatives": ["twelve"]})
    rec = suite.make_record(ex, "text_only", "e2", None, "Total: 3124", [0] * geo.T, 0, {}, {}, geo,
                            extra={"hit_max_tokens": True, "num_generated_tokens": 32})
    assert rec["correct"] is True and rec["boundary_correct"] is False and rec["unicode_exact"] is False
    assert rec["hit_max_tokens"] is True and rec["num_generated_tokens"] == 32 and rec["is_empty_pred"] is False
    assert rec["pred_text"] == "Total: 3124" and rec["answer_text"] == "12"
    assert 0.0 <= rec["char_edit_sim"] <= 1.0
    keys = {k for k, _ in suite.ROW_KEYS}
    assert {"boundary_acc", "unicode_exact_acc", "char_edit_sim", "empty_pred_rate", "hit_max_tokens_rate"} <= keys
    assert {"boundary_correct", "unicode_exact", "char_edit_sim", "is_empty_pred", "hit_max_tokens"} <= set(suite.AVG_KEYS)
    gd = backend.generate_text_detailed(ex, None)
    assert set(gd) == {"text", "num_generated_tokens", "hit_max_tokens"}
    assert backend.generate_text(ex, None) == gd["text"]


# --------------------------------------------------------------------------------------
# Arm parsing
# --------------------------------------------------------------------------------------


def test_parse_new_arms(suite) -> None:
    p = suite.parse_arm
    s = p("regular_lattice_valid_p1")
    assert s.policy == "lattice" and s.lattice_phase == 1 and s.mask_key == "regular_lattice_valid_p1"
    assert p("regular_lattice_valid").lattice_phase is None
    s = p("dense_gather_regular_lattice_valid_p3")
    assert s.encode == "gather" and s.lattice_phase == 3
    assert p("sobel_b_blocks_matched_quota_tiles").policy == "sobel_b_mq_tiles"
    s = p("sobel_b_blocks_matched_quota_tiles_s2")
    assert s.policy == "sobel_b_mq_tiles" and s.seed_idx == 2 and s.signal == "mc"
    s = p("sobel_b_matched_quota_cells_s1")
    assert s.policy == "sobel_b_mq_cells" and s.seed_idx == 1
    assert p("sobel_b_spatially_shuffled_s2").policy == "sobel_b_shuffled" and p("sobel_b_spatially_shuffled_s2").seed_idx == 2
    assert p("sobel_b_translated").seed_idx == 0 and p("sobel_b_translated_s1").seed_idx == 1
    s = p("sparse_encode_native_sobel_b")
    assert s.kind == "native_routed" and s.encode == "sparse" and s.policy == "sobel_b" and s.mask_key == "sobel_b"
    assert p("dense_native_16f_valid").kind == "native_dense_sub"
    for bad in ("native_sobel_b", "dense_gather_native_text_only", "regular_lattice_valid_px"):
        with pytest.raises(ValueError):
            p(bad)
    for sprint in ("pre_e", "e1", "e2", "e3", "e4"):
        assert suite.resolve_arms(sprint, None)
    assert {"pre_e", "e1", "e4"} <= set(suite.RETENTION_SPRINTS)
    args = suite.parse_args(["--sprint", "e4", "--dry-run-stub"])
    assert args.num_frames == 16 and args.out_dir == "results/p17_e4"
    assert suite.parse_args(["--sprint", "e4"]).num_frames == 32
    assert suite.parse_args(["--sprint", "e3"]).frame_counts == "16,32,64"
    assert suite.parse_args(["--sprint", "e3", "--dry-run-stub"]).frame_counts == "8,16"
    a = suite.parse_args(["--sprint", "e1", "--fixed-mrope-extent", "--prior-batch1-records", "x.jsonl"])
    assert a.fixed_mrope_extent is True and a.prior_batch1_records == "x.jsonl"
    assert suite.parse_args(["--sprint", "e1"]).fixed_mrope_extent is False


def test_e3_arm_sets(suite) -> None:
    sets = suite.e3_arm_sets([64, 16, 32], None)
    assert sets[16] == list(suite.E3_ARMS_SMALL) and sets[32] == list(suite.E3_ARMS_MID)
    assert sets[64] == list(suite.E3_ARMS_LARGE)
    stub = suite.e3_arm_sets([8, 16], None)
    assert stub[8] == list(suite.E3_ARMS_SMALL) and stub[16] == list(suite.E3_ARMS_MID)
    assert suite.e3_arm_sets([8, 16], "sobel_b,uniform_valid_s0") == {8: ["sobel_b", "uniform_valid_s0"],
                                                                      16: ["sobel_b", "uniform_valid_s0"]}


def test_native_keep_mask_helpers(suite) -> None:
    m = torch.zeros(2, 4, dtype=torch.bool)
    m[0, 1] = m[1, 2] = True
    keep = suite._local_region_mask_to_native_visual_keep_mask(m, 2, 2, 4)
    assert keep.shape == (2 * 4 * 4,) and int(keep.sum()) == 8
    assert torch.equal(keep, suite.region_mask_to_native_visual_keep_mask(m, 2, 2, 4))
    raster = torch.arange(2 * 4 * 4, dtype=torch.float32)[:, None].repeat(1, 3)
    reg = suite._raster_to_regions(raster, 2, 2, 2, 2)  # [G, R, tpr, D]
    coords = suite._coords(m, 2)
    a, _ = suite._local_reorder_sparse_region_tokens_for_hf_scaffold(reg[m], None, coords, 4)
    b, _ = suite.reorder_sparse_region_tokens_for_hf_scaffold(reg[m], None, coords, 4)
    assert torch.equal(a, raster[keep]) and torch.equal(b, raster[keep])


# --------------------------------------------------------------------------------------
# 4. end-to-end --dry-run-stub runs
# --------------------------------------------------------------------------------------


def test_pre_e_dry_run_and_prior_batch1(suite, tmp_root: Path) -> None:
    out = _run(suite, "pre_e", tmp_root)
    recs = _read_jsonl(out / "pre_e_records.jsonl")
    assert {r["arm"] for r in recs} == set(suite.PRE_E_ARMS) and len(recs) == 4 * len(suite.PRE_E_ARMS)
    by = _by_arm(recs)
    for r in by["sparse_encode_regular_lattice_valid_p1"].values():
        assert r["region_cos"] is not None and r["selected_regions"] == 256
    # p1 is a different lattice than the default phase on at least one video
    assert any(by["dense_gather_regular_lattice_valid_p1"][e]["packed_mask_hex"]
               != by["dense_gather_regular_lattice_valid"][e]["packed_mask_hex"] for e in by["dense_gather_regular_lattice_valid"])
    summ = json.loads((out / "pre_e_summary.json").read_text(encoding="utf-8"))
    assert (out / "pre_e_summary.md").exists()
    assert {c["question"] for c in summ["losses"]} >= {"L(regular_lattice_valid)", "L(regular_lattice_valid_p1)"}
    assert summ["interactions"] == [] and summ["prior_records_used"] == 0
    integ = summ["native_integrity"]
    assert integ["native_video_mode"] and integ["n_examples"] == 4 and not integ["errors"]
    assert [m["mask"] for m in integ["per_mask"]] == list(suite.PRE_E_PARTIAL_MASKS)
    assert integ["max_abs_diff"] == 0.0 and integ["agree_rate"] == 1.0
    empties = {m["mask"]: m["groups_empty"] for m in integ["per_mask"]}
    assert empties == {"irregular": 0, "empty_mid_group": 1, "empty_last_group": 1}

    # archived Batch 1 controls on the same questions -> I_lattice, I_MAD, I_MAD - I_lattice
    b1 = _run(suite, "batch1", tmp_root, "--arms", "uniform_valid_s0,uniform_valid_s1,uniform_valid_s2,sobel_outlier_r025")
    out2 = _run(suite, "pre_e", tmp_root, "--prior-batch1-records", str(b1 / "batch1_records.jsonl"), key="pre_e_prior")
    summ2 = json.loads((out2 / "pre_e_summary.json").read_text(encoding="utf-8"))
    assert summ2["prior_records_used"] == 4 * 8
    inter = {d["name"]: d for d in summ2["interactions"]}
    assert set(inter) == {"I_MAD", "I_lattice", "I_MAD_minus_I_lattice", "I_lattice_p1"}
    assert inter["I_lattice"]["policy"] == "regular_lattice_valid" and inter["I_lattice"]["base"] == "uniform_valid_avg"
    assert inter["I_MAD_minus_I_lattice"]["did_acc"] == pytest.approx(
        inter["I_MAD"]["did_acc"] - inter["I_lattice"]["did_acc"])
    assert {c["question"] for c in summ2["losses"]} >= {"L(uniform_valid_avg)", "L(sobel_outlier_r025)"}


def test_e1_dry_run(suite, tmp_root: Path) -> None:
    out = _run(suite, "e1", tmp_root)
    recs = _read_jsonl(out / "e1_records.jsonl")
    assert {r["arm"] for r in recs} == set(suite.E1_ARMS) and len(recs) == 4 * len(suite.E1_ARMS)
    by = _by_arm(recs)
    for e, r in by["sobel_b_spatially_shuffled"].items():
        assert r["counts_per_frame"] == by["sparse_encode_sobel_b"][e]["counts_per_frame"]
    for r in by["sparse_encode_sobel_outlier_r025"].values():
        assert r["region_cos"] is not None and r["selected_tokens"] == 256
    summ = json.loads((out / "e1_summary.json").read_text(encoding="utf-8"))
    assert {"dense_gather_uniform_valid_avg", "sparse_encode_uniform_valid_avg"} <= {r["arm"] for r in summ["rows"]}
    assert {d["name"] for d in summ["interactions"]} == {"I_MAD", "I_lattice", "I_MAD_minus_I_lattice", "I_sobel_b"}
    assert "L(uniform_valid_avg)" in {c["question"] for c in summ["losses"]}
    qs = {(c["a"], c["b"]) for c in summ["comparisons"]}
    assert ("sparse_encode_sobel_b", "sobel_b_spatially_shuffled") in qs and ("sparse_encode_sobel_b", "rect_dense_t4") in qs
    assert ("dense_gather_sobel_outlier_r025", "dense_full") in qs and summ["per_task"]


def test_e2_dry_run_direct_metrics(suite, tmp_root: Path) -> None:
    out = _run(suite, "e2", tmp_root)
    recs = _read_jsonl(out / "e2_records.jsonl")
    assert {r["arm"] for r in recs} == set(suite.E2_ARMS) and len(recs) == 4 * len(suite.E2_ARMS)
    answers = {r["answer_text"] for r in recs}
    assert {"12", "STOP", "东京"} <= answers
    for r in recs:
        assert r["eval_method"] == "containment_match" and isinstance(r["pred_text"], str)
        for k in ("boundary_correct", "unicode_exact", "char_edit_sim", "is_empty_pred", "hit_max_tokens", "pred_text",
                  "num_generated_tokens", "answer_text"):
            assert k in r
        alts = [r["answer_text"]] + (["stop sign"] if r["answer_text"] == "STOP" else []) + (
            ["cafe 3"] if r["answer_text"] == "Café 3" else [])
        assert r["correct"] == any(suite.containment_match(a, r["pred_text"]) for a in alts)
        assert r["boundary_correct"] == any(suite.boundary_containment_match(a, r["pred_text"]) for a in alts)
    summ = json.loads((out / "e2_summary.json").read_text(encoding="utf-8"))
    row_arms = {r["arm"] for r in summ["rows"]}
    assert "uniform_valid_avg" in row_arms
    for row in summ["rows"]:
        assert row["boundary_acc"] is not None and row["char_edit_sim"] is not None
    metrics = {c.get("metric", "correct") for c in summ["comparisons"]}
    assert metrics == set(suite.DIRECT_METRICS)
    assert {(c["a"], c["b"]) for c in summ["comparisons"]} >= {("sobel_b", "uniform_valid_avg"),
                                                               ("regular_lattice_valid", "rect_dense_t4")}


def test_e3_dry_run_matched_quota(suite, tmp_root: Path) -> None:
    out = _run(suite, "e3", tmp_root, "--frame-counts", "4,8,16")
    recs = _read_jsonl(out / "e3_records.jsonl")
    by = _by_arm(recs)
    assert set(by) == ({f"{a}@T04" for a in suite.E3_ARMS_SMALL} | {f"{a}@T08" for a in suite.E3_ARMS_MID}
                       | {f"{a}@T16" for a in suite.E3_ARMS_LARGE})
    for T, ref, ctrl in ((4, "sobel_b_blocks", "sobel_b_blocks_matched_quota_tiles_s0"),
                         (8, "sobel_b_blocks", "sobel_b_blocks_matched_quota_tiles_s2"),
                         (16, "sobel_b", "sobel_b_matched_quota_cells_s1")):
        rr, cc = by[f"{ref}@T{T:02d}"], by[f"{ctrl}@T{T:02d}"]
        for e in rr:
            assert cc[e]["counts_per_frame"] == rr[e]["counts_per_frame"]
            assert cc[e]["actual_attn_gflops"] == pytest.approx(rr[e]["actual_attn_gflops"])
            assert cc[e]["selected_regions"] == rr[e]["selected_regions"] and cc[e]["padding_fraction"] == 0.0
    assert by["sobel_b@T08"][next(iter(by["sobel_b@T08"]))]["routing_scope"] == "fullclip"
    assert by["sobel_b@T04"][next(iter(by["sobel_b@T04"]))]["routing_scope"].startswith("chunk")
    summ = json.loads((out / "e3_summary.json").read_text(encoding="utf-8"))
    assert summ["matched_quota_audit"] and all(a["counts_match"] == 1.0 and a["flops_match"] == 1.0
                                               for a in summ["matched_quota_audit"])
    row_arms = {r["arm"] for r in summ["rows"]}
    assert {"uniform_valid_avg@T04", "sobel_b_blocks_matched_quota_tiles_avg@T08", "disjoint_blocks_valid_avg@T08",
            "sobel_b_matched_quota_cells_avg@T16"} <= row_arms
    qs = {(c["a"], c["b"]) for c in summ["comparisons"]}
    assert ("sobel_b_blocks@T08", "sobel_b_blocks_matched_quota_tiles_avg@T08") in qs
    assert ("sobel_b@T16", "sobel_b_matched_quota_cells_avg@T16") in qs
    assert summ["per_task"] and {r["task"] for r in summ["per_task"]} == {"synthetic_cuts", "synthetic_micro"}


def test_e4_dry_run_native_bridge(suite, tmp_root: Path) -> None:
    out = _run(suite, "e4", tmp_root)
    recs = _read_jsonl(out / "e4_records.jsonl")
    assert {r["arm"] for r in recs} == set(suite.E4_ARMS) and len(recs) == 4 * len(suite.E4_ARMS)
    T, G, R = 16, 8, 64
    by = _by_arm(recs)
    for arm, rs in by.items():
        for r in rs.values():
            assert r["total_seq_len"] > r["selected_tokens"] > 0 and r["native_video_mode"]
            if arm == suite.E4_DENSE_SUB_ARM:
                assert r["num_frames"] == T // 2 and r["num_time_groups"] == T // 4
                assert len(r["native_frames"]) == T // 2 and r["padding_fraction"] == 0.0
            else:
                assert r["num_frames"] == T and r["num_time_groups"] == G
                assert r["selected_regions"] == G * R // 4 and r["keep_ratio_groups"] == pytest.approx(0.25)
                assert len(r["counts_per_frame"]) == G
                if arm.startswith("sparse_encode_"):
                    assert r["region_cos"] is not None
    for e, r in by["sparse_encode_native_sobel_b"].items():
        assert r["packed_mask_hex"] == by["dense_gather_native_sobel_b"][e]["packed_mask_hex"], "same group masks"
        assert r["selected_tokens"] == by["dense_gather_native_sobel_b"][e]["selected_tokens"]
    summ = json.loads((out / "e4_summary.json").read_text(encoding="utf-8"))
    assert summ["num_time_groups"] == G and summ["k_total_groups"] == G * R // 4
    assert {d["name"] for d in summ["interactions"]} == {"I_MAD", "I_lattice", "I_MAD_minus_I_lattice", "I_sobel_b"}
    assert any(r["arm"] == "sparse_encode_native_uniform_valid_avg" for r in summ["rows"])
    assert all(r["total_seq_len"] is not None for r in summ["rows"])


def test_e4_group_signal_is_pair_max(suite) -> None:
    args = suite.parse_args(["--sprint", "e4", "--dry-run-stub", "--device", "cpu"])
    backend = suite.build_backend(args, torch.device("cpu"))
    it = suite.synthetic_items(2, 0)[0]
    clip = suite.load_clip(it.src, 16, args, None)
    ctx = suite.Context(backend, args, suite.Peripherals(backend, args), suite.make_geometry(args, backend, 16), clip,
                        it.ex.video_id, suite.VideoCache(it.ex.video_id))
    gctx = suite.GroupContext(ctx, suite.make_geometry(args, backend, 8))
    per_frame, _ = ctx.signal("mc")
    grouped, _ = gctx.signal("mc")
    assert grouped.shape == (8, 64) and torch.equal(grouped, per_frame.view(8, 2, 64).amax(1))
    m, info = gctx.mask(suite.replace(suite.parse_arm("sparse_encode_native_sobel_b"), kind="routed"))
    assert m.shape == (8, 64) and int(m.sum()) == 128 and info["routing_scope"] == "chunk8"


# --------------------------------------------------------------------------------------
# 5. --resume idempotency
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("sprint,extra", [("e1", ()), ("e3", ("--frame-counts", "4,8"))])
def test_resume_idempotent(suite, tmp_path: Path, sprint: str, extra: tuple[str, ...]) -> None:
    out = tmp_path / sprint
    base = ["--sprint", sprint, "--dry-run-stub", "--device", "cpu", "--n-boot", "20", "--max-examples", "2",
            "--out-dir", str(out), *extra]
    path = out / f"{sprint}_records.jsonl"
    assert suite.main(base) == 0
    first = _read_jsonl(path)
    keys = [(r["example_id"], r["arm"]) for r in first]
    assert len(keys) == len(set(keys))
    # simulate an interrupted run: drop the last 3 records and leave a truncated tail line
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-3]) + "\n" + lines[-3][: len(lines[-3]) // 2], encoding="utf-8")
    assert suite.main(base + ["--resume"]) == 0
    second = _read_jsonl(path)
    assert sorted((r["example_id"], r["arm"]) for r in second) == sorted(keys)
    assert suite.main(base + ["--resume"]) == 0
    third = _read_jsonl(path)
    assert len(third) == len(first) and len({(r["example_id"], r["arm"]) for r in third}) == len(first)
    kept = {(r["example_id"], r["arm"]): r for r in first[:-3]}
    for r in third:
        k = (r["example_id"], r["arm"])
        if k in kept:
            assert r["choice_logits"] == kept[k]["choice_logits"], "existing records reused verbatim"


# --------------------------------------------------------------------------------------
# 6. holdout stager: cross-manifest overlap audit + canonical video IDs
# --------------------------------------------------------------------------------------


def _mme_record(idx: int, task: str, video: str, duration: Any, method: str = "multiple_choice",
                answer: Any = "B") -> dict[str, Any]:
    rec = {"index": idx, "task": task, "video_index": video, "question": f"Q{idx}?", "eval_method": method,
           "answer": answer, "task_type": "t", "duration": duration}
    if method == "multiple_choice":
        rec["option"] = ["A. x", "B. y", "C. z"]
    return rec


OVERLAP_RECORDS = [
    _mme_record(1, "complex_reasoning", "3", 45),                                     # MCQ on video 3
    _mme_record(2, "subtitle", "6.mp4", 30),                                          # MCQ on video 6
    _mme_record(3, "math_formula", "11", 20),                                         # banned via "...:11.mp4"
    _mme_record(4, "location_recognition", "3", 10, "containment_match", "EXIT"),     # direct, shares video 3
    _mme_record(5, "attribute_recognition", "7", 10, "containment_match", "red"),     # direct only
    _mme_record(6, "handwriting_recognition", "6", 12, "containment_match", "hi"),    # direct, shares video 6
]


def _overlap_root(root: Path) -> None:
    mme = root / "mme_videoocr"
    mme.mkdir(parents=True)
    (mme / "dataset.json").write_text(json.dumps(OVERLAP_RECORDS), encoding="utf-8")
    (root / "manifest_eval.jsonl").write_text(json.dumps({"example_id": "e", "video_id": "mme_videoocr:11.mp4"}) + "\n",
                                              encoding="utf-8")
    (root / "manifest_dev.jsonl").write_text("", encoding="utf-8")


def test_canonical_video_ids(stager, tmp_path: Path) -> None:
    assert stager.canonical_video_id("mme_videoocr:abc.mp4") == "mme_videoocr:abc"
    assert stager.canonical_video_id("mme_videoocr:abc.MKV") == "mme_videoocr:abc"
    assert stager.canonical_video_id("mme_videoocr:abc") == "mme_videoocr:abc"
    assert stager.canonical_video_id("mvbench:perception/videos/x.webm") == "mvbench:perception/videos/x"
    p = tmp_path / "prior.jsonl"
    p.write_text(json.dumps({"video_id": "mme_videoocr:11.mp4"}) + "\n", encoding="utf-8")
    banned, _ = stager.prior_video_ids([p])
    assert banned == {"mme_videoocr:11"}
    mcq, direct, stats = stager.build_mme_holdout(OVERLAP_RECORDS, tmp_path / "v", {"mme_videoocr:11.mp4"}, 60.0)
    assert stats["dropped_prior_video"] == 1 and "mme_videoocr:11" not in {e.video_id for e in mcq}
    assert stager.mcq_direct_shared_videos(mcq, direct) == ["mme_videoocr:3", "mme_videoocr:6"]


def test_stage_holdout_reports_shared_videos(stager, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "data"
    _overlap_root(root)
    rc = stager.main(["--data-root", str(root), "--datasets", "mme_videoocr", "--skip-download",
                      "--offline-annotations", "--min-free-gb", "0"])
    assert rc == 0
    assert "mme_mcq_direct_shared_video_count=2" in capsys.readouterr().out
    report = json.loads((root / stager.REPORT_OUT).read_text(encoding="utf-8"))
    mme = report["per_dataset"]["mme_videoocr"]
    assert mme["mme_mcq_direct_shared_video_count"] == 2 and report["mme_mcq_direct_shared_video_count"] == 2
    assert mme["mme_mcq_direct_shared_videos"] == ["mme_videoocr:3", "mme_videoocr:6"]
    assert "dropped_direct_shared_with_mcq" not in mme
    direct = _read_jsonl(root / stager.DIRECT_OUT)
    assert len(direct) == 3, "shared videos are NOT dropped by default"
    assert report["banned_prior_videos"] == 1


def test_stage_holdout_disjoint_direct_from_mcq(stager, tmp_path: Path) -> None:
    root = tmp_path / "data"
    _overlap_root(root)
    rc = stager.main(["--data-root", str(root), "--datasets", "mme_videoocr", "--skip-download",
                      "--offline-annotations", "--min-free-gb", "0", "--disjoint-direct-from-mcq"])
    assert rc == 0
    report = json.loads((root / stager.REPORT_OUT).read_text(encoding="utf-8"))
    mme = report["per_dataset"]["mme_videoocr"]
    assert mme["mme_mcq_direct_shared_video_count"] == 2 and mme["dropped_direct_shared_with_mcq"] == 2
    direct = _read_jsonl(root / stager.DIRECT_OUT)
    assert [d["video_id"] for d in direct] == ["mme_videoocr:7"]
    mcq = _read_jsonl(root / stager.MCQ_OUT)
    assert len(mcq) == 2, "the MCQ set is never touched"
    assert mme["direct_items"] == 1


def test_fixed_mrope_extent_passthrough(suite, tmp_path: Path) -> None:
    """``--fixed-mrope-extent`` hands ``fixed_grid_thw = (T, grid*side, grid*side)`` to backends whose
    ``score_detailed`` accepts it (and is silently dropped for those that do not)."""
    args = suite.parse_args(["--sprint", "e1", "--dry-run-stub", "--device", "cpu", "--fixed-mrope-extent"])
    backend = suite.build_backend(args, torch.device("cpu"))
    seen: list[Any] = []
    orig = backend.score_detailed

    def spy(ex, tokens, coords=None, deepstack=None, tokens_per_region=None, grid_thw=None, scoring_protocol=None,
            fixed_grid_thw=None):
        seen.append(fixed_grid_thw)
        return orig(ex, tokens, coords, deepstack, tokens_per_region, grid_thw, scoring_protocol)

    backend.score_detailed = spy
    it = suite.synthetic_items(1, 0)[0]
    with (tmp_path / "r.jsonl").open("w", encoding="utf-8") as f:
        recs = suite.evaluate_items("e1", [it], ["text_only", "sobel_b", "rect_dense_t4"], backend, args,
                                    suite.Peripherals(backend, args), f)
    side = int(round(math.sqrt(backend.tokens_per_region)))
    assert seen == [None, (16, 8 * side, 8 * side), None], "text-only and rect arms keep their own extents"
    assert recs[1]["fixed_grid_thw"] == [16, 8 * side, 8 * side] and "fixed_grid_thw" not in recs[0]


def test_qwen_generate_text_kv_cache_parity(suite) -> None:
    """KV-cached greedy decoding matches uncached decoding token-for-token on a tiny real Qwen3-VL."""
    from types import SimpleNamespace

    from test_p17_native_video_bridge import _offline_oracle

    oracle, model = _offline_oracle()
    backend = object.__new__(suite.Qwen3VLBackend)
    backend.oracle = oracle
    backend.device = oracle.device
    backend.tokens_per_region = 4

    D = model.config.text_config.hidden_size
    g = torch.Generator().manual_seed(7)
    vis = torch.randn(3, 4, D, generator=g)
    ds = [torch.randn(3, 4, D, generator=g) for _ in range(len(model.config.vision_config.deepstack_visual_indexes))]
    coords = torch.tensor([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=torch.long)
    ex = SimpleNamespace(question="What text is shown on the sign?")

    cached = backend.generate_text_detailed(ex, vis, coords=coords, deepstack=ds, tokens_per_region=4,
                                            max_new_tokens=6, use_kv_cache=True)
    uncached = backend.generate_text_detailed(ex, vis, coords=coords, deepstack=ds, tokens_per_region=4,
                                              max_new_tokens=6, use_kv_cache=False)
    assert cached == uncached and cached["num_generated_tokens"] > 0

    # Also verify text_only (no visual tokens, pos0=None)
    cached_txt = backend.generate_text_detailed(ex, None, max_new_tokens=6, use_kv_cache=True)
    uncached_txt = backend.generate_text_detailed(ex, None, max_new_tokens=6, use_kv_cache=False)
    assert cached_txt == uncached_txt
