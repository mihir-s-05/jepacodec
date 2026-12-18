"""Tests for the synthetic diagnostic slices and the analytical FLOP / token-parity calculator."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

from jepacodec.benchmarks import SLICE_GENERATORS, SLICE_IDS, DiagnosticClip, generate_diagnostic_suite
from jepacodec.profiling import (
    PARITY_ARMS,
    REFERENCE_VALUES,
    compute_llm_prefill_flops,
    compute_phase0_budget_table,
    compute_vit_flops,
    format_budget_markdown,
    measure_wall_clock,
    reference_flops,
    vit_flops_breakdown,
)

IMG = 128
T = 32
GRID = 8
R = GRID * GRID
PHASE0_PRESETS = ("onevision_dinov3", "qwen3vl_dinov3", "qwen3vl_vjepa21_192", "qwen3vl_vjepa21_256")
ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------------------
# Synthetic slices
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def clips() -> dict[str, DiagnosticClip]:
    return {sid: SLICE_GENERATORS[sid](seed=1234, num_frames=T, image_size=IMG) for sid in SLICE_IDS}


@pytest.mark.parametrize("slice_id", SLICE_IDS)
def test_slice_shapes_and_bounds(clips: dict[str, DiagnosticClip], slice_id: str) -> None:
    clip = clips[slice_id]
    assert clip.slice_id == slice_id
    assert clip.frames.shape == (T, 3, IMG, IMG)
    assert clip.frames.dtype == torch.float32
    assert torch.isfinite(clip.frames).all()
    assert float(clip.frames.min()) >= 0.0 and float(clip.frames.max()) <= 1.0
    assert clip.gt_mask.shape == (T, R) and clip.gt_mask.dtype == torch.bool
    assert clip.familiar_cut_mask.shape == (T,) and clip.familiar_cut_mask.dtype == torch.bool
    assert clip.distractor_mask is not None and clip.distractor_mask.shape == (T, R)
    assert int(clip.gt_mask.sum()) > 0, "every slice must contain ground-truth salient cells"
    assert clip.num_frames == T and clip.num_regions == R and clip.image_size == (IMG, IMG)


def test_recurring_cuts_familiar_cuts(clips: dict[str, DiagnosticClip]) -> None:
    clip = clips["recurring_cuts"]
    fam = clip.familiar_cut_mask
    assert int(fam.sum()) > 0
    # A familiar cut re-enters an already-seen room: the whole frame is not ground truth.
    for t in fam.nonzero().flatten().tolist():
        assert not bool(clip.gt_mask[t].all())


def test_relocated_object_masks(clips: dict[str, DiagnosticClip]) -> None:
    clip = clips["relocated_object"]
    reloc = clip.metadata["relocation_mask"]
    assert reloc.shape == (T, R) and int(reloc.sum()) > 0
    assert bool((reloc <= clip.gt_mask).all()), "relocation cells are a subset of the GT cells"
    assert int(clip.familiar_cut_mask.sum()) > 0
    r_old, r_new = clip.metadata["r_old"], clip.metadata["r_new"]
    assert r_old != r_new and reloc[:, r_old].any() and reloc[:, r_new].any()


def test_foliage_distractors_disjoint_from_gt(clips: dict[str, DiagnosticClip]) -> None:
    clip = clips["handheld_foliage"]
    assert int(clip.distractor_mask.sum()) > 0
    assert not bool((clip.distractor_mask & clip.gt_mask).any())


def test_micro_events_have_no_cuts(clips: dict[str, DiagnosticClip]) -> None:
    clip = clips["micro_events"]
    assert int(clip.familiar_cut_mask.sum()) == 0
    assert int(clip.gt_mask.sum()) < T * R // 4, "micro events are sparse"


@pytest.mark.parametrize("slice_id", SLICE_IDS)
def test_slices_deterministic(slice_id: str) -> None:
    gen = SLICE_GENERATORS[slice_id]
    a = gen(seed=77, num_frames=T, image_size=IMG)
    b = gen(seed=77, num_frames=T, image_size=IMG)
    c = gen(seed=78, num_frames=T, image_size=IMG)
    assert torch.equal(a.frames, b.frames)
    assert torch.equal(a.gt_mask, b.gt_mask)
    assert torch.equal(a.familiar_cut_mask, b.familiar_cut_mask)
    assert torch.equal(a.distractor_mask, b.distractor_mask)
    assert not torch.equal(a.frames, c.frames)


def test_diagnostic_suite_layout() -> None:
    suite = generate_diagnostic_suite(seed=3, num_clips_per_slice=2, num_frames=T, image_size=IMG)
    assert len(suite) == 2 * len(SLICE_IDS)
    assert [c.slice_id for c in suite] == [s for s in SLICE_IDS for _ in range(2)]
    assert len({c.name for c in suite}) == len(suite)
    again = generate_diagnostic_suite(seed=3, num_clips_per_slice=2, num_frames=T, image_size=IMG)
    assert all(torch.equal(x.frames, y.frames) for x, y in zip(suite, again))


# --------------------------------------------------------------------------------------
# FLOP calculator
# --------------------------------------------------------------------------------------


def test_vitl14_448_reference() -> None:
    gf = compute_vit_flops((448 // 14) ** 2, 1024, 24, mlp_ratio=4.0, patch_size=14) / 1e9
    assert gf == pytest.approx(722.8, abs=2.0)
    assert reference_flops()["vitl14_448_gflops_per_frame"] == pytest.approx(REFERENCE_VALUES["vitl14_448_gflops_per_frame"], abs=2.0)


def test_vits14_224_reference() -> None:
    gf = compute_vit_flops((224 // 14) ** 2, 384, 12, mlp_ratio=4.0, patch_size=14) / 1e9
    assert gf == pytest.approx(12.18, abs=0.3)


def test_llm_7b_prefill_reference() -> None:
    seconds, tps = 60.0, 256
    gf_per_s = compute_llm_prefill_flops(tps * seconds, non_embed_params=6.5e9, num_layers=28, embed_dim=3584) / seconds / 1e9
    assert gf_per_s == pytest.approx(4117.0, abs=50.0)


def test_vit_breakdown_terms() -> None:
    L, D, depth, p = 256, 384, 12, 14
    b = vit_flops_breakdown(L, D, depth, patch_size=p)
    assert b.qkv_out == pytest.approx(depth * 8 * L * D * D)
    assert b.mlp == pytest.approx(depth * 2 * 2 * L * D * 4 * D)
    assert b.attention == pytest.approx(depth * 4 * L * L * D)
    assert b.patch_embed == pytest.approx(2 * L * 3 * p * p * D)
    assert b.total == pytest.approx(compute_vit_flops(L, D, depth, patch_size=p))
    # Block-diagonal attention: T equal blocks cost 1/T of joint attention; linear terms unchanged.
    blk = vit_flops_breakdown(L, D, depth, patch_size=p, num_attn_blocks=8)
    assert blk.attention == pytest.approx(b.attention / 8)
    assert blk.linear == pytest.approx(b.linear)


@pytest.mark.parametrize("preset", PHASE0_PRESETS)
def test_peripheral_overhead_gate(preset: str) -> None:
    rep = compute_phase0_budget_table(preset)
    assert rep.overhead_gate_passed
    assert rep.peripheral_pct_of_strided_vision < 20.0
    sub = rep.component("Peripheral subtotal (E stack)")
    assert sub.pct_of_strided_vision == pytest.approx(rep.peripheral_pct_of_strided_vision)
    assert sub.gflops_per_s == pytest.approx(rep.peripheral_gflops_per_s)


@pytest.mark.parametrize("preset", PHASE0_PRESETS)
def test_varlen_attention_much_cheaper(preset: str) -> None:
    rep = compute_phase0_budget_table(preset, use_per_frame_varlen=True)
    assert rep.foveal_attn_varlen_gflops_per_chunk < 0.25 * rep.foveal_attn_crossframe_gflops_per_chunk
    assert rep.varlen_attn_ratio < 0.25
    xf = compute_phase0_budget_table(preset, use_per_frame_varlen=False)
    assert rep.row("E").foveal_gflops_per_s < xf.row("E").foveal_gflops_per_s
    assert rep.row("E").k_headroom >= xf.row("E").k_headroom


@pytest.mark.parametrize("preset", PHASE0_PRESETS + ("reference_vitl14_448",))
def test_parity_rows(preset: str) -> None:
    rep = compute_phase0_budget_table(preset, video_seconds=60.0)
    assert [r.arm for r in rep.rows] == list(PARITY_ARMS)
    base = rep.row("A-strided-hi-res")
    assert base.relative_cost == pytest.approx(1.0)
    assert base.vision_gflops_per_s == pytest.approx(rep.strided_vision_gflops_per_s)
    # Token parity: every non-dense arm sends K * tokens_per_region tokens per chunk to the LLM.
    tok = rep.k * rep.tokens_per_region * rep.fps / rep.chunk_frames
    for arm in PARITY_ARMS[1:]:
        row = rep.row(arm)
        assert row.llm_tokens_per_s == pytest.approx(tok)
        assert row.llm_prefill_gflops_per_s == pytest.approx(base.llm_prefill_gflops_per_s)
        assert row.total_gflops_per_s == pytest.approx(row.vision_gflops_per_s + row.llm_prefill_gflops_per_s)
        assert row.k_headroom is not None and row.k_headroom > 0
    dense = rep.row("A-dense")
    assert dense.llm_tokens_per_s == pytest.approx(rep.fps * rep.num_regions * rep.tokens_per_region)
    assert dense.relative_cost > 1.0
    # Peripheral costs are monotone in the stack: B < D <= E-lite / E.
    assert rep.row("B").peripheral_gflops_per_s < rep.row("D").peripheral_gflops_per_s
    assert rep.row("D").peripheral_gflops_per_s < rep.row("E").peripheral_gflops_per_s
    assert all(math.isfinite(r.total_gflops_per_s) for r in rep.rows)


def test_reference_preset_values() -> None:
    rep = compute_phase0_budget_table("reference_vitl14_448")
    ref = rep.reference
    assert ref["vitl14_448_gflops_per_frame"] == pytest.approx(722.8, abs=2.0)
    assert ref["vits14_224_gflops_per_frame"] == pytest.approx(12.18, abs=0.3)
    assert ref["llm7b_prefill_60s_256tps_gflops_per_s"] == pytest.approx(4117.0, abs=50.0)
    assert rep.component("Peripheral encoder").gflops_per_frame == pytest.approx(12.18, abs=0.3)


def test_budget_errors() -> None:
    with pytest.raises(ValueError):
        compute_phase0_budget_table("nope")
    with pytest.raises(ValueError):
        compute_phase0_budget_table("onevision_dinov3", k=0)


def test_format_budget_markdown() -> None:
    md = format_budget_markdown(compute_phase0_budget_table("qwen3vl_vjepa21_256"))
    for arm in PARITY_ARMS:
        assert f"| {arm} |" in md
    assert "Peripheral subtotal" in md and "PASS" in md and "Reference check" in md


def test_measure_wall_clock() -> None:
    calls = {"n": 0}

    def fn() -> None:
        calls["n"] += 1
        torch.ones(64, 64) @ torch.ones(64, 64)

    stats = measure_wall_clock(fn, warmup=2, iters=3, device="cpu")
    assert calls["n"] == 5
    assert stats["iters"] == 3 and len(stats["times_ms"]) == 3
    assert 0.0 <= stats["min_ms"] <= stats["median_ms"] <= stats["max_ms"]
    assert stats["mean_ms"] >= 0.0


# --------------------------------------------------------------------------------------
# Script smoke tests
# --------------------------------------------------------------------------------------


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_sparse_vit_sanity_script(capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_script("check_sparse_vit_sanity")
    rc = mod.main(["--backbone", "stub", "--image-size", "128", "--num-frames", "4", "--device", "cpu",
                   "--embed-dim", "64", "--depth", "2", "--num-heads", "2"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "VERDICT:" in out and "| 0.21 |" in out


def test_phase0_pilot_script(capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_script("run_phase0_pilot")
    rc = mod.main(["--image-size", "128", "--num-clips", "1", "--num-frames", "16", "--device", "cpu",
                   "--arms", "A-strided-hi-res,A-strided-hi-fps,B", "--skip-foveal-vit", "--no-warmup"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Overhead gate" in out and "Gate 1" in out and "Gate 2" in out and "Gate 3" in out
    assert "VERDICT:" in out
