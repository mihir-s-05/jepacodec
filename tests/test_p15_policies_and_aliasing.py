"""P1.5: V-JEPA temporal-aliasing fix, letterbox valid-area metadata, mask policies, diagnostics."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from jepacodec.benchmarks import (
    LetterboxMeta,
    compute_rectangular_size,
    letterbox_frames,
    letterbox_frames_with_meta,
    resize_frames_rectangular,
    valid_region_mask_from_shape,
)
from jepacodec.config import GridConfig, PeripheralConfig
from jepacodec.peripheral import PeripheralEncoder, PeripheralOutput, compute_native_temporal_surprise
from jepacodec.routing import (
    chunk_rank,
    compute_mask_diagnostics,
    coverage_cells_valid,
    mask_blended_semantic_sobel,
    mask_contiguous_blocks,
    mask_regular_lattice,
    mask_sobel_b,
    mask_sobel_fixed_per_frame,
    mask_sobel_outlier,
    mask_spatially_shuffled,
    mask_translated_coherent,
    mask_uniform,
    pack_mask_hex,
    robust_sobel_outlier,
    select_topk_constrained,
    unpack_mask_hex,
    within_frame_rank,
)

GH = GW = 8
R = GH * GW


# --------------------------------------------------------------------------------------
# 1. V-JEPA even/odd temporal aliasing
# --------------------------------------------------------------------------------------


def _legacy_interp_surprise(z_tub: torch.Tensor, T: int) -> torch.Tensor:
    """P1 behaviour: interpolate tubelet latents to T frames, then adjacent-frame cosine."""
    tg, r, d = z_tub.shape
    tok = z_tub.permute(1, 2, 0).reshape(1, r * d, tg)
    z = F.interpolate(tok, size=T, mode="linear", align_corners=False).reshape(r, d, T).permute(2, 0, 1)
    return compute_native_temporal_surprise(z, temporal_stride=1)


def _even_share(scores: torch.Tensor, k: int) -> float:
    mask = select_topk_constrained(scores, k, grid_h=GH, grid_w=GW)
    return compute_mask_diagnostics(mask, GH, GW)["even_frame_fraction"]


def test_vjepa_aliasing_regression_legacy_vs_native():
    g = torch.Generator().manual_seed(0)
    legacy, native = [], []
    for _ in range(50):
        z = torch.randn(8, R, 32, generator=g)
        legacy.append(_even_share(_legacy_interp_surprise(z, 16), 256))
        native.append(_even_share(compute_native_temporal_surprise(z, temporal_stride=2, mode="pair_shared"), 256))
    assert min(legacy) > 0.85
    assert all(0.40 <= s <= 0.60 for s in native), (min(native), max(native))


def test_native_surprise_shapes_and_values():
    z = torch.randn(2, 4, R, 16)
    d1 = compute_native_temporal_surprise(z)  # stride 1
    assert d1.shape == (2, 4, R)
    assert torch.all(d1[:, 0] == 0)
    exp = 1 - F.cosine_similarity(z[:, 2], z[:, 1], dim=-1)
    torch.testing.assert_close(d1[:, 2], exp)

    d2 = compute_native_temporal_surprise(z, temporal_stride=2)
    assert d2.shape == (2, 8, R)
    assert torch.all(d2[:, :2] == 0)
    torch.testing.assert_close(d2[:, 0::2], d1)
    torch.testing.assert_close(d2[:, 1::2], d1)
    assert compute_native_temporal_surprise(z, temporal_stride=2, num_frames=7).shape == (2, 7, R)

    lin = compute_native_temporal_surprise(z[0], temporal_stride=2, mode="linear", num_frames=8)
    assert lin.shape == (8, R) and torch.all(lin[0] == 0)
    with pytest.raises(ValueError):
        compute_native_temporal_surprise(z, temporal_stride=2, mode="bogus")


def test_native_surprise_from_peripheral_output():
    tub = torch.randn(1, 4, R, 8)
    out = PeripheralOutput(
        region_latents=torch.randn(1, 7, R, 8),
        subpatch_latents=torch.randn(1, 7, R, 4, 8),
        tubelet_latents=tub,
        temporal_stride=2,
    )
    d = compute_native_temporal_surprise(out)
    assert d.shape == (1, 7, R)
    torch.testing.assert_close(d, compute_native_temporal_surprise(tub, 2, num_frames=7))
    legacy = PeripheralOutput(torch.randn(1, 5, R, 8), torch.randn(1, 5, R, 4, 8))
    assert legacy.tubelet_latents is None and legacy.temporal_stride == 1
    assert compute_native_temporal_surprise(legacy).shape == (1, 5, R)


class _FakeVJEPA(nn.Module):
    """Mimics the HF V-JEPA 2 interface: per-tubelet mean-pooled patches -> hidden tokens."""

    def __init__(self, hidden: int = 384, patch: int = 16, tubelet: int = 2):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=hidden, patch_size=patch, tubelet_size=tubelet)
        self.proj = nn.Linear(3 * patch * patch, hidden, bias=False)
        self.patch, self.tubelet = patch, tubelet

    def forward(self, pixel_values_videos, skip_predictor=True):
        b, t, c, h, w = pixel_values_videos.shape
        x = pixel_values_videos.view(b, t // self.tubelet, self.tubelet, c, h, w).mean(2)
        p = self.patch
        x = x.unfold(3, p, p).unfold(4, p, p)  # b, tg, c, hp, wp, p, p
        x = x.permute(0, 1, 3, 4, 2, 5, 6).reshape(b, -1, c * p * p)
        return types.SimpleNamespace(last_hidden_state=self.proj(x))


def test_peripheral_encoder_vjepa_exposes_tubelet_latents():
    torch.manual_seed(0)
    enc = PeripheralEncoder(PeripheralConfig(backbone="vjepa21_vitb16"), GridConfig(peripheral_size=256))
    enc.hf_model = _FakeVJEPA()
    frames = torch.rand(1, 8, 3, 256, 256)
    out = enc(frames)
    assert out.region_latents.shape == (1, 8, R, 384)
    assert out.temporal_stride == 2
    assert out.tubelet_latents is not None and out.tubelet_latents.shape == (1, 4, R, 384)
    # tubelet latents are the un-interpolated tokens: frame 0 of region_latents == tubelet 0
    torch.testing.assert_close(out.region_latents[:, 0], out.tubelet_latents[:, 0], atol=1e-5, rtol=1e-5)
    assert compute_native_temporal_surprise(out).shape == (1, 8, R)
    # odd T pads to whole tubelets
    out7 = enc(frames[:, :7])
    assert out7.region_latents.shape[1] == 7 and out7.tubelet_latents.shape[1] == 4
    assert compute_native_temporal_surprise(out7).shape == (1, 7, R)


def test_stub_encoder_backward_compatible():
    enc = PeripheralEncoder(PeripheralConfig(backbone="stub", embed_dim=64), GridConfig())
    out = enc(torch.rand(1, 4, 3, 256, 256))
    assert out.tubelet_latents is None and out.temporal_stride == 1
    assert compute_native_temporal_surprise(out).shape == (1, 4, R)


# --------------------------------------------------------------------------------------
# 2. Letterbox metadata + rectangular decoding
# --------------------------------------------------------------------------------------


def test_letterbox_meta_16x9():
    meta = LetterboxMeta.from_shape(1080, 1920, 512)
    assert (meta.y0, meta.y1, meta.x0, meta.x1) == (112, 400, 0, 512)
    m = meta.valid_region_mask(8, 8).view(8, 8)
    assert m[2:6].all() and not m[:2].any() and not m[6:].any()
    assert int(m.sum()) == 32
    assert torch.equal(valid_region_mask_from_shape(1080, 1920, 512, 8, 8), m.flatten())


def test_letterbox_meta_9x16_and_square():
    m = valid_region_mask_from_shape(1920, 1080, 512, 8, 8).view(8, 8)
    assert m[:, 2:6].all() and not m[:, :2].any() and not m[:, 6:].any()
    assert valid_region_mask_from_shape(512, 512, 512, 8, 8).all()
    # threshold 1.0 -> only fully valid cells; extreme aspect never yields an empty mask
    assert valid_region_mask_from_shape(100, 4000, 512, 8, 8, min_valid_frac=0.99).any()


def test_letterbox_with_meta_matches_legacy():
    frames = torch.rand(3, 3, 90, 160)
    boxed, meta = letterbox_frames_with_meta(frames, 128)
    assert torch.equal(boxed, letterbox_frames(frames, 128))
    assert boxed[:, :, : meta.y0].abs().sum() == 0 and boxed[:, :, meta.y1 :].abs().sum() == 0
    assert meta.orig_h == 90 and meta.orig_w == 160 and meta.target_size == 128


@pytest.mark.parametrize(
    "hw,target,expected",
    [((1080, 1920), 64, (192, 320)), ((1920, 1080), 64, (320, 192)), ((512, 512), 64, (256, 256))],
)
def test_compute_rectangular_size(hw, target, expected):
    nh, nw = compute_rectangular_size(*hw, target)
    assert (nh, nw) == expected
    assert nh % 32 == 0 and nw % 32 == 0
    assert (nh // 32) * (nw // 32) <= target


@pytest.mark.parametrize("hw", [(1080, 1920), (1920, 1080), (480, 640), (720, 720), (240, 1600)])
@pytest.mark.parametrize("target", [1, 16, 64, 100])
def test_rectangular_budget_and_divisibility(hw, target):
    nh, nw = compute_rectangular_size(*hw, target)
    tok = (nh // 32) * (nw // 32)
    assert nh % 32 == 0 and nw % 32 == 0 and 1 <= tok <= target
    assert tok >= 0.75 * target or target < 4
    assert compute_rectangular_size(*hw, 0) == (32, 32)


def test_resize_frames_rectangular():
    frames = torch.rand(16, 3, 108, 192)
    out = resize_frames_rectangular(frames, 64)
    assert out.shape == (16, 3, 192, 320)
    assert 16 * (192 // 32) * (320 // 32) <= 1024
    assert out.min() >= 0 and out.max() <= 1


# --------------------------------------------------------------------------------------
# 3. Mask policies
# --------------------------------------------------------------------------------------

VALID_169 = valid_region_mask_from_shape(1080, 1920, 512, GH, GW)  # 32 valid cells


def _policies(T: int, k: int, valid, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    sobel = torch.rand(T, R, generator=g)
    sem = torch.rand(T, R, generator=g)
    ref = mask_sobel_outlier(sobel, k, valid_mask=valid)
    return {
        "uniform": lambda: mask_uniform(T, R, k, seed=3, valid_mask=valid),
        "regular_lattice": lambda: mask_regular_lattice(T, GH, GW, k, phase=1, valid_mask=valid),
        "contiguous_blocks": lambda: mask_contiguous_blocks(T, GH, GW, k, seed=3, valid_mask=valid),
        "sobel_b": lambda: mask_sobel_b(sobel, k, valid_mask=valid),
        "sobel_outlier": lambda: mask_sobel_outlier(sobel, k, valid_mask=valid),
        "sobel_outlier_rank": lambda: mask_sobel_outlier(sobel, k, valid_mask=valid, rank_norm=True),
        "sobel_outlier_capped": lambda: mask_sobel_outlier(
            sobel, k, valid_mask=valid, max_per_frame=-(-k // T)
        ),
        "sobel_fixed_per_frame": lambda: mask_sobel_fixed_per_frame(sobel, k, valid_mask=valid),
        "spatially_shuffled": lambda: mask_spatially_shuffled(ref, seed=3, valid_mask=valid),
        "translated_coherent": lambda: mask_translated_coherent(ref, GH, GW, seed=3, valid_mask=valid),
        "blended": lambda: mask_blended_semantic_sobel(sobel, sem, k, lam=0.25, valid_mask=valid),
        "blended_frame": lambda: mask_blended_semantic_sobel(
            sobel, sem, k, lam=0.5, valid_mask=valid, rank_scope="frame"
        ),
    }


@pytest.mark.parametrize("T,k", [(4, 1), (4, 37), (8, 96), (16, 256), (32, 300), (64, 256)])
@pytest.mark.parametrize("valid", [None, VALID_169], ids=["full", "16x9"])
def test_all_policies_exact_k_deterministic_and_valid(T, k, valid):
    for name, fn in _policies(T, k, valid).items():
        a, b = fn(), fn()
        assert a.dtype == torch.bool and a.shape == (T, R), name
        assert int(a.sum()) == k, (name, int(a.sum()))
        assert torch.equal(a, b), f"{name} not deterministic"
        if valid is not None and k <= T * int(valid.sum()):
            diag = compute_mask_diagnostics(a, GH, GW, valid_mask=valid)
            assert diag["padding_fraction"] == 0.0, name


def test_policies_spill_into_padding_only_when_needed():
    T, k = 4, 4 * 32 + 10  # more than all valid cells
    for name, fn in _policies(T, k, VALID_169).items():
        m = fn()
        assert int(m.sum()) == k
        assert int((m & VALID_169.view(1, R)).sum()) == T * 32, name  # every valid cell used


def test_max_per_frame_cap():
    T, k = 16, 256
    g = torch.Generator().manual_seed(1)
    sobel = torch.rand(T, R, generator=g)
    sobel[3] += 10.0  # one hot frame would otherwise hoard the budget
    free = select_topk_constrained(sobel, k)
    assert int(free.sum(1).max()) == R
    for cap in (16, 20):
        m = select_topk_constrained(sobel, k, reserve=0.25, max_per_frame=cap, valid_mask=None)
        assert int(m.sum()) == k and int(m.sum(1).max()) <= cap
        m = mask_sobel_outlier(sobel, k, reserve=0.25, max_per_frame=cap)
        assert int(m.sum()) == k and int(m.sum(1).max()) <= cap
        m = mask_blended_semantic_sobel(sobel, torch.rand(T, R), k, max_per_frame=cap, valid_mask=VALID_169)
        assert int(m.sum()) == k and int(m.sum(1).max()) <= cap
    # infeasible cap -> relaxed only as needed, exact k still holds
    m = select_topk_constrained(sobel, k, max_per_frame=8)
    assert int(m.sum()) == k


@pytest.mark.parametrize("T,k", [(4, 64), (8, 128), (16, 256), (32, 256), (64, 256)])
def test_proportional_reserve(T, k):
    scores = torch.zeros(T, R)
    scores[0] = 100.0  # adaptive slots would all go to frame 0
    k_cov = int(round(0.25 * k))
    cov = set(coverage_cells_valid(T, GH, GW, k_cov))
    assert len(cov) == k_cov
    m = select_topk_constrained(scores, k, reserve=0.25)
    assert int(m.sum()) == k and all(bool(m[t, r]) for t, r in cov)
    counts = torch.zeros(T, dtype=torch.long)
    for t, _ in cov:
        counts[t] += 1
    assert int(counts.max()) - int(counts.min()) <= 1  # balanced across frames
    if T == 64:  # k_cov = 64 at T=64, K=256: one coverage cell per frame
        assert torch.all(counts == 1)


def test_coverage_small_n_evenly_spaced_frames():
    cells = coverage_cells_valid(64, GH, GW, 8)
    frames = sorted(t for t, _ in cells)
    assert len(set(frames)) == 8
    gaps = [b - a for a, b in zip(frames, frames[1:])]
    assert max(gaps) - min(gaps) <= 1
    vcells = coverage_cells_valid(16, GH, GW, 100, valid_mask=VALID_169)
    assert all(bool(VALID_169[r]) for _, r in vcells)


def test_lambda_zero_equals_sobel_outlier_bit_for_bit():
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        for T in (4, 16, 64):
            sobel = torch.rand(T, R, generator=g)
            sobel[:, ::5] = 0.0  # plenty of ties after the ReLU
            sem = torch.rand(T, R, generator=g)
            for valid in (None, VALID_169):
                for k in (1, 3 * T, 4 * T):
                    kw = dict(reserve=0.25, phase=seed, valid_mask=valid, max_per_frame=None)
                    ref = mask_sobel_outlier(sobel, k, **kw)
                    assert torch.equal(ref, mask_sobel_outlier(sobel, k, rank_norm=True, **kw))
                    assert torch.equal(ref, mask_blended_semantic_sobel(sobel, sem, k, lam=0.0, **kw))
    # lam > 0 actually moves the mask
    sobel, sem = torch.rand(16, R), torch.rand(16, R)
    assert not torch.equal(
        mask_blended_semantic_sobel(sobel, sem, 64, lam=0.0),
        mask_blended_semantic_sobel(sobel, sem, 64, lam=1.0),
    )


def test_chunk_scope_preserves_temporal_reallocation():
    T = 8
    sobel = torch.rand(T, R) * 0.01
    sobel[5, :20] += 100.0  # a hot frame
    sem = torch.rand(T, R)
    chunk = mask_blended_semantic_sobel(sobel, sem, 64, lam=0.25, reserve=0.0)
    frame = mask_blended_semantic_sobel(sobel, sem, 64, lam=0.25, reserve=0.0, rank_scope="frame")
    assert int(chunk[5].sum()) > int(frame[5].sum())


def test_rank_transforms():
    s = torch.tensor([[3.0, 1.0, 3.0, 2.0], [0.0, 0.0, 0.0, 0.0]])
    r = within_frame_rank(s)
    assert r.min() >= 0 and r.max() <= 1
    assert r[0, 0] > r[0, 2] > r[0, 3] > r[0, 1]  # ties: earlier index ranks higher
    assert r[1].tolist() == [1.0, 2 / 3, 1 / 3, 0.0]
    v = torch.tensor([True, True, False, True])
    rv = within_frame_rank(s, v)
    assert torch.all(rv[:, 2] == -1.0) and torch.all(rv[:, [0, 1, 3]] >= 0)
    c = chunk_rank(s)
    assert c.max() == 1.0 and c.min() == 0.0 and len(set(c.flatten().tolist())) == 8


def test_robust_sobel_outlier():
    x = torch.ones(2, R)
    x[0, 5] = 10.0
    x[1] = torch.arange(R, dtype=torch.float32)
    o = robust_sobel_outlier(x)
    assert torch.all(o >= 0)
    assert o[0, 5] > 1e3 and o[0, 0] == 0  # MAD = 0 -> huge z for the outlier only
    assert o[1, -1] > o[1, 40] and o[1, 0] == 0
    vm = torch.zeros(R, dtype=torch.bool)
    vm[:32] = True
    assert robust_sobel_outlier(x, vm).shape == (2, R)


def test_sobel_fixed_per_frame_quotas():
    T, k = 16, 100
    m = mask_sobel_fixed_per_frame(torch.rand(T, R), k)
    assert m.sum(1).tolist() == [7] * 4 + [6] * 12


def test_shuffled_and_translated_preserve_counts():
    T, k = 16, 80
    sobel = torch.rand(T, R)
    ref = mask_sobel_outlier(sobel, k, valid_mask=VALID_169)
    sh = mask_spatially_shuffled(ref, seed=1, valid_mask=VALID_169)
    tr = mask_translated_coherent(ref, GH, GW, seed=1, valid_mask=VALID_169)
    for m in (sh, tr):
        assert torch.equal(m.sum(1), ref.sum(1))
        assert compute_mask_diagnostics(m, GH, GW, VALID_169)["padding_fraction"] == 0.0
    assert not torch.equal(sh, ref)
    # a single 2x2 block translates rigidly -> still one 4-connected component
    blk = torch.zeros(4, R, dtype=torch.bool)
    for t in range(4):
        for c in (18, 19, 26, 27):
            blk[t, c] = True
    moved = mask_translated_coherent(blk, GH, GW, seed=0)
    d = compute_mask_diagnostics(moved, GH, GW)
    assert d["num_connected_components"] == 1.0 and d["mean_selected_neighbors"] == 2.0
    assert not torch.equal(moved, blk)
    # full valid area selected -> no rigid shift fits; cyclic wrap keeps counts
    full = VALID_169.view(1, R).expand(2, R).clone()
    wrapped = mask_translated_coherent(full, GH, GW, seed=0, valid_mask=VALID_169)
    assert torch.equal(wrapped, full)


def test_contiguous_blocks_are_coherent():
    m = mask_contiguous_blocks(8, GH, GW, 8 * 8, block_h=2, block_w=2, seed=0)
    d = compute_mask_diagnostics(m, GH, GW)
    lattice = compute_mask_diagnostics(mask_regular_lattice(8, GH, GW, 64), GH, GW)
    uniform = compute_mask_diagnostics(mask_uniform(8, R, 64, seed=0), GH, GW)
    assert d["mean_selected_neighbors"] > uniform["mean_selected_neighbors"]
    assert d["mean_selected_neighbors"] > lattice["mean_selected_neighbors"]


def test_uniform_balanced():
    m = mask_uniform(16, R, 100, seed=0)
    c = m.sum(1)
    assert int(c.max()) - int(c.min()) <= 1


# --------------------------------------------------------------------------------------
# 4. Diagnostics
# --------------------------------------------------------------------------------------


def test_mask_diagnostics_values():
    m = torch.zeros(4, R, dtype=torch.bool)
    m[0, [0, 1, 8, 9]] = True  # one 2x2 block: 4 cells, 2 neighbours each
    m[1, [0, 1, 8, 9]] = True  # persists from frame 0
    m[2, [0, 63]] = True  # two isolated cells; cell 0 persists
    d = compute_mask_diagnostics(m, GH, GW)
    assert d["num_selected"] == 10 and d["counts_per_frame"] == [4, 4, 2, 0]
    assert d["num_connected_components"] == pytest.approx((1 + 1 + 2) / 3)
    assert d["mean_selected_neighbors"] == pytest.approx((8 + 8 + 0) / 10)
    assert d["temporal_persistence"] == pytest.approx(5 / 6)
    assert d["even_frame_fraction"] == pytest.approx(6 / 10)
    assert 0.0 < d["frame_entropy"] < 1.0
    assert d["padding_fraction"] == 0.0
    vm = torch.ones(R, dtype=torch.bool)
    vm[63] = False
    assert compute_mask_diagnostics(m, GH, GW, vm)["padding_fraction"] == pytest.approx(0.1)
    assert torch.equal(unpack_mask_hex(d["packed_mask_hex"], 4, R), m)
    even = compute_mask_diagnostics(torch.ones(4, R, dtype=torch.bool), GH, GW)
    assert even["frame_entropy"] == pytest.approx(1.0)


@pytest.mark.parametrize("T,Rr", [(1, 1), (3, 5), (16, 64), (7, 13)])
def test_bitpack_roundtrip(T, Rr):
    g = torch.Generator().manual_seed(T * 100 + Rr)
    m = torch.rand(T, Rr, generator=g) > 0.5
    h = pack_mask_hex(m)
    assert len(h) == 2 * ((T * Rr + 7) // 8)
    assert torch.equal(unpack_mask_hex(h, T, Rr), m)


# --------------------------------------------------------------------------------------
# Review regressions
# --------------------------------------------------------------------------------------


def test_cap_holds_on_coverage_cells_with_uneven_valid():
    T, k, cap = 4, 40, 10
    valid = torch.zeros(T, R, dtype=torch.bool)
    valid[0] = True  # frame 0 has all the valid capacity -> coverage round-robin overloads it
    valid[1:, :2] = True
    m = select_topk_constrained(torch.rand(T, R), k, reserve=1.0, valid_mask=valid, max_per_frame=cap)
    assert int(m.sum()) == k and int(m.sum(1).max()) <= cap


def test_relaxed_cap_stays_valid_first():
    T, k = 4, 40
    scores = torch.zeros(T, R)
    scores[:, 32:] = 100.0  # padding cells score highest
    vm = torch.zeros(R, dtype=torch.bool)
    vm[:32] = True
    m = select_topk_constrained(scores, k, valid_mask=vm, max_per_frame=2)  # cap infeasible (8 < 40)
    assert int(m.sum()) == k
    assert compute_mask_diagnostics(m, GH, GW, vm)["padding_fraction"] == 0.0


def test_lambda_zero_equality_when_k_exceeds_valid():
    T = 4
    g = torch.Generator().manual_seed(7)
    sobel, sem = torch.rand(T, R, generator=g), torch.rand(T, R, generator=g)
    for k in (T * 32 + 1, T * 32 + 37, T * R - 1):
        ref = mask_sobel_outlier(sobel, k, valid_mask=VALID_169)
        assert torch.equal(ref, mask_sobel_outlier(sobel, k, valid_mask=VALID_169, rank_norm=True))
        assert torch.equal(ref, mask_blended_semantic_sobel(sobel, sem, k, lam=0.0, valid_mask=VALID_169))
    c = chunk_rank(sobel, VALID_169)
    pad = ~VALID_169.view(1, R).expand(T, R)
    assert c[pad].max() <= -1.0 and c[pad].min() >= -2.0 and c[~pad].min() >= 0.0


def test_uneven_valid_quotas_avoid_padding():
    T = 4
    valid = torch.zeros(T, R, dtype=torch.bool)
    valid[0, :40] = True
    valid[1, :4] = True
    valid[2, :4] = True
    valid[3, :4] = True  # total valid = 52
    for k in (20, 52):
        for m in (
            mask_uniform(T, R, k, seed=0, valid_mask=valid),
            mask_contiguous_blocks(T, GH, GW, k, seed=0, valid_mask=valid),
        ):
            assert int(m.sum()) == k
            assert compute_mask_diagnostics(m, GH, GW, valid)["padding_fraction"] == 0.0
