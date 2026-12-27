"""Foveal backbone parity (OneVision ordering fix, Qwen3-VL native parity) and Taylor-oracle validation."""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepacodec.config import FovealConfig
from jepacodec.foveal import SparseFovealViT, evaluate_sparse_retention
from jepacodec.foveal.sparse_vit import _OneVisionBackbone, pair_frames_temporal
from jepacodec.oracle import (
    InterventionReport,
    compute_taylor_loss_impact,
    mrope_position_ids_from_coords,
    run_taylor_intervention_validation,
    sort_visual_tokens_raster,
    spearman_corr,
)

NEW_KEYS = (
    "patch_cos_centered",
    "region_cos_centered",
    "patch_rel_l2",
    "region_rel_l2",
    "region_norm_ratio",
    "patch_top1_retrieval",
)


# --------------------------------------------------------------------------------------
# OneVision-Encoder: upstream conditional-gather quirk
# --------------------------------------------------------------------------------------


class _MockOneVision(nn.Module):
    """Replicates upstream ``modeling_onevision_encoder.py`` index handling.

    Patches are embedded in global raster order ``(t, y, x)`` with a position embedding of
    their raster index; the ``visible_indices`` gather runs **only** when
    ``num_visible != total_patches`` (the upstream quirk).  The trunk is token-local, so any
    selection of patches yields exactly the dense features of those patches: an ordering bug
    is the only way to lose parity.
    """

    def __init__(self, patch: int, dim: int, max_tokens: int) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=dim, patch_size=patch, image_mean=(0.5,) * 3, image_std=(0.5,) * 3)
        self.p = patch
        self.embed = nn.Linear(3 * patch * patch, dim)
        self.pos = nn.Parameter(torch.randn(max_tokens, dim))
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, pixel_values: torch.Tensor, visible_indices: torch.Tensor | None = None):
        B, C, T, H, W = pixel_values.shape
        p = self.p
        Hp, Wp = H // p, W // p
        x = pixel_values.reshape(B, C, T, Hp, p, Wp, p).permute(0, 2, 3, 5, 1, 4, 6).reshape(B, T * Hp * Wp, -1)
        h = self.embed(x) + self.pos[: T * Hp * Wp]
        total_patches = T * Hp * Wp
        if visible_indices is not None:
            num_visible = visible_indices.shape[1]
            if num_visible != total_patches:  # upstream quirk: full keep skips the gather
                h = torch.gather(h, 1, visible_indices.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        h = h + self.mlp(h)
        return SimpleNamespace(last_hidden_state=h)


def _onevision_vit(T: int = 16) -> tuple[SparseFovealViT, _MockOneVision]:
    torch.manual_seed(0)
    grid = SimpleNamespace(native_size=64, patch_size=4, grid_h=4, grid_w=4)  # 16px regions, P = 16
    vit = SparseFovealViT(FovealConfig(backbone="onevision_large"), grid).eval()
    mock = _MockOneVision(patch=4, dim=16, max_tokens=T * 256).eval()
    vit._hf = _OneVisionBackbone("mock", vit, model=mock)
    return vit, mock


def _cos_min(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float(), b.float(), dim=-1).min())


def test_mock_onevision_replicates_full_keep_quirk():
    """Control: region-major visible_indices at full keep come back in raster order."""
    vit, mock = _onevision_vit(T=2)
    frames = torch.rand(1, 2, 3, 64, 64)
    R, P = vit.num_regions, vit.patches_per_region
    idx = torch.arange(2 * R).unsqueeze(0)
    _, pos = __import__("jepacodec.foveal.sparse_vit", fromlist=["x"]).extract_region_patches(
        frames, idx // R, idx % R, vit.grid_h, vit.grid_w, vit.patch_size
    )
    region_major = (pos[..., 0] * 256 + pos[..., 1] * 16 + pos[..., 2]).reshape(1, -1)
    video = vit._hf._video(frames)
    with torch.no_grad():
        quirky = mock(video, visible_indices=region_major).last_hidden_state
        raster = mock(video).last_hidden_state
    torch.testing.assert_close(quirky, raster)  # gather silently skipped
    # What the legacy adapter did with it: view as region-major -> wrong features.
    legacy = quirky.view(1, 2 * R, P, -1)
    native = vit.forward_native_dense(frames).patch_tokens
    assert _cos_min(legacy, native) < 0.9


def test_onevision_dense_order_fix_full_and_near_full_keep():
    T = 16
    vit, _ = _onevision_vit(T)
    R, P = vit.num_regions, vit.patches_per_region
    N = T * R  # 256 regions -> keep 0.998 drops exactly one region
    frames = torch.rand(1, T, 3, 64, 64)
    with torch.no_grad():
        native = vit.forward_native_dense(frames)
        full = vit.forward_dense(frames)
        assert native.region_tokens.shape == (1, N, 4, 16) and native.patch_tokens.shape == (1, N, P, 16)
        assert _cos_min(full.patch_tokens, native.patch_tokens) > 0.9999
        assert _cos_min(full.region_tokens, native.region_tokens) > 0.9999
        # 1 dropped region -> true sparse mode (visible_indices honoured upstream).
        keep = torch.cat([torch.arange(0, 37), torch.arange(38, N)]).unsqueeze(0)
        near = vit(frames, keep // R, keep % R)
        assert _cos_min(near.patch_tokens, native.patch_tokens[:, keep[0]]) > 0.9999
        assert _cos_min(near.region_tokens, native.region_tokens[:, keep[0]]) > 0.9999
        # Unsorted request order is honoured on both paths.
        perm = torch.randperm(N).unsqueeze(0)
        shuffled = vit(frames, perm // R, perm % R)
        assert _cos_min(shuffled.region_tokens, native.region_tokens[:, perm[0]]) > 0.9999

    res = evaluate_sparse_retention(vit, frames, keep_ratios=(1.0, 0.998, 0.25))
    assert res[0.998]["k"] == N - 1
    for ratio in (1.0, 0.998, 0.25):
        assert res[ratio]["region_cos"] > 0.9999 and res[ratio]["patch_cos"] > 0.9999
        assert res[ratio]["region_cos_centered"] > 0.9999
        assert res[ratio]["patch_rel_l2"] < 1e-4
        assert res[ratio]["patch_top1_retrieval"] == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# Sparse retention diagnostics (stub)
# --------------------------------------------------------------------------------------


def _stub(native_video_mode: bool = False) -> SparseFovealViT:
    torch.manual_seed(0)
    grid = SimpleNamespace(native_size=128, patch_size=8, grid_h=4, grid_w=4)  # 32px regions, P = 16
    cfg = FovealConfig(embed_dim=32, depth=2, num_heads=4)
    return SparseFovealViT(cfg, grid, attn_impl="mask", native_video_mode=native_video_mode).eval()


def test_evaluate_sparse_retention_rich_diagnostics():
    vit = _stub()
    frames = torch.rand(1, 2, 3, 128, 128)
    res = evaluate_sparse_retention(vit, frames, keep_ratios=(1.0, 0.5, 0.25))
    for ratio, r in res.items():
        for key in NEW_KEYS + ("region_cos", "region_cos_min", "patch_cos", "k"):
            assert key in r and math.isfinite(r[key]), (ratio, key)
    full = res[1.0]
    for key in ("region_cos", "patch_cos", "region_cos_centered", "patch_cos_centered",
                "region_norm_ratio", "patch_top1_retrieval"):
        assert full[key] == pytest.approx(1.0, abs=1e-5), key
    assert full["region_rel_l2"] == pytest.approx(0.0, abs=1e-5)
    assert full["patch_rel_l2"] == pytest.approx(0.0, abs=1e-5)
    assert 0.0 <= res[0.25]["patch_top1_retrieval"] <= 1.0
    assert res[0.25]["patch_rel_l2"] > 0.0
    # Centering removes the shared direction, so it can only be as or more pessimistic here.
    assert res[0.25]["patch_cos_centered"] <= res[0.25]["patch_cos"] + 1e-3


def test_sanity_script_keep_ratios_and_columns(capsys):
    import importlib.util
    import pathlib
    import sys

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "check_sparse_vit_sanity.py"
    spec = importlib.util.spec_from_file_location("_sanity_script_parity", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert tuple(mod.KEEP_RATIOS) == (1.0, 0.998, 0.5, 0.25, 0.21)
    rc = mod.main(["--backbone", "stub", "--image-size", "128", "--num-frames", "4", "--device", "cpu",
                   "--embed-dim", "32", "--depth", "1", "--num-heads", "2"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "| 0.998 |" in out and "| 0.21 |" in out
    assert "centered" in out and "rel-L2" in out and "top-1" in out and "VERDICT:" in out


# --------------------------------------------------------------------------------------
# Native video mode (frame pairing)
# --------------------------------------------------------------------------------------


def test_pair_frames_temporal_pads_odd_T():
    frames = torch.arange(3, dtype=torch.float32).view(1, 3, 1, 1, 1).expand(1, 3, 3, 4, 4)
    g = pair_frames_temporal(frames, 2)
    assert g.shape == (1, 2, 2, 3, 4, 4)
    assert g[0, :, :, 0, 0, 0].tolist() == [[0.0, 1.0], [2.0, 2.0]]  # (0,1), (2, 2-padded)


def test_stub_native_video_mode_shapes():
    vit = _stub(native_video_mode=True)
    assert vit.num_time_slots(3) == 2 and vit.num_time_slots(4) == 2
    frames = torch.rand(2, 3, 3, 128, 128)
    with torch.no_grad():
        dense = vit.forward_dense(frames)
        assert dense.region_tokens.shape == (2, 2 * 16, 4, 32)
        assert vit.dense_region_tokens(frames).shape == (2, 2, 16, 4, 32)
        # Slot 1 of a 3-frame clip is (frame 2, frame 2): it does not depend on frames 0/1.
        idx = torch.tensor([[16 + 3, 16 + 9]]).expand(2, -1)
        base = vit(frames, idx // 16, idx % 16).region_tokens
        pert = frames.clone()
        pert[:, :2] = torch.rand_like(pert[:, :2])
        torch.testing.assert_close(vit(pert, idx // 16, idx % 16).region_tokens, base)
    res = evaluate_sparse_retention(vit, frames, keep_ratios=(1.0, 0.5))
    assert res[1.0]["k"] == 32 and res[1.0]["region_cos"] == pytest.approx(1.0, abs=1e-5)
    assert not _stub().native_video_mode  # backward-compatible default


# --------------------------------------------------------------------------------------
# Qwen3-VL: sparse adapter vs the real (tiny, random) Qwen3VLVisionModel
# --------------------------------------------------------------------------------------


def _tiny_qwen_vit(native_video_mode: bool):
    qmod = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

    from jepacodec.foveal.sparse_vit import _Qwen3VLBackbone

    torch.manual_seed(0)
    vcfg = Qwen3VLVisionConfig(depth=3, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=24,
                               patch_size=4, temporal_patch_size=2, spatial_merge_size=2,
                               num_position_embeddings=64, deepstack_visual_indexes=[0, 1])
    visual = qmod.Qwen3VLVisionModel(vcfg).eval()
    grid = SimpleNamespace(native_size=32, patch_size=4, grid_h=2, grid_w=2)  # 16px regions, P = 16
    vit = SparseFovealViT(FovealConfig(backbone="qwen3_vl_4b"), grid, native_video_mode=native_video_mode)
    vit._hf = _Qwen3VLBackbone("tiny", vit, visual=visual)
    return vit, visual


@pytest.mark.parametrize("native_video_mode", [False, True])
def test_qwen3vl_sparse_matches_native_vision_model(native_video_mode):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vit, _ = _tiny_qwen_vit(native_video_mode)
        B, T = 2, 3
        S = 2 if native_video_mode else 3
        frames = torch.rand(B, T, 3, 32, 32)
        with torch.no_grad():
            native = vit.forward_native_dense(frames)
            full = vit.forward_dense(frames)
        assert full.region_tokens.shape == (B, S * 4, 4, 24)
        assert full.patch_tokens.shape == (B, S * 4, 16, 32)
        assert len(full.deepstack_tokens) == 2 and full.deepstack_tokens[0].shape == (B, S * 4, 4, 24)
        assert full.grid_thw.tolist() == [[S, 8, 8]] * B == native.grid_thw.tolist()
        assert _cos_min(full.region_tokens, native.region_tokens) > 0.999
        assert _cos_min(full.patch_tokens, native.patch_tokens) > 0.999
        for a, b in zip(full.deepstack_tokens, native.deepstack_tokens):
            assert _cos_min(a, b) > 0.999
        # Unsorted request order == sorted order, re-indexed.
        idx = torch.tensor([[5, 0, 3], [1, 6, 2]]) % (S * 4)
        srt, _ = idx.sort(-1)
        with torch.no_grad():
            u = vit(frames, idx // 4, idx % 4).region_tokens
            s = vit(frames, srt // 4, srt % 4).region_tokens
        inv = torch.argsort(torch.argsort(idx, -1), -1)
        torch.testing.assert_close(u, torch.gather(s, 1, inv[..., None, None].expand_as(s)), atol=1e-5, rtol=1e-4)
        res = evaluate_sparse_retention(vit, frames, keep_ratios=(1.0, 0.5))
        assert res[1.0]["deepstack_cos"] > 0.999 and res[1.0]["patch_top1_retrieval"] == pytest.approx(1.0)


def test_qwen3vl_merger_is_trainable_while_tower_frozen():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vit, visual = _tiny_qwen_vit(False)
        assert not any(p.requires_grad for p in visual.parameters())  # frozen at load
        visual.merger.requires_grad_(True)
        out = vit(torch.rand(1, 2, 3, 32, 32), torch.tensor([[0, 1]]), torch.tensor([[0, 3]]))
        assert out.region_tokens.requires_grad and not out.patch_tokens.requires_grad
        out.region_tokens.sum().backward()
        assert visual.merger.linear_fc2.weight.grad is not None
        assert visual.blocks[0].attn.qkv.weight.grad is None


# --------------------------------------------------------------------------------------
# Taylor oracle
# --------------------------------------------------------------------------------------


def test_taylor_clamp_after_sum_cancels_opposite_token_contributions():
    D = 4
    fov = torch.zeros(1, 1, 2, 4, D)
    proj = fov.clone()
    proj[..., 0] = 1.0  # every token moves by +1 along channel 0
    w = torch.zeros(1, 1, 2, 4, D)
    # Region 0: token 0 hurts (+1), token 1 helps (-1) -> they cancel when swapped together.
    w[0, 0, 0, 0, 0], w[0, 0, 0, 1, 0] = 1.0, -1.0
    # Region 1: two hurting tokens.
    w[0, 0, 1, 0, 0], w[0, 0, 1, 2, 0] = 1.0, 0.5

    def loss_fn(x):
        return (w * x).sum()

    exact = compute_taylor_loss_impact(fov, proj, loss_fn)  # default clamp_after_sum=True
    per_tok = compute_taylor_loss_impact(fov, proj, loss_fn, clamp_after_sum=False)
    assert exact[0, 0, 0].item() == pytest.approx(0.0)
    assert per_tok[0, 0, 0].item() == pytest.approx(1.0)
    assert exact[0, 0, 1].item() == pytest.approx(1.5) and per_tok[0, 0, 1].item() == pytest.approx(1.5)
    # Exact for a linear loss: matches the measured swap.
    for r in range(2):
        x = fov.clone()
        x[0, 0, r] = proj[0, 0, r]
        measured = float(loss_fn(x) - loss_fn(fov))
        assert exact[0, 0, r].item() == pytest.approx(max(measured, 0.0), abs=1e-6)


def test_spearman_corr_basics():
    assert spearman_corr([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman_corr([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman_corr([1, 1, 1], [1, 2, 3]) == 0.0  # constant -> no information
    assert spearman_corr([1.0], [2.0]) == 0.0
    # Ties use average ranks: x ranks [0.5, 0.5, 2, 3].
    assert spearman_corr([1, 1, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833, abs=1e-6)
    a = torch.randn(50)
    assert spearman_corr(a, a.exp()) == pytest.approx(1.0)  # monotone invariance
    with pytest.raises(ValueError):
        spearman_corr([1, 2], [1, 2, 3])


def _synthetic_teacher(B=2, T=4, R=16, D=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    fov = torch.randn(B, T, R, 4, D, generator=g)
    e = F.normalize(torch.randn(D, generator=g), dim=0)
    sens = torch.rand(B, T, R, generator=g) ** 3  # heavy-tailed loss sensitivity per region
    w = sens[..., None, None] * e  # [B, T, R, 1, D]
    # Swap direction: unit along the sensitive axis + large orthogonal noise of random size,
    # so the raw residual ||P - F|| is unrelated to the loss change.
    noise = torch.randn(B, T, R, 4, D, generator=g)
    noise = noise - (noise * e).sum(-1, keepdim=True) * e
    noise = F.normalize(noise, dim=-1) * (5.0 * torch.rand(B, T, R, 1, 1, generator=g))
    proj = fov + e + noise
    return fov, proj, w


def test_intervention_validation_passes_for_exact_taylor_teacher():
    fov, proj, w = _synthetic_teacher()

    def loss_fn(x):  # linear + tiny quadratic: Taylor is (near) exact
        return (w * x).sum() + 1e-4 * (x ** 2).sum()

    sobel = torch.rand(fov.shape[:3], generator=torch.Generator().manual_seed(3))
    rep = run_taylor_intervention_validation(fov, proj, loss_fn, sobel_scores=sobel, num_interventions=16, seed=0)
    assert isinstance(rep, InterventionReport)
    assert rep.num_interventions == 2 * 16
    assert set(rep.strata) == {"taylor", "residual", "sobel", "random"}
    assert rep.indices.shape == (32, 3) and rep.delta_loss.shape == (32,)
    assert len({tuple(r) for r in rep.indices.tolist()}) == 32  # no duplicate interventions
    assert rep.spearman_taylor > 0.95
    assert rep.spearman_taylor_token_clamp > 0.9
    assert abs(rep.spearman_residual) < rep.spearman_taylor - 0.1
    assert rep.spearman_sobel is not None
    assert rep.top_quartile_lift >= 2.0
    assert rep.passed_gate
    s = rep.summary()
    assert s["passed_gate"] is True and s["num_interventions"] == 32
    # Measured deltas really are the counterfactual swaps.
    b, t, r = rep.indices[0].tolist()
    x = fov.clone()
    x[b, t, r] = proj[b, t, r]
    assert rep.delta_loss[0].item() == pytest.approx(float(loss_fn(x) - loss_fn(fov)), rel=1e-4, abs=1e-5)


def test_intervention_validation_fails_for_zero_gradient_distraction():
    fov, proj, _ = _synthetic_teacher(seed=1)
    anchor = fov.clone()

    def loss_fn(x):  # teacher at its optimum: zero gradient, yet every swap hurts
        return ((x - anchor) ** 2).sum()

    rep = run_taylor_intervention_validation(fov, proj, loss_fn, num_interventions=12, seed=0)
    assert torch.all(rep.taylor_scores == 0)
    assert rep.spearman_taylor == 0.0
    assert rep.spearman_residual > 0.9  # here the residual is the right answer
    assert (rep.delta_loss > 0).all()
    assert not rep.passed_gate
    assert math.isfinite(rep.top_quartile_lift)


def test_intervention_validation_constant_loss_is_clean():
    fov, proj, _ = _synthetic_teacher(B=1, T=2, R=4, seed=2)
    rep = run_taylor_intervention_validation(fov, proj, lambda x: x.sum() * 0.0, num_interventions=8)
    assert rep.num_interventions == 8
    assert rep.spearman_taylor == 0.0 and rep.top_quartile_lift == 0.0
    assert not rep.passed_gate


# --------------------------------------------------------------------------------------
# Qwen3-VL oracle helpers
# --------------------------------------------------------------------------------------


def test_mrope_positions_from_coords_layout():
    # [text x3][vision: 2 regions x 4 tokens][text x2]
    L = 3 + 8 + 2
    mask = torch.zeros(1, L, dtype=torch.bool)
    mask[0, 3:11] = True
    coords = torch.tensor([[0, 0, 1], [1, 1, 0]])  # (t, ry, rx)
    pos = mrope_position_ids_from_coords(mask, coords)
    assert pos.shape == (3, 1, L)
    assert pos[:, 0, :3].tolist() == [[0, 1, 2]] * 3
    # Region (0, 0, 1): y in {0, 1}, x in {2, 3}; region (1, 1, 0): y in {2, 3}, x in {0, 1}.
    assert pos[0, 0, 3:11].tolist() == [3, 3, 3, 3, 4, 4, 4, 4]
    assert pos[1, 0, 3:11].tolist() == [3, 3, 4, 4, 5, 5, 6, 6]
    assert pos[2, 0, 3:11].tolist() == [5, 6, 5, 6, 3, 4, 3, 4]
    assert pos[:, 0, 11:].tolist() == [[7, 8]] * 3  # resumes at start + max extent (4)
    with pytest.raises(ValueError):
        mrope_position_ids_from_coords(mask, coords[:1])


def test_mrope_positions_match_hf_get_rope_index():
    qmod = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig

    import inspect

    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]}),
        vision_config=dict(depth=1, hidden_size=16, num_heads=2, intermediate_size=32, out_hidden_size=16,
                           patch_size=4, deepstack_visual_indexes=[0]),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = qmod.Qwen3VLModel(cfg)
    T, Hm, Wm = 1, 4, 4
    n_vis = T * Hm * Wm
    L = 3 + n_vis + 2
    ids = torch.ones(1, L, dtype=torch.long)
    mask = torch.zeros(1, L, dtype=torch.bool)
    mask[0, 3 : 3 + n_vis] = True
    ids[0, 2] = cfg.vision_start_token_id
    ids[mask] = cfg.image_token_id
    ids[0, 3 + n_vis] = cfg.vision_end_token_id
    kw = {"image_grid_thw": torch.tensor([[T, 2 * Hm, 2 * Wm]]), "attention_mask": torch.ones_like(ids)}
    if "mm_token_type_ids" in inspect.signature(model.get_rope_index).parameters:
        kw["mm_token_type_ids"] = mask.to(torch.int32)
    ref, _ = model.get_rope_index(ids, **kw)
    # One region covering the whole merged grid -> raster token order == Qwen's order.
    ours = mrope_position_ids_from_coords(mask, torch.tensor([[0, 0, 0]]), tokens_per_region=Hm * Wm)
    assert torch.equal(ours, ref.long())

    # Multi-region (2x2 regions of 2x2 tokens = 4x4 merged grid) sorted into raster order also matches exactly!
    reg_coords = torch.tensor([[0, ry, rx] for ry in range(2) for rx in range(2)])
    perm, tok_coords = sort_visual_tokens_raster(reg_coords, tokens_per_region=4)
    assert perm.numel() == n_vis and perm.unique().numel() == n_vis
    ours_sorted = mrope_position_ids_from_coords(mask, tok_coords, tokens_per_region=1)
    assert torch.equal(ours_sorted, ref.long())
    # Verify raster reading order: row 0 left-to-right spans both rx=0 and rx=1 before row 1.
    assert tok_coords[:4].tolist() == [[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]]
    assert tok_coords[4:8].tolist() == [[0, 1, 0], [0, 1, 1], [0, 1, 2], [0, 1, 3]]
