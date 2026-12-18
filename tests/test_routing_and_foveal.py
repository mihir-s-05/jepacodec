"""Tests for the router, the sparse foveal ViT, the Taylor oracle and the Phase 0 pipeline.

Everything runs on CPU with tiny stub backbones (no CUDA, no downloads).
"""

from __future__ import annotations

import importlib.util
import math

import pytest
import torch
import torch.nn.functional as F

from jepacodec.config import (
    FovealConfig,
    GridConfig,
    MemoryConfig,
    PeripheralConfig,
    Phase0Config,
    RouterConfig,
)
from jepacodec.foveal import FovealOutput, SparseFovealViT, evaluate_sparse_retention
from jepacodec.oracle import (
    PeripheralToFovealProjector,
    compute_taylor_loss_impact,
    fit_projector,
    router_distillation_loss,
)
from jepacodec.pipeline import Phase0Pipeline, PipelineChunkOutput, resolve_memory_kind
from jepacodec.routing import RoutingOutput, TriSignalRouter

HAS_TITANS = importlib.util.find_spec("jepacodec.memory.titans_mac") is not None


# --------------------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------------------

R16 = 16  # 4x4 macro grid


def _router(arm: str = "E", k: int = 4) -> TriSignalRouter:
    router = TriSignalRouter(RouterConfig(arm=arm), grid_h=4, grid_w=4, default_k=k)
    router.reset(batch_size=1, device="cpu")
    return router


def _route_z(router: TriSignalRouter, e_jepa, e_sobel, mem, k=None) -> RoutingOutput:
    # Signals are given directly as z-scores (normalize=False) to test the routing equation.
    return router(e_jepa, e_sobel, mem, k=k, normalize=False)


def test_familiar_hard_cut_is_suppressed_without_contrast_leak():
    torch.manual_seed(0)
    e_jepa = 3.0 + 0.5 * torch.randn(1, 1, R16)  # whole frame changed: high median
    out = _route_z(_router("E"), e_jepa, torch.zeros(1, 1, R16), torch.full((1, 1, R16), -4.0))
    assert out.p_cut.item() > 0.8
    scores = out.scores[0, 0]
    # Global term is gated down by the familiar-memory novelty gate psi ~= 0.1.
    assert scores.mean().item() < 0.6
    # Spatial contrast of e_jepa must not leak into the scores on a hard cut.
    assert scores.std().item() < 0.05 * e_jepa.std().item()


def test_familiar_hard_cut_suppresses_sobel_and_broad_foliage():
    """Broad 40% foliage shimmer stays below the Cantelli tripwire; familiar cuts gate Sobel down."""
    torch.manual_seed(0)
    router = _router("E", k=4)
    # Prime history with calm frames.
    for _ in range(3):
        router(0.05 + 0.01 * torch.randn(1, 4, R16), 0.01 + 0.002 * torch.randn(1, 4, R16), 0.5 + 0.02 * torch.randn(1, 4, R16))
    # Frame with 40% (6/16) high-energy foliage: spatial z-score <= sqrt(10/6) = 1.29 < sobel_threshold=2.0.
    e_jepa = 0.05 + 0.01 * torch.randn(1, 1, R16)
    e_sobel = torch.full((1, 1, R16), 0.01)
    e_sobel[0, 0, :6] = 0.10
    out_foliage = router(e_jepa, e_sobel, torch.full((1, 1, R16), 0.05), update_state=False)
    # Single localized LED flip (1/16): spatial z-score = sqrt(15) = 3.87 > 2.0 -> fires strongly.
    e_led = torch.full((1, 1, R16), 0.01)
    e_led[0, 0, 0] = 0.10
    out_led = router(e_jepa, e_led, torch.full((1, 1, R16), 0.05), update_state=False)
    assert out_led.scores[0, 0, 0] > out_foliage.scores[0, 0, 0] + 0.5


def test_novel_hard_cut_scores_high():
    torch.manual_seed(0)
    e_jepa = 3.0 + 0.5 * torch.randn(1, 1, R16)
    sobel = torch.zeros(1, 1, R16)
    fam = _route_z(_router("E"), e_jepa, sobel, torch.full((1, 1, R16), -4.0))
    nov = _route_z(_router("E"), e_jepa, sobel, torch.full((1, 1, R16), 4.0))
    assert nov.p_cut.item() > 0.8
    assert nov.scores.mean().item() > 2.0
    assert nov.scores.mean().item() > 4.0 * fam.scores.mean().item()


def test_local_anomaly_in_familiar_scene_scores_highest():
    torch.manual_seed(0)
    anomaly = 9
    e_jepa = 0.1 * torch.randn(1, 1, R16)
    e_jepa[0, 0, anomaly] = 5.0
    for arm in ("E", "E-lite", "D"):
        out = _route_z(
            _router(arm, k=1), e_jepa, torch.zeros(1, 1, R16), torch.full((1, 1, R16), -4.0)
        )
        assert out.p_cut.item() < 0.2, arm
        assert int(out.scores[0, 0].argmax()) == anomaly, arm
        assert out.topk_r[0].tolist() == [anomaly], arm
        assert bool(out.selected_mask[0, 0, anomaly]) and int(out.selected_mask.sum()) == 1


def test_online_normalized_cut_detection():
    """With online normalization, a calm history makes a later global jump a hard cut."""
    torch.manual_seed(0)
    router = _router("E", k=4)
    for _ in range(5):
        calm = 0.1 + 0.02 * torch.randn(1, 4, R16)
        router(calm, 0.01 * torch.rand(1, 4, R16), 0.5 + 0.02 * torch.randn(1, 4, R16))
    e = 0.1 + 0.02 * torch.randn(1, 4, R16)
    e[:, 2:] += 0.7  # frames 2, 3 are a cut
    out = router(e, 0.01 * torch.rand(1, 4, R16), 0.5 + 0.02 * torch.randn(1, 4, R16))
    assert (out.p_cut[0, :2] < 0.2).all()
    assert (out.p_cut[0, 2:] > 0.8).all()


def test_staleness_increments_and_resets_on_selection():
    router = _router("B", k=4)
    T = 2
    # Chunk 1: cells 0..3 fire at the last frame (t=1).
    s1 = torch.zeros(1, T, R16)
    s1[0, 1, 0:4] = 10.0
    out1 = _route_z(router, None, s1, None)
    assert out1.staleness[0, 0].tolist() == [1.0] * R16  # fresh stream: prev 0 + t + 1
    assert out1.selected_mask[0, 1, 0:4].all() and int(out1.selected_mask.sum()) == 4
    st = router.staleness_state[0]
    assert st[0:4].tolist() == [0.0] * 4  # selected at the last frame -> reset to 0
    assert st[4:].tolist() == [2.0] * (R16 - 4)  # not selected -> prev + T

    # Chunk 2: cells 4..7 fire at frame 0.
    s2 = torch.zeros(1, T, R16)
    s2[0, 0, 4:8] = 10.0
    out2 = _route_z(router, None, s2, None)
    assert out2.staleness[0, 0, 0:4].tolist() == [1.0] * 4
    assert out2.staleness[0, 0, 4:].tolist() == [3.0] * (R16 - 4)
    assert out2.staleness[0, 1, 4:].tolist() == [4.0] * (R16 - 4)
    st = router.staleness_state[0]
    assert st[0:4].tolist() == [2.0] * 4  # 0 + T
    assert st[4:8].tolist() == [1.0] * 4  # selected at t=0 -> T - 1 - 0
    assert st[8:].tolist() == [4.0] * (R16 - 8)  # never selected: 2 + T


# --------------------------------------------------------------------------------------
# Sparse foveal ViT
# --------------------------------------------------------------------------------------

TINY_GRID = GridConfig(
    native_size=128,
    peripheral_size=64,
    patch_size=8,
    grid_h=4,
    grid_w=4,
    chunk_frames=4,
    fps=4.0,
    foveal_regions_per_chunk=12,
    tokens_per_region=4,
)


def _vit(attn_impl: str = "mask", per_frame: bool = True) -> SparseFovealViT:
    torch.manual_seed(0)
    cfg = FovealConfig(embed_dim=32, depth=2, num_heads=4, use_per_frame_varlen=per_frame)
    return SparseFovealViT(cfg, TINY_GRID, attn_impl=attn_impl).eval()


def _sorted_idx(B: int, n: int, k: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(n, generator=gen)[:k] for _ in range(B)])
    return idx.sort(dim=-1).values


@pytest.mark.parametrize("attn_impl", ["mask", "padded"])
def test_sparse_vit_output_shapes(attn_impl):
    vit = _vit(attn_impl)
    B, T, K, R = 2, 3, 7, 16
    frames = torch.rand(B, T, 3, 128, 128)
    idx = _sorted_idx(B, T * R, K)
    out = vit(frames, idx // R, idx % R)
    assert isinstance(out, FovealOutput)
    assert out.region_tokens.shape == (B, K, 4, 32)
    assert out.patch_tokens.shape == (B, K, 16, 32)
    assert out.coords_tyx.shape == (B, K, 3)
    assert torch.equal(out.coords_tyx[..., 0], idx // R)
    assert torch.equal(out.coords_tyx[..., 1] * 4 + out.coords_tyx[..., 2], idx % R)
    assert torch.isfinite(out.region_tokens).all()


@pytest.mark.parametrize("attn_impl", ["mask", "padded"])
def test_sparse_vit_per_frame_attention_isolation(attn_impl):
    vit = _vit(attn_impl)
    B, T, R = 1, 3, 16
    frames = torch.rand(B, T, 3, 128, 128)
    # Regions from frames 0, 1 and 2 (sorted by frame like the router output).
    idx = torch.tensor([[0, 3, 5, 10, 16 + 1, 16 + 7, 16 + 12, 32 + 4]])
    t, r = idx // R, idx % R
    with torch.no_grad():
        base = vit(frames, t, r).region_tokens
        perturbed = frames.clone()
        perturbed[:, 1] = torch.rand_like(perturbed[:, 1])
        pert = vit(perturbed, t, r).region_tokens
    f0 = (t[0] == 0)
    f1 = (t[0] == 1)
    torch.testing.assert_close(pert[:, f0], base[:, f0], atol=1e-6, rtol=0.0)
    assert (pert[:, f1] - base[:, f1]).abs().max() > 1e-3  # frame 1 itself did change


def test_joint_attention_mixes_frames():
    """Control: without per-frame varlen, frame-1 pixels DO influence frame-0 tokens."""
    vit = _vit("mask", per_frame=False)
    frames = torch.rand(1, 2, 3, 128, 128)
    idx = torch.tensor([[0, 3, 16 + 1, 16 + 7]])
    with torch.no_grad():
        base = vit(frames, idx // 16, idx % 16).region_tokens
        frames[:, 1] = torch.rand_like(frames[:, 1])
        pert = vit(frames, idx // 16, idx % 16).region_tokens
    assert (pert[:, :2] - base[:, :2]).abs().max() > 1e-5


def test_evaluate_sparse_retention():
    vit = _vit("mask")
    frames = torch.rand(1, 2, 3, 128, 128)
    res = evaluate_sparse_retention(vit, frames, keep_ratios=(1.0, 0.5, 0.25, 0.21))
    assert set(res) == {1.0, 0.5, 0.25, 0.21}
    assert res[1.0]["region_cos"] == pytest.approx(1.0, abs=1e-5)
    assert res[1.0]["patch_cos"] == pytest.approx(1.0, abs=1e-5)
    for ratio in (0.5, 0.25, 0.21):
        for key in ("region_cos", "region_cos_min", "patch_cos"):
            assert math.isfinite(res[ratio][key])
            assert -1.0 - 1e-5 <= res[ratio][key] <= 1.0 + 1e-5
    assert res[0.21]["k"] == round(0.21 * 2 * 16)


# --------------------------------------------------------------------------------------
# Taylor oracle
# --------------------------------------------------------------------------------------


def test_fit_projector_reduces_mse():
    torch.manual_seed(0)
    B, T, R, Dp, Df = 2, 2, 8, 24, 16
    S = torch.randn(B, T, R, 4, Dp)
    W = torch.randn(Dp, Df) / math.sqrt(Dp)
    Fd = torch.tanh(S @ W) * 2.0 + 0.5
    proj = PeripheralToFovealProjector(Dp, Df, hidden_dim=64)
    assert proj(S).shape == (B, T, R, 4, Df)
    with torch.no_grad():
        mse_before = F.mse_loss(proj(S), Fd).item()
    hist = fit_projector(proj, S, Fd, steps=150, lr=1e-2)
    with torch.no_grad():
        mse_after = F.mse_loss(proj(S), Fd).item()
    assert len(hist) == 150 and hist[-1] < hist[0]
    assert mse_after < 0.2 * mse_before
    assert not proj.training


def test_taylor_impact_isolates_sensitive_and_poorly_approximated_regions():
    torch.manual_seed(0)
    B, T, R, D = 1, 2, 4, 8
    fov = torch.randn(B, T, R, 4, D)
    # Loss-sensitivity per region: frame 0 regions 0..1 and frame 1 region 3 matter;
    # everything else is "foliage" (zero gradient).
    w = torch.zeros(B, T, R)
    w[0, 0, 0] = w[0, 0, 1] = w[0, 1, 3] = 1.0
    y_star = fov + 0.1 * torch.randn_like(fov)  # teacher optimum close to the foveal tokens

    def loss_fn(x):
        return (w[..., None, None] * (x - y_star).pow(2)).sum()

    proj = fov.clone()  # by default: perfectly approximated by the peripheral stream
    away = fov - y_star  # direction that increases the loss
    # Sensitive + poorly approximated:
    proj[0, 0, 0] = fov[0, 0, 0] + 5.0 * away[0, 0, 0] / away[0, 0, 0].norm(dim=-1, keepdim=True)
    proj[0, 1, 3] = fov[0, 1, 3] + 5.0 * away[0, 1, 3] / away[0, 1, 3].norm(dim=-1, keepdim=True)
    # Foliage: badly approximated but the teacher does not care.
    proj[0, 0, 2] = fov[0, 0, 2] + 5.0 * torch.randn(4, D)
    proj[0, 1, 0] = fov[0, 1, 0] + 5.0 * torch.randn(4, D)
    # (0, 0, 1): sensitive but already well approximated (tiny residual).
    proj[0, 0, 1] = fov[0, 0, 1] + 1e-4 * torch.randn(4, D)

    fov_in = fov.clone()
    impact = compute_taylor_loss_impact(fov_in, proj, loss_fn)
    assert impact.shape == (B, T, R)
    assert not impact.requires_grad
    assert torch.equal(fov_in, fov) and not fov_in.requires_grad  # input untouched
    assert (impact >= 0).all()

    high = {(0, 0), (1, 3)}
    hi_min = min(impact[0, t, r].item() for t, r in high)
    assert hi_min > 0.5
    for t in range(T):
        for r in range(R):
            if (t, r) not in high:
                assert impact[0, t, r].item() < 1e-2 * hi_min, (t, r, impact[0, t, r].item())
    assert impact[0, 0, 2].item() == 0.0 and impact[0, 1, 0].item() == 0.0  # zero-grad foliage


def test_taylor_impact_with_fitted_projector_end_to_end():
    """Pre-fitted projector: mappable regions ~0, one unmappable sensitive region dominates."""
    torch.manual_seed(1)
    B, T, R, Dp, Df = 1, 2, 4, 12, 8
    S = torch.randn(B, T, R, 4, Dp)
    W = torch.randn(Dp, Df) / math.sqrt(Dp)
    fov = S @ W
    detail = 3.0 * torch.randn(4, Df)
    fov[0, 1, 2] += detail  # fine detail the peripheral stream cannot predict
    # Pre-fit on a separate "corpus" (as in practice), then apply to the evaluated chunk.
    S_corpus = torch.randn(4, 4, R, 4, Dp)
    proj = PeripheralToFovealProjector(Dp, Df, hidden_dim=64)
    fit_projector(proj, S_corpus, S_corpus @ W, steps=400, lr=1e-2)
    with torch.no_grad():
        P = proj(S)
    # The teacher wants slightly *more* of the observed foveal content everywhere,
    # and much more of the unpredictable detail.
    anchor = fov + 0.05 * torch.randn_like(fov)
    anchor[0, 1, 2] = fov[0, 1, 2] + detail

    def loss_fn(x):
        return ((x - anchor) ** 2).sum()

    impact = compute_taylor_loss_impact(fov, P, loss_fn)
    assert torch.isfinite(impact).all()
    others = impact.clone()
    others[0, 1, 2] = 0.0
    assert impact.flatten().argmax().item() == 1 * R + 2
    assert impact[0, 1, 2].item() > 10.0 * others.max().item()


def test_router_distillation_loss_decreases_smoothly():
    torch.manual_seed(0)
    B, T, R = 2, 3, 16
    oracle = F.relu(torch.randn(B, T, R)) * 2.0
    scores = torch.zeros(B, T, R, requires_grad=True)
    opt = torch.optim.SGD([scores], lr=1.0)
    losses = []
    for _ in range(200):
        opt.zero_grad()
        loss = router_distillation_loss(scores, oracle, temperature=0.5)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(b <= a + 1e-7 for a, b in zip(losses, losses[1:]))  # monotone (convex, lr <= 1/L)
    assert losses[-1] < 0.05 * losses[0]
    # Ranking learned: the oracle's top region is the router's top region.
    assert torch.equal(scores.detach().flatten(1).argmax(-1), oracle.flatten(1).argmax(-1))


def test_router_distillation_loss_all_zero_oracle_is_safe():
    scores = torch.randn(2, 2, 16, requires_grad=True)
    oracle = torch.zeros(2, 2, 16)
    loss = router_distillation_loss(scores, oracle)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.equal(scores.grad, torch.zeros_like(scores))
    # One empty row + one informative row: only the informative row contributes.
    oracle[1, 0, 3] = 1.0
    scores.grad = None
    loss = router_distillation_loss(scores, oracle, scale_invariant=True)
    loss.backward()
    assert torch.isfinite(loss) and loss.item() > 0
    assert torch.equal(scores.grad[0], torch.zeros_like(scores.grad[0]))


# --------------------------------------------------------------------------------------
# Phase 0 pipeline
# --------------------------------------------------------------------------------------


def _pipeline_cfg(arm: str) -> Phase0Config:
    return Phase0Config(
        grid=TINY_GRID,
        router=RouterConfig(arm=arm),
        peripheral=PeripheralConfig(embed_dim=48, predictor_layers=1, predictor_heads=4, mem_dim=32),
        memory=MemoryConfig(kind="titans", mem_dim=32, hidden_dim=64, bank_size=64, num_readout_tokens=4),
        foveal=FovealConfig(embed_dim=32, depth=1, num_heads=4),
    )


def _moving_frames(B: int, T: int, start: int, size: int = 128) -> torch.Tensor:
    gen = torch.Generator().manual_seed(123)
    base = torch.rand(B, 3, size // 8, size // 8, generator=gen)
    base = F.interpolate(base, size=(size, size), mode="bilinear", align_corners=False)
    frames = [torch.roll(base, shifts=(2 * (start + t), 3 * (start + t)), dims=(-2, -1)) for t in range(T)]
    out = torch.stack(frames, dim=1)
    out[:, :, :, 40:56, 40:56] = (start % 2)  # a blinking square: local event
    return out.clamp(0, 1)


PIPELINE_ARMS = ["A-strided-hi-res", "A-strided-hi-fps", "A-dense", "B", "D", "E-lite"] + (
    ["E"] if HAS_TITANS else []
)


def test_resolve_memory_kind():
    assert resolve_memory_kind(_pipeline_cfg("E-lite")) == "cosine"
    assert resolve_memory_kind(_pipeline_cfg("E")) == "titans"
    for arm in ("B", "D", "A-dense", "A-strided-hi-res", "A-strided-hi-fps"):
        assert resolve_memory_kind(_pipeline_cfg(arm)) == "none"
    cfg = _pipeline_cfg("E")
    cfg.memory.kind = "cosine"
    assert resolve_memory_kind(cfg) == "cosine"
    cfg.memory.kind = "none"
    assert resolve_memory_kind(cfg) == "none"


@pytest.mark.parametrize("arm", PIPELINE_ARMS)
def test_pipeline_arms(arm):
    torch.manual_seed(0)
    cfg = _pipeline_cfg(arm)
    pipe = Phase0Pipeline(cfg).eval()
    B, T, R = 2, 4, 16
    K = T * R if arm == "A-dense" else cfg.grid.foveal_regions_per_chunk
    pipe.reset(batch_size=B, device="cpu")
    outs: list[PipelineChunkOutput] = []
    with torch.no_grad():
        for c in range(3):
            outs.append(pipe.process_chunk(_moving_frames(B, T, start=c * T)))

    for out in outs:
        ro = out.routing
        assert ro.scores.shape == (B, T, R)
        assert ro.selected_mask.shape == (B, T, R)
        assert (ro.selected_mask.sum(dim=(1, 2)) == K).all()
        assert ro.topk_t.shape == (B, K)
        # selected_mask and the Top-K indices agree exactly
        b_idx = torch.arange(B).view(B, 1).expand(B, K)
        assert ro.selected_mask[b_idx, ro.topk_t, ro.topk_r].all()
        assert out.foveal.region_tokens.shape == (B, K, 4, 32)
        assert out.foveal.patch_tokens.shape == (B, K, 16, 32)
        assert torch.equal(out.foveal.coords_tyx[..., 0], ro.topk_t)
        assert torch.isfinite(out.foveal.region_tokens).all()
        assert out.sobel_energy.shape == (B, T, R)
        assert out.jepa_error.shape == (B, T, R)
        assert out.peripheral_summary.shape == (B, T, 48)
        assert torch.isfinite(ro.scores).all()

    last = outs[-1]
    if arm.startswith("A-"):
        assert torch.equal(last.sobel_energy, torch.zeros(B, T, R))
        assert torch.equal(last.jepa_error, torch.zeros(B, T, R))
        assert last.mem_surprise is None and last.mem_readout is None
        assert torch.equal(last.peripheral_summary, torch.zeros(B, T, 48))
        # Deterministic arms are fully reproducible chunk to chunk.
        assert torch.equal(outs[0].routing.selected_mask, last.routing.selected_mask)
        if arm == "A-strided-hi-res":
            # k = 12 < R: one full key frame (t = 0), first 12 regions in raster order.
            assert last.routing.selected_mask[:, 0, :12].all()
        if arm == "A-strided-hi-fps":
            per_frame = last.routing.selected_mask.sum(dim=-1)
            assert (per_frame == K // T).all()  # equal per-frame quota
    elif arm == "B":
        assert last.sobel_energy.abs().sum() > 0
        assert torch.equal(last.jepa_error, torch.zeros(B, T, R))
        assert last.mem_surprise is None
        assert pipe._prev_z is None  # peripheral stream never ran
    else:
        assert last.sobel_energy.abs().sum() > 0
        assert last.jepa_error.abs().sum() > 0
        assert torch.isfinite(last.jepa_error).all()
        assert last.peripheral_summary.abs().sum() > 0
        if arm == "D":
            assert last.mem_surprise is None and last.mem_readout is None
        else:
            assert last.mem_surprise is not None and last.mem_surprise.shape == (B, T, R)
            assert torch.isfinite(last.mem_surprise).all()
            assert last.mem_readout is not None
            assert last.mem_readout.shape[0] == B and last.mem_readout.shape[-1] == 32


def test_pipeline_reset_clears_streaming_state():
    pipe = Phase0Pipeline(_pipeline_cfg("E-lite")).eval()
    B, T = 1, 4
    pipe.reset(B, "cpu")
    with torch.no_grad():
        pipe.process_chunk(_moving_frames(B, T, 0))
        pipe.process_chunk(_moving_frames(B, T, T))
    assert pipe._prev_z is not None and pipe.sobel._prev_y is not None
    assert pipe.router.staleness_state.abs().sum() > 0
    assert int(pipe.memory.num_entries.sum()) > 0
    pipe.reset(B, "cpu")
    assert pipe._prev_z is None and pipe.sobel._prev_y is None
    assert torch.equal(pipe.router.staleness_state, torch.zeros(B, 16))
    assert not pipe.router.normalizer.initialized.any()
    assert int(pipe.memory.num_entries.sum()) == 0
    # After a reset the stream restarts identically.
    pipe2 = Phase0Pipeline(_pipeline_cfg("E-lite")).eval()
    pipe2.load_state_dict(pipe.state_dict())
    pipe2.reset(B, "cpu")
    with torch.no_grad():
        a = pipe.process_chunk(_moving_frames(B, T, 0))
        b = pipe2.process_chunk(_moving_frames(B, T, 0))
    assert torch.equal(a.routing.selected_mask, b.routing.selected_mask)
    torch.testing.assert_close(a.routing.scores, b.routing.scores)


def test_pipeline_compute_unused_signals_keeps_routing():
    cfg = _pipeline_cfg("A-strided-hi-res")
    lean = Phase0Pipeline(cfg).eval()
    full = Phase0Pipeline(cfg, compute_unused_signals=True).eval()
    full.load_state_dict(lean.state_dict(), strict=False)
    frames = _moving_frames(1, 4, 0)
    for p in (lean, full):
        p.reset(1, "cpu")
    with torch.no_grad():
        a = lean.process_chunk(frames)
        b = full.process_chunk(frames)
    assert torch.equal(a.routing.selected_mask, b.routing.selected_mask)
    torch.testing.assert_close(a.foveal.region_tokens, b.foveal.region_tokens)
    assert b.peripheral_summary.abs().sum() > 0 and a.peripheral_summary.abs().sum() == 0
