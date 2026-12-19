"""Phase 2 codec: layout helpers, alignment hierarchy, the 5 models, losses and masks."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from jepacodec.codec import (
    EVAL_CATEGORIES,
    CodecConfig,
    CodecLoss,
    LastObsCopyCodec,
    MemorylessSpatialCodec,
    MotionAlignedCopyCodec,
    PeripheralPriorCodec,
    PredictiveFoveatedCodec,
    align_hidden_state,
    align_observation_cache,
    budgeted_init_mask,
    build_codec,
    compute_correspondence,
    compute_stream_scales,
    count_parameters,
    feature_distance,
    gather_grid_to_sparse,
    grid_to_regions,
    region_mask_to_token_grid,
    regions_to_grid,
    scatter_sparse_to_grid,
    stratified_eval_metrics,
)
from jepacodec.routing.mask_policies import mask_sobel_b

TINY = dict(vis_dim=32, periph_dim=16, hidden_dim=32, obs_proj_dim=8, grid_h=4, grid_w=4, num_heads=4)


def tiny_cfg(**kw) -> CodecConfig:
    return CodecConfig(**{**TINY, **kw})


def make_batch(cfg: CodecConfig, B: int = 2, T: int = 5, p_obs: float = 0.3, static: bool = True, seed: int = 0):
    """Static-ish scene (no cuts) with random sparse observations of a dense teacher."""
    g = torch.Generator().manual_seed(seed)
    H, W = cfg.tok_h, cfg.tok_w
    base = torch.randn(B, 1, H, W, cfg.periph_dim, generator=g)
    noise = 0.05 * torch.randn(B, T, H, W, cfg.periph_dim, generator=g)
    periph = base + noise if static else torch.randn(B, T, H, W, cfg.periph_dim, generator=g)
    teacher = torch.randn(B, T, cfg.num_streams, H, W, cfg.vis_dim, generator=g)
    regions = torch.rand(B, T, cfg.grid_h * cfg.grid_w, generator=g) < p_obs
    regions[:, 0, :2] = True
    mask = region_mask_to_token_grid(regions, cfg.grid_h, cfg.grid_w)
    sparse = torch.where(mask[:, :, None, :, :, None], teacher, torch.zeros_like(teacher))
    return periph, teacher, sparse, mask


def obs_slots(mask: torch.Tensor, S: int) -> torch.Tensor:
    return mask[:, :, None].expand(-1, -1, S, -1, -1)


def randomize_residuals(net: PredictiveFoveatedCodec, std: float = 0.05) -> None:
    """Break the zero-init of R's residual heads so the hidden state influences outputs."""
    g = torch.Generator().manual_seed(123)
    with torch.no_grad():
        w = net.res_heads.proj.weight
        w.copy_(std * torch.randn(w.shape, generator=g))


# =========================================================================== layout helpers
def test_regions_grid_roundtrip_and_layout():
    gh, gw, D = 8, 8, 5
    x = torch.randn(3, 2, gh * gw, 4, D)
    g = regions_to_grid(x, gh, gw)
    assert g.shape == (3, 2, 16, 16, D)
    assert torch.equal(grid_to_regions(g, gh, gw), x)
    # region (gy, gx) = (1, 2) -> r = 10; token j = 3 -> (gy*2 + 1, gx*2 + 1) = (3, 5)
    assert torch.equal(g[0, 0, 3, 5], x[0, 0, 10, 3])
    assert torch.equal(g[1, 1, 2, 4], x[1, 1, 10, 0])
    # non-square grid
    y = torch.randn(6 * 4, 4, D)
    assert torch.equal(grid_to_regions(regions_to_grid(y, 6, 4), 6, 4), y)


def test_region_mask_to_token_grid():
    m = torch.zeros(2, 64, dtype=torch.bool)
    m[0, 9] = True  # (gy, gx) = (1, 1)
    tg = region_mask_to_token_grid(m, 8, 8)
    assert tg.shape == (2, 16, 16)
    assert int(tg[0].sum()) == 4 and bool(tg[0, 2:4, 2:4].all())
    assert not bool(tg[1].any())


def test_scatter_gather_sparse_roundtrip():
    gh, gw, S, D, T = 8, 8, 4, 6, 3
    g = torch.Generator().manual_seed(0)
    obs = torch.rand(T, gh * gw, generator=g) < 0.3
    K = int(obs.sum())
    sparse = torch.randn(K, S, 4, D, generator=g)
    grid = scatter_sparse_to_grid(sparse, obs, gh, gw)
    assert grid.shape == (T, S, 16, 16, D)
    assert torch.equal(gather_grid_to_sparse(grid, obs, gh, gw), sparse)
    tok = region_mask_to_token_grid(obs, gh, gw)  # zeros on unobserved slots
    assert bool((grid.permute(0, 2, 3, 1, 4)[~tok] == 0).all())
    # batched packing + dense per-region layout give the same grid
    obs_b = obs[None].expand(2, T, gh * gw)
    sp_b = torch.cat([sparse, sparse + 1.0])
    grid_b = scatter_sparse_to_grid(sp_b, obs_b, gh, gw)
    assert torch.equal(grid_b[0], grid)
    assert torch.equal(gather_grid_to_sparse(grid_b, obs_b, gh, gw), sp_b)
    dense = torch.randn(2, T, gh * gw, S, 4, D, generator=g)
    grid_d = scatter_sparse_to_grid(dense, obs, gh, gw)
    assert torch.equal(gather_grid_to_sparse(grid_d, obs_b, gh, gw), dense[obs_b])


# =========================================================================== parameter budget
def test_parameter_counts_production_dims():
    counts = {}
    for kind in "pcwm":
        counts[kind] = count_parameters(build_codec(kind, CodecConfig()))
    counts["r_raw"] = count_parameters(build_codec("r", CodecConfig(cache_mode="raw")))
    counts["r_innov"] = count_parameters(build_codec("r", CodecConfig(cache_mode="innovation")))
    print("param counts @ D_vis=2560, D_p=384, S=4, hidden=256:", counts)
    r, m = counts["r_raw"], counts["m"]
    assert 5_000_000 <= r <= 9_500_000
    assert 5_000_000 <= m <= 9_500_000
    assert abs(m - r) / r <= 0.15
    assert counts["r_innov"] == r
    assert counts["p"] < 3_000_000


# =========================================================================== identity init
@pytest.mark.parametrize("kind,mode", [("m", "raw"), ("r", "raw"), ("r", "innovation"), ("c", "raw"), ("w", "raw")])
def test_exact_identity_on_observed_slots_tiny(kind, mode):
    torch.manual_seed(0)
    cfg = tiny_cfg(cache_mode=mode)
    periph, _, sparse, mask = make_batch(cfg, T=4)
    out = build_codec(kind, cfg)(periph, sparse, mask)
    sel = obs_slots(mask, cfg.num_streams)
    assert float((out.reconstructed[sel] - sparse[sel]).abs().max()) == 0.0
    assert torch.equal(out.observed_tokens(mask), sparse.movedim(2, -2)[mask])


@pytest.mark.parametrize("kind,mode", [("m", "raw"), ("r", "raw"), ("r", "innovation")])
def test_exact_identity_on_observed_slots_production(kind, mode):
    torch.manual_seed(0)
    cfg = CodecConfig(cache_mode=mode)
    periph, _, sparse, mask = make_batch(cfg, B=1, T=2)
    with torch.no_grad():
        out = build_codec(kind, cfg)(periph, sparse, mask)
    sel = obs_slots(mask, cfg.num_streams)
    assert out.reconstructed.shape == (1, 2, 4, 16, 16, 2560)
    assert float((out.reconstructed[sel] - sparse[sel]).abs().max()) == 0.0


# =========================================================================== cache isolation
@pytest.mark.parametrize("kind,mode", [("r", "raw"), ("r", "innovation"), ("c", "raw"), ("w", "raw")])
def test_observation_cache_written_strictly_on_observed_slots(kind, mode):
    torch.manual_seed(0)
    cfg = tiny_cfg(cache_mode=mode)
    B, T = 2, 4
    H, W, S = cfg.tok_h, cfg.tok_w, cfg.num_streams
    base = torch.randn(B, 1, H, W, cfg.periph_dim)
    periph = base.expand(B, T, H, W, cfg.periph_dim).contiguous()  # static scene -> identity alignment
    teacher = torch.randn(B, T, S, H, W, cfg.vis_dim)
    regions = torch.zeros(B, T, cfg.grid_h * cfg.grid_w, dtype=torch.bool)
    regions[:, 0, ::3] = True  # set A
    regions[:, 2, 1::4] = True  # set B; frames 1 and 3 observe nothing
    mask = region_mask_to_token_grid(regions, cfg.grid_h, cfg.grid_w)
    sparse = torch.where(mask[:, :, None, :, :, None], teacher, torch.zeros_like(teacher))
    net = build_codec(kind, cfg)
    if isinstance(net, PredictiveFoveatedCodec):
        randomize_residuals(net)  # predictions now differ from observations
    st = None
    for t in range(T):
        prev = st
        out = net(periph[:, t:t + 1], sparse[:, t:t + 1], mask[:, t:t + 1], state=st)
        st = out.state
        M = mask[:, t]
        Mx = M[:, None, :, :, None].expand_as(st.obs_cache)
        Y = sparse[:, t]
        if kind == "r" and mode == "innovation":
            with torch.no_grad():
                P = net.prior_heads(net.prior_norm(net.periph_adapter(periph[:, t])))
            expect_obs = Y - P
        else:
            expect_obs = Y
        assert torch.allclose(st.obs_cache[Mx], expect_obs[Mx], atol=1e-6, rtol=0)  # always updated on M=1
        if prev is not None:
            assert torch.equal(st.obs_cache[~Mx], prev.obs_cache[~Mx])  # never overwritten on M=0
            assert torch.equal(st.obs_valid, prev.obs_valid | M)
            assert torch.equal(st.obs_age[M], torch.zeros_like(st.obs_age[M]))
            keep = prev.obs_valid & ~M
            assert torch.equal(st.obs_age[keep], prev.obs_age[keep] + 1)
        else:
            assert torch.equal(st.obs_valid, M)
            assert bool((st.obs_cache[~Mx] == 0).all())


# =========================================================================== alignment hierarchy
def _shift_scene(D: int = 24, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    prev = torch.randn(1, 16, 16, D, generator=g)
    cur = torch.empty_like(prev)
    cur[:, :, 1:] = prev[:, :, :-1]  # content moves right by 1 token: src_x = x - 1
    cur[:, :, 0] = torch.randn(1, 16, D, generator=g)
    return prev, cur


@pytest.mark.parametrize("with_shift", [True, False])
def test_alignment_recovers_shifted_patch(with_shift):
    prev, cur = _shift_scene()
    shifts = torch.tensor([[32.0, 0.0]]) if with_shift else None  # 32 px @ 512 -> 1 token
    a = compute_correspondence(prev, cur, shifts, native_size=512, search_radius=2)
    ys, xs = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    expect = ys * 16 + (xs - 1)
    inner = xs >= 1
    assert torch.equal(a.src_idx[0][inner], expect[inner])
    assert not bool(a.chose_identity[0][inner].any())
    assert bool((a.best_sim[0][inner] > 0.999).all())
    assert bool((a.fb_consistent[0][inner] == 1).all())
    assert bool(a.src_valid[0][inner].all())
    if with_shift:
        assert bool((a.global_agree[0][inner] == 1).all())
    assert not bool(a.is_cut.any())
    assert torch.allclose(a.delta_z, 1 - a.best_sim)
    # discrete cache gather moves the 2560-d-style cache exactly (no blur)
    cache = torch.arange(256.0).view(1, 1, 16, 16, 1).expand(1, 2, 16, 16, 3).contiguous()
    valid = torch.ones(1, 16, 16, dtype=torch.bool)
    A, V, age = align_observation_cache(cache, valid, torch.zeros(1, 16, 16), a)
    assert torch.equal(A[0, 1, :, :, 0][inner], expect[inner].float())
    assert bool(V.all()) and bool((age == 1).all())
    h = torch.randn(1, 16, 16, 8)
    h_al = align_hidden_state(h, a)
    assert torch.equal(h_al[0, 5, 6], h[0, 5, 5])
    h_bil = align_hidden_state(h, a, shifts if with_shift else torch.tensor([[32.0, 0.0]]), mode="bilinear")
    assert torch.allclose(h_bil[0, 5, 6], h[0, 5, 5], atol=1e-5)


def test_alignment_identity_lock_for_screen_fixed_subtitles():
    prev, cur = _shift_scene()
    cur[:, 14:] = prev[:, 14:]  # subtitle rows stay screen-fixed while the background pans
    a = compute_correspondence(prev, cur, torch.tensor([[32.0, 0.0]]))
    assert bool(a.chose_identity[0, 14:].all())
    ys, xs = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    assert torch.equal(a.src_idx[0, 14:], (ys * 16 + xs)[14:])
    assert not bool(a.chose_identity[0, :14, 1:].any())
    assert bool((a.global_agree[0, :14, 1:] == 1).all())
    assert bool((a.global_agree[0, 14:] == 0).all())  # identity disagrees with the global pan
    assert not bool(a.is_cut.any())


def test_alignment_scene_cut_detection_and_cache_reset():
    g = torch.Generator().manual_seed(1)
    prev = torch.randn(2, 16, 16, 24, generator=g)
    cur = prev.clone()
    cur[1] = torch.randn(16, 16, 24, generator=g)  # cut only in batch element 1
    a = compute_correspondence(prev, cur, cut_threshold=0.45)
    assert a.is_cut.tolist() == [False, True]
    valid = torch.ones(2, 16, 16, dtype=torch.bool)
    _, V, _ = align_observation_cache(torch.zeros(2, 1, 16, 16, 4), valid, torch.zeros(2, 16, 16), a)
    assert bool(V[0].all()) and not bool(V[1].any())
    h = align_hidden_state(torch.ones(2, 16, 16, 4), a)
    assert bool((h[1] == 0).all()) and bool((h[0] == 1).all())
    # letterbox padding (static) must not mask a cut: median only over valid tokens
    cur2 = prev.clone()
    cur2[:, 4:12] = torch.randn(2, 8, 16, 24, generator=g)
    vm = torch.zeros(16, 16, dtype=torch.bool)
    vm[4:12] = True
    assert not bool(compute_correspondence(prev, cur2).is_cut.any())
    assert bool(compute_correspondence(prev, cur2, valid=vm).is_cut.all())


@pytest.mark.parametrize("kind", ["r", "w", "c"])
def test_cut_zeroes_gate_and_obs_valid(kind):
    torch.manual_seed(0)
    cfg = tiny_cfg()
    B, H, W = 2, cfg.tok_h, cfg.tok_w
    periph = torch.randn(B, 2, H, W, cfg.periph_dim)  # frame 1 is an unrelated scene -> cut
    teacher = torch.randn(B, 2, cfg.num_streams, H, W, cfg.vis_dim)
    mask = torch.zeros(B, 2, H, W, dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 1, :4, :4] = True
    sparse = torch.where(mask[:, :, None, :, :, None], teacher, torch.zeros_like(teacher))
    out = build_codec(kind, cfg)(periph, sparse, mask)
    assert bool(out.aux["is_cut"][:, 1].all())
    assert bool((out.gate[:, 1] == 0).all())
    assert torch.equal(out.state.obs_valid, mask[:, 1])
    # no cut: the cache is reused on previously observed slots
    static = periph[:, :1].expand(B, 2, H, W, cfg.periph_dim)
    out2 = build_codec(kind, cfg)(static, sparse, mask)
    assert not bool(out2.aux["is_cut"].any())
    assert bool((out2.gate[:, 1][obs_slots(~mask, cfg.num_streams)[:, 1]] > 0).all())


def test_w_gate_matches_analytic_formula():
    cfg = tiny_cfg()
    periph, _, sparse, mask = make_batch(cfg, T=2)
    net = build_codec("w", cfg)
    with torch.no_grad():
        out = net(periph, sparse, mask)
        a = compute_correspondence(periph[:, 0], periph[:, 1], search_radius=cfg.search_radius)
        P = net.prior.prior_streams(periph[:, 1])
    assert bool((out.gate[:, 0] == 0).all())  # nothing cached before frame 0
    V = mask[:, 0].flatten(1).gather(1, a.src_idx.flatten(1)).view_as(mask[:, 0])
    expect = V.float() * torch.sigmoid(8.0 * (a.best_sim - 0.75)) * math.exp(-0.1 * 1)
    assert torch.allclose(out.gate[:, 1, 0], expect, atol=1e-6)
    gx = expect[:, None, :, :, None]
    A = sparse[:, 0].flatten(2, 3)[torch.arange(2)[:, None, None], torch.arange(cfg.num_streams)[None, :, None],
                                   a.src_idx.flatten(1)[:, None, :]].view_as(sparse[:, 0])
    blend = gx * A + (1 - gx) * P
    miss = obs_slots(~mask, cfg.num_streams)[:, 1]
    assert torch.allclose(out.reconstructed[:, 1][miss], blend[miss], atol=1e-5)


# =========================================================================== TBPTT / gradients
@pytest.mark.parametrize("kind,mode", [("p", "raw"), ("m", "raw"), ("r", "raw"), ("r", "innovation"), ("w", "raw")])
def test_backward_with_tbptt_finite_grads(kind, mode):
    torch.manual_seed(0)
    cfg = tiny_cfg(cache_mode=mode)
    periph, teacher, sparse, mask = make_batch(cfg, T=6)
    net = build_codec(kind, cfg)
    out = net(periph, sparse, mask, tbptt_steps=4, sobel_grid=torch.rand(2, 6, cfg.tok_h, cfg.tok_w))
    loss_fn = CodecLoss(torch.ones(cfg.num_streams))
    loss, metrics = loss_fn(out, teacher, mask, periph=periph)
    assert math.isfinite(float(loss))
    loss.backward()
    n_grad = 0
    for name, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
            n_grad += 1
    assert n_grad > 0
    if kind == "r":
        assert float(net.res_heads.proj.weight.grad.abs().sum()) > 0  # zero-init path still learns
        assert net.gate_mlp[0].weight.grad is not None


def test_tbptt_cuts_gradient_through_state():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    periph, _, sparse, mask = make_batch(cfg, T=6)
    net = build_codec("r", cfg)
    randomize_residuals(net)

    def grad_to_early_frames(tbptt):
        sp = sparse.clone().requires_grad_(True)
        out = net(periph, sp, mask, tbptt_steps=tbptt)
        out.reconstructed[:, 4:].sum().backward()
        return float(sp.grad[:, :4].abs().sum())

    assert grad_to_early_frames(None) > 0
    assert grad_to_early_frames(4) == 0.0


# =========================================================================== interventions
def _iv_setup(seed: int = 0):
    torch.manual_seed(seed)
    cfg = tiny_cfg()
    periph, teacher, sparse, mask = make_batch(cfg, T=5, p_obs=0.4, seed=seed)
    net = build_codec("r", cfg).eval()
    randomize_residuals(net)
    return cfg, net, periph, teacher, sparse, mask


def test_interventions_alter_outputs():
    cfg, net, periph, teacher, sparse, mask = _iv_setup()
    with torch.no_grad():
        base = net(periph, sparse, mask)
        later = slice(1, None)
        diffs = {}
        for name, val in [
            ("zero_history", True),
            ("disable_hidden", True),
            ("disable_cache", True),
            ("swap_history", True),
            ("swap_history_tensor", torch.tensor([1, 0])),
            ("shuffle_history", True),
            ("oracle_prev_streams", teacher),
        ]:
            key = "swap_history" if name == "swap_history_tensor" else name
            out = net(periph, sparse, mask, interventions={key: val})
            assert out.reconstructed.shape == base.reconstructed.shape
            diffs[name] = float((out.reconstructed[:, later] - base.reconstructed[:, later]).abs().max())
            if name == "disable_cache":
                assert bool((out.gate == 0).all())
            if name == "zero_history":
                assert bool((out.gate == 0).all())  # no valid cache entries ever survive
            if name == "shuffle_history":
                assert out.aux["order"] != list(range(5))
            if name == "disable_hidden":
                assert float(out.gate.max()) > 0  # cache A_t still used
        for name, d in diffs.items():
            assert d > 0, name
        assert torch.equal(net(periph, sparse, mask).reconstructed, base.reconstructed)


def test_disable_alignment_changes_motion_scene():
    torch.manual_seed(0)
    cfg = tiny_cfg(grid_h=8, grid_w=8)
    B, T, H, W = 1, 3, 16, 16
    g = torch.Generator().manual_seed(3)
    world = torch.randn(B, H, W + T, cfg.periph_dim, generator=g)
    periph = torch.stack([world[:, :, T - t:T - t + W] for t in range(T)], 1)  # pans right 1 tok/frame
    shifts = torch.tensor([[0.0, 0.0], [32.0, 0.0], [32.0, 0.0]]).expand(B, T, 2)
    teacher = torch.randn(B, T, cfg.num_streams, H, W, cfg.vis_dim)
    mask = torch.zeros(B, T, H, W, dtype=torch.bool)
    mask[:, 0] = True
    sparse = torch.where(mask[:, :, None, :, :, None], teacher, torch.zeros_like(teacher))
    net = build_codec("r", cfg).eval()
    with torch.no_grad():
        a = net(periph, sparse, mask, shifts_px=shifts)
        b = net(periph, sparse, mask, shifts_px=shifts, interventions={"disable_alignment": True})
    assert a.aux["frac_motion"] > 0.5
    assert float((a.prior_pred[:, 1:] - b.prior_pred[:, 1:]).abs().max()) > 0
    w = build_codec("w", cfg)
    with torch.no_grad():
        wa = w(periph, sparse, mask, shifts_px=shifts)
    # W copies the aligned cache: token (y, x) at t=1 comes from (y, x-1) at t=0
    g1 = wa.gate[0, 1, 0, 5, 6]
    P = w.prior.prior_streams(periph[:, 1])[0, :, 5, 6]
    expect = g1 * teacher[0, 0, :, 5, 5] + (1 - g1) * P
    assert torch.allclose(wa.reconstructed[0, 1, :, 5, 6], expect, atol=1e-5)


def test_memoryless_models_ignore_history_interventions():
    cfg = tiny_cfg()
    periph, teacher, sparse, mask = make_batch(cfg, T=3)
    for kind in ("p", "m"):
        net = build_codec(kind, cfg).eval()
        with torch.no_grad():
            a = net(periph, sparse, mask)
            b = net(periph, sparse, mask, interventions={"zero_history": True, "shuffle_history": True})
        assert torch.equal(a.reconstructed, b.reconstructed)


# =========================================================================== budgeted init mask
def test_budgeted_init_mask_16x9_valid():
    T, gh, gw = 8, 8, 8
    R = gh * gw
    valid = torch.zeros(gh, gw, dtype=torch.bool)
    valid[2:6] = True  # 16:9 letterbox -> 32 valid cells
    valid = valid.flatten()
    g = torch.Generator().manual_seed(0)
    sobel = torch.rand(T, R, generator=g)
    sobel[0] = 0.0  # cold start: no Sobel energy on frame 0
    k = 64
    m = budgeted_init_mask(sobel, k, grid_h=gh, grid_w=gw, valid_mask=valid)
    assert m.shape == (T, R) and int(m.sum()) == k
    assert int(m[0].sum()) == 32 and torch.equal(m[0], valid)
    assert int((m & ~valid[None]).sum()) == 0  # 0% padding
    plain = mask_sobel_b(sobel, k, valid_mask=valid)
    assert int(plain[0].sum()) == 0  # the bug being fixed
    m2 = budgeted_init_mask(sobel, k, valid_mask=valid, rest_policy="sobel_outlier")
    assert int(m2.sum()) == k and int(m2[0].sum()) == 32 and int((m2 & ~valid[None]).sum()) == 0


def test_budgeted_init_mask_full_valid_and_edges():
    T, R = 8, 64
    sobel = torch.rand(T, R)
    m = budgeted_init_mask(sobel, 64)
    assert int(m.sum()) == 64 and int(m[0].sum()) == 32
    m1 = budgeted_init_mask(sobel, 1)
    assert int(m1.sum()) == 1 and int(m1[0].sum()) == 1
    mfull = budgeted_init_mask(sobel, T * R)
    assert bool(mfull.all())
    mt1 = budgeted_init_mask(sobel[:1], 10)
    assert int(mt1.sum()) == 10
    mn = budgeted_init_mask(sobel, 40, init_mode="none")
    assert int(mn.sum()) == 40


# =========================================================================== losses / metrics
def test_feature_distance_and_stream_scales():
    x = [torch.randn(10, 7) * (s + 1) for s in range(4)]
    sc = compute_stream_scales(x)
    assert sc.shape == (4,) and sc.dtype == torch.float32
    assert sc[3] > sc[0]
    clip = torch.randn(2, 3, 4, 2, 2, 7)
    sc2 = compute_stream_scales([clip, clip], stream_dim=2)
    ref = clip.pow(2).movedim(2, 0).reshape(4, -1).mean(1).sqrt()
    assert torch.allclose(sc2, ref, atol=1e-5)
    d = feature_distance(clip, clip, sc2)
    assert d.shape == (2, 3, 4, 2, 2) and float(d.abs().max()) < 1e-4
    d2 = feature_distance(clip + 1.0, clip, sc2)
    assert bool((d2 > 0).all())


def test_codec_loss_and_stratified_metrics():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    B, T, H, W = 2, 6, cfg.tok_h, cfg.tok_w
    g = torch.Generator().manual_seed(5)
    base = torch.randn(B, 1, H, W, cfg.periph_dim, generator=g)
    periph = base.expand(B, T, H, W, cfg.periph_dim).clone()
    periph[:, 2, :2] = torch.randn(B, 2, W, cfg.periph_dim, generator=g)  # local change
    periph[:, 4:] = torch.randn(B, 1, H, W, cfg.periph_dim, generator=g)  # scene cut at t=4
    teacher = torch.randn(B, T, cfg.num_streams, H, W, cfg.vis_dim, generator=g)
    mask = torch.zeros(B, T, H, W, dtype=torch.bool)
    mask[:, 0, :4] = True
    mask[:, 1, 4:6] = True
    mask[:, 3, :, :2] = True
    mask[:, 5, 6:] = True
    valid = torch.ones(B, H, W, dtype=torch.bool)
    valid[:, :, -1] = False
    mask &= valid[:, None]
    sparse = torch.where(mask[:, :, None, :, :, None], teacher, torch.zeros_like(teacher))
    scale = compute_stream_scales([teacher], stream_dim=2)
    sobel = torch.rand(B, T, H, W, generator=g)
    for kind in ("r", "m", "w"):
        net = build_codec(kind, cfg)
        out = net(periph, sparse, mask, valid_grid=valid, sobel_grid=sobel)
        loss_fn = CodecLoss(scale, contrastive_weight=0.1)
        loss, met = loss_fn(out, teacher, mask, valid_grid=valid, periph=periph, sobel_grid=sobel)
        assert math.isfinite(float(loss))
        loss.backward()
        for k in ("observed", "missing_with_history", "missing_no_history", "high_detail_changed", "padding"):
            assert met[f"{k}/n"] > 0, k
            assert math.isfinite(met[f"{k}/dist"])
        assert math.isfinite(met["loss/contrastive"]) and met["loss/contrastive"] > 0
        if kind == "r":
            assert out.aux["is_cut"][:, 4].all() and not out.aux["is_cut"][:, 1:4].any()
            assert met["loss/past_only"] > 0
    res = stratified_eval_metrics(out.reconstructed.detach(), teacher, mask, valid, periph, scale)
    for c in EVAL_CATEGORIES:
        assert res[f"{c}/n"] > 0, c
        for k in ("nmse", "rel_l2", "cos", "cos_s0", "cos_s3"):
            assert math.isfinite(res[f"{c}/{k}"]), (c, k)
    assert res["overall_valid/n"] == float(valid[:, None].expand(B, T, H, W).sum())
    assert res["overall_valid_unobserved/n"] == res["prev_obs_unchanged/n"] + res["prev_obs_moved_or_changed/n"] + res["never_observed/n"]
    # perfect prediction -> zero error, cosine one
    perfect = stratified_eval_metrics(teacher, teacher, mask, valid, periph, scale)
    assert perfect["overall_valid/nmse"] == 0.0 and abs(perfect["overall_valid/cos"] - 1.0) < 1e-5


# =========================================================================== misc API
def test_single_stream_and_region_mask_inputs():
    cfg = tiny_cfg(num_streams=1)
    periph, teacher, sparse, mask = make_batch(cfg, T=3)
    regions = grid_to_regions(mask[..., None].float(), cfg.grid_h, cfg.grid_w)[..., 0, 0].bool()  # [B, T, R]
    for kind in "pcwmr":
        net = build_codec(kind, cfg)
        out = net(periph, sparse, regions, dt_sec=torch.tensor([[0.0, 0.5, 0.5]] * 2))
        assert out.reconstructed.shape == sparse.shape
        assert out.gate.shape == (2, 3, 1, cfg.tok_h, cfg.tok_w)
        assert out.confidence.shape == (2, 3, cfg.tok_h, cfg.tok_w)
    loss, _ = CodecLoss(torch.ones(1))(out, teacher, mask, periph=periph)
    assert math.isfinite(float(loss))


def test_build_codec_and_state_detach():
    cfg = tiny_cfg()
    assert isinstance(build_codec("P", cfg), PeripheralPriorCodec)
    assert isinstance(build_codec("c", cfg), LastObsCopyCodec)
    assert isinstance(build_codec("w", cfg), MotionAlignedCopyCodec)
    assert isinstance(build_codec("m", cfg), MemorylessSpatialCodec)
    assert isinstance(build_codec("r", cfg), PredictiveFoveatedCodec)
    with pytest.raises(ValueError):
        build_codec("x", cfg)
    with pytest.raises(ValueError):
        CodecConfig(cache_mode="bogus")
    periph, _, sparse, mask = make_batch(cfg, T=2)
    out = build_codec("r", cfg)(periph, sparse, mask)
    st = out.state.detach()
    assert not st.hidden.requires_grad and out.state.hidden.requires_grad
    assert out.past_only_pred.shape == (2, 2, cfg.tok_h, cfg.tok_w, cfg.hidden_dim)
    frozen = LastObsCopyCodec(cfg, freeze_prior=True)
    assert count_parameters(frozen, trainable_only=True) == 0


@pytest.mark.parametrize("kind,mode", [("p", "raw"), ("c", "raw"), ("w", "raw"), ("m", "raw"),
                                       ("r", "raw"), ("r", "innovation")])
def test_bf16_autocast_all_models(kind, mode):
    cfg = tiny_cfg(cache_mode=mode)
    periph, teacher, sparse, mask = make_batch(cfg, B=2, T=4)
    periph_bf = periph.to(torch.bfloat16)
    sparse_bf = sparse.to(torch.bfloat16)
    net = build_codec(kind, cfg)
    scales = torch.ones(cfg.num_streams)
    loss_fn = CodecLoss(scales)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = net(periph_bf, sparse_bf, mask)
    assert torch.isfinite(out.reconstructed.float()).all()
    if kind in ("p", "m", "r"):
        loss, _ = loss_fn(out, teacher, mask, periph=periph)
        assert math.isfinite(float(loss))
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
