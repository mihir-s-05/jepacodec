"""P1.5: GPU sensor ablations, packed full-clip sparse encoding, padding-free rectangular dense
encoding, and native (unmodified HF) video parity scoring."""

from __future__ import annotations

import inspect
import warnings
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from jepacodec.config import FovealConfig
from jepacodec.foveal import SparseFovealViT
from jepacodec.foveal.sparse_vit import pair_frames_temporal
from jepacodec.oracle.taylor import (
    Qwen3VLTaylorOracle,
    mrope_position_ids_from_coords,
    sort_visual_tokens_raster,
)
from jepacodec.sensors import (
    MotionCompensatedSobelSensor,
    compute_raw_frame_diff,
    compute_static_sobel_magnitude,
    compute_uncompensated_sobel_diff,
    rgb_to_luma,
)


def _cos_min(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1, a.shape[-1]), b.float().reshape(-1, b.shape[-1]), dim=-1).min())


# --------------------------------------------------------------------------------------
# 1. Sensor ablations
# --------------------------------------------------------------------------------------

ABLATIONS = (compute_static_sobel_magnitude, compute_raw_frame_diff, compute_uncompensated_sobel_diff)


def _smooth_texture(h: int, w: int, seed: int = 0, cells: int = 16) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(1, 3, cells, cells * w // h, generator=g)
    return F.interpolate(base, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1)[0]


def _pan_clip(T: int = 5, H: int = 96, W: int = 96, step: int = 4, seed: int = 0) -> torch.Tensor:
    """Pure horizontal camera pan over a smooth texture: [1, T, 3, H, W]."""
    big = _smooth_texture(H, W + step * T, seed=seed, cells=12)
    return torch.stack([big[:, :, t * step : t * step + W] for t in range(T)]).unsqueeze(0)


@pytest.mark.parametrize("fn", ABLATIONS)
@pytest.mark.parametrize("grid", [(8, 8), (4, 6)])
def test_ablation_shapes_dtype_device(fn, grid):
    gh, gw = grid
    frames = torch.rand(2, 5, 3, 48, 48)
    out = fn(frames, grid_h=gh, grid_w=gw)
    assert out.shape == (2, 5, gh * gw)
    assert out.dtype == torch.float32 and out.device == frames.device
    assert torch.isfinite(out).all() and (out >= 0).all()
    # Half-precision input still returns float32, T = 1 is valid.
    assert fn(frames.half(), gh, gw).dtype == torch.float32
    assert fn(frames[:, :1], gh, gw).shape == (2, 1, gh * gw)
    with pytest.raises(ValueError):
        fn(frames[0], gh, gw)


@pytest.mark.parametrize("fn", (compute_raw_frame_diff, compute_uncompensated_sobel_diff))
def test_diffs_are_zero_at_t0(fn):
    frames = torch.rand(2, 4, 3, 32, 32)
    out = fn(frames, 4, 4)
    assert torch.equal(out[:, 0], torch.zeros_like(out[:, 0]))
    assert (out[:, 1:] > 0).all()
    assert torch.equal(fn(frames[:, :1], 4, 4), torch.zeros(2, 1, 16))


def test_static_edges_light_up_only_static_sobel():
    # High-contrast checkerboard (text-like edges) in the left half, flat grey right half; no motion.
    H = W = 64
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    img = ((yy // 4 + xx // 4) % 2).float()
    img[:, W // 2 :] = 0.5
    frames = img.expand(3, H, W).unsqueeze(0).unsqueeze(0).expand(1, 4, 3, H, W).contiguous()
    stat = compute_static_sobel_magnitude(frames, 4, 4).view(1, 4, 4, 4)
    left, right = stat[..., :2], stat[..., 2:]
    assert float(left.min()) > 0.1
    assert float(right[..., 1:].max()) < 1e-5  # regions away from the texture boundary: pure eps floor
    assert float(left.min()) > 1e3 * float(right[..., 1:].max())
    # Identical in every frame (stateless, no temporal differencing).
    assert torch.allclose(stat[:, 0], stat[:, 3])
    # Zero motion -> both temporal ablations are exactly zero.
    assert float(compute_raw_frame_diff(frames, 4, 4).abs().max()) == 0.0
    assert float(compute_uncompensated_sobel_diff(frames, 4, 4).abs().max()) == 0.0


def test_ablations_match_the_sensor_math():
    frames = torch.rand(2, 4, 3, 40, 40)
    sensor = MotionCompensatedSobelSensor(grid_h=4, grid_w=4)
    # Static magnitude == the sensor's own Sobel magnitude, region-pooled.
    y = rgb_to_luma(frames).flatten(0, 1)
    ref = F.adaptive_avg_pool2d(sensor.sobel_magnitude(y), (4, 4)).view(2, 4, 16)
    torch.testing.assert_close(compute_static_sobel_magnitude(frames, 4, 4), ref, rtol=1e-6, atol=1e-7)
    # Uncompensated diff == sensor(compensate=False) (valid mask is all ones there).
    unc = sensor(frames, compensate=False).energy
    torch.testing.assert_close(compute_uncompensated_sobel_diff(frames, 4, 4), unc, rtol=1e-5, atol=1e-7)
    # Raw diff == explicit channel-mean |I_t - I_{t-1}| region means.
    d = (frames[:, 1:] - frames[:, :-1]).abs().mean(2)  # [B, T-1, H, W]
    raw_ref = d.view(2, 3, 4, 10, 4, 10).mean(dim=(3, 5)).reshape(2, 3, 16)
    torch.testing.assert_close(compute_raw_frame_diff(frames, 4, 4)[:, 1:], raw_ref, rtol=1e-5, atol=1e-7)


def test_uncompensated_vs_compensated_on_pure_pan():
    frames = _pan_clip(T=5, H=96, W=96, step=4)
    sensor = MotionCompensatedSobelSensor(grid_h=4, grid_w=4, align_downsample=48)
    out = sensor(frames)
    assert torch.allclose(out.shifts[0, 1:, 0], torch.full((4,), -4.0), atol=0.5)  # camera pans right
    comp = out.energy[:, 1:]
    unc = compute_uncompensated_sobel_diff(frames, 4, 4)[:, 1:]
    raw = compute_raw_frame_diff(frames, 4, 4)[:, 1:]
    # Interior regions (no exposed borders) - motion compensation removes the pan almost entirely.
    inner = unc.view(1, 4, 4, 4)[..., 1:3, 1:3]
    inner_c = comp.view(1, 4, 4, 4)[..., 1:3, 1:3]
    assert float(inner.mean()) > 5.0 * float(inner_c.mean())
    assert float(unc.mean()) > 3.0 * float(comp.mean())
    assert (raw > 0).all() and (unc > 0).all()
    # Every textured region lights up in the uncompensated ablation.
    assert float(unc.min()) > 0.2 * float(unc.mean())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA host-sync check needs a GPU")
def test_cuda_sensors_have_no_host_syncs():  # pragma: no cover - GPU only
    frames = torch.rand(2, 6, 3, 128, 128, device="cuda")
    sensor = MotionCompensatedSobelSensor(grid_h=8, grid_w=8).cuda()
    sensor(frames)  # warm caches (hann window / grids)
    for fn in ABLATIONS:
        fn(frames)  # warm Sobel kernel cache
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        outs = [fn(frames) for fn in ABLATIONS]
        so = sensor(frames)
        so2 = sensor(frames)  # uses the cached previous frame
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert all(o.is_cuda and o.shape == (2, 6, 64) for o in outs)
    assert so.energy.is_cuda and so2.energy.shape == (2, 6, 64)


# --------------------------------------------------------------------------------------
# 2a. Rectangular dense encoding - stub
# --------------------------------------------------------------------------------------


def _stub_vit(native_size=32, patch=4, grid=2, native_video_mode=False, dim=32, depth=2):
    torch.manual_seed(0)
    g = SimpleNamespace(native_size=native_size, patch_size=patch, grid_h=grid, grid_w=grid)
    cfg = FovealConfig(backbone="stub", embed_dim=dim, depth=depth, num_heads=2)
    return SparseFovealViT(cfg, g, native_video_mode=native_video_mode).eval()


def _expected_coords(S, Hm, Wm):
    return torch.tensor([[t, y, x] for t in range(S) for y in range(Hm) for x in range(Wm)])


@pytest.mark.parametrize("native_video_mode", [False, True])
def test_stub_rectangular_dense_shapes_and_coords(native_video_mode):
    vit = _stub_vit(native_video_mode=native_video_mode)
    B, T, H, W = 2, 3, 16, 32  # patch 4 -> Hp=4, Wp=8 -> Hm=2, Wm=4 -> 8 tokens / frame
    S = 2 if native_video_mode else 3
    with torch.no_grad():
        out = vit.forward_rectangular_dense(torch.rand(B, T, 3, H, W))
    N = S * 8
    assert out.region_tokens.shape == (B, N, 1, 32)
    assert out.patch_tokens.shape == (B, N, 4, 32)
    assert out.coords_tyx.shape == (B, N, 3)
    assert torch.equal(out.coords_tyx[0], _expected_coords(S, 2, 4)) and torch.equal(out.coords_tyx[1], out.coords_tyx[0])
    assert out.grid_thw.tolist() == [[S, 4, 8]] * B
    assert out.deepstack_tokens is None
    with pytest.raises(ValueError):
        vit.forward_rectangular_dense(torch.rand(1, 2, 3, 16, 36))  # 36 not divisible by 2 * 4


@pytest.mark.parametrize("native_video_mode", [False, True])
def test_stub_rectangular_dense_equals_forward_dense_at_square_size(native_video_mode):
    """At the square native size the padding-free path is forward_dense re-ordered to raster."""
    vit = _stub_vit(native_video_mode=native_video_mode)
    frames = torch.rand(1, 4, 3, 32, 32)
    with torch.no_grad():
        rect = vit.forward_rectangular_dense(frames)
        dense = vit.forward_dense(frames)
    perm, tok_coords = sort_visual_tokens_raster(dense.coords_tyx[0], vit.tokens_per_region)
    assert torch.equal(tok_coords, rect.coords_tyx[0])
    D = dense.region_tokens.shape[-1]
    torch.testing.assert_close(rect.region_tokens[0, :, 0], dense.region_tokens.reshape(-1, D)[perm], atol=1e-5, rtol=1e-4)
    # Patch tokens: dense regions are row-major 4x4 patch grids; regroup into 2x2 windows.
    pt = dense.patch_tokens.reshape(-1, 2, 2, 2, 2, D).permute(0, 1, 3, 2, 4, 5).reshape(-1, 4, D)
    torch.testing.assert_close(rect.patch_tokens[0], pt[perm], atol=1e-5, rtol=1e-4)


# --------------------------------------------------------------------------------------
# 2b. Rectangular dense encoding - tiny real Qwen3VLVisionModel
# --------------------------------------------------------------------------------------


def _tiny_qwen(native_video_mode: bool, native_size: int = 32):
    qmod = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

    from jepacodec.foveal.sparse_vit import _Qwen3VLBackbone

    torch.manual_seed(0)
    vcfg = Qwen3VLVisionConfig(depth=3, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=24,
                               patch_size=4, temporal_patch_size=2, spatial_merge_size=2,
                               num_position_embeddings=64, deepstack_visual_indexes=[0, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        visual = qmod.Qwen3VLVisionModel(vcfg).eval()
    grid = SimpleNamespace(native_size=native_size, patch_size=4, grid_h=2, grid_w=2)
    vit = SparseFovealViT(FovealConfig(backbone="qwen3_vl_4b"), grid, native_video_mode=native_video_mode)
    vit._hf = _Qwen3VLBackbone("tiny", vit, visual=visual)
    return vit, visual


def _hf_style_pixel_values(frames: torch.Tensor, video: bool, p: int = 4, m: int = 2, tps: int = 2):
    """Independent re-implementation of Qwen2-VL/Qwen3-VL processor patch flattening.

    ``frames [B, T, 3, H, W]`` in [0, 1] -> (pixel_values, grid_thw).  Image mode: every frame is
    its own image tiled over ``tps``; video mode: one video per batch row, last frame repeated to a
    multiple of ``tps``.
    """
    B, T, C, H, W = frames.shape
    gh, gw = H // p, W // p
    pv, grids = [], []
    x = (frames - 0.5) / 0.5
    for b in range(B):
        clips = [x[b, t : t + 1].repeat(tps, 1, 1, 1) for t in range(T)] if not video else [x[b]]
        for clip in clips:
            if clip.shape[0] % tps:
                clip = torch.cat([clip, clip[-1:].repeat(tps - clip.shape[0] % tps, 1, 1, 1)])
            gt = clip.shape[0] // tps
            patches = clip.reshape(gt, tps, C, gh // m, m, p, gw // m, m, p)
            patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)  # HF processor transpose
            pv.append(patches.reshape(gt * gh * gw, C * tps * p * p))
            grids.append([gt, gh, gw])
    return torch.cat(pv), torch.tensor(grids)


@pytest.mark.parametrize("native_video_mode", [False, True])
def test_qwen_rectangular_dense_matches_direct_visual(native_video_mode):
    vit, visual = _tiny_qwen(native_video_mode)
    B, T, H, W = 2, 3, 16, 32  # Hp=4, Wp=8 -> Hm=2, Wm=4 -> 8 merged tokens / frame (slot)
    S = 2 if native_video_mode else 3
    N = S * 8
    frames = torch.rand(B, T, 3, H, W)
    with torch.no_grad():
        out = vit.forward_rectangular_dense(frames)
        pv, grid = _hf_style_pixel_values(frames, video=native_video_mode)
        # Transformers 4.x returns only merged and DeepStack states. Observe its pre-merger patches too.
        patches = []
        handle = visual.merger.register_forward_pre_hook(lambda _, args: patches.append(args[0]))
        try:
            ref = visual(pv, grid_thw=grid)
        finally:
            handle.remove()
        if isinstance(ref, tuple):
            ref = SimpleNamespace(pooler_output=ref[0], deepstack_features=ref[1], last_hidden_state=patches[0])
    assert out.region_tokens.shape == (B, N, 1, 24)
    assert out.patch_tokens.shape == (B, N, 4, 32)
    assert out.coords_tyx.shape == (B, N, 3) and torch.equal(out.coords_tyx[0], _expected_coords(S, 2, 4))
    assert out.grid_thw.tolist() == [[S, 4, 8]] * B
    assert len(out.deepstack_tokens) == 2 and out.deepstack_tokens[0].shape == (B, N, 1, 24)
    assert _cos_min(out.region_tokens.reshape(-1, 24), ref.pooler_output) > 0.9999
    torch.testing.assert_close(out.region_tokens.reshape(-1, 24), ref.pooler_output, atol=1e-5, rtol=1e-4)
    assert _cos_min(out.patch_tokens.reshape(-1, 32), ref.last_hidden_state) > 0.9999
    for ours, theirs in zip(out.deepstack_tokens, ref.deepstack_features):
        assert _cos_min(ours.reshape(-1, 24), theirs) > 0.9999


def test_qwen_rectangular_dense_equals_native_dense_at_square_size():
    vit, _ = _tiny_qwen(False)
    frames = torch.rand(1, 2, 3, 32, 32)
    with torch.no_grad():
        rect = vit.forward_rectangular_dense(frames)
        nat = vit.forward_native_dense(frames)
    perm, tok_coords = sort_visual_tokens_raster(nat.coords_tyx[0], 4)
    assert torch.equal(tok_coords, rect.coords_tyx[0])
    torch.testing.assert_close(rect.region_tokens[0, :, 0], nat.region_tokens.reshape(-1, 24)[perm], atol=1e-5, rtol=1e-4)
    for a, b in zip(rect.deepstack_tokens, nat.deepstack_tokens):
        torch.testing.assert_close(a[0, :, 0], b.reshape(-1, 24)[perm], atol=1e-5, rtol=1e-4)


# --------------------------------------------------------------------------------------
# 3. Packed single-pass sparse encoding at long T
# --------------------------------------------------------------------------------------


def _sorted_random_selection(B, N, K, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(N, generator=g)[:K] for _ in range(B)])
    return idx.sort(dim=-1).values


@pytest.mark.parametrize("T", [32, 64])
def test_stub_packed_sparse_long_clip_sorted_by_time(T):
    vit = _stub_vit(native_size=64, patch=8, grid=4, dim=32, depth=2)  # R = 16, region 16px, P = 4
    R = vit.num_regions
    B, K = 2, 256
    frames = torch.rand(B, T, 3, 64, 64)
    idx = _sorted_random_selection(B, T * R, K, seed=T)
    tt, rr = idx // R, idx % R
    with torch.no_grad():
        a = vit(frames, tt, rr)
        b = vit(frames, tt, rr, sorted_by_time=True)
    assert a.region_tokens.shape == (B, K, 1, 32) and a.patch_tokens.shape == (B, K, 4, 32)
    assert torch.equal(a.region_tokens, b.region_tokens) and torch.equal(a.patch_tokens, b.patch_tokens)
    assert torch.equal(a.coords_tyx, torch.stack([tt, rr // 4, rr % 4], -1))
    assert torch.isfinite(a.region_tokens).all()


@pytest.mark.parametrize("T,native_video_mode", [(32, False), (64, True)])
def test_qwen_packed_sparse_long_clip(T, native_video_mode):
    vit, _ = _tiny_qwen(native_video_mode)
    R = vit.num_regions  # 4 regions of 4x4 patches
    S = vit.num_time_slots(T)
    B, K = 1, min(256, S * R) // 2
    frames = torch.rand(B, T, 3, 32, 32)
    idx = _sorted_random_selection(B, S * R, K, seed=1)
    with torch.no_grad():
        a = vit(frames, idx // R, idx % R)
        b = vit(frames, idx // R, idx % R, sorted_by_time=True)
        full = vit.forward_dense(frames)
        nat = vit.forward_native_dense(frames)
    assert torch.equal(a.region_tokens, b.region_tokens) and torch.equal(a.patch_tokens, b.patch_tokens)
    for x, y in zip(a.deepstack_tokens, b.deepstack_tokens):
        assert torch.equal(x, y)
    assert a.grid_thw.tolist() == [[S, 8, 8]]
    # Full keep in one packed forward == the native dense vision model.
    assert full.region_tokens.shape == (B, S * R, 4, 24)
    assert _cos_min(full.region_tokens, nat.region_tokens) > 0.9999
    assert _cos_min(full.patch_tokens, nat.patch_tokens) > 0.9999


@pytest.mark.parametrize("native_video_mode", [False, True])
def test_qwen_gather_patches_equals_full_patchify(native_video_mode):
    vit, _ = _tiny_qwen(native_video_mode)
    hf = vit._hf
    frames = torch.rand(2, 5, 3, 32, 32)  # odd T exercises video-mode padding
    full, S = hf._patchify(frames, torch.float32)
    assert S == vit.num_time_slots(5)
    gidx = torch.randperm(full.shape[0])[:97]
    sel, S2 = hf._gather_patches(frames, gidx, torch.float32, 8, 8)
    assert S2 == S and torch.equal(sel, full[gidx])
    # Rectangular patchify follows the frame's own size.
    rect, _ = hf._patchify(torch.rand(1, 2, 3, 16, 32), torch.float32)
    assert rect.shape == (vit.num_time_slots(2) * 4 * 8, 3 * 2 * 4 * 4)


# --------------------------------------------------------------------------------------
# 4. M-RoPE with per-token coords (tokens_per_region = 1) on a rectangular grid
# --------------------------------------------------------------------------------------


def _tiny_qwen3vl_model(vocab_size: int = 64, patch_size: int = 4):
    qmod = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig

    torch.manual_seed(0)
    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=vocab_size, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]}),
        vision_config=dict(depth=2, hidden_size=16, num_heads=2, intermediate_size=32, out_hidden_size=16,
                           patch_size=patch_size, deepstack_visual_indexes=[0], num_position_embeddings=64),
    )
    return qmod, cfg


@pytest.mark.parametrize("T", [1, 2])
def test_mrope_tpr1_rectangular_matches_hf_get_rope_index(T):
    qmod, cfg = _tiny_qwen3vl_model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = qmod.Qwen3VLModel(cfg)
    # Per-token coords straight from the padding-free rectangular encoder: 2 x 4 merged grid.
    vit = _stub_vit()
    with torch.no_grad():
        rect = vit.forward_rectangular_dense(torch.rand(1, T, 3, 16, 32))
    coords = rect.coords_tyx[0]
    Hm, Wm = 2, 4
    n_vis = T * Hm * Wm
    assert coords.shape == (n_vis, 3)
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
    ours = mrope_position_ids_from_coords(mask, coords, tokens_per_region=1)
    assert torch.equal(ours, ref.long())
    # [1, N, 3] coords and the raster-sort helper (identity on raster input) agree too.
    assert torch.equal(mrope_position_ids_from_coords(mask, rect.coords_tyx, tokens_per_region=1), ours)
    perm, tok = sort_visual_tokens_raster(coords, tokens_per_region=1)
    assert torch.equal(perm, torch.arange(n_vis)) and torch.equal(tok, coords)


# --------------------------------------------------------------------------------------
# 5. Oracle: tokens_per_region = 1 scoring vs the unmodified HF processor + model forward
# --------------------------------------------------------------------------------------


def _offline_oracle():
    """Tiny random Qwen3-VL + a real Qwen3VLProcessor built from a locally cached Qwen3 tokenizer."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no cached Qwen3 tokenizer: {e!r}")
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    qmod, cfg = _tiny_qwen3vl_model(vocab_size=len(tok), patch_size=16)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = qmod.Qwen3VLForConditionalGeneration(cfg).eval().requires_grad_(False)
        ip = transformers.Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2,
                                                image_mean=[0.5] * 3, image_std=[0.5] * 3)
        vp = Qwen3VLVideoProcessor(patch_size=16, merge_size=2, temporal_patch_size=2,
                                   image_mean=[0.5] * 3, image_std=[0.5] * 3)
        processor = Qwen3VLProcessor(image_processor=ip, tokenizer=tok, video_processor=vp)
    oracle = Qwen3VLTaylorOracle(model_id="tiny", device="cpu", dtype=torch.float32)
    oracle.model, oracle.processor = model, processor
    return oracle, model


def _foveal_on(visual, native_video_mode: bool):
    from jepacodec.foveal.sparse_vit import _Qwen3VLBackbone

    grid = SimpleNamespace(native_size=64, patch_size=16, grid_h=2, grid_w=2)
    vit = SparseFovealViT(FovealConfig(backbone="qwen3_vl_4b"), grid, native_video_mode=native_video_mode)
    vit._hf = _Qwen3VLBackbone("tiny", vit, visual=visual)
    return vit


def test_score_mcq_tpr1_matches_native_hf_image_mode():
    oracle, model = _offline_oracle()
    vit = _foveal_on(model.model.visual, native_video_mode=False)
    g = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (1, 1, 3, 64, 96), generator=g).float() / 255.0  # uint8-exact, 2x3 merged
    q, choices = "What colour dominates the frame?", ["red", "green", "blue", "grey"]
    with torch.no_grad():
        out = vit.forward_rectangular_dense(frames)
    assert out.region_tokens.shape == (1, 6, 1, 16)
    ours = oracle.score_mcq_choices(
        out.region_tokens, out.deepstack_tokens, q, choices, coords_tyx=out.coords_tyx[0], tokens_per_region=1,
    )
    native = oracle.score_mcq_native_hf(frames[0], q, choices, native_video_mode=False)
    assert set(ours) == set(native)
    assert set(ours) >= {
        "letters", "logprobs", "pred_idx", "pred_letter", "margin", "num_visual_tokens",
        "scoring_protocol", "candidate_prob_mass", "centered_logprobs", "is_tie", "tied_indices", "candidate_token_ids",
    }
    assert ours["num_visual_tokens"] == native["num_visual_tokens"] == 6
    assert ours["letters"] == native["letters"] == ["A", "B", "C", "D"]
    assert ours["logprobs"] == pytest.approx(native["logprobs"], abs=1e-5)
    assert ours["pred_idx"] == native["pred_idx"]
    # Negative control: dropping DeepStack moves the logprobs by >> the parity tolerance (~1e-3).
    no_ds = oracle.score_mcq_choices(out.region_tokens, None, q, choices, coords_tyx=out.coords_tyx[0], tokens_per_region=1)
    assert max(abs(a - b) for a, b in zip(no_ds["logprobs"], native["logprobs"])) > 1e-4
    # uint8 input path == float input path.
    u8 = oracle.score_mcq_native_hf((frames[0] * 255).round().to(torch.uint8), q, choices, native_video_mode=False)
    assert u8["logprobs"] == pytest.approx(native["logprobs"], abs=1e-6)
    # Blind baseline differs from the visual one and has no visual tokens.
    blind = oracle.score_mcq_choices(None, None, q, choices, text_only=True)
    assert blind["num_visual_tokens"] == 0 and blind["logprobs"] != pytest.approx(ours["logprobs"], abs=1e-6)


def test_score_mcq_native_hf_video_mode_runs():
    oracle, _ = _offline_oracle()
    frames = torch.rand(4, 3, 64, 96)  # T=4 -> 2 temporal groups x (2 x 3) merged tokens
    res = oracle.score_mcq_native_hf(frames, "Is something moving?", ["yes", "no", "unsure"], fps=2.0)
    assert res["num_visual_tokens"] == 2 * 6
    assert len(res["logprobs"]) == 3 and res["pred_letter"] in ("A", "B", "C")
    assert res["margin"] >= 0
    lp = torch.tensor(res["logprobs"])
    assert torch.isfinite(lp).all() and (lp <= 0).all()
    # Batch-of-one 5D input is accepted; other batch sizes are rejected.
    res5 = oracle.score_mcq_native_hf(frames[None], "Is something moving?", ["yes", "no", "unsure"], fps=2.0)
    assert res5["logprobs"] == pytest.approx(res["logprobs"], abs=1e-6)
    with pytest.raises(ValueError):
        oracle.score_mcq_native_hf(frames[None].expand(2, -1, -1, -1, -1), "q", ["a", "b"])
