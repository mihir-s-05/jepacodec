"""P1.7 / Pre-E (Sprint E4): native-video partial-mask bridge.

* ``mrope_position_ids_from_coords(..., fixed_grid_thw=...)``: text after a sparse visual block
  resumes at the full candidate grid's offset (legacy behaviour unchanged by default).
* ``region_mask_to_native_visual_keep_mask`` / ``reorder_sparse_region_tokens_for_hf_scaffold``:
  region keep-masks -> HF native raster keep-masks, region-major sparse tokens -> raster slots.
* Stage-4 partial masks on the exact HF video scaffold (irregular per-group counts, empty
  intermediate group, empty final group): scaffold integrity, bit-exact feature selection,
  native-dense parity and the sparse ``SparseFovealViT`` path.

All tests run offline on CPU (tiny random ``Qwen3VLForConditionalGeneration`` + a real
``Qwen3VLProcessor`` built from the locally cached ``Qwen/Qwen3-4B`` tokenizer; skipped when it is
not cached).
"""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import pytest
import torch

from jepacodec.config import FovealConfig
from jepacodec.foveal import SparseFovealViT
from jepacodec.oracle import (
    Qwen3VLTaylorOracle,
    mrope_position_ids_from_coords,
    region_mask_to_native_visual_keep_mask,
    reorder_sparse_region_tokens_for_hf_scaffold,
    sort_visual_tokens_raster,
)
from jepacodec.oracle import taylor as taylor_mod

Q, CHOICES = "What is shown in the clip?", ["a cat", "a dog", "a car", "a tree"]
TIMESTAMPS = [0.0, 1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _legacy_mrope(visual_mask: torch.Tensor, coords_tyx: torch.Tensor, tpr: int) -> torch.Tensor:
    """Verbatim copy of the pre-P1.7 implementation (selected-extent text resume)."""
    B, L = visual_mask.shape
    side = int(round(math.sqrt(tpr)))
    coords = coords_tyx.long()
    if coords.dim() == 2:
        coords = coords.unsqueeze(0).expand(B, -1, -1)
    j = torch.arange(tpr)
    tt = coords[..., 0:1].expand(-1, -1, tpr).reshape(B, -1)
    yy = (coords[..., 1:2] * side + j // side).reshape(B, -1)
    xx = (coords[..., 2:3] * side + j % side).reshape(B, -1)
    pos = torch.zeros(3, B, L, dtype=torch.long)
    for b in range(B):
        vis = visual_mask[b].nonzero().flatten()
        if vis.numel() == 0:
            pos[:, b] = torch.arange(L)
            continue
        start, end = int(vis[0]), int(vis[-1]) + 1
        pos[:, b, :start] = torch.arange(start)
        pos[0, b, start:end] = start + tt[b]
        pos[1, b, start:end] = start + yy[b]
        pos[2, b, start:end] = start + xx[b]
        extent = int(max(tt[b].max(), yy[b].max(), xx[b].max())) + 1
        pos[:, b, end:] = start + extent + torch.arange(L - end)
    return pos


def _all_coords(T: int, gh: int, gw: int) -> torch.Tensor:
    t, y, x = torch.meshgrid(torch.arange(T), torch.arange(gh), torch.arange(gw), indexing="ij")
    return torch.stack([t, y, x], -1).reshape(-1, 3)


def _block_mask(L: int, start: int, n: int) -> torch.Tensor:
    m = torch.zeros(1, L, dtype=torch.bool)
    m[0, start:start + n] = True
    return m


def _region_mask_from_counts(counts, R: int, seed: int) -> torch.Tensor:
    """``[T_g, R]`` bool with ``counts[t]`` randomly chosen regions per temporal group."""
    g = torch.Generator().manual_seed(seed)
    rm = torch.zeros(len(counts), R, dtype=torch.bool)
    for t, c in enumerate(counts):
        rm[t, torch.randperm(R, generator=g)[:c]] = True
    return rm


def _real_qwen_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no cached Qwen3 tokenizer: {e!r}")


_ORACLE_CACHE: dict[str, tuple] = {}


def _offline_oracle():
    """Tiny random Qwen3-VL (fp32, CPU) + a real ``Qwen3VLProcessor`` (cached Qwen3 tokenizer)."""
    if "o" in _ORACLE_CACHE:
        return _ORACLE_CACHE["o"]
    transformers = pytest.importorskip("transformers")
    qmod = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    tok = _real_qwen_tokenizer()
    torch.manual_seed(0)
    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]}),
        vision_config=dict(depth=2, hidden_size=16, num_heads=2, intermediate_size=32, out_hidden_size=16,
                           patch_size=16, deepstack_visual_indexes=[0], num_position_embeddings=64),
    )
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
    _ORACLE_CACHE["o"] = (oracle, model)
    return oracle, model


def _frames(T: int, seed: int, size: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (T, 3, size, size), generator=g).float() / 255.0  # uint8-exact


def _max_diff(a: dict, b: dict) -> float:
    return max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))


# --------------------------------------------------------------------------------------
# 1. Fixed-extent M-RoPE
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("tpr", [1, 4])
def test_mrope_default_is_legacy_bit_for_bit(tpr):
    g = torch.Generator().manual_seed(0)
    for T, gh, gw in ((3, 2, 2), (2, 4, 3), (6, 2, 2)):
        coords = _all_coords(T, gh, gw)
        for sel in (torch.arange(coords.shape[0]), torch.randperm(coords.shape[0], generator=g)[:5]):
            c = coords[sel]
            n = c.shape[0] * tpr
            vm = _block_mask(n + 11, 4, n)
            new = mrope_position_ids_from_coords(vm, c, tpr)
            assert torch.equal(new, _legacy_mrope(vm, c, tpr))
            assert torch.equal(new, mrope_position_ids_from_coords(vm, c, tpr, fixed_grid_thw=None))
            assert torch.equal(new, mrope_position_ids_from_coords(vm, c[None], tpr))  # [1, K, 3]
    # No visual tokens: plain 1D positions, fixed grid irrelevant.
    vm = torch.zeros(1, 7, dtype=torch.bool)
    assert torch.equal(mrope_position_ids_from_coords(vm, torch.zeros(0, 3, dtype=torch.long), 4,
                                                      fixed_grid_thw=(4, 8, 8)),
                       torch.arange(7).view(1, 1, 7).expand(3, 1, 7))


def test_mrope_fixed_grid_preserves_dense_text_resume_when_last_frame_omitted():
    T, gh, gw, tpr, start, n_text = 6, 2, 2, 4, 5, 9  # merged grid 4x4 -> extent dominated by T
    H_m, W_m = gh * 2, gw * 2
    coords = _all_coords(T, gh, gw)
    dense_vm = _block_mask(start + coords.shape[0] * tpr + n_text, start, coords.shape[0] * tpr)
    dense = mrope_position_ids_from_coords(dense_vm, coords, tpr)
    dense_resume = int(dense[0, 0, start + coords.shape[0] * tpr])
    assert dense_resume == start + max(T, H_m, W_m) == start + 6
    # Full keep: fixed grid == default.
    assert torch.equal(dense, mrope_position_ids_from_coords(dense_vm, coords, tpr, fixed_grid_thw=(T, H_m, W_m)))

    sparse = coords[coords[:, 0] < T - 1]  # omit the last frame
    n = sparse.shape[0] * tpr
    vm = _block_mask(start + n + n_text, start, n)
    legacy = mrope_position_ids_from_coords(vm, sparse, tpr)
    fixed = mrope_position_ids_from_coords(vm, sparse, tpr, fixed_grid_thw=(T, H_m, W_m))
    # Same prefix and same visual positions; only the text after the block differs.
    assert torch.equal(legacy[:, :, : start + n], fixed[:, :, : start + n])
    assert int(legacy[0, 0, start + n]) == dense_resume - 1  # legacy shifts text one slot earlier
    assert torch.equal(fixed[:, 0, start + n:], dense[:, 0, start + coords.shape[0] * tpr:])
    # Tensor / list grids are accepted; extents beyond the fixed grid still win.
    assert torch.equal(fixed, mrope_position_ids_from_coords(vm, sparse, tpr, fixed_grid_thw=torch.tensor([T, H_m, W_m])))
    small = mrope_position_ids_from_coords(vm, sparse, tpr, fixed_grid_thw=(1, 1, 1))
    assert torch.equal(small, legacy)
    # Omitting the bottom border rows (H dominant) is fixed the same way.
    c2 = _all_coords(1, 4, 2)
    c2_sparse = c2[c2[:, 1] < 3]
    n2 = c2_sparse.shape[0] * tpr
    vm2 = _block_mask(n2 + 3, 0, n2)
    assert int(mrope_position_ids_from_coords(vm2, c2_sparse, tpr)[1, 0, n2]) == 6
    assert int(mrope_position_ids_from_coords(vm2, c2_sparse, tpr, fixed_grid_thw=(1, 8, 4))[1, 0, n2]) == 8
    with pytest.raises(ValueError):
        mrope_position_ids_from_coords(vm, sparse, tpr, fixed_grid_thw=(T, H_m))


def test_fixed_grid_thw_forwarded_through_score_and_generate():
    oracle, _ = _offline_oracle()
    T, gh, gw, tpr = 6, 2, 2, 4
    coords = _all_coords(T, gh, gw)
    g = torch.Generator().manual_seed(11)
    tokens = torch.randn(1, coords.shape[0], tpr, 16, generator=g)
    ds = [torch.randn(1, coords.shape[0], tpr, 16, generator=g)]
    grid = (T, gh * 2, gw * 2)

    dense = oracle.score_mcq_choices(tokens, ds, Q, CHOICES, coords_tyx=coords)
    dense_fixed = oracle.score_mcq_choices(tokens, ds, Q, CHOICES, coords_tyx=coords, fixed_grid_thw=grid)
    assert dense_fixed["logprobs"] == dense["logprobs"]  # full keep: identical
    assert dense["total_seq_len"] == dense_fixed["total_seq_len"]

    keep = coords[:, 0] < T - 1  # omit the last frame
    sp_tok, sp_ds, sp_c = tokens[:, keep], [d[:, keep] for d in ds], coords[keep]
    legacy = oracle.score_mcq_choices(sp_tok, sp_ds, Q, CHOICES, coords_tyx=sp_c)
    fixed = oracle.score_mcq_choices(sp_tok, sp_ds, Q, CHOICES, coords_tyx=sp_c, fixed_grid_thw=grid)
    assert legacy["num_visual_tokens"] == fixed["num_visual_tokens"] == int(keep.sum()) * tpr
    assert legacy["total_seq_len"] == fixed["total_seq_len"] == dense["total_seq_len"] - 4 * tpr
    assert _max_diff(legacy, fixed) > 1e-7  # the text resume offset conditions the answer

    # Same positions reach the decoder: compare the runner's M-RoPE directly.
    seen: list[tuple[torch.Tensor, torch.Tensor, object]] = []
    orig = taylor_mod.mrope_position_ids_from_coords

    def spy(visual_mask, *a, **k):
        out = orig(visual_mask, *a, **k)
        seen.append((visual_mask.clone(), out, k.get("fixed_grid_thw")))
        return out

    taylor_mod.mrope_position_ids_from_coords = spy
    try:
        oracle.score_mcq_choices(sp_tok, sp_ds, Q, CHOICES, coords_tyx=sp_c)
        oracle.score_mcq_choices(sp_tok, sp_ds, Q, CHOICES, coords_tyx=sp_c, fixed_grid_thw=grid)
        oracle.generate_mcq_answer(Q, CHOICES, sp_tok, sp_ds, coords_tyx=sp_c, fixed_grid_thw=grid,
                                   max_new_tokens=1, scoring_protocol="answer_colon_space")
    finally:
        taylor_mod.mrope_position_ids_from_coords = orig
    assert len(seen) == 3 and [s[2] for s in seen] == [None, grid, grid]
    for (vm, pos, fg), expect in zip(seen, (5, 6, 6)):
        vis = vm[0].nonzero().flatten()
        start, end = int(vis[0]), int(vis[-1]) + 1
        # <|vision_end|> after the block: start + 5 (selected extent) vs start + max(T, H_m, W_m) = start + 6.
        assert pos[:, 0, end].tolist() == [start + expect] * 3
    assert torch.equal(seen[1][1], seen[2][1])  # generate uses the same positions as the scorer
    gen = oracle.generate_mcq_answer(Q, CHOICES, sp_tok, sp_ds, coords_tyx=sp_c, fixed_grid_thw=grid, max_new_tokens=2)
    assert len(gen["generated_token_ids"]) <= 2


# --------------------------------------------------------------------------------------
# 2. Region keep-mask <-> native raster bridge
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("gh,gw", [(8, 8), (4, 8)])
@pytest.mark.parametrize("tpr", [4, 1])
@pytest.mark.parametrize("counts", [[9, 3, 17, 1], [0, 5, 7, 2], [6, 0, 6, 4], [8, 4, 4, 0], [0, 0, 0, 0]])
def test_keep_mask_matches_raster_sorted_region_tokens(gh, gw, tpr, counts):
    side = int(math.sqrt(tpr))
    R, T = gh * gw, len(counts)
    rm = _region_mask_from_counts(counts, R, seed=sum(counts) + gh + tpr)
    keep = region_mask_to_native_visual_keep_mask(rm, gh, gw, tpr)
    assert keep.dtype == torch.bool and keep.shape == (T * gh * side * gw * side,)
    assert int(keep.sum()) == int(rm.sum()) * tpr
    # [T_g, H, W] input gives the same mask.
    assert torch.equal(keep, region_mask_to_native_visual_keep_mask(rm.view(T, gh, gw), gh, gw, tpr))
    # Exact correspondence with the raster-sorted token coordinates of the kept regions.
    nz = rm.nonzero()  # [K, 2] (t, r), region-major
    coords = torch.stack([nz[:, 0], nz[:, 1] // gw, nz[:, 1] % gw], -1)
    perm, tok_c = sort_visual_tokens_raster(coords, tpr)
    Hm, Wm = gh * side, gw * side
    flat = tok_c[:, 0] * Hm * Wm + tok_c[:, 1] * Wm + tok_c[:, 2]
    assert torch.equal(flat, keep.nonzero().flatten())
    # Per temporal group the kept token count matches the region counts.
    assert keep.view(T, -1).sum(1).tolist() == [c * tpr for c in counts]

    # Reorder: a dense raster tensor gathered by keep == region-major tokens reordered.
    D = 3
    dense_raster = torch.randn(T * Hm * Wm, D)
    raster_grid = dense_raster.view(T, Hm, Wm, D)
    j = torch.arange(tpr)
    ty = (coords[:, 1:2] * side + j // side)
    tx = (coords[:, 2:3] * side + j % side)
    region_tokens = raster_grid[coords[:, 0:1].expand(-1, tpr), ty, tx]  # [K, tpr, D] region-major
    ds = [region_tokens * 2.0, region_tokens - 1.0]
    vis, ds_r = reorder_sparse_region_tokens_for_hf_scaffold(region_tokens[None], [d[None] for d in ds], coords[None], tpr)
    assert vis.shape == (int(keep.sum()), D)
    assert torch.equal(vis, dense_raster[keep])
    assert ds_r is not None and torch.equal(ds_r[0], dense_raster[keep] * 2.0) and torch.equal(ds_r[1], dense_raster[keep] - 1.0)
    # Unbatched inputs and no DeepStack.
    vis2, none = reorder_sparse_region_tokens_for_hf_scaffold(region_tokens, None, coords, tpr)
    assert none is None and torch.equal(vis2, vis)


def test_keep_mask_and_reorder_validation_and_empty():
    with pytest.raises(ValueError):
        region_mask_to_native_visual_keep_mask(torch.ones(2, 16, dtype=torch.bool), 4, 4, tokens_per_region=3)
    with pytest.raises(ValueError):
        region_mask_to_native_visual_keep_mask(torch.ones(2, 15, dtype=torch.bool), 4, 4)
    with pytest.raises(ValueError):
        region_mask_to_native_visual_keep_mask(torch.ones(2, 4, 3, dtype=torch.bool), 4, 4)
    # 0/1 integer masks are accepted.
    k = region_mask_to_native_visual_keep_mask(torch.tensor([[1, 0], [0, 1]]), 1, 2, 4)
    assert k.tolist() == [True, True, False, False, True, True, False, False,
                          False, False, True, True, False, False, True, True]
    # K == 0.
    vis, ds = reorder_sparse_region_tokens_for_hf_scaffold(
        torch.zeros(1, 0, 4, 5), [torch.zeros(1, 0, 4, 5)], torch.zeros(1, 0, 3, dtype=torch.long), 4
    )
    assert vis.shape == (0, 5) and ds is not None and ds[0].shape == (0, 5)
    with pytest.raises(ValueError):
        reorder_sparse_region_tokens_for_hf_scaffold(torch.zeros(2, 3, 4, 5), None, torch.zeros(3, 3, dtype=torch.long), 4)
    with pytest.raises(ValueError):
        reorder_sparse_region_tokens_for_hf_scaffold(torch.zeros(3, 1, 5), None, torch.zeros(3, 3, dtype=torch.long), 4)


# --------------------------------------------------------------------------------------
# 3. Stage-4 partial masks on the tiny real Qwen3-VL native video scaffold
# --------------------------------------------------------------------------------------

GH = GW = 4  # 4x4 region grid of 2x2 merged tokens -> 8x8 merged grid (256 px frames, 16 px patches)
TPR = 4
NATIVE = 256
PATTERNS = {
    "irregular": [8, 2, 5, 1],
    "empty_intermediate": [6, 0, 6, 4],
    "empty_final": [8, 4, 4, 0],
}


def _video_vit(visual) -> SparseFovealViT:
    from jepacodec.foveal.sparse_vit import _Qwen3VLBackbone

    grid = SimpleNamespace(native_size=NATIVE, patch_size=16, grid_h=GH, grid_w=GW)
    vit = SparseFovealViT(FovealConfig(backbone="qwen3_vl_4b"), grid, native_video_mode=True)
    vit._hf = _Qwen3VLBackbone("tiny", vit, visual=visual)
    return vit


_SCAFFOLD_CACHE: dict[str, tuple] = {}


def _video_setup():
    if "s" in _SCAFFOLD_CACHE:
        return _SCAFFOLD_CACHE["s"]
    oracle, model = _offline_oracle()
    frames = _frames(8, seed=17, size=NATIVE)
    sc = oracle.prepare_native_hf_mcq_inputs(frames, Q, CHOICES, native_video_mode=True, timestamps_sec=TIMESTAMPS)
    hf_vis, hf_ds = oracle.extract_hf_visual_features(sc)
    vit = _video_vit(model.model.visual)
    with torch.no_grad():
        native = vit.forward_native_dense(frames[None])
    _SCAFFOLD_CACHE["s"] = (oracle, frames, sc, hf_vis, hf_ds, vit, native)
    return _SCAFFOLD_CACHE["s"]


def test_native_video_scaffold_layout_and_dense_parity():
    oracle, frames, sc, hf_vis, hf_ds, vit, native = _video_setup()
    n_vis = 4 * (GH * 2) * (GW * 2)
    assert sc["num_visual_tokens"] == n_vis == hf_vis.shape[0]
    assert sc["grid_thw"].tolist() == [[4, GH * 4, GW * 4]]  # 4 temporal groups of 16x16 patches
    assert sc["position_ids_source"] == "get_rope_index"
    tok = oracle.processor.tokenizer
    txt = tok.decode(sc["input_ids"][0][~sc["visual_mask"][0]])
    # Temporal groups (0, 1.5), (3, 4.5), (6, 7.5), (9, 10.5) -> <0.8>, <3.8>, <6.8>, <9.8> seconds.
    for s in ("<0.8 seconds>", "<3.8 seconds>", "<6.8 seconds>", "<9.8 seconds>"):
        assert s in txt, txt[:300]
    # Stage 1 == Stage 2 == native dense (Stage 3) on the full scaffold.
    s1 = oracle.score_mcq_native_hf(frames, Q, CHOICES, native_video_mode=True, timestamps_sec=TIMESTAMPS)
    s2 = oracle.score_mcq_from_hf_scaffold(sc, hf_vis, hf_ds)
    assert s1["total_seq_len"] == s2["total_seq_len"] == sc["input_ids"].shape[1]
    assert _max_diff(s1, s2) < 1e-4 and s1["pred_idx"] == s2["pred_idx"]
    vis3, ds3 = reorder_sparse_region_tokens_for_hf_scaffold(
        native.region_tokens, native.deepstack_tokens, native.coords_tyx, TPR
    )
    torch.testing.assert_close(vis3, hf_vis.float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ds3[0], hf_ds[0].float(), atol=1e-4, rtol=1e-4)
    # The raster keep-mask's merged grid is the scaffold's own per-group (h, w) M-RoPE layout.
    vis_pos = sc["visual_mask"][0].nonzero().flatten()
    pos_vis = sc["position_ids"][:, 0, vis_pos].view(3, 4, GH * 2 * GW * 2)
    _, tok_c = sort_visual_tokens_raster(native.coords_tyx[0], TPR)
    for t in range(4):
        rel = pos_vis[1:, t] - pos_vis[1:, t, :1]
        assert torch.equal(rel.T, tok_c[t * 64:(t + 1) * 64, 1:])


@pytest.mark.parametrize("pattern", list(PATTERNS))
def test_stage4_partial_mask_integrity_and_parity(pattern):
    oracle, frames, sc, hf_vis, hf_ds, vit, native = _video_setup()
    counts = PATTERNS[pattern]
    R = GH * GW
    rm = _region_mask_from_counts(counts, R, seed=len(pattern))
    keep = region_mask_to_native_visual_keep_mask(rm, GH, GW, TPR)
    n_full = sc["num_visual_tokens"]
    n_keep = int(keep.sum())
    assert keep.numel() == n_full and n_keep == sum(counts) * TPR

    # ---- Scaffold integrity.
    sp = oracle.sparsify_hf_scaffold(sc, keep)
    ids, vm, pos = sp["input_ids"], sp["visual_mask"], sp["position_ids"]
    full_ids, full_vm, full_pos = sc["input_ids"], sc["visual_mask"], sc["position_ids"]
    L = full_ids.shape[1]
    vis_pos = full_vm[0].nonzero().flatten()
    assert ids.shape[1] == L - (n_full - n_keep) and int(vm.sum()) == n_keep
    assert torch.equal(ids[0][~vm[0]], full_ids[0][~full_vm[0]])  # text, timestamps, delimiters, in order
    assert torch.equal(pos[:, 0][:, ~vm[0]], full_pos[:, 0][:, ~full_vm[0]])  # exact dense positions
    assert torch.equal(pos[:, 0][:, vm[0]], full_pos[:, 0, vis_pos[keep]])  # retained visual tokens
    assert torch.equal(ids[0][vm[0]], full_ids[0, vis_pos[keep]])
    tok = oracle.processor.tokenizer
    txt = tok.decode(ids[0][~vm[0]])
    assert txt.count("<|vision_start|>") == txt.count("<|vision_end|>") == 4
    for s in ("<0.8 seconds>", "<3.8 seconds>", "<6.8 seconds>", "<9.8 seconds>"):
        assert s in txt
    # Empty temporal groups leave adjacent <|vision_start|><|vision_end|> delimiters.
    vs, ve = tok.convert_tokens_to_ids("<|vision_start|>"), tok.convert_tokens_to_ids("<|vision_end|>")
    starts = (ids[0] == vs).nonzero().flatten()
    for t, c in enumerate(counts):
        nxt = int(starts[t]) + 1 + c * TPR
        assert int(ids[0, nxt]) == ve and int(vm[0, int(starts[t]) + 1: nxt].sum()) == c * TPR
    # Continuation positions: the sparse last token still holds the dense maximum (text after the
    # final visual block keeps its dense position, even when that block is empty).
    assert int(pos.max()) == int(full_pos.max()) == int(full_pos[:, 0, -1].max())
    assert torch.equal(pos[:, 0, -1], full_pos[:, 0, -1])
    run_s, prefix_s, nv = oracle._scaffold_runner(sc, hf_vis, hf_ds, keep)
    assert nv == n_keep and torch.equal(prefix_s, ids)

    # ---- Full-length features selected by keep == pre-gathered features, bit-for-bit.
    s_full = oracle.score_mcq_from_hf_scaffold(sc, hf_vis, hf_ds, keep_visual_mask=keep)
    s_sel = oracle.score_mcq_from_hf_scaffold(sc, hf_vis[keep], [d[keep] for d in hf_ds], keep_visual_mask=keep)
    assert _max_diff(s_full, s_sel) == 0.0 and s_full == s_sel
    assert s_full["total_seq_len"] == L - (n_full - n_keep)
    assert s_full["num_visual_tokens"] == n_keep
    assert all(math.isfinite(x) for x in s_full["logprobs"])
    # Mixed: kept-only main embeds with full-length DeepStack.
    s_mix = oracle.score_mcq_from_hf_scaffold(sc, hf_vis[keep], hf_ds, keep_visual_mask=keep)
    assert s_mix["logprobs"] == s_full["logprobs"]

    # ---- Native dense SparseFovealViT gathered by region mask + reordered == HF features + keep.
    sel = rm.reshape(-1).nonzero().flatten()  # region-major index t * R + r
    vis_n, ds_n = reorder_sparse_region_tokens_for_hf_scaffold(
        native.region_tokens[:, sel], [d[:, sel] for d in native.deepstack_tokens], native.coords_tyx[:, sel], TPR
    )
    assert vis_n.shape == (n_keep, 16)
    torch.testing.assert_close(vis_n, hf_vis[keep].float(), atol=1e-4, rtol=1e-4)
    s_nat = oracle.score_mcq_from_hf_scaffold(sc, vis_n, ds_n, keep_visual_mask=keep)
    assert _max_diff(s_nat, s_full) < 1e-4 and s_nat["pred_idx"] == s_full["pred_idx"]
    assert s_nat["total_seq_len"] == s_full["total_seq_len"]

    # ---- Partial sparse forward (only the kept regions are encoded) runs through the scaffold.
    t_idx = (sel // R)[None]
    r_idx = (sel % R)[None]
    with torch.no_grad():
        out = vit(frames[None], t_idx, r_idx, sorted_by_time=True)
    assert out.region_tokens.shape == (1, sel.numel(), TPR, 16)
    vis_sp, ds_sp = reorder_sparse_region_tokens_for_hf_scaffold(
        out.region_tokens, out.deepstack_tokens, out.coords_tyx, TPR
    )
    assert vis_sp.shape[0] == n_keep and (ds_sp is None or all(d.shape[0] == n_keep for d in ds_sp))
    s_sp = oracle.score_mcq_from_hf_scaffold(sc, vis_sp, ds_sp, keep_visual_mask=keep)
    assert s_sp["num_visual_tokens"] == n_keep and s_sp["total_seq_len"] == s_full["total_seq_len"]
    assert all(math.isfinite(x) and x <= 0 for x in s_sp["logprobs"])
    # Greedy generation on the same partial scaffold.
    gen = oracle.generate_mcq_answer(Q, CHOICES, vis_sp, ds_sp, scaffold=sc, keep_visual_mask=keep, max_new_tokens=1)
    assert len(gen["generated_token_ids"]) <= 1


def test_stage4_all_visual_tokens_dropped():
    oracle, frames, sc, hf_vis, hf_ds, vit, native = _video_setup()
    keep = region_mask_to_native_visual_keep_mask(torch.zeros(4, GH * GW, dtype=torch.bool), GH, GW, TPR)
    sp = oracle.sparsify_hf_scaffold(sc, keep)
    L = sc["input_ids"].shape[1]
    assert sp["input_ids"].shape[1] == L - sc["num_visual_tokens"] and not bool(sp["visual_mask"].any())
    assert torch.equal(sp["position_ids"][:, 0], sc["position_ids"][:, 0][:, ~sc["visual_mask"][0]])
    a = oracle.score_mcq_from_hf_scaffold(sc, hf_vis, hf_ds, keep_visual_mask=keep)
    vis0, ds0 = reorder_sparse_region_tokens_for_hf_scaffold(
        torch.zeros(1, 0, TPR, 16), [torch.zeros(1, 0, TPR, 16)], torch.zeros(1, 0, 3, dtype=torch.long), TPR
    )
    b = oracle.score_mcq_from_hf_scaffold(sc, vis0, ds0, keep_visual_mask=keep)
    assert a == b and a["num_visual_tokens"] == 0 and a["total_seq_len"] == L - sc["num_visual_tokens"]
    assert all(math.isfinite(x) for x in a["logprobs"])


def test_total_seq_len_reported_by_all_scorers():
    oracle, frames, sc, hf_vis, hf_ds, vit, native = _video_setup()
    blind = oracle.score_mcq_choices(None, None, Q, CHOICES, text_only=True)
    prefix_text = oracle._user_prompt(oracle._mcq_text(Q, CHOICES)[1], 0) + "Answer:"
    assert blind["total_seq_len"] == len(oracle.processor.tokenizer(prefix_text, add_special_tokens=False).input_ids)
    tokens = torch.zeros(1, 3, TPR, 16)
    vis = oracle.score_mcq_choices(tokens, None, Q, CHOICES, coords_tyx=_all_coords(3, 1, 1))
    assert vis["total_seq_len"] == blind["total_seq_len"] + 3 * TPR + 2  # pads + vision delimiters
    full = oracle.score_mcq_from_hf_scaffold(sc, hf_vis, hf_ds)
    assert full["total_seq_len"] == sc["input_ids"].shape[1]
