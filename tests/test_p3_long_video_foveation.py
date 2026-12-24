"""Unit & integration tests for Phase 3 long-video foveation, retroactive zoom, and audit fixes."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepacodec.routing.long_video import (
    build_hybrid_mem_delta_mask,
    build_retroactive_zoom_mask,
    build_scout_keyframe_mask,
    build_scout_kf_delta_mask,
    extract_contrastive_visual_attention,
    horizontal_neighbor_smooth,
    select_novelty_keyframes,
    upsample_scout_attention_to_regions,
    valid_masked_scene_memory,
)

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


# --------------------------------------------------------------------------------------
# 1. Valid-masked scene memory (letterbox padding immunity + scene novelty)
# --------------------------------------------------------------------------------------


def test_valid_masked_scene_memory_ignores_letterbox_padding() -> None:
    """Identical padding bars across 50% of the frame must not fool scene cut detection."""
    T, R, D = 10, 64, 32
    g = torch.Generator().manual_seed(0)
    valid = torch.zeros(8, 8, dtype=torch.bool)
    valid[2:6, :] = True  # 16:9 letterbox (32 valid, 32 padding)
    valid_flat = valid.flatten()

    scene_a = torch.randn(R, D, generator=g)
    scene_b = -scene_a  # completely different scene on valid cells
    pad_bar = torch.ones(D) * 5.0  # strong identical black-bar embedding on padding cells

    z = torch.empty(T, R, D)
    for t in range(T):
        base = scene_a if (t < 4 or t >= 7) else scene_b
        z[t] = torch.where(valid_flat[:, None], base, pad_bar[None, :])

    mem = valid_masked_scene_memory(z, valid_flat, grid_h=8, grid_w=8, match_threshold=0.85)
    # t=0: new scene A; t=1..3: familiar A; t=4: new scene B (must NOT be masked by pad_bar!);
    # t=5..6: familiar B; t=7..9: familiar return to scene A!
    assert mem.num_scenes == 2
    assert not bool(mem.is_familiar[0])
    assert bool(mem.is_familiar[1:4].all())
    assert not bool(mem.is_familiar[4])
    assert bool(mem.is_familiar[5:7].all())
    assert bool(mem.is_familiar[7:].all())
    # Surprise on padding cells must be identically 0.
    assert float(mem.surprise[:, ~valid_flat].abs().max()) == 0.0
    # Returning to familiar scene A at t=7 must have near-zero surprise.
    assert float(mem.surprise[7, valid_flat].max()) < 1e-4


def test_select_novelty_keyframes_captures_distinct_scenes_and_skips_blank() -> None:
    T, R, D = 16, 64, 16
    valid = torch.ones(R, dtype=torch.bool)
    # 4 distinct scenes at [1..3], [4..7], [8..11], [12..15], with frame 0 completely blank (0 sobel).
    basis = torch.eye(4, D)
    sk = torch.empty(T, D)
    for t in range(T):
        sk[t] = basis[t // 4]
    static_sobel = torch.ones(T, R)
    static_sobel[0] = 0.0  # blank fade-in
    static_sobel[2] = 5.0  # sharpest frame in scene 0

    kfs = select_novelty_keyframes(sk, static_sobel, valid, n_keyframes=4)
    assert len(kfs) == 4
    assert 2 in kfs  # anchored on sharpest non-blank frame, not blank frame 0
    assert {f // 4 for f in kfs} == {0, 1, 2, 3}  # hits all 4 scenes


# --------------------------------------------------------------------------------------
# 2. Hybrid Mem-Delta & Retroactive Zoom masks (budget exactness, valid-first, localization)
# --------------------------------------------------------------------------------------


def test_hybrid_mem_delta_mask_exact_budget_and_novelty_focus() -> None:
    T, R, D = 32, 64, 24
    g = torch.Generator().manual_seed(7)
    valid = torch.zeros(8, 8, dtype=torch.bool)
    valid[2:6, :] = True  # 32 valid cells per frame
    valid_flat = valid.flatten()

    z = torch.randn(1, R, D, generator=g).expand(T, R, D).clone()
    # Inject a brief needle event at t=19, region r=27 (valid row 3, col 3)
    z[19, 27] = -z[19, 27] * 3.0
    sobel = torch.zeros(T, R)
    sobel[19, 27] = 10.0
    static_sob = torch.ones(T, R)

    K = 128
    mask, info = build_hybrid_mem_delta_mask(z, sobel, static_sob, valid_flat, K, kf_frac=0.5)
    assert mask.shape == (T, R)
    assert int(mask.sum()) == K
    assert not bool(mask[:, ~valid_flat].any())  # strictly valid-only
    assert info["n_kf_regions"] == 64  # 2 intact keyframes x 32 valid cells
    assert bool(mask[19, 27])  # needle must be captured by foveal delta!


def test_retroactive_zoom_and_scout_keyframe_masks() -> None:
    T, R, D = 64, 64, 16
    valid = torch.zeros(8, 8, dtype=torch.bool)
    valid[2:6, :] = True  # 32 valid cells per frame
    valid_flat = valid.flatten()

    # Padding-free coarse scout [S=32, Hc=3, Wc=5] with a sharp query peak at slot 21 (frames 42-43), cell (1, 3)
    scout = torch.zeros(32, 3, 5)
    scout[21, 1, 3] = 10.0
    reg_scores = upsample_scout_attention_to_regions(scout, T, valid_mask=valid_flat, temporal_stride=2, content_only=True)
    assert reg_scores.shape == (T, R)
    # Invalid padding rows must stay strictly suppressed.
    assert float(reg_scores[:, ~valid_flat].max()) <= -1e5
    # Peak must map to frames 42..43 inside valid rows 2..5!
    peak_t = int(reg_scores.max(dim=1).values.argmax().item())
    assert peak_t in (42, 43)

    z = torch.ones(T, R, D)
    sobel = torch.zeros(T, R)
    static_sob = torch.ones(T, R)
    K = 256

    mask_bu50, info_bu50 = build_retroactive_zoom_mask(reg_scores, z, sobel, static_sob, valid_flat, K, bu_frac=0.5)
    assert int(mask_bu50.sum()) == K
    assert not bool(mask_bu50[:, ~valid_flat].any())
    assert info_bu50["k_bu"] == 128 and info_bu50["k_td"] == 128
    assert bool(mask_bu50[42].any() or mask_bu50[43].any())

    mask_td100, info_td100 = build_retroactive_zoom_mask(reg_scores, z, sobel, static_sob, valid_flat, K, bu_frac=0.0)
    assert int(mask_td100.sum()) == K
    assert info_td100["k_bu"] == 0 and info_td100["k_td"] == K
    assert bool(mask_td100[42].any() or mask_td100[43].any())

    mask_kf, info_kf = build_scout_keyframe_mask(reg_scores, valid_flat, K)
    assert int(mask_kf.sum()) == K
    assert not bool(mask_kf[:, ~valid_flat].any())
    assert any(f in (42, 43) for f in info_kf["kf_frames"])


def test_retroactive_zoom_sobel_b_policy_no_periph() -> None:
    T, R = 64, 64
    valid = torch.zeros(8, 8, dtype=torch.bool)
    valid[2:6, :] = True  # 32 valid cells per frame
    valid_flat = valid.flatten()

    scout = torch.zeros(32, 3, 5)
    scout[21, 1, 3] = 10.0  # maps to frames 42-43
    reg_scores = upsample_scout_attention_to_regions(scout, T, valid_mask=valid_flat, temporal_stride=2, content_only=True)

    sobel = torch.zeros(T, R)
    sobel[7, 20] = 15.0  # strong bottom-up motion event on a valid cell
    static_sob = torch.ones(T, R)
    K = 256

    mask, info = build_retroactive_zoom_mask(
        reg_scores, None, sobel, static_sob, valid_flat, K, bu_frac=0.5, bu_policy="sobel_b"
    )
    assert mask.shape == (T, R)
    assert int(mask.sum()) == K
    assert not bool(mask[:, ~valid_flat].any())  # strictly valid-only
    assert info["k_bu"] == 128 and info["k_td"] == 128
    assert info["bu_policy"] == "sobel_b"
    assert bool(mask[7, 20])  # sobel_b floor captures strong motion event
    assert bool(mask[42].any() or mask[43].any())  # TD zoom captures scout peak

    with pytest.raises(ValueError, match="bu_policy"):
        build_retroactive_zoom_mask(reg_scores, None, sobel, static_sob, valid_flat, K, bu_policy="invalid")
    with pytest.raises(ValueError, match="z_periph"):
        build_retroactive_zoom_mask(reg_scores, None, sobel, static_sob, valid_flat, K, bu_frac=0.5, bu_policy="hybrid")


def test_build_scout_kf_delta_mask() -> None:
    T, R = 64, 64
    valid = torch.zeros(8, 8, dtype=torch.bool)
    valid[2:6, :] = True  # 32 valid cells per frame
    valid_flat = valid.flatten()

    scout = torch.zeros(32, 3, 5)
    scout[21, 1, 3] = 10.0  # maps to frames 42-43
    reg_scores = upsample_scout_attention_to_regions(scout, T, valid_mask=valid_flat, temporal_stride=2, content_only=True)

    sobel = torch.zeros(T, R)
    sobel[7, 20] = 15.0  # valid cell (row 2, col 4) on another frame
    K = 256

    mask, info = build_scout_kf_delta_mask(reg_scores, sobel, valid_flat, K, kf_frac=0.5, grid_h=8, grid_w=8)
    assert mask.shape == (T, R)
    assert int(mask.sum()) == K
    assert not bool(mask[:, ~valid_flat].any())  # strictly valid cells
    assert info["n_kf_regions"] == 128  # 4 intact keyframes x 32 valid cells
    assert info["n_delta_regions"] == 128
    assert len(info["kf_frames"]) == 4
    assert any(f in (42, 43) for f in info["kf_frames"])  # intact keyframe hits scout peak
    assert all(bool(mask[f, valid_flat].all()) for f in info["kf_frames"])  # intact keyframes
    assert bool(mask[7, 20])  # delta hits Sobel spike on another frame
    assert info["total_unique_frames"] == int(mask.any(dim=1).sum().item())


def test_horizontal_neighbor_smooth_respects_valid_boundary() -> None:
    valid = torch.zeros(4, 4, dtype=torch.bool)
    valid[1:3, :] = True
    s = torch.zeros(1, 16)
    s[0, 5] = 1.0  # row 1, col 1
    out = horizontal_neighbor_smooth(s, valid.flatten(), 4, 4, alpha=0.2)
    assert out[0, 4] > 0 and out[0, 6] > 0  # left & right neighbours boosted
    assert float(out[0, ~valid.flatten()].abs().max()) == 0.0  # padding untouched


# --------------------------------------------------------------------------------------
# 3. CrossModalAttentionCollector (exact match to manual GQA + RoPE + causal attention)
# --------------------------------------------------------------------------------------


class _DummyQwenAttn(nn.Module):
    """Minimal mirror of Qwen3VLTextAttention (GQA + q_norm/k_norm + RoPE)."""

    def __init__(self, hidden: int = 32, n_q: int = 4, n_kv: int = 2) -> None:
        super().__init__()
        self.head_dim = hidden // n_q
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(hidden, n_q * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv * self.head_dim, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)

    def forward(self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor]):
        return hidden_states, None


def test_cross_modal_attention_collector_matches_exact_gqa_and_subtracts_sink() -> None:
    mod = _load_script("eval_long_video_foveation")
    torch.manual_seed(42)
    attn = _DummyQwenAttn(hidden=32, n_q=4, n_kv=2).eval()
    layer = SimpleNamespace(self_attn=attn)

    L = 12  # [0: bos, 1..6: 6 visual tokens, 7: vision_end(blind), 8..11: query + last]
    vis_pos = torch.arange(1, 7)
    blind_pos = 7
    query_pos = torch.arange(8, 12)
    hs = torch.randn(1, L, 32)
    angles = torch.randn(1, L, 8)
    pe = (angles.cos(), angles.sin())

    col = mod.CrossModalAttentionCollector([layer], [0], L, vis_pos, query_pos, blind_pos)
    with col:
        attn(hidden_states=hs, position_embeddings=pe)
        # Subsequent 1-token autoregressive step must be ignored!
        attn(hidden_states=hs[:, :1], position_embeddings=(pe[0][:, :1], pe[1][:, :1]))

    assert len(col.query_attns) == 1
    assert col.query_attns[0].shape == (4, 4, 6)
    assert col.blind_attns[0].shape == (4, 1, 6)

    # Verify exact match against independent dense attention calculation.
    q = attn.q_norm(attn.q_proj(hs).view(1, L, 4, 8)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hs).view(1, L, 2, 8)).transpose(1, 2)
    q = mod._apply_rope(q, *pe)
    k = mod._apply_rope(k, *pe).repeat_interleave(2, dim=1)
    full_logits = torch.matmul(q[0].float(), k[0].float().transpose(-1, -2)) * attn.scaling
    tri = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    full_probs = F.softmax(full_logits.masked_fill(tri.unsqueeze(0), -float("inf")), dim=-1)
    torch.testing.assert_close(col.query_attns[0], full_probs[:, query_pos][:, :, vis_pos], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(col.blind_attns[0], full_probs[:, [blind_pos]][:, :, vis_pos], atol=1e-5, rtol=1e-5)

    rel, diag = col.aggregate(sink_beta=0.5)
    assert rel.shape == (6,)
    assert 0.0 <= diag["attn_entropy_norm"] <= 1.0001
    assert diag["attn_layers_captured"] == 1


def test_contrastive_attention_suppresses_static_sink() -> None:
    # Token 0 is a huge sink attended equally by blind and query; token 3 is query-only.
    a_b = torch.tensor([[[[0.80, 0.04, 0.04, 0.04, 0.04, 0.04]]]])
    a_q = torch.tensor([[[[0.40, 0.02, 0.02, 0.50, 0.03, 0.03]]]])
    rel, _ = extract_contrastive_visual_attention(a_q, a_b, sink_beta=0.6)
    assert int(rel.argmax().item()) == 3  # query target beats sink after subtraction!


# --------------------------------------------------------------------------------------
# 4. End-to-end CPU dry-run of eval_long_video_foveation.py (MCQ + Direct + Resume)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("direct", [False, True])
def test_eval_long_video_foveation_cpu_dry_run_and_resume(tmp_path: Path, direct: bool) -> None:
    mod = _load_script("eval_long_video_foveation")
    out_dir = tmp_path / ("direct" if direct else "mcq")
    argv = [
        "--dry-run-stub",
        "--out-dir", str(out_dir),
        "--max-examples", "2",
        "--num-frames", "16",
        "--k-regions", "64",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--scout-tpf", "8",
        "--n-boot", "20",
    ]
    if direct:
        argv.append("--direct-recognition")
    mod.main(argv)

    rec_path = out_dir / "long_video_records.jsonl"
    sum_path = out_dir / "long_video_summary.json"
    md_path = out_dir / "long_video_summary.md"
    assert rec_path.exists() and sum_path.exists() and md_path.exists()

    recs = [json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(recs) == 2 * len(mod.DEFAULT_ARMS)
    assert "scout_zoom_sobel_bu50_t64" in mod.DEFAULT_ARMS
    assert "scout_zoom_sobel_bu50_t64" in mod.SCOUT_ARMS
    assert "scout_zoom_sobel_bu50_t64" not in mod.PERIPH_ARMS
    sobel_recs = [r for r in recs if r["arm"] == "scout_zoom_sobel_bu50_t64"]
    assert sobel_recs and all(r["periph_ms"] == 0.0 and r["bu_policy"] == "sobel_b" for r in sobel_recs)
    assert "scout_kf_bu50_t64" in mod.DEFAULT_ARMS
    assert "scout_kf_bu50_t64" in mod.SCOUT_ARMS
    assert "scout_kf_bu50_t64" not in mod.PERIPH_ARMS
    kf_bu_recs = [r for r in recs if r["arm"] == "scout_kf_bu50_t64"]
    assert kf_bu_recs and all(r["periph_ms"] == 0.0 for r in kf_bu_recs)
    # Resume must write zero duplicate rows.
    mod.main(argv + ["--resume"])
    recs2 = [json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(recs2) == len(recs)


# --------------------------------------------------------------------------------------
# 5. Audit fixes verification (build_p2_feature_cache + eval_p2_downstream)
# --------------------------------------------------------------------------------------


def test_audit_fix_eval_p2_downstream_passes_fixed_mrope_on_direct(tmp_path: Path) -> None:
    mod = _load_script("eval_p2_downstream")
    out_dir = tmp_path / "p2f_direct"
    mod.main([
        "--dry-run-stub",
        "--direct-recognition",
        "--out-dir", str(out_dir),
        "--max-examples", "2",
        "--num-frames", "8",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--arms", "dense_full_4096,raw_sparse_1024,m_1b_full_4096",
        "--n-boot", "20",
    ])
    recs = [json.loads(line) for line in (out_dir / "downstream_records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_recs = [r for r in recs if r["arm"] == "raw_sparse_1024"]
    assert raw_recs and raw_recs[0].get("fixed_grid_thw") == [8, 16, 16]
    m_recs = [r for r in recs if r["arm"] == "m_1b_full_4096"]
    assert m_recs and "feat_cos_1b_unobs" in m_recs[0] and "feat_cos_1b_unobs_incl_pad" in m_recs[0]
