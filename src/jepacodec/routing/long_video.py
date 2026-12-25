"""Long-horizon (T=64-128) peripheral-memory foveated routing and retroactive zoom.

Designed to stay at a strict visual-token budget (e.g. ``K=256`` macro-regions = 1,024 genuine
high-res Qwen3-VL tokens) without dense feature-canvas reconstruction:

1. :func:`valid_masked_scene_memory`: two-stage scene-conditioned nonparametric memory on
   peripheral latents ``z_periph [T, R, D]`` where global scene keys and 3x3 local motion-
   compensated comparisons strictly exclude letterbox padding (``~valid_mask``).
2. :func:`select_novelty_keyframes`: greedy k-center (Farthest-Point Sampling) over valid-masked
   scene embeddings, anchored on the sharpest non-blank frame, to pick spatially intact diverse
   keyframes across long clips.
3. :func:`build_hybrid_mem_delta_mask`: query-agnostic **Hybrid Keyframe + Foveal Delta** mask:
   allocates ``kf_frac`` of the region budget to intact novelty keyframes (preserving multi-word
   OCR layout) and the rest to memory-gated Sobel + vs-keyframe peripheral deltas (with mild
   horizontal strip coherence).
4. :func:`upsample_scout_attention_to_regions` & :func:`build_retroactive_zoom_mask`: **Two-Pass
   Breadcrumb + Lazy Retroactive Zoom** combining a guaranteed bottom-up archival floor
   (``bu_frac``) with top-down query-conditioned coarse-scout attention zoom (``1 - bu_frac``),
   plus :func:`build_scout_keyframe_mask` for whole-frame vs localized crop zoom ablations.

All functions are pure PyTorch, deterministic, and guarantee exact region count ``k_total`` with
valid cells strictly prioritised over padding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from jepacodec.routing.mask_policies import mask_sobel_b, robust_sobel_outlier

__all__ = [
    "SceneMemorySignals",
    "build_adaptive_strip_zoom_mask",
    "build_hybrid_mem_delta_mask",
    "build_retroactive_zoom_mask",
    "build_scout_keyframe_mask",
    "build_scout_kf_delta_mask",
    "build_unified_scout_kf_mask",
    "extract_contrastive_visual_attention",
    "horizontal_neighbor_smooth",
    "select_novelty_keyframes",
    "upsample_scout_attention_to_regions",
    "valid_masked_scene_memory",
]


@dataclass
class SceneMemorySignals:
    """Outputs of :func:`valid_masked_scene_memory` over one clip."""

    scene_keys: Tensor  # [T, D] L2-normalised valid-masked frame descriptors
    appearance_novelty: Tensor  # [T] frame-level novelty in [0, 2]
    scene_change: Tensor  # [T, R] local motion-compensated change against matched scene
    surprise: Tensor  # [T, R] combined memory surprise (familiar -> scene_change, novel -> appearance_novelty)
    is_familiar: Tensor  # [T] bool
    best_sim: Tensor  # [T] cosine to matched stored scene
    num_scenes: int


def _normalize_valid_mask(valid_mask: Tensor | None, T: int, R: int, device: torch.device) -> Tensor:
    """Return ``[T, R]`` bool valid mask (falls back to all-True when None or empty)."""
    if valid_mask is None:
        return torch.ones(T, R, dtype=torch.bool, device=device)
    v = valid_mask.to(device=device).bool()
    if v.numel() == R:
        v = v.reshape(1, R).expand(T, R).clone()
    elif v.shape == (T, R):
        v = v.clone()
    else:
        raise ValueError(f"valid_mask must have R={R} or [T={T}, R={R}] elements, got {tuple(valid_mask.shape)}")
    empty = ~v.any(dim=-1)
    if bool(empty.any()):
        v[empty] = True
    return v


def _local_max_sim_masked(
    q: Tensor, grid: Tensor, valid_r: Tensor, grid_h: int, grid_w: int, radius: int
) -> Tensor:
    """Motion-compensated local max cosine ``[R]`` excluding invalid padding neighbours."""
    R, D = q.shape
    if radius <= 0:
        return (q * grid).sum(dim=-1)
    g = grid.transpose(0, 1).reshape(1, D, grid_h, grid_w)
    vm = valid_r.float().reshape(1, 1, grid_h, grid_w)
    # Zero-pad both grid and valid mask (so out-of-bounds neighbours are marked invalid).
    g = F.pad(g, (radius, radius, radius, radius), mode="constant", value=0.0)
    vm = F.pad(vm, (radius, radius, radius, radius), mode="constant", value=0.0)
    k = 2 * radius + 1
    nb = F.unfold(g, kernel_size=k).view(D, k * k, R)  # [D, k^2, R]
    nb_ok = F.unfold(vm, kernel_size=k).view(k * k, R) > 0.5  # [k^2, R]
    sims = torch.einsum("rd,dkr->rk", q, nb)  # [R, k^2]
    # Keep identity slot eligible even if a cell is invalid, so max never sees all -inf.
    center = (k * k) // 2
    ok = nb_ok.transpose(0, 1).clone()  # [R, k^2]
    ok[:, center] = True
    sims = sims.masked_fill(~ok, -float("inf"))
    return sims.max(dim=-1).values


@torch.no_grad()
def valid_masked_scene_memory(
    z_periph: Tensor,
    valid_mask: Tensor | None = None,
    *,
    grid_h: int = 8,
    grid_w: int = 8,
    bank_size: int = 128,
    match_threshold: float = 0.85,
    search_radius: int = 1,
    ema_decay: float = 0.95,
    refresh_change_threshold: float = 0.15,
) -> SceneMemorySignals:
    """Two-stage scene-conditioned nonparametric memory strictly masked to ``valid_mask``.

    Letterbox padding cells are excluded from both the global scene key mean and the local
    motion-compensated neighbourhood comparison so black bars never inflate scene similarity.
    """
    if z_periph.dim() != 3:
        raise ValueError(f"z_periph must be [T, R, D], got {tuple(z_periph.shape)}")
    T, R, D = z_periph.shape
    if R != grid_h * grid_w:
        raise ValueError(f"R={R} != grid {grid_h}x{grid_w}")
    dev = z_periph.device
    valid = _normalize_valid_mask(valid_mask, T, R, dev)
    q_all = F.normalize(z_periph.float(), dim=-1, eps=1e-6)  # [T, R, D]

    v_f = valid.float().unsqueeze(-1)  # [T, R, 1]
    scene_keys = F.normalize((q_all * v_f).sum(dim=1) / v_f.sum(dim=1).clamp_min(1.0), dim=-1, eps=1e-6)

    keys_bank = torch.zeros(bank_size, D, device=dev, dtype=torch.float32)
    grids_bank = torch.zeros(bank_size, R, D, device=dev, dtype=torch.float32)
    filled_mask = torch.zeros(bank_size, device=dev, dtype=torch.bool)
    ptr_t = torch.zeros((), device=dev, dtype=torch.long)

    app_nov = torch.empty(T, device=dev, dtype=torch.float32)
    best_sim_out = torch.empty(T, device=dev, dtype=torch.float32)
    is_fam = torch.zeros(T, device=dev, dtype=torch.bool)
    scene_chg = torch.empty(T, R, device=dev, dtype=torch.float32)
    surprise = torch.empty(T, R, device=dev, dtype=torch.float32)

    if T > 0:
        keys_bank[0] = scene_keys[0]
        grids_bank[0] = q_all[0]
        filled_mask[0] = True
        app_nov[0] = 1.0
        best_sim_out[0] = 0.0
        is_fam[0] = False
        scene_chg[0] = valid[0].float()
        surprise[0] = valid[0].float()
        ptr_t = torch.tensor(1 % bank_size, device=dev, dtype=torch.long)

    for t in range(1, T):
        qt = q_all[t]
        sk = scene_keys[t]
        vt = valid[t]
        sims = (keys_bank @ sk).masked_fill(~filled_mask, -float("inf"))  # [bank_size]
        bsim, bidx_t = sims.max(dim=0)
        fam_t = bsim.double() >= match_threshold
        nov = (1.0 - bsim).clamp(0.0, 2.0)
        old_grid = grids_bank[bidx_t]
        lmax = _local_max_sim_masked(qt, old_grid, vt, grid_h, grid_w, search_radius)
        chg = (1.0 - lmax).clamp(0.0, 2.0)

        app_nov[t] = nov
        best_sim_out[t] = bsim
        is_fam[t] = fam_t
        scene_chg[t] = torch.where(vt, chg, torch.zeros_like(chg))
        sur = torch.where(fam_t, chg, nov.expand(R))
        surprise[t] = torch.where(vt, sur, torch.zeros_like(sur))

        low = (chg < refresh_change_threshold) & vt
        blended = F.normalize(ema_decay * old_grid + (1.0 - ema_decay) * qt, dim=-1, eps=1e-6)
        blended_grid = torch.where(low.unsqueeze(-1), blended, old_grid)
        blended_key = F.normalize(ema_decay * keys_bank[bidx_t] + (1.0 - ema_decay) * sk, dim=-1, eps=1e-6)

        write_idx = torch.where(fam_t, bidx_t, ptr_t)
        keys_bank[write_idx] = torch.where(fam_t, blended_key, sk)
        grids_bank[write_idx] = torch.where(fam_t, blended_grid, qt)
        filled_mask[write_idx] = True
        ptr_t = torch.where(fam_t, ptr_t, (ptr_t + 1) % bank_size)

    num_scenes = int(filled_mask.sum().item())

    return SceneMemorySignals(
        scene_keys=scene_keys,
        appearance_novelty=app_nov,
        scene_change=scene_chg,
        surprise=surprise,
        is_familiar=is_fam,
        best_sim=best_sim_out,
        num_scenes=num_scenes,
    )


@torch.no_grad()
def select_novelty_keyframes(
    scene_keys: Tensor,
    static_sobel: Tensor | None,
    valid_mask: Tensor | None,
    n_keyframes: int,
    *,
    appearance_novelty: Tensor | None = None,
    temporal_spread_tie: float = 0.02,
    min_frame_gap: int | None = None,
) -> list[int]:
    """Greedy k-center (Farthest-Point Sampling) over ``scene_keys [T, D]``.

    Anchors on the frame with the highest valid-mean ``static_sobel`` (avoids dark/blank fades)
    and iteratively picks the frame furthest in cosine distance from all already-selected
    keyframes, enforcing ``min_frame_gap`` (relaxed if needed) so keyframes do not bunch on
    adjacent transition frames.
    """
    T = int(scene_keys.shape[0])
    n = max(0, min(int(n_keyframes), T))
    if n == 0:
        return []
    if n == T:
        return list(range(T))

    dev = scene_keys.device
    sk = F.normalize(scene_keys.float(), dim=-1, eps=1e-6)
    sim_mat = (sk @ sk.T).clamp(-1.0, 1.0)
    dist_mat = (1.0 - sim_mat).clamp_min(0.0)  # [T, T]

    # Anchor frame: sharpest valid visual content (avoids blank fade-in at t=0).
    if static_sobel is not None and static_sobel.dim() == 2 and static_sobel.shape[0] == T:
        R = int(static_sobel.shape[1])
        vm = _normalize_valid_mask(valid_mask, T, R, dev)
        vf = vm.float()
        sharp = (static_sobel.to(dev).float() * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
        if float(sharp.max() - sharp.min()) > 1e-6:
            first = int(sharp.argmax().item())
        else:
            first = 0
    else:
        first = 0

    chosen = [first]
    chosen_mask = torch.zeros(T, dtype=torch.bool, device=dev)
    chosen_mask[first] = True
    min_dist = dist_mat[first].clone()

    t_idx = torch.arange(T, device=dev, dtype=torch.long)
    gap = int(min_frame_gap) if min_frame_gap is not None else max(1, T // (2 * max(1, n)))
    nov_bonus = (
        appearance_novelty.to(dev).float().clamp(0.0, 2.0) * 0.01
        if appearance_novelty is not None
        else torch.zeros(T, device=dev, dtype=torch.float32)
    )

    for _ in range(1, n):
        chosen_t_idx = torch.tensor(chosen, device=dev, dtype=torch.long)
        min_frame_dist = (t_idx[:, None] - chosen_t_idx[None, :]).abs().min(dim=1).values
        min_tdist = min_frame_dist.float() / max(1, T - 1)
        score = min_dist + temporal_spread_tie * min_tdist + nov_bonus
        elig = (~chosen_mask) & (min_frame_dist >= gap)
        if not bool(elig.any()):
            elig = ~chosen_mask
        score = score.masked_fill(~elig, -1e9)
        nxt = int(score.argmax().item())
        chosen.append(nxt)
        chosen_mask[nxt] = True
        min_dist = torch.minimum(min_dist, dist_mat[nxt])

    return sorted(chosen)


def horizontal_neighbor_smooth(
    scores: Tensor, valid_mask: Tensor | None, grid_h: int, grid_w: int, alpha: float = 0.15
) -> Tensor:
    """Mild 1D horizontal smoothing within valid cells so multi-word OCR strips stay intact."""
    if alpha <= 0.0 or grid_w <= 1:
        return scores
    T, R = scores.shape
    dev = scores.device
    vm = _normalize_valid_mask(valid_mask, T, R, dev).view(T, grid_h, grid_w).float()
    s = scores.float().view(T, grid_h, grid_w) * vm
    left = F.pad(s[:, :, :-1], (1, 0))
    right = F.pad(s[:, :, 1:], (0, 1))
    w_left = F.pad(vm[:, :, :-1], (1, 0)) * alpha
    w_right = F.pad(vm[:, :, 1:], (0, 1)) * alpha
    w_self = vm * (1.0 - 2.0 * alpha)
    denom = (w_self + w_left + w_right).clamp_min(1e-6)
    smoothed = (w_self * s + w_left * left + w_right * right) / denom
    out = torch.where(vm > 0.5, smoothed, scores.float().view(T, grid_h, grid_w))
    return out.view(T, R).to(scores.dtype)


def _norm_valid_signal(scores: Tensor, valid: Tensor) -> Tensor:
    """Tie-aware normalisation of ``scores [T, R]`` over ``valid [T, R]`` into ``[0, 1]``.

    Combines exact average-tie percentile rank (50%) and robust quantile-scaled magnitude
    ``(x - p05) / (p99 - p05)`` (50%). Equal values ALWAYS receive identical scores (zero
    early-frame bias on sparse or constant signals); invalid cells receive ``-1.0``.
    """
    dev = scores.device
    out = torch.full(scores.shape, -1.0, dtype=torch.float32, device=dev)
    idx = torch.nonzero(valid.reshape(-1), as_tuple=False).flatten()
    m = int(idx.numel())
    if m == 0:
        return out
    vals = torch.nan_to_num(scores.reshape(-1)[idx].double(), nan=0.0)
    vmin, vmax = vals.min(), vals.max()
    if float((vmax - vmin).item()) <= 1e-12:
        out.reshape(-1)[idx] = 0.0
        return out
    # Exact average-tie rank via left/right searchsorted on sorted values (fully vectorised).
    sv, _ = torch.sort(vals)
    lo = torch.searchsorted(sv, vals, side="left").double()
    hi = (torch.searchsorted(sv, vals, side="right") - 1).double()
    avg_rank = 0.5 * (lo + hi) / max(1.0, float(m - 1))
    q_lo, q_hi = torch.quantile(sv, torch.tensor([0.05, 0.99], device=dev, dtype=torch.float64))
    span = float((q_hi - q_lo).item())
    if span <= 1e-12:
        span = float((vmax - vmin).item())
        q_lo = vmin
    mag = ((vals - q_lo) / max(span, 1e-12)).clamp(0.0, 1.0)
    out.reshape(-1)[idx] = (0.5 * avg_rank + 0.5 * mag).float()
    return out


def _select_exact_topk(scores: Tensor, valid: Tensor, already: Tensor, k_need: int) -> Tensor:
    """Pick exact ``k_need`` cells not in ``already``, prioritising ``valid`` cells first."""
    T, R = scores.shape
    dev = scores.device
    if k_need <= 0:
        return torch.zeros(T, R, dtype=torch.bool, device=dev)
    flat_s = torch.nan_to_num(scores.double().reshape(-1), nan=-1e6)
    # Deterministic earliest-index tie break inside each priority bucket.
    idx_bias = torch.arange(T * R, device=dev, dtype=torch.float64) * (-1e-12)
    elig_valid = (valid & ~already).reshape(-1)
    elig_pad = (~valid & ~already).reshape(-1)

    picked = torch.zeros(T * R, dtype=torch.bool, device=dev)
    rem = int(k_need)
    for bucket in (elig_valid, elig_pad):
        if rem <= 0:
            break
        n_avail = int(bucket.sum().item())
        if n_avail == 0:
            continue
        take = min(rem, n_avail)
        cand_idx = torch.nonzero(bucket, as_tuple=False).flatten()
        cand_scores = flat_s[cand_idx] + idx_bias[cand_idx]
        top_local = torch.topk(cand_scores, k=take, largest=True, sorted=False).indices
        picked[cand_idx[top_local]] = True
        rem -= take
    return picked.view(T, R)


@torch.no_grad()
def build_hybrid_mem_delta_mask(
    z_periph: Tensor,
    sobel_energy: Tensor,
    static_sobel: Tensor | None,
    valid_mask: Tensor | None,
    k_total: int,
    *,
    grid_h: int = 8,
    grid_w: int = 8,
    kf_frac: float = 0.5,
    horiz_smooth: float = 0.15,
    weights: tuple[float, float, float] = (0.45, 0.30, 0.25),
    match_threshold: float = 0.85,
) -> tuple[Tensor, dict[str, Any]]:
    """Query-agnostic Hybrid Peripheral-Memory Keyframe + Foveal Delta mask.

    Allocates ~``kf_frac`` of ``k_total`` to intact max-diversity keyframes (all valid cells of
    each selected keyframe) and the remaining budget to non-keyframe cells ranked by
    ``w_sobel * rank(sobel_outlier) + w_kf * rank(dist_to_nearest_kf) + w_mem * rank(mem_surprise)``.
    """
    T, R, _ = z_periph.shape
    if R != grid_h * grid_w:
        raise ValueError(f"R={R} != grid {grid_h}x{grid_w}")
    k_total = int(k_total)
    if not 1 <= k_total <= T * R:
        raise ValueError(f"k_total must be in [1, {T * R}], got {k_total}")
    dev = z_periph.device
    valid = _normalize_valid_mask(valid_mask, T, R, dev)
    v_per_frame = int(valid[0].sum().item())

    mem = valid_masked_scene_memory(
        z_periph, valid, grid_h=grid_h, grid_w=grid_w, match_threshold=match_threshold
    )

    k_kf_target = round(float(kf_frac) * k_total)
    n_kf = min(T, k_kf_target // max(1, v_per_frame)) if kf_frac > 0 and v_per_frame > 0 else 0
    if kf_frac > 0 and n_kf == 0 and k_total >= v_per_frame > 0:
        n_kf = 1

    kf_frames = select_novelty_keyframes(
        mem.scene_keys, static_sobel, valid, n_kf, appearance_novelty=mem.appearance_novelty
    )
    mask = torch.zeros(T, R, dtype=torch.bool, device=dev)
    for kf in kf_frames:
        mask[kf] = valid[kf]
    n_kf_regions = int(mask.sum().item())
    if n_kf_regions > k_total:  # edge case when per-frame valid count varies
        mask = _select_exact_topk(
            (static_sobel.to(dev) if static_sobel is not None else sobel_energy.to(dev)).float(),
            valid & mask,
            torch.zeros_like(mask),
            k_total,
        )
        n_kf_regions = int(mask.sum().item())

    k_delta = k_total - n_kf_regions
    if k_delta > 0:
        q_all = F.normalize(z_periph.float(), dim=-1, eps=1e-6)
        if kf_frames:
            kf_q = q_all[torch.tensor(kf_frames, device=dev, dtype=torch.long)]  # [N_kf, R, D]
            # Per-region min cosine distance to ANY already-selected keyframe at the same location.
            sims_kf = torch.einsum("trd,krd->trk", q_all, kf_q).clamp(-1.0, 1.0)
            dist_to_kf = (1.0 - sims_kf.max(dim=-1).values).clamp_min(0.0)
        else:
            dist_to_kf = mem.surprise.clone()

        sob = sobel_energy.to(dev).float()
        sob_out = robust_sobel_outlier(sob, valid)
        if static_sobel is not None and float(sob_out[valid].max().item()) <= 1e-6:
            # Static video fallback: use static edge energy so text still gets prioritised.
            sob_out = static_sobel.to(dev).double()

        r_sob = _norm_valid_signal(sob_out, valid)
        r_kf = _norm_valid_signal(dist_to_kf, valid)
        r_mem = _norm_valid_signal(mem.surprise, valid)
        w_s, w_k, w_m = weights
        delta_score = w_s * r_sob + w_k * r_kf + w_m * r_mem
        if horiz_smooth > 0:
            delta_score = horizontal_neighbor_smooth(delta_score, valid, grid_h, grid_w, alpha=horiz_smooth)
        delta_mask = _select_exact_topk(delta_score, valid, mask, k_delta)
        mask = mask | delta_mask

    assert int(mask.sum().item()) == k_total, f"expected {k_total}, got {int(mask.sum().item())}"
    info = {
        "kf_frames": kf_frames,
        "n_kf_regions": n_kf_regions,
        "n_delta_regions": k_total - n_kf_regions,
        "num_scenes": mem.num_scenes,
        "unique_frames": int(mask.any(dim=1).sum().item()),
    }
    return mask, info


def upsample_scout_attention_to_regions(
    scout_scores: Tensor,
    T: int,
    *,
    grid_h: int = 8,
    grid_w: int = 8,
    valid_mask: Tensor | None = None,
    temporal_stride: int = 2,
    content_only: bool = False,
) -> Tensor:
    """Upsample coarse scout attention ``[S, Hc, Wc]`` to native macro-regions ``[T, grid_h * grid_w]``.

    When ``content_only=True`` (padding-free rectangular coarse scout) and ``valid_mask`` is
    provided, ``scout_scores`` is interpolated strictly onto the valid content bounding box of
    the letterboxed ``grid_h x grid_w`` grid so spatial alignment matches the native frames.
    """
    if scout_scores.dim() != 3:
        raise ValueError(f"scout_scores must be [S, Hc, Wc], got {tuple(scout_scores.shape)}")
    S = int(scout_scores.shape[0])
    dev = scout_scores.device
    v_full = _normalize_valid_mask(valid_mask, T, grid_h * grid_w, dev) if valid_mask is not None else None
    if content_only and v_full is not None:
        v2d = v_full[0].view(grid_h, grid_w)
        ys = torch.nonzero(v2d.any(dim=1), as_tuple=False).flatten()
        xs = torch.nonzero(v2d.any(dim=0), as_tuple=False).flatten()
        y0, y1 = int(ys[0].item()), int(ys[-1].item()) + 1
        x0, x1 = int(xs[0].item()), int(xs[-1].item()) + 1
        sp = torch.full((S, grid_h, grid_w), -1e6, device=dev, dtype=torch.float32)
        sp[:, y0:y1, x0:x1] = F.interpolate(
            scout_scores.float().unsqueeze(1), size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False
        ).squeeze(1)
    else:
        sp = F.interpolate(
            scout_scores.float().unsqueeze(1), size=(grid_h, grid_w), mode="bilinear", align_corners=False
        ).squeeze(1)
    # Temporal expansion along stride (native video pairs frames [2s, 2s+1])
    if temporal_stride > 1:
        reg = sp.repeat_interleave(int(temporal_stride), dim=0)
        if reg.shape[0] < T:
            reg = torch.cat([reg, reg[-1:].expand(T - reg.shape[0], -1, -1)], dim=0)
        reg = reg[:T]
    elif S != T:
        reg = F.interpolate(sp.permute(1, 2, 0).unsqueeze(0), size=T, mode="linear", align_corners=False)
        reg = reg[0].permute(2, 0, 1)
    else:
        reg = sp
    reg = reg.reshape(T, grid_h * grid_w)
    if v_full is not None:
        reg = torch.where(v_full, reg, torch.full_like(reg, -1e6))
    return reg


@torch.no_grad()
def build_retroactive_zoom_mask(
    scout_region_scores: Tensor,
    z_periph: Tensor | None,
    sobel_energy: Tensor,
    static_sobel: Tensor | None,
    valid_mask: Tensor | None,
    k_total: int,
    *,
    bu_frac: float = 0.5,
    bu_policy: str = "hybrid",
    grid_h: int = 8,
    grid_w: int = 8,
    kf_frac_bu: float = 0.5,
    detail_tie_weight: float = 0.20,
    horiz_smooth: float = 0.20,
    match_threshold: float = 0.85,
) -> tuple[Tensor, dict[str, Any]]:
    """Two-Pass Bottom-Up Archival Floor + Query-Driven Retroactive ``zoom(t, r)`` mask.

    * ``bu_frac > 0``: reserves ``k_bu = round(bu_frac * k_total)`` regions via a query-agnostic
      bottom-up archival floor selected by ``bu_policy``:
        - ``"hybrid"`` (default): :func:`build_hybrid_mem_delta_mask` using ``z_periph``.
        - ``"sobel_b"``: DINOv2-free :func:`mask_sobel_b` using ``sobel_energy`` only
          (``z_periph`` may be ``None``).
    * Remaining ``k_td = k_total - k_bu`` regions: selected by fusing the upsampled coarse-scout
      cross-modal attention ``scout_region_scores [T, R]`` with local high-frequency detail
      (``static_sobel + sobel_energy``, breaking 2x2 coarse-block ties toward crisp text/edges)
      and mild horizontal strip smoothing so zoomed words remain readable.
    """
    if bu_policy not in ("hybrid", "sobel_b"):
        raise ValueError(f"bu_policy must be 'hybrid' or 'sobel_b', got {bu_policy!r}")
    T, R = scout_region_scores.shape
    if R != grid_h * grid_w:
        raise ValueError(f"R={R} != grid {grid_h}x{grid_w}")
    k_total = int(k_total)
    if not 1 <= k_total <= T * R:
        raise ValueError(f"k_total must be in [1, {T * R}], got {k_total}")
    dev = scout_region_scores.device
    valid = _normalize_valid_mask(valid_mask, T, R, dev)

    k_bu = max(0, min(k_total, round(float(bu_frac) * k_total)))
    k_td = k_total - k_bu

    bu_mask = torch.zeros(T, R, dtype=torch.bool, device=dev)
    bu_info: dict[str, Any] = {"kf_frames": [], "n_kf_regions": 0, "n_delta_regions": 0, "num_scenes": 0}
    if k_bu > 0:
        if bu_policy == "sobel_b":
            bu_mask = mask_sobel_b(sobel_energy.to(dev), k_bu, valid_mask=valid)
        else:
            if z_periph is None:
                raise ValueError("z_periph must not be None when bu_policy='hybrid' and k_bu > 0")
            bu_mask, bu_info = build_hybrid_mem_delta_mask(
                z_periph,
                sobel_energy,
                static_sobel,
                valid,
                k_bu,
                grid_h=grid_h,
                grid_w=grid_w,
                kf_frac=kf_frac_bu,
                match_threshold=match_threshold,
            )

    r_scout = _norm_valid_signal(scout_region_scores.to(dev).float(), valid)
    detail = sobel_energy.to(dev).float()
    if static_sobel is not None:
        detail = detail + static_sobel.to(dev).float()
    r_detail = _norm_valid_signal(detail, valid)
    td_score = (1.0 - detail_tie_weight) * r_scout + detail_tie_weight * r_detail
    if horiz_smooth > 0:
        td_score = horizontal_neighbor_smooth(td_score, valid, grid_h, grid_w, alpha=horiz_smooth)

    # Diagnostic: overlap of unconstrained top-k_td with BU floor before deduplication.
    td_unconstrained = _select_exact_topk(td_score, valid, torch.zeros_like(bu_mask), max(1, k_td)) if k_td > 0 else None
    overlap = float((td_unconstrained & bu_mask).sum().item()) / max(1, k_td) if td_unconstrained is not None else 0.0

    td_mask = _select_exact_topk(td_score, valid, bu_mask, k_td) if k_td > 0 else torch.zeros_like(bu_mask)
    mask = bu_mask | td_mask
    assert int(mask.sum().item()) == k_total, f"expected {k_total}, got {int(mask.sum().item())}"

    td_frames = torch.nonzero(td_mask.any(dim=1), as_tuple=False).flatten().tolist()
    info = {
        "k_bu": k_bu,
        "k_td": k_td,
        "bu_policy": bu_policy,
        "bu_kf_frames": bu_info["kf_frames"],
        "bu_td_overlap": overlap,
        "zoom_unique_frames": len(td_frames),
        "total_unique_frames": int(mask.any(dim=1).sum().item()),
        "top_zoom_frames": td_frames[:16],
    }
    return mask, info


@torch.no_grad()
def build_scout_keyframe_mask(
    scout_region_scores: Tensor,
    valid_mask: Tensor | None,
    k_total: int,
    *,
    grid_h: int = 8,
    grid_w: int = 8,
    min_frame_gap: int = 4,
) -> tuple[Tensor, dict[str, Any]]:
    """Whole-frame zoom ablation ``zoom(t)``: select entire intact frames ranked by scout attention.

    Uses non-maximum suppression with ``min_frame_gap`` so frame-level zoom doesn't waste two
    intact keyframes on adjacent frames of the same temporal pair; any leftover regions (< V)
    are filled from the highest-scoring remaining valid cells.
    """
    T, R = scout_region_scores.shape
    if R != grid_h * grid_w:
        raise ValueError(f"R={R} != grid {grid_h}x{grid_w}")
    k_total = int(k_total)
    dev = scout_region_scores.device
    valid = _normalize_valid_mask(valid_mask, T, R, dev)
    valid_cpu = valid.detach().cpu()
    sc_cpu = scout_region_scores.detach().cpu().float()
    v_per_frame = int(valid_cpu[0].sum().item())
    n_kf = min(T, k_total // max(1, v_per_frame)) if v_per_frame > 0 else 0

    # Frame score = top-25% mean of valid cells in frame (focused on local evidence, not background avg).
    frame_scores = torch.empty(T, dtype=torch.float32)
    for t in range(T):
        vals = sc_cpu[t][valid_cpu[t]]
        k_top = max(1, vals.numel() // 4)
        frame_scores[t] = vals.topk(k_top).values.mean()

    order = torch.argsort(frame_scores, descending=True, stable=True).tolist()
    chosen: list[int] = []
    # First pass with min_frame_gap NMS; relax if not enough frames remain.
    for gap in (min_frame_gap, 1, 0):
        for t in order:
            if len(chosen) >= n_kf:
                break
            if t in chosen:
                continue
            if all(abs(t - c) >= gap for c in chosen):
                chosen.append(t)
        if len(chosen) >= n_kf:
            break
    chosen.sort()

    mask_cpu = torch.zeros(T, R, dtype=torch.bool)
    valid_counts = valid_cpu.sum(dim=1).tolist()
    n_kf_regions = 0
    for t in chosen:
        if n_kf_regions + valid_counts[t] <= k_total:
            mask_cpu[t] = valid_cpu[t]
            n_kf_regions += valid_counts[t]
    rem = k_total - n_kf_regions
    if rem > 0:
        mask_cpu = mask_cpu | _select_exact_topk(sc_cpu, valid_cpu, mask_cpu, rem)
    assert int(mask_cpu.sum().item()) == k_total
    unique_frames = int(mask_cpu.any(dim=1).sum().item())
    return mask_cpu.to(dev), {"kf_frames": chosen, "n_kf_regions": n_kf_regions, "unique_frames": unique_frames}


@torch.no_grad()
def build_scout_kf_delta_mask(
    scout_region_scores: Tensor,
    sobel_energy: Tensor,
    valid_mask: Tensor | None,
    k_total: int,
    *,
    kf_frac: float = 0.5,
    grid_h: int = 8,
    grid_w: int = 8,
    min_frame_gap: int = 4,
) -> tuple[Tensor, dict[str, Any]]:
    """Unified DINOv2-free arm: intact Pass-1 scout keyframes + ``mask_sobel_b`` foveal deltas.

    Allocates ``k_kf = round(kf_frac * k_total)`` regions to complete intact frames chosen by
    :func:`build_scout_keyframe_mask` (zero leftover partial cells from keyframe selection) and
    fills the remaining ``k_total - n_kf_regions`` regions from non-keyframe cells ranked by
    ``sobel_energy`` (valid cells strictly prioritised over padding).
    """
    T, R = scout_region_scores.shape
    if R != grid_h * grid_w:
        raise ValueError(f"R={R} != grid {grid_h}x{grid_w}")
    k_total = int(k_total)
    if not 1 <= k_total <= T * R:
        raise ValueError(f"k_total must be in [1, {T * R}], got {k_total}")
    dev = scout_region_scores.device
    valid = _normalize_valid_mask(valid_mask, T, R, dev)

    k_kf = max(0, min(k_total, round(float(kf_frac) * k_total)))
    _, kf_info = build_scout_keyframe_mask(
        scout_region_scores, valid, k_kf, grid_h=grid_h, grid_w=grid_w, min_frame_gap=min_frame_gap
    )
    chosen: list[int] = list(kf_info["kf_frames"])

    kf_mask = torch.zeros(T, R, dtype=torch.bool, device=dev)
    kept: list[int] = []
    for t in chosen:
        if int(kf_mask.sum().item()) + int(valid[t].sum().item()) <= k_kf:
            kf_mask[t] = valid[t]
            kept.append(t)
    n_kf_regions = int(kf_mask.sum().item())

    k_delta = k_total - n_kf_regions
    delta_mask = (
        _select_exact_topk(sobel_energy.to(dev).float(), valid, kf_mask, k_delta)
        if k_delta > 0
        else torch.zeros_like(kf_mask)
    )
    mask = kf_mask | delta_mask
    assert int(mask.sum().item()) == k_total, f"expected {k_total}, got {int(mask.sum().item())}"
    return mask, {
        "kf_frames": kept,
        "n_kf_regions": n_kf_regions,
        "n_delta_regions": k_delta,
        "total_unique_frames": int(mask.any(dim=1).sum().item()),
    }


def _expand_coarse_scene_keys(coarse_scene_keys: Tensor, T: int, device: torch.device) -> Tensor:
    """Expand ``[S, D]`` (``S <= T``) L2-normalized coarse scene descriptors cleanly to ``[T, D]``."""
    if coarse_scene_keys.dim() != 2:
        raise ValueError(f"coarse_scene_keys must be [S, D], got {tuple(coarse_scene_keys.shape)}")
    S = int(coarse_scene_keys.shape[0])
    if S <= 0 or S > T:
        raise ValueError(f"coarse_scene_keys length S={S} must be in [1, T={T}]")
    sk = F.normalize(coarse_scene_keys.to(device=device).float(), dim=-1, eps=1e-6)
    if S < T:
        stride = math.ceil(T / S)
        sk = sk.repeat_interleave(stride, dim=0)[:T]
    return sk


@torch.no_grad()
def build_unified_scout_kf_mask(
    scout_region_scores: Tensor,
    coarse_scene_keys: Tensor,
    valid_mask: Tensor | None,
    k_total: int,
    *,
    bu_kf_frac: float = 0.35,
    grid_h: int = 8,
    grid_w: int = 8,
    min_frame_gap: int = 4,
) -> tuple[Tensor, dict[str, Any]]:
    """Zero-DINOv2 unified intact-keyframe routing combining Pass-1 global diversity and attention.

    * Bottom-up (BU): picks ``n_bu_kf`` intact frames via :func:`select_novelty_keyframes` over
      Pass-1's own ``coarse_scene_keys [S, D]`` (no DINOv2) for global scene coverage.
    * Top-down (TD): picks the remaining ``n_td_kf`` intact frames ranked by Pass-1 attention
      (top-25% valid cell mean per frame), enforcing ``min_frame_gap`` NMS against BOTH BU and
      already-chosen TD frames (relaxing the gap if needed).
    * Any remainder smaller than one full frame is filled with ``_select_exact_topk``.
    """
    T, R = scout_region_scores.shape
    if R != grid_h * grid_w:
        raise ValueError(f"R={R} != grid {grid_h}x{grid_w}")
    k_total = int(k_total)
    if not 1 <= k_total <= T * R:
        raise ValueError(f"k_total must be in [1, {T * R}], got {k_total}")
    dev = scout_region_scores.device
    valid = _normalize_valid_mask(valid_mask, T, R, dev)
    valid_cpu = valid.detach().cpu()
    sc_cpu = scout_region_scores.detach().cpu().float()
    scene_keys_T = _expand_coarse_scene_keys(coarse_scene_keys, T, dev)

    v_per_frame = int(valid_cpu[0].sum().item())
    n_total_kf = min(T, k_total // max(1, v_per_frame)) if v_per_frame > 0 else 0
    if bu_kf_frac > 0 and n_total_kf >= 2:
        n_bu_kf = min(n_total_kf, max(1, round(float(bu_kf_frac) * n_total_kf)))
    else:
        n_bu_kf = 0
    n_td_kf = n_total_kf - n_bu_kf

    bu_kfs = (
        select_novelty_keyframes(
            scene_keys_T,
            None,
            valid,
            n_bu_kf,
            min_frame_gap=max(int(min_frame_gap), T // (2 * max(1, n_bu_kf))),
        )
        if n_bu_kf > 0
        else []
    )

    frame_scores = torch.empty(T, dtype=torch.float32)
    for t in range(T):
        vals = sc_cpu[t][valid_cpu[t]]
        k_top = max(1, vals.numel() // 4)
        frame_scores[t] = vals.topk(k_top).values.mean()
    order = torch.argsort(frame_scores, descending=True, stable=True).tolist()

    already = set(bu_kfs)
    td_kfs: list[int] = []
    if n_td_kf > 0:
        gaps: list[int] = []
        for g_val in (int(min_frame_gap), max(1, int(min_frame_gap) // 2), 1, 0):
            if g_val not in gaps:
                gaps.append(g_val)
        for gap in gaps:
            for t in order:
                if len(td_kfs) >= n_td_kf:
                    break
                if t in already or t in td_kfs:
                    continue
                if all(abs(t - c) >= gap for c in bu_kfs) and all(abs(t - c) >= gap for c in td_kfs):
                    td_kfs.append(t)
            if len(td_kfs) >= n_td_kf:
                break
    td_kfs.sort()

    kf_frames = sorted(bu_kfs + td_kfs)
    mask_cpu = torch.zeros(T, R, dtype=torch.bool)
    valid_counts = valid_cpu.sum(dim=1).tolist()
    n_kf_regions = 0
    for t in kf_frames:
        if n_kf_regions + valid_counts[t] <= k_total:
            mask_cpu[t] = valid_cpu[t]
            n_kf_regions += valid_counts[t]
    rem = k_total - n_kf_regions
    if rem > 0:
        mask_cpu = mask_cpu | _select_exact_topk(sc_cpu, valid_cpu, mask_cpu, rem)
    assert int(mask_cpu.sum().item()) == k_total, f"expected {k_total}, got {int(mask_cpu.sum().item())}"
    unique_frames = int(mask_cpu.any(dim=1).sum().item())
    return mask_cpu.to(dev), {
        "bu_kf_frames": bu_kfs,
        "td_kf_frames": td_kfs,
        "kf_frames": kf_frames,
        "n_kf_regions": n_kf_regions,
        "unique_frames": unique_frames,
    }


@torch.no_grad()
def build_adaptive_strip_zoom_mask(
    scout_region_scores: Tensor,
    coarse_scene_keys: Tensor,
    valid_mask: Tensor | None,
    k_total: int,
    *,
    bu_kf_frac: float = 0.25,
    strip_rows: int = 2,
    grid_h: int = 8,
    grid_w: int = 8,
    min_frame_gap: int = 2,
) -> tuple[Tensor, dict[str, Any]]:
    """Zero-DINOv2 BU novelty keyframes + full-width contiguous horizontal strip zoom.

    Reserves roughly ``bu_kf_frac * k_total`` regions for intact novelty keyframes from Pass-1's
    own ``coarse_scene_keys`` and fills the remaining budget with non-overlapping full-width
    contiguous horizontal bands (``strip_rows`` valid rows x all valid columns) scored by the
    top-50% mean of ``scout_region_scores``, with temporal NMS between strips overlapping the
    same vertical band. Any leftover smaller than a full strip is filled with ``_select_exact_topk``.
    """
    T, R = scout_region_scores.shape
    if R != grid_h * grid_w:
        raise ValueError(f"R={R} != grid {grid_h}x{grid_w}")
    k_total = int(k_total)
    if not 1 <= k_total <= T * R:
        raise ValueError(f"k_total must be in [1, {T * R}], got {k_total}")
    sr = int(strip_rows)
    if not 1 <= sr <= grid_h:
        raise ValueError(f"strip_rows must be in [1, {grid_h}], got {sr}")
    dev = scout_region_scores.device
    valid = _normalize_valid_mask(valid_mask, T, R, dev)
    scene_keys_T = _expand_coarse_scene_keys(coarse_scene_keys, T, dev)

    valid_cpu = valid.detach().cpu()
    v_per_frame = int(valid_cpu[0].sum().item())
    k_bu_target = round(float(bu_kf_frac) * k_total)
    n_bu_kf = min(T, k_bu_target // max(1, v_per_frame)) if bu_kf_frac > 0 and v_per_frame > 0 else 0
    if bu_kf_frac > 0 and n_bu_kf == 0 and k_total >= 2 * v_per_frame > 0:
        n_bu_kf = 1

    bu_kfs = (
        select_novelty_keyframes(
            scene_keys_T,
            None,
            valid,
            n_bu_kf,
            min_frame_gap=max(int(min_frame_gap), T // (2 * max(1, n_bu_kf))),
        )
        if n_bu_kf > 0
        else []
    )
    bu_set = set(bu_kfs)

    sc_cpu = scout_region_scores.detach().cpu().float()
    sc_2d_cpu = sc_cpu.view(T, grid_h, grid_w)
    valid_2d_cpu = valid_cpu.view(T, grid_h, grid_w)
    mask_cpu = torch.zeros(T, R, dtype=torch.bool)
    valid_counts = valid_cpu.sum(dim=1).tolist()
    n_filled = 0
    for t in bu_kfs:
        if n_filled + valid_counts[t] <= k_total:
            mask_cpu[t] = valid_cpu[t]
            n_filled += valid_counts[t]

    mask_2d_cpu = mask_cpu.view(T, grid_h, grid_w)
    rem = k_total - n_filled

    # Score every valid full-width contiguous horizontal strip (t, r_start) on non-BU frames (on CPU, zero CUDA syncs).
    cands: list[tuple[float, int, int, int]] = []
    for t in range(T):
        if t in bu_set:
            continue
        for r_start in range(grid_h - sr + 1):
            band_valid = valid_2d_cpu[t, r_start : r_start + sr]
            if not bool(band_valid.any(dim=1).all()):
                continue
            col_mask = band_valid.all(dim=0)
            n_cols = int(col_mask.sum().item())
            if n_cols == 0 or not bool((band_valid == col_mask.unsqueeze(0)).all()):
                continue
            if bool(mask_2d_cpu[t, r_start : r_start + sr].any()):
                continue
            vals = sc_2d_cpu[t, r_start : r_start + sr][band_valid]
            k_top = max(1, (vals.numel() + 1) // 2)
            score = float(vals.topk(k_top).values.mean().item())
            cands.append((score, t, r_start, int(vals.numel())))

    cands.sort(key=lambda x: (-x[0], x[1], x[2]))
    picked_strips: list[tuple[int, int]] = []
    strip_frames: list[int] = []
    min_strip_size = min((c[3] for c in cands), default=0)
    if min_strip_size > 0 and rem >= min_strip_size:
        gaps: list[int] = []
        for g_val in (int(min_frame_gap), max(1, int(min_frame_gap) // 2), 1, 0):
            if g_val not in gaps:
                gaps.append(g_val)
        for gap in gaps:
            for _score, t, r_start, s_size in cands:
                if rem < min_strip_size:
                    break
                if s_size > rem:
                    continue
                if bool(mask_2d_cpu[t, r_start : r_start + sr].any()):
                    continue
                if gap > 0 and any(
                    abs(t - ct) < gap and max(r_start, cr) < min(r_start + sr, cr + sr)
                    for ct, cr in picked_strips
                ):
                    continue
                mask_2d_cpu[t, r_start : r_start + sr] = valid_2d_cpu[t, r_start : r_start + sr]
                picked_strips.append((t, r_start))
                strip_frames.append(t)
                rem -= s_size
            if rem < min_strip_size:
                break

    mask = mask_cpu.to(dev)
    if rem > 0:
        sc = scout_region_scores.to(dev).float()
        mask = mask | _select_exact_topk(sc, valid, mask, rem)
        unique_frames = int(mask.any(dim=1).sum().item())
        assert int(mask.sum().item()) == k_total, f"expected {k_total}, got {int(mask.sum().item())}"
    else:
        unique_frames = int(mask_cpu.any(dim=1).sum().item())
        assert int(mask_cpu.sum().item()) == k_total, f"expected {k_total}, got {int(mask_cpu.sum().item())}"
    return mask, {
        "bu_kf_frames": bu_kfs,
        "n_strips": len(picked_strips),
        "strip_frames": sorted(set(strip_frames)),
        "unique_frames": unique_frames,
    }


def extract_contrastive_visual_attention(
    attn_query_to_vis: Tensor,
    attn_blind_to_vis: Tensor | None = None,
    *,
    sink_beta: float = 0.5,
    valid_vis_mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Aggregate multi-layer/head visual attention ``[L, H, Q, N_vis]`` -> ``[N_vis]`` relevance.

    Uses ``attn_blind_to_vis`` (e.g. from ``<|vision_end|>``, strictly causal BEFORE the question)
    to subtract question-blind visual attention sinks without an extra forward pass.
    """
    a_q = attn_query_to_vis.float().mean(dim=-2)  # [..., N_vis] averaged over query positions
    if attn_blind_to_vis is not None:
        a_b = attn_blind_to_vis.float()
        while a_b.dim() > a_q.dim():
            a_b = a_b.mean(dim=-2)
        rel_per_head = F.relu(a_q - float(sink_beta) * a_b)
    else:
        rel_per_head = a_q.clamp_min(0.0)
    # Reduce over all leading (layer, head) dims -> [N_vis]
    reduce_dims = tuple(range(rel_per_head.dim() - 1))
    rel = rel_per_head.mean(dim=reduce_dims) if reduce_dims else rel_per_head

    # Fallback if sink subtraction zeroed everything out.
    if float(rel.max().item()) <= 1e-12:
        rel = a_q.mean(dim=reduce_dims) if reduce_dims else a_q
        rel = rel.clamp_min(0.0)

    if valid_vis_mask is not None:
        vm = valid_vis_mask.to(rel.device).bool().reshape(-1)
        rel = torch.where(vm, rel, torch.zeros_like(rel))
        valid_rel = rel[vm]
    else:
        valid_rel = rel

    # Normalized entropy diagnostic in [0, 1] (0 = single-token collapse, 1 = flat uniform).
    n = int(valid_rel.numel())
    if n > 1 and float(valid_rel.sum().item()) > 1e-12:
        p = (valid_rel / valid_rel.sum()).clamp_min(1e-12)
        ent = float(-(p * p.log()).sum().item() / float(torch.tensor(float(n)).log().item()))
        peak_ratio = float(p.max().item() * n)
    else:
        ent, peak_ratio = 1.0, 1.0

    return rel, {"attn_entropy_norm": ent, "attn_peak_ratio": peak_ratio}
