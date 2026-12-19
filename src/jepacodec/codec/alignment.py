"""Token-grid layout helpers and the 3-level motion-alignment hierarchy (Phase 2 codec).

Layout conventions (shared by every Phase 2 module):

* A frame is a ``grid_h x grid_w`` grid of macro-regions (``R = grid_h * grid_w``), each
  holding ``tpr = 4`` merged visual tokens arranged ``2 x 2`` (``side = 2``).
* The merged token grid is ``H_m = 2 * grid_h`` by ``W_m = 2 * grid_w``; region ``(gy, gx)``
  token ``j`` sits at ``(gy * 2 + j // 2, gx * 2 + j % 2)``.
* Packed sparse observations are ``[K_total, S, 4, D]`` in row-major ``(t, r)`` order of the
  ``True`` entries of a ``[T, R]`` observation mask (``torch.nonzero`` order).

Motion alignment works on peripheral token grids ``z [B, H_m, W_m, D_p]`` and produces a
*discrete* source index per destination token, so the 2560-d observation cache is moved by
an exact gather (no repeated bilinear blurring of high-dimensional features):

* Level 0: identity ``(0, 0)`` (gets ``identity_bonus``: screen-fixed overlays such as
  subtitles stay locked while the background pans).
* Level 1: rounded global translation from the Sobel sensor's ``shifts_px``.
* Level 2: ``(2r+1) x (2r+1)`` local search window centred on the global translation.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F
from torch import Tensor

SIDE = 2
TOKENS_PER_REGION = SIDE * SIDE

__all__ = [
    "SIDE",
    "TOKENS_PER_REGION",
    "AlignmentInfo",
    "align_hidden_state",
    "align_observation_cache",
    "compute_correspondence",
    "gather_grid_to_sparse",
    "gather_tokens",
    "grid_to_regions",
    "identity_alignment",
    "region_mask_to_token_grid",
    "regions_to_grid",
    "scatter_sparse_to_grid",
]


# --------------------------------------------------------------------------- layout helpers
def regions_to_grid(x: Tensor, grid_h: int, grid_w: int) -> Tensor:
    """``[..., R, 4, D] -> [..., H_m, W_m, D]`` (region ``(gy, gx)`` token ``j`` lands at
    ``(gy * 2 + j // 2, gx * 2 + j % 2)``)."""
    R = grid_h * grid_w
    if x.dim() < 3 or x.shape[-3] != R or x.shape[-2] != TOKENS_PER_REGION:
        raise ValueError(f"expected [..., R={R}, 4, D], got {tuple(x.shape)}")
    lead, D = x.shape[:-3], x.shape[-1]
    y = x.reshape(*lead, grid_h, grid_w, SIDE, SIDE, D)
    n = len(lead)
    # [..., gh, gw, sy, sx, D] -> [..., gh, sy, gw, sx, D]
    y = y.permute(*range(n), n, n + 2, n + 1, n + 3, n + 4)
    return y.reshape(*lead, grid_h * SIDE, grid_w * SIDE, D)


def grid_to_regions(x: Tensor, grid_h: int, grid_w: int) -> Tensor:
    """Exact inverse of :func:`regions_to_grid`: ``[..., H_m, W_m, D] -> [..., R, 4, D]``."""
    Hm, Wm = grid_h * SIDE, grid_w * SIDE
    if x.dim() < 3 or x.shape[-3] != Hm or x.shape[-2] != Wm:
        raise ValueError(f"expected [..., H_m={Hm}, W_m={Wm}, D], got {tuple(x.shape)}")
    lead, D = x.shape[:-3], x.shape[-1]
    y = x.reshape(*lead, grid_h, SIDE, grid_w, SIDE, D)
    n = len(lead)
    y = y.permute(*range(n), n, n + 2, n + 1, n + 3, n + 4)
    return y.reshape(*lead, grid_h * grid_w, TOKENS_PER_REGION, D)


def region_mask_to_token_grid(mask: Tensor, grid_h: int, grid_w: int) -> Tensor:
    """``[..., R] bool -> [..., H_m, W_m] bool`` (each region covers its ``2 x 2`` tokens)."""
    R = grid_h * grid_w
    if mask.shape[-1] != R:
        raise ValueError(f"expected [..., R={R}], got {tuple(mask.shape)}")
    m = mask.reshape(*mask.shape[:-1], grid_h, grid_w)
    return m.repeat_interleave(SIDE, dim=-2).repeat_interleave(SIDE, dim=-1)


def scatter_sparse_to_grid(sparse_streams: Tensor, obs_mask: Tensor, grid_h: int, grid_w: int) -> Tensor:
    """Packed sparse observations -> dense token grid (zeros where unobserved).

    * ``sparse_streams [K_total, S, 4, D]`` + ``obs_mask [T, R]`` -> ``[T, S, H_m, W_m, D]``
      (``obs_mask [B, T, R]`` -> ``[B, T, S, H_m, W_m, D]``, packing order ``(b, t, r)``).
    * ``sparse_streams [B, T, R, S, 4, D]`` (dense per-region layout) + ``obs_mask [T, R]``
      or ``[B, T, R]`` -> ``[B, T, S, H_m, W_m, D]`` with unobserved regions zeroed.
    """
    R = grid_h * grid_w
    mask = obs_mask.bool()
    if mask.shape[-1] != R:
        raise ValueError(f"obs_mask last dim must be R={R}, got {tuple(obs_mask.shape)}")
    if sparse_streams.dim() == 6:  # dense per-region layout [B, T, R, S, 4, D]
        B, T = sparse_streams.shape[:2]
        if sparse_streams.shape[2] != R:
            raise ValueError(f"expected [B, T, R={R}, S, 4, D], got {tuple(sparse_streams.shape)}")
        m = mask.expand(B, T, R) if mask.dim() == 2 else mask
        dense = torch.where(m[..., None, None, None], sparse_streams, torch.zeros_like(sparse_streams))
        return regions_to_grid(dense.movedim(3, 2), grid_h, grid_w)  # [B, T, S, R, 4, D] -> grid
    if sparse_streams.dim() != 4 or sparse_streams.shape[2] != TOKENS_PER_REGION:
        raise ValueError(f"expected packed [K_total, S, 4, D], got {tuple(sparse_streams.shape)}")
    K, S, _, D = sparse_streams.shape
    n_obs = int(mask.sum())
    if n_obs != K:
        raise ValueError(f"obs_mask selects {n_obs} regions but sparse_streams has K_total={K}")
    dense = sparse_streams.new_zeros(*mask.shape, S, TOKENS_PER_REGION, D)  # [..., R, S, 4, D]
    dense[mask] = sparse_streams
    return regions_to_grid(dense.movedim(-3, -4), grid_h, grid_w)  # [..., S, R, 4, D] -> grid


def gather_grid_to_sparse(grid_streams: Tensor, obs_mask: Tensor, grid_h: int, grid_w: int) -> Tensor:
    """Exact inverse of :func:`scatter_sparse_to_grid` on observed slots:
    ``[T, S, H_m, W_m, D]`` + ``obs_mask [T, R]`` -> ``[K_total, S, 4, D]`` (also
    ``[B, T, S, H_m, W_m, D]`` + ``[B, T, R]``)."""
    mask = obs_mask.bool()
    regions = grid_to_regions(grid_streams, grid_h, grid_w)  # [..., S, R, 4, D]
    regions = regions.movedim(-3, -4)  # [..., R, S, 4, D]
    if regions.shape[:-3] != mask.shape:
        raise ValueError(f"grid leading dims {tuple(regions.shape[:-3])} != obs_mask {tuple(mask.shape)}")
    return regions[mask]


# --------------------------------------------------------------------------- alignment info
@dataclass
class AlignmentInfo:
    """Per-destination-token correspondence from the previous to the current frame."""

    src_idx: Tensor  # [B, H_m, W_m] long, flat source token index in [0, H_m * W_m)
    src_valid: Tensor  # [B, H_m, W_m] bool
    best_sim: Tensor  # [B, H_m, W_m] float, cosine of the chosen correspondence
    sim_margin: Tensor  # [B, H_m, W_m] float, top1 - top2 search score
    fb_consistent: Tensor  # [B, H_m, W_m] float {0, 1}
    global_agree: Tensor  # [B, H_m, W_m] float {0, 1}
    chose_identity: Tensor  # [B, H_m, W_m] bool
    is_cut: Tensor  # [B] bool
    delta_z: Tensor  # [B, H_m, W_m] float, 1 - best_sim

    def detach(self) -> "AlignmentInfo":
        return AlignmentInfo(**{f.name: getattr(self, f.name).detach() for f in fields(self)})


def _flat_identity(B: int, H: int, W: int, device: torch.device) -> Tensor:
    return torch.arange(H * W, device=device).view(1, H, W).expand(B, H, W)


def identity_alignment(B: int, H: int, W: int, device: torch.device | None = None,
                       dtype: torch.dtype = torch.float32) -> AlignmentInfo:
    """Alignment used when there is no previous frame: identity, no cut, full confidence."""
    ones = torch.ones(B, H, W, device=device, dtype=dtype)
    return AlignmentInfo(
        src_idx=_flat_identity(B, H, W, ones.device).clone(),
        src_valid=torch.ones(B, H, W, dtype=torch.bool, device=ones.device),
        best_sim=ones.clone(),
        sim_margin=torch.zeros_like(ones),
        fb_consistent=ones.clone(),
        global_agree=ones.clone(),
        chose_identity=torch.ones(B, H, W, dtype=torch.bool, device=ones.device),
        is_cut=torch.zeros(B, dtype=torch.bool, device=ones.device),
        delta_z=torch.zeros_like(ones),
    )


def _global_offset(shifts_px: Tensor | None, B: int, H: int, W: int, native_size: int,
                   device: torch.device) -> Tensor:
    """``(dx, dy)`` px -> integer ``(oy, ox)`` token offset with ``src = dst + (oy, ox)``."""
    if shifts_px is None:
        return torch.zeros(B, 2, dtype=torch.long, device=device)
    s = shifts_px.to(device=device, dtype=torch.float32).reshape(B, 2)
    dx_tok = s[:, 0] * (W / float(native_size))
    dy_tok = s[:, 1] * (H / float(native_size))
    oy = torch.round(-dy_tok).long().clamp(-(H - 1), H - 1)
    ox = torch.round(-dx_tok).long().clamp(-(W - 1), W - 1)
    return torch.stack([oy, ox], dim=-1)


def _candidates(gofs: Tensor, radius: int) -> tuple[Tensor, Tensor]:
    """Candidate offsets ``[B, K, 2]`` (index 0 = explicit identity) and a duplicate mask
    marking window entries that coincide with the identity (scored only once, with bonus)."""
    B = gofs.shape[0]
    a = torch.arange(-radius, radius + 1, device=gofs.device)
    win = torch.stack(torch.meshgrid(a, a, indexing="ij"), dim=-1).reshape(-1, 2)  # [K0, 2]
    window = gofs[:, None, :] + win[None]  # [B, K0, 2]
    ident = torch.zeros(B, 1, 2, dtype=torch.long, device=gofs.device)
    cands = torch.cat([ident, window], dim=1)
    dup = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=gofs.device), (window == 0).all(-1)], dim=1)
    return cands, dup


def _match(src: Tensor, dst: Tensor, cands: Tensor, dup: Tensor, identity_bonus: float):
    """Best candidate source for every destination token (fully vectorised).

    ``src, dst``: L2-normalised ``[B, H, W, D]``. Returns ``(best_k [B, N], idx [B, N, K],
    sim [B, N, K], score [B, N, K])`` with ``N = H * W``.
    """
    B, H, W, D = dst.shape
    N, K = H * W, cands.shape[1]
    ys = torch.arange(H, device=dst.device).view(1, 1, H, 1)
    xs = torch.arange(W, device=dst.device).view(1, 1, 1, W)
    sy = ys + cands[..., 0].view(B, K, 1, 1)
    sx = xs + cands[..., 1].view(B, K, 1, 1)
    inb = (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W)  # [B, K, H, W]
    idx = (sy.clamp(0, H - 1) * W + sx.clamp(0, W - 1)).reshape(B, K, N).transpose(1, 2)  # [B, N, K]
    full = torch.bmm(dst.reshape(B, N, D), src.reshape(B, N, D).transpose(1, 2))  # [B, N(dst), N(src)]
    sim = full.gather(2, idx)  # [B, N, K]
    ok = inb.reshape(B, K, N).transpose(1, 2) & ~dup[:, None, :]
    score = sim.clone()
    score[..., 0] = score[..., 0] + identity_bonus
    score = torch.where(ok, score, torch.full_like(score, -3.0))
    best_k = score.argmax(dim=-1)  # first max -> identity wins ties
    return best_k, idx, sim, score, ok


@torch.no_grad()
def compute_correspondence(
    z_prev: Tensor,
    z_cur: Tensor,
    shifts_px: Tensor | None = None,
    *,
    native_size: int = 512,
    search_radius: int = 2,
    identity_bonus: float = 0.03,
    cut_threshold: float = 0.45,
    valid: Tensor | None = None,
    min_valid_sim: float = -1.0,
) -> AlignmentInfo:
    """3-level (identity / global / local-window) correspondence ``z_prev -> z_cur``.

    Args:
        z_prev, z_cur: ``[B, H_m, W_m, D_p]`` peripheral token grids.
        shifts_px: optional ``[B, 2]`` ``(dx, dy)`` in full-res pixels, Sobel-sensor convention
            (``src_x = x - dx``); scaled to tokens by ``W_m / native_size`` / ``H_m / native_size``.
        valid: optional ``[B, H_m, W_m]`` / ``[H_m, W_m]`` bool; the cut median only looks at
            valid tokens (letterbox padding is static and would mask cuts otherwise).
        min_valid_sim: correspondences with ``best_sim <= min_valid_sim`` are marked invalid.
    """
    if z_prev.shape != z_cur.shape or z_cur.dim() != 4:
        raise ValueError(f"z_prev / z_cur must both be [B, H, W, D], got {tuple(z_prev.shape)} / {tuple(z_cur.shape)}")
    B, H, W, _ = z_cur.shape
    device = z_cur.device
    p = F.normalize(z_prev.float(), dim=-1, eps=1e-6)
    c = F.normalize(z_cur.float(), dim=-1, eps=1e-6)
    gofs = _global_offset(shifts_px, B, H, W, native_size, device)

    cands, dup = _candidates(gofs, int(search_radius))
    best_k, idx, sim, score, ok = _match(p, c, cands, dup, identity_bonus)
    bk = best_k.unsqueeze(-1)
    src_idx = idx.gather(-1, bk).squeeze(-1)  # [B, N]
    best_sim = sim.gather(-1, bk).squeeze(-1)
    if score.shape[-1] >= 2:
        top2 = score.topk(2, dim=-1).values
        margin = (top2[..., 0] - top2[..., 1]).clamp(0.0, 2.0)
    else:
        margin = torch.full_like(best_sim, 2.0)
    chosen = cands.gather(1, best_k.unsqueeze(-1).expand(B, best_k.shape[1], 2))  # [B, N, 2]
    chose_identity = best_k == 0
    global_agree = (chosen == gofs[:, None, :]).all(-1)

    # Forward-backward check: match cur -> prev with negated candidate offsets.
    bcands, bdup = _candidates(-gofs, int(search_radius))
    bbest, _, _, _, _ = _match(c, p, bcands, bdup, identity_bonus)
    boff = bcands.gather(1, bbest.unsqueeze(-1).expand(B, bbest.shape[1], 2))  # [B, N(prev), 2]
    boff_at_src = boff.gather(1, src_idx.unsqueeze(-1).expand(B, src_idx.shape[1], 2))
    fb = ((chosen + boff_at_src).abs().amax(-1) <= 1)

    src_valid = ok.gather(-1, bk).squeeze(-1) & (best_sim > min_valid_sim)
    delta = 1.0 - best_sim
    dz = delta.view(B, H, W)
    if valid is not None:
        v = valid.to(device=device).bool()
        v = v.expand(B, H, W) if v.dim() == 2 else v
        med = torch.where(v, dz, torch.full_like(dz, float("nan"))).flatten(1).nanmedian(dim=1).values
    else:
        med = dz.flatten(1).median(dim=1).values
    is_cut = torch.nan_to_num(med, nan=0.0) > cut_threshold

    return AlignmentInfo(
        src_idx=src_idx.view(B, H, W),
        src_valid=src_valid.view(B, H, W),
        best_sim=best_sim.view(B, H, W),
        sim_margin=margin.view(B, H, W),
        fb_consistent=fb.view(B, H, W).float(),
        global_agree=global_agree.view(B, H, W).float(),
        chose_identity=chose_identity.view(B, H, W),
        is_cut=is_cut,
        delta_z=dz,
    )


# --------------------------------------------------------------------------- cache / state warping
def gather_tokens(x: Tensor, src_idx: Tensor) -> Tensor:
    """Discrete token gather on the grid.

    ``x``: ``[B, H, W]``, ``[B, H, W, D]`` or ``[B, S, H, W, D]``; ``src_idx``: ``[B, H, W]``
    flat source indices. Returns ``x`` re-indexed so ``out[b, ..., p] = x[b, ..., src_idx[b, p]]``.
    """
    B, H, W = src_idx.shape
    N = H * W
    bi = torch.arange(B, device=x.device)
    flat_idx = src_idx.reshape(B, N).to(x.device)
    if x.dim() == 3:
        return x.reshape(B, N)[bi[:, None], flat_idx].view(B, H, W)
    if x.dim() == 4:
        return x.reshape(B, N, x.shape[-1])[bi[:, None], flat_idx].view(B, H, W, x.shape[-1])
    if x.dim() == 5:
        S, D = x.shape[1], x.shape[-1]
        si = torch.arange(S, device=x.device)
        out = x.reshape(B, S, N, D)[bi[:, None, None], si[None, :, None], flat_idx[:, None, :]]
        return out.view(B, S, H, W, D)
    raise ValueError(f"unsupported gather shape {tuple(x.shape)}")


def align_observation_cache(
    obs_cache: Tensor,
    obs_valid: Tensor,
    obs_age: Tensor,
    align: AlignmentInfo,
    *,
    disable_alignment: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Warp the observation cache ``[B, S, H_m, W_m, D]`` (and its validity / age) by the
    discrete correspondence. Validity is dropped where the correspondence is invalid and on
    every token of a cut frame; ages of still-valid tokens grow by one frame."""
    B = obs_valid.shape[0]
    if disable_alignment:
        A, V, age = obs_cache, obs_valid.bool(), obs_age
        src_ok = torch.ones_like(V)
    else:
        A = gather_tokens(obs_cache, align.src_idx)
        V = gather_tokens(obs_valid.bool(), align.src_idx)
        age = gather_tokens(obs_age, align.src_idx)
        src_ok = align.src_valid.bool()
    keep = V & src_ok & ~align.is_cut.view(B, 1, 1).to(V.device)
    age = torch.where(keep, age + 1, torch.zeros_like(age))
    return A, keep, age


def align_hidden_state(
    h_prev: Tensor,
    align: AlignmentInfo,
    shifts_px: Tensor | None = None,
    *,
    native_size: int = 512,
    disable_alignment: bool = False,
    mode: str = "gather",
) -> Tensor:
    """Align the compact hidden state ``[B, H_m, W_m, D_h]``.

    ``mode="gather"`` reuses the discrete correspondence; ``mode="bilinear"`` (with
    ``shifts_px``) applies a smooth global translation (zeros flow in at exposed borders).
    The state is zeroed on frames flagged as cuts.
    """
    B, H, W, _ = h_prev.shape
    if disable_alignment:
        h = h_prev
    elif mode == "bilinear" and shifts_px is not None:
        s = shifts_px.to(device=h_prev.device, dtype=torch.float32).reshape(B, 2)
        dx_tok = s[:, 0] * (W / float(native_size))
        dy_tok = s[:, 1] * (H / float(native_size))
        ys = torch.arange(H, device=h_prev.device, dtype=torch.float32).view(1, H, 1) - dy_tok.view(B, 1, 1)
        xs = torch.arange(W, device=h_prev.device, dtype=torch.float32).view(1, 1, W) - dx_tok.view(B, 1, 1)
        gx = (2.0 * xs + 1.0) / W - 1.0
        gy = (2.0 * ys + 1.0) / H - 1.0
        grid = torch.stack([gx.expand(B, H, W), gy.expand(B, H, W)], dim=-1).to(h_prev.dtype)
        h = F.grid_sample(h_prev.permute(0, 3, 1, 2), grid, mode="bilinear", padding_mode="zeros",
                          align_corners=False).permute(0, 2, 3, 1)
    elif mode == "gather":
        h = gather_tokens(h_prev, align.src_idx)
    else:
        raise ValueError(f"unknown mode {mode!r} (or bilinear without shifts_px)")
    cut = align.is_cut.view(B, 1, 1, 1).to(h.device)
    return torch.where(cut, torch.zeros_like(h), h)
