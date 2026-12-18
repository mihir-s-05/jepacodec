"""Tri-Signal Median Cut-Gated Router.

Fuses three per-region signals into a single routing score per ``(t, r)``:

* ``e_jepa``   - JEPA temporal prediction error (peripheral latent surprise),
* ``e_sobel``  - motion-compensated Sobel energy (cheap pixel-level change),
* ``s_mem``    - long-term memory surprise (cosine novelty bank / Titans MAC),

plus a per-region *staleness* prior.  The key idea is the **median cut gate**:
when the *spatial median* of the JEPA error in a frame is high, the whole frame
changed (a hard cut / global camera event).  In that case the per-region local
contrast is uninformative, so the score is driven by a *global* term that is
itself suppressed by the memory novelty gate (a *familiar* cut - e.g. the
broadcast switching back to a known camera - is cheap to ignore).  When the
median is low, the frame is "familiar" and the score is driven by local
contrast ``relu(e - median)`` (localized anomalies fire).

Refined routing equation (all signals online-normalized to z-scores)::

    m_t      = median_r(e_jepa_norm[b, t, :])
    p_cut    = sigmoid(cut_sharpness * (m_t - cut_threshold))
    psi      = novelty_floor + (1 - novelty_floor) * sigmoid(s_mem_norm)   (1 if no memory)
    global   = relu(m_t) * psi
    local    = (1 - p_cut) * relu(e_jepa_norm - m_t)
    stale    = clamp(staleness, max=max_staleness) / max_staleness

    score_E  = w_global * global + w_local * local + w_sobel * e_sobel_norm + w_staleness * stale
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:  # pragma: no cover - typing only, avoid hard import-time coupling
    from jepacodec.config import RouterConfig

__all__ = [
    "RoutingOutput",
    "OnlineSignalNormalizer",
    "TriSignalRouter",
    "SUPPORTED_ARMS",
    "DETERMINISTIC_ARMS",
    "MEMORY_ARMS",
]

DETERMINISTIC_ARMS = ("A-dense", "A-strided-hi-res", "A-strided-hi-fps")
SUPPORTED_ARMS = ("B", "D", "E-lite", "E-scene", "E") + DETERMINISTIC_ARMS
MEMORY_ARMS = ("E", "E-lite", "E-scene")


@dataclass
class RoutingOutput:
    """Result of routing one chunk of ``T`` frames over ``R`` macro-regions.

    Attributes:
        scores: ``[B, T, R]`` routing scores (differentiable w.r.t. the input signals).
        weights: ``[B, T, R]`` softmax over the flattened ``T*R`` scores (MoD gating).
        topk_indices: ``[B, K]`` flat index ``t * R + r`` in ``[0, T*R)``, sorted
            ascending (i.e. grouped by frame, then region) for packed per-frame attention.
        topk_t: ``[B, K]`` frame index of each selected region.
        topk_r: ``[B, K]`` region index of each selected region.
        p_cut: ``[B, T]`` soft hard-cut probability per frame.
        staleness: ``[B, T, R]`` staleness (frames since last foveal visit) used for scoring.
        selected_mask: ``[B, T, R]`` bool mask of the selected regions.
        counts_per_frame: ``[B, T]`` int64 number of selected regions per frame.
        attn_sq_sum: ``[B]`` float32 exact ``sum_t n_t^2`` (per-frame attention cost).
    """

    scores: Tensor
    weights: Tensor
    topk_indices: Tensor
    topk_t: Tensor
    topk_r: Tensor
    p_cut: Tensor
    staleness: Tensor
    selected_mask: Tensor
    counts_per_frame: Tensor | None = None
    attn_sq_sum: Tensor | None = None

    @property
    def k(self) -> int:
        return int(self.topk_indices.shape[1])


# --------------------------------------------------------------------------------------
# Online normalization
# --------------------------------------------------------------------------------------


class OnlineSignalNormalizer(nn.Module):
    """Causal per-channel z-score normalizer with EMA running statistics.

    Each signal channel ``c`` keeps a running location / scale estimate.  A chunk is
    normalized with the statistics accumulated from *previous* chunks only, and the
    statistics are updated afterwards - so no information from the current or future
    chunks leaks into the normalization of the current chunk.  The very first chunk
    (cold start) has no history and falls back to its own statistics.

    Two estimators are supported:

    * ``robust=False`` - mean / standard deviation,
    * ``robust=True``  - median / (IQR / 1.349), resistant to heavy-tailed bursts
      (e.g. a hard cut producing huge errors everywhere for a frame).

    Statistics are always detached: gradients flow through ``(x - loc) / scale`` only.
    """

    def __init__(
        self,
        num_channels: int = 3,
        decay: float = 0.95,
        eps: float = 1e-6,
        robust: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        self.num_channels = int(num_channels)
        self.decay = float(decay)
        self.eps = float(eps)
        self.robust = bool(robust)
        self.register_buffer("loc", torch.zeros(num_channels))
        self.register_buffer("scale", torch.ones(num_channels))
        self.register_buffer("initialized", torch.zeros(num_channels, dtype=torch.bool))
        self.register_buffer("num_updates", torch.zeros(num_channels, dtype=torch.long))

    def reset(self) -> None:
        self.loc.zero_()
        self.scale.fill_(1.0)
        self.initialized.zero_()
        self.num_updates.zero_()

    @torch.no_grad()
    def _chunk_stats(self, x: Tensor) -> tuple[Tensor, Tensor]:
        flat = x.detach().float().reshape(-1)
        flat = flat[torch.isfinite(flat)]
        if flat.numel() == 0:
            return torch.zeros((), device=x.device), torch.ones((), device=x.device)
        if self.robust:
            q = torch.quantile(flat, torch.tensor([0.25, 0.5, 0.75], device=flat.device))
            loc = q[1]
            scale = (q[2] - q[0]) / 1.349
            # Degenerate IQR (e.g. mostly-constant signal): fall back to std.
            if float(scale) <= self.eps:
                scale = flat.std(unbiased=False)
        else:
            loc = flat.mean()
            scale = flat.std(unbiased=False)
        return loc, scale.clamp_min(self.eps)

    def forward(self, x: Tensor, channel: int = 0, update: bool | None = None) -> Tensor:
        """Normalize ``x`` (any shape) for signal ``channel``.

        Args:
            x: raw signal tensor.
            channel: which signal channel's statistics to use.
            update: whether to update the running statistics after normalizing.
                Defaults to ``True`` (online operation).
        """
        if not 0 <= channel < self.num_channels:
            raise IndexError(f"channel {channel} out of range [0, {self.num_channels})")
        if update is None:
            update = True
        chunk_loc, chunk_scale = self._chunk_stats(x)
        if bool(self.initialized[channel]):
            loc = self.loc[channel]
            scale = self.scale[channel]
        else:  # cold start: no history yet
            loc, scale = chunk_loc, chunk_scale
        out = (x - loc.to(x.dtype)) / (scale.to(x.dtype) + self.eps)
        if update:
            self._update(channel, chunk_loc, chunk_scale)
        return out

    @torch.no_grad()
    def _update(self, channel: int, loc: Tensor, scale: Tensor) -> None:
        loc = loc.to(self.loc.dtype)
        scale = scale.to(self.scale.dtype)
        if bool(self.initialized[channel]):
            d = self.decay
            self.loc[channel] = d * self.loc[channel] + (1.0 - d) * loc
            self.scale[channel] = d * self.scale[channel] + (1.0 - d) * scale
        else:
            self.loc[channel] = loc
            self.scale[channel] = scale
            self.initialized[channel] = True
        self.num_updates[channel] += 1


# --------------------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------------------


def _cfg(cfg: Any, name: str, default: Any) -> Any:
    return getattr(cfg, name, default) if cfg is not None else default


class TriSignalRouter(nn.Module):
    """Median cut-gated tri-signal router with chunk-level Top-K selection.

    Args:
        cfg: ``RouterConfig`` (duck-typed; missing fields fall back to defaults).
        grid_h, grid_w: macro-region grid; ``R = grid_h * grid_w``.
        default_k: default Top-K budget per chunk (``GridConfig.foveal_regions_per_chunk``).
        robust_norm: use median/IQR online normalization instead of mean/std.

    Signal channels of the internal normalizer: 0 = JEPA error, 1 = Sobel, 2 = memory.

    Staleness is a stateful ``[B, R]`` counter (frames since the region was last
    selected).  For frame ``t`` of a chunk, the scoring staleness is
    ``prev[b, r] + t + 1`` (selection inside the chunk is decided jointly, so within-chunk
    resets are applied only after Top-K).  After selection the counter becomes
    ``T - 1 - t_last`` for regions selected at last frame ``t_last`` and ``prev + T``
    otherwise.
    """

    CH_JEPA, CH_SOBEL, CH_MEM = 0, 1, 2

    def __init__(
        self,
        cfg: "RouterConfig | Any" = None,
        grid_h: int = 8,
        grid_w: int = 8,
        default_k: int = 108,
        robust_norm: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.arm: str = str(_cfg(cfg, "arm", "E"))
        if self.arm not in SUPPORTED_ARMS:
            raise ValueError(f"Unknown router arm {self.arm!r}; expected one of {SUPPORTED_ARMS}")
        self.w_global = float(_cfg(cfg, "w_global", 1.0))
        self.w_local = float(_cfg(cfg, "w_local", 1.0))
        self.w_sobel = float(_cfg(cfg, "w_sobel", 0.6))
        self.w_mem = float(_cfg(cfg, "w_mem", 0.6))
        self.w_staleness = float(_cfg(cfg, "w_staleness", 0.25))
        self.cut_threshold = float(_cfg(cfg, "cut_threshold", 1.5))
        self.cut_sharpness = float(_cfg(cfg, "cut_sharpness", 4.0))
        self.novelty_floor = float(_cfg(cfg, "novelty_floor", 0.02))
        self.sobel_threshold = float(_cfg(cfg, "sobel_threshold", 2.0))
        self.mem_threshold = float(_cfg(cfg, "mem_threshold", 0.25))
        self.mem_sharpness = float(_cfg(cfg, "mem_sharpness", 2.0))
        self.max_staleness = float(_cfg(cfg, "max_staleness", 32))
        self.norm_eps = float(_cfg(cfg, "norm_eps", 1e-6))
        self.ema_decay = float(_cfg(cfg, "ema_decay", 0.95))
        self.coverage_reserve = float(_cfg(cfg, "coverage_reserve", 0.0))
        if not 0.0 <= self.coverage_reserve < 1.0:
            raise ValueError(f"coverage_reserve must be in [0, 1), got {self.coverage_reserve}")

        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.num_regions = self.grid_h * self.grid_w
        self.default_k = int(default_k)

        self.normalizer = OnlineSignalNormalizer(
            num_channels=3, decay=self.ema_decay, eps=self.norm_eps, robust=robust_norm
        )
        # Stateful per-region staleness counter, [B, R]; lazily (re)initialized.
        self.register_buffer("staleness_state", torch.zeros(0, self.num_regions), persistent=False)

    # ------------------------------------------------------------------ state
    def reset(self, batch_size: int, device: torch.device | str | None = None, reset_stats: bool = True) -> None:
        """Reset staleness counters (and, optionally, the online normalizer statistics)."""
        device = torch.device(device) if device is not None else self.staleness_state.device
        self.staleness_state = torch.zeros(batch_size, self.num_regions, device=device)
        if reset_stats:
            self.normalizer.reset()
            self.normalizer.to(device)

    def _ensure_state(self, batch_size: int, device: torch.device) -> None:
        if self.staleness_state.shape[0] != batch_size or self.staleness_state.device != device:
            self.reset(batch_size, device, reset_stats=False)

    def chunk_staleness(self, T: int) -> Tensor:
        """Scoring staleness ``[B, T, R]`` for the next chunk (``prev + t + 1``)."""
        steps = torch.arange(1, T + 1, device=self.staleness_state.device, dtype=self.staleness_state.dtype)
        return self.staleness_state.unsqueeze(1) + steps.view(1, T, 1)

    @torch.no_grad()
    def _update_staleness(self, selected_mask: Tensor) -> None:
        B, T, R = selected_mask.shape
        t_idx = torch.arange(T, device=selected_mask.device).view(1, T, 1).expand(B, T, R)
        last_t = torch.where(selected_mask, t_idx, torch.full_like(t_idx, -1)).amax(dim=1)  # [B, R]
        any_sel = last_t >= 0
        new_state = torch.where(
            any_sel,
            (T - 1 - last_t).to(self.staleness_state.dtype),
            self.staleness_state + T,
        )
        # Bound to avoid unbounded growth (anything beyond max_staleness is clamped in scoring).
        self.staleness_state = new_state.clamp(max=4.0 * self.max_staleness)

    # ---------------------------------------------------------------- scoring
    def compute_scores(
        self,
        e_jepa: Tensor | None,
        e_sobel: Tensor | None,
        mem_surprise: Tensor | None,
        staleness: Tensor,
        *,
        normalize: bool = True,
        update_stats: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """Compute ``(scores [B,T,R], p_cut [B,T])`` for the learned/heuristic arms."""
        ref = e_jepa if e_jepa is not None else e_sobel
        if ref is None:
            raise ValueError("At least one of e_jepa / e_sobel must be provided")
        B, T, R = ref.shape
        stale_term = staleness.clamp(max=self.max_staleness) / self.max_staleness

        def norm(x: Tensor | None, ch: int) -> Tensor | None:
            if x is None:
                return None
            return self.normalizer(x, ch, update=update_stats) if normalize else x

        sobel_n = norm(e_sobel, self.CH_SOBEL)
        if sobel_n is None:
            sobel_n = torch.zeros_like(ref)

        if self.arm == "B":
            p_cut = torch.zeros(B, T, device=ref.device, dtype=ref.dtype)
            return self.w_sobel * sobel_n + 0.05 * stale_term, p_cut

        if e_jepa is None:
            raise ValueError(f"Arm {self.arm!r} requires the JEPA error signal")
        jepa_n = norm(e_jepa, self.CH_JEPA)
        m_t = jepa_n.median(dim=-1).values  # [B, T] spatial median per frame
        p_cut = torch.sigmoid(self.cut_sharpness * (m_t - self.cut_threshold))

        use_memory = self.arm in MEMORY_ARMS and mem_surprise is not None
        if use_memory:
            mem_n = norm(mem_surprise, self.CH_MEM)
            mem_excess = F.relu(mem_n - self.mem_threshold)
            psi = self.novelty_floor + (1.0 - self.novelty_floor) * torch.tanh(self.mem_sharpness * mem_excess)
            mem_term = torch.log1p(mem_excess)
        else:
            psi = torch.ones_like(jepa_n)
            mem_term = torch.zeros_like(jepa_n)

        # Smooth log1p compression prevents extreme z-scores (e.g. +40 sigma after a quiet chunk)
        # from swamping the memory novelty gate on familiar hard cuts.
        global_term = torch.log1p(F.relu(m_t)).unsqueeze(-1) * psi
        local_term = (1.0 - p_cut).unsqueeze(-1) * torch.log1p(F.relu(jepa_n - m_t.unsqueeze(-1)))

        # Sparse-outlier Sobel tripwire: require BOTH causal above-history elevation AND
        # within-frame spatial outlier z-score > sobel_threshold. By Cantelli's bound, broad
        # background texture covering >=25% of a frame cannot exceed ~1.73 sigma spatially,
        # whereas localized micro-events (1-2 cells) exceed 5+ sigma. Also cut-gated so familiar
        # hard cuts cannot override memory suppression via raw pixel-edge diffs.
        if e_sobel is not None:
            if normalize:
                f_mean = e_sobel.mean(dim=-1, keepdim=True)
                f_std = e_sobel.std(dim=-1, unbiased=False, keepdim=True).clamp_min(self.norm_eps)
                sobel_spatial_z = (e_sobel - f_mean) / f_std
                sobel_outlier = torch.minimum(sobel_n, sobel_spatial_z)
            else:
                sobel_outlier = sobel_n
            cut_gate = (1.0 - p_cut).unsqueeze(-1) + p_cut.unsqueeze(-1) * psi
            sobel_term = torch.log1p(F.relu(sobel_outlier - self.sobel_threshold)) * cut_gate
        else:
            sobel_term = torch.zeros_like(jepa_n)

        scores = (
            self.w_global * global_term
            + self.w_local * local_term
            + self.w_sobel * sobel_term
            + self.w_mem * mem_term
            + self.w_staleness * stale_term
        )
        return scores, p_cut

    def deterministic_scores(self, B: int, T: int, k: int, device: torch.device) -> Tensor:
        """Priority scores reproducing the deterministic A-* baselines exactly via Top-K."""
        R = self.num_regions
        t = torch.arange(T, device=device, dtype=torch.float32).view(T, 1)
        r = torch.arange(R, device=device, dtype=torch.float32).view(1, R)
        if self.arm == "A-dense":
            prio = -(t * R + r)  # everything is selected (k = T*R)
        elif self.arm == "A-strided-hi-res":
            # Full native-resolution frames at a uniform temporal stride.
            n_frames = max(1, min(T, math.ceil(k / R)))
            frames = torch.linspace(0, T - 1, n_frames, device=device).round().long().unique()
            is_key = torch.zeros(T, 1, device=device)
            is_key[frames] = 1.0
            prio = is_key * (2.0 * T * R) - (t * R + r)
        elif self.arm == "A-strided-hi-fps":
            prio = self.coverage_priority(T, device)
        else:  # pragma: no cover
            raise ValueError(self.arm)
        return prio.unsqueeze(0).expand(B, T, R).contiguous()

    def coverage_priority(self, T: int, device: torch.device) -> Tensor:
        """``[T, R]`` A-strided-hi-fps priority: every frame, a spatially strided subset of
        regions rotating over time (equal per-frame quotas, deterministic tie-break)."""
        R = self.num_regions
        t = torch.arange(T, device=device, dtype=torch.float32).view(T, 1)
        r = torch.arange(R, device=device, dtype=torch.float32).view(1, R)
        step = _coprime_step(R)
        offset = max(1, R // max(1, T))
        rank = torch.remainder(r * step + t * offset, R)  # permutation of [0, R) per frame
        return -(rank * T + t)

    def _select_topk(self, flat: Tensor, k: int, T: int) -> Tensor:
        """Unsorted ``[B, k]`` selected flat indices, honouring the coverage reserve."""
        B, N = flat.shape
        scores = flat.detach()
        use_reserve = self.coverage_reserve > 0.0 and self.arm not in DETERMINISTIC_ARMS and k < N
        k_cov = max(0, min(k - 1, int(round(k * self.coverage_reserve)))) if use_reserve else 0
        if k_cov == 0:
            return scores.topk(k, dim=-1).indices
        cov_idx = self.coverage_priority(T, flat.device).flatten().topk(k_cov).indices  # [k_cov]
        cov_idx = cov_idx.unsqueeze(0).expand(B, k_cov)
        # Masked (reserved) slots must rank strictly below every remaining entry.
        masked = torch.nan_to_num(scores.float(), nan=-3.0e38, posinf=3.0e38, neginf=-3.0e38)
        masked = masked.scatter(1, cov_idx, float("-inf"))
        adaptive_idx = masked.topk(k - k_cov, dim=-1).indices
        return torch.cat([cov_idx, adaptive_idx], dim=-1)

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        e_jepa: Tensor | None,
        e_sobel: Tensor | None,
        mem_surprise: Tensor | None = None,
        k: int | None = None,
        *,
        normalize: bool = True,
        update_state: bool = True,
    ) -> RoutingOutput:
        """Route one chunk.

        Args:
            e_jepa: ``[B, T, R]`` raw JEPA prediction error.
            e_sobel: ``[B, T, R]`` raw motion-compensated Sobel energy.
            mem_surprise: ``[B, T, R]`` raw memory surprise, or ``None``.
            k: Top-K budget per chunk (defaults to ``default_k``; clamped to ``T*R``).
            normalize: online z-score the signals (set ``False`` if already normalized).
            update_state: update normalizer statistics and staleness counters.
        """
        ref = e_jepa if e_jepa is not None else e_sobel
        if ref is None:
            raise ValueError("At least one of e_jepa / e_sobel must be provided")
        B, T, R = ref.shape
        if R != self.num_regions:
            raise ValueError(f"Expected R={self.num_regions} regions, got {R}")
        device = ref.device
        self._ensure_state(B, device)
        staleness = self.chunk_staleness(T).to(ref.dtype)

        k = self.default_k if k is None else int(k)
        if self.arm == "A-dense":
            k = T * R
        k = max(1, min(k, T * R))

        if self.arm in DETERMINISTIC_ARMS:
            scores = self.deterministic_scores(B, T, k, device).to(ref.dtype)
            p_cut = torch.zeros(B, T, device=device, dtype=ref.dtype)
        else:
            scores, p_cut = self.compute_scores(
                e_jepa, e_sobel, mem_surprise, staleness, normalize=normalize, update_stats=update_state
            )

        flat = scores.flatten(1)
        weights = torch.softmax(flat, dim=-1).view(B, T, R)
        topk_idx = self._select_topk(flat, k, T)
        topk_idx, _ = topk_idx.sort(dim=-1)  # group by frame for packed per-frame attention
        topk_t = torch.div(topk_idx, R, rounding_mode="floor")
        topk_r = topk_idx % R
        selected = torch.zeros(B, T * R, dtype=torch.bool, device=device)
        selected.scatter_(1, topk_idx, True)
        selected = selected.view(B, T, R)
        counts_per_frame = selected.sum(dim=-1)  # [B, T] int64
        attn_sq_sum = counts_per_frame.float().pow(2).sum(dim=-1)  # [B]

        if update_state:
            self._update_staleness(selected)

        return RoutingOutput(
            scores=scores,
            weights=weights,
            topk_indices=topk_idx,
            topk_t=topk_t,
            topk_r=topk_r,
            p_cut=p_cut,
            staleness=staleness,
            selected_mask=selected,
            counts_per_frame=counts_per_frame,
            attn_sq_sum=attn_sq_sum,
        )


def _coprime_step(n: int) -> int:
    """A step ~ n * golden ratio that is coprime with ``n`` (spatially spread permutation)."""
    if n <= 2:
        return 1
    start = max(1, int(round(n * 0.6180339887)))
    for delta in range(n):
        for cand in (start + delta, start - delta):
            if 0 < cand < n and math.gcd(cand, n) == 1:
                return cand
    return 1
