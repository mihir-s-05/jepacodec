"""Arm E-scene: scene-conditioned nonparametric memory (two-stage retrieval).

A per-batch-element FIFO bank of up to ``bank_size`` stored *scenes*. Each scene
keeps an L2-normalised pooled key ``[mem_dim]`` and an L2-normalised per-region
layout grid ``[R, mem_dim]``. For each frame ``t`` (in temporal order):

1. ``q = normalize(proj(z_t))`` ``[B, R, m]`` and ``scene_q = normalize(mean_r q)``.
2. **Scene retrieval.** ``best_sim = max_s cos(scene_q, key_s)`` (0 if the bank is
   empty) and ``appearance_novelty = clamp(1 - best_sim, 0, 2)`` (1 if empty).
3. **Motion-compensated local comparison.** Against the best-matching stored grid,
   ``local_max_sim[b, r] = max_{|dy|,|dx| <= radius} cos(q[b, r], grid[b, y+dy, x+dx])``
   (edge-clamped), ``scene_change = clamp(1 - local_max_sim, 0, 2)``.
4. **Combine.** Unfamiliar scene (``best_sim < match_threshold`` or empty bank):
   ``surprise = appearance_novelty`` broadcast over regions and the scene is inserted
   FIFO. Familiar scene: ``surprise = scene_change`` (near 0 on unchanged *and* on
   small camera shifts, high only on genuinely changed / relocated regions), and the
   matched scene is slowly EMA-refreshed on low-change regions only, so a relocated
   object does not instantly overwrite the remembered layout.

Unlike the content-addressed cosine bank (E-lite), a familiar object appearing in a
new place within a familiar scene *is* surprising; unlike Titans MAC with a fixed
positional key, a small global translation is *not*.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import GridConfig, MemoryConfig
from .cosine_bank import MemoryOutput, _semi_orthogonal_


class SceneConditionedMemory(nn.Module):
    def __init__(
        self,
        in_dim: int = 384,
        mem_dim: int = 256,
        grid_h: int = 8,
        grid_w: int = 8,
        bank_size: int = 128,
        match_threshold: float = 0.85,
        search_radius: int = 1,
        num_readout_tokens: int = 8,
        ema_decay: float = 0.95,
        refresh_change_threshold: float = 0.15,
        readout_decay: float = 0.8,
        readout_temp: float = 0.1,
        seed: int = 0,
    ):
        super().__init__()
        if bank_size < 1:
            raise ValueError(f"bank_size must be >= 1, got {bank_size}")
        if search_radius < 0:
            raise ValueError(f"search_radius must be >= 0, got {search_radius}")
        self.in_dim = int(in_dim)
        self.mem_dim = int(mem_dim)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.num_regions = self.grid_h * self.grid_w
        self.bank_size = int(bank_size)
        self.match_threshold = float(match_threshold)
        self.search_radius = int(search_radius)
        self.num_readout = int(num_readout_tokens)
        self.ema_decay = float(ema_decay)
        self.refresh_change_threshold = float(refresh_change_threshold)
        self.readout_decay = float(readout_decay)
        self.readout_temp = float(readout_temp)

        self.proj = nn.Linear(self.in_dim, self.mem_dim, bias=False)
        _semi_orthogonal_(self.proj.weight, seed)
        slots = torch.empty(self.num_readout, self.mem_dim)
        if self.num_readout <= self.mem_dim:
            _semi_orthogonal_(slots, seed + 1)
        else:
            slots.normal_(generator=torch.Generator().manual_seed(seed + 1))
        self.slots = nn.Parameter(F.normalize(slots, dim=-1))

        # runtime state (not persistent)
        self.scene_keys: Tensor | None = None  # [B, S, m]
        self.scene_grids: Tensor | None = None  # [B, S, R, m]
        self.valid: Tensor | None = None  # [B, S] bool
        self.ptr: Tensor | None = None  # [B] long
        self._filled: int = 0  # high-water mark of populated slots across the batch
        self.readout_state: Tensor | None = None  # [B, M, m]
        # diagnostics of the last processed chunk
        self.last_appearance_novelty: Tensor | None = None  # [B, T]
        self.last_scene_change: Tensor | None = None  # [B, T, R]
        self.last_scene_match: Tensor | None = None  # [B, T] bool (familiar scene)
        self.last_best_sim: Tensor | None = None  # [B, T]

    @classmethod
    def from_config(
        cls, cfg: MemoryConfig, embed_dim: int, grid: GridConfig | None = None, **kw
    ) -> "SceneConditionedMemory":
        grid = grid or GridConfig()
        params = dict(
            in_dim=embed_dim,
            mem_dim=cfg.mem_dim,
            grid_h=grid.grid_h,
            grid_w=grid.grid_w,
            bank_size=int(getattr(cfg, "scene_bank_size", 128)),
            match_threshold=float(getattr(cfg, "scene_match_threshold", 0.85)),
            search_radius=int(getattr(cfg, "scene_search_radius", 1)),
            num_readout_tokens=cfg.num_readout_tokens,
        )
        params.update(kw)
        return cls(**params)

    # ------------------------------------------------------------------ state
    def reset(self, batch_size: int, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> None:
        device = torch.device(device) if device is not None else self.proj.weight.device
        dtype = dtype or self.proj.weight.dtype
        s, r, m = self.bank_size, self.num_regions, self.mem_dim
        self.scene_keys = torch.zeros(batch_size, s, m, device=device, dtype=dtype)
        self.scene_grids = torch.zeros(batch_size, s, r, m, device=device, dtype=dtype)
        self.valid = torch.zeros(batch_size, s, dtype=torch.bool, device=device)
        self.ptr = torch.zeros(batch_size, dtype=torch.long, device=device)
        self._filled = 0
        self.readout_state = None
        self.last_appearance_novelty = None
        self.last_scene_change = None
        self.last_scene_match = None
        self.last_best_sim = None

    @property
    def num_scenes(self) -> Tensor:
        assert self.valid is not None
        return self.valid.sum(dim=-1)

    # ---------------------------------------------------------------- helpers
    def local_max_similarity(self, q: Tensor, grid: Tensor) -> Tensor:
        """Motion-compensated similarity.

        q, grid: ``[B, R, m]`` (L2-normalised) -> ``[B, R]`` max cosine of ``q[b, r]`` over the
        ``(2*radius+1)^2`` edge-clamped neighbourhood of ``r`` in ``grid``.
        """
        b, r, m = q.shape
        gh, gw, rad = self.grid_h, self.grid_w, self.search_radius
        if rad == 0:
            return (q * grid).sum(dim=-1)
        g = grid.transpose(1, 2).reshape(b, m, gh, gw)
        g = F.pad(g, (rad, rad, rad, rad), mode="replicate")  # edge clamp
        k = 2 * rad + 1
        nb = F.unfold(g, kernel_size=k).view(b, m, k * k, r)  # [B, m, k*k, R]
        sims = torch.einsum("brm,bmkr->brk", q, nb.to(q.dtype))
        return sims.max(dim=-1).values

    def _frame(self, q: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """q: [B, R, m] -> (surprise [B,R], appearance_novelty [B], scene_change [B,R], familiar [B], best_sim [B])."""
        assert self.scene_keys is not None and self.scene_grids is not None
        assert self.valid is not None and self.ptr is not None
        b, r, m = q.shape
        bidx = torch.arange(b, device=q.device)
        scene_q = F.normalize(q.mean(dim=1), dim=-1)  # [B, m]

        # Stage 1: scene retrieval (scan only the populated prefix [:filled]).
        filled = self._filled
        if filled == 0:
            empty = torch.ones(b, dtype=torch.bool, device=q.device)
            best_sim = torch.zeros(b, device=q.device, dtype=q.dtype)
            best_idx = torch.zeros(b, dtype=torch.long, device=q.device)
            appearance_novelty = torch.ones(b, device=q.device, dtype=q.dtype)
            scene_change = torch.ones(b, r, device=q.device, dtype=q.dtype)
            familiar = torch.zeros(b, dtype=torch.bool, device=q.device)
            surprise = torch.ones(b, r, device=q.device, dtype=q.dtype)
        else:
            valid_active = self.valid[:, :filled]
            empty = ~valid_active.any(dim=-1)  # [B]
            sims = torch.einsum("bm,bsm->bs", scene_q, self.scene_keys[:, :filled].to(q.dtype))
            sims = sims.masked_fill(~valid_active, -float("inf"))
            best_sim, best_idx = sims.max(dim=-1)
            best_sim = torch.where(empty, torch.zeros_like(best_sim), best_sim)
            appearance_novelty = (1.0 - best_sim).clamp(0.0, 2.0)
            appearance_novelty = torch.where(empty, torch.ones_like(appearance_novelty), appearance_novelty)

            # Stage 2: motion-compensated local comparison with the best stored scene.
            best_grid = self.scene_grids[bidx, best_idx]  # [B, R, m] (fancy-index copy)
            local_max = self.local_max_similarity(q, best_grid)
            scene_change = (1.0 - local_max).clamp(0.0, 2.0)
            scene_change = torch.where(empty[:, None], torch.ones_like(scene_change), scene_change)

            familiar = (~empty) & (best_sim >= self.match_threshold)  # [B]
            surprise = torch.where(familiar[:, None], scene_change, appearance_novelty[:, None].expand(b, r))

        with torch.no_grad():
            qd = q.detach().to(self.scene_grids.dtype)
            sqd = scene_q.detach().to(self.scene_keys.dtype)
            # Only clone scene_keys if autograd saved it for backward; scene_grids is never
            # aliased by best_grid (fancy indexing makes a copy) so in-place update is always safe.
            keys = self.scene_keys.clone() if q.requires_grad else self.scene_keys
            grids = self.scene_grids
            valid = self.valid
            # Familiar: slow EMA refresh of the matched scene, only on low-change regions.
            if bool(familiar.any()):
                fb = bidx[familiar]
                fi = best_idx[familiar]
                old_grid = grids[fb, fi]  # [F, R, m]
                low = (scene_change.detach()[familiar] < self.refresh_change_threshold).unsqueeze(-1)
                blended = F.normalize(self.ema_decay * old_grid + (1.0 - self.ema_decay) * qd[familiar], dim=-1)
                grids[fb, fi] = torch.where(low, blended, old_grid)
                keys[fb, fi] = F.normalize(
                    self.ema_decay * keys[fb, fi] + (1.0 - self.ema_decay) * sqd[familiar], dim=-1
                )
            # Unfamiliar: FIFO insertion of the new scene.
            insert = ~familiar
            if bool(insert.any()):
                ib = bidx[insert]
                ip = self.ptr[insert]
                keys[ib, ip] = sqd[insert]
                grids[ib, ip] = qd[insert]
                valid[ib, ip] = True
                self._filled = max(self._filled, int(ip.max().item()) + 1)
            self.scene_keys = keys
            self.ptr = torch.where(insert, (self.ptr + 1) % self.bank_size, self.ptr)
        return surprise, appearance_novelty, scene_change, familiar, best_sim

    def _readout(self, q: Tensor, surprise: Tensor) -> Tensor:
        """Surprise-weighted slot attention pooling: [B, R, m], [B, R] -> [B, M, m]."""
        logits = torch.einsum("km,brm->bkr", self.slots.to(q.dtype), q) / self.readout_temp
        logits = logits + torch.log(surprise.clamp_min(0) + 1e-3)[:, None, :]
        attn = logits.softmax(dim=-1)
        return F.normalize(torch.einsum("bkr,brm->bkm", attn, q), dim=-1)

    # ---------------------------------------------------------------- chunk API
    def step_chunk(self, z: Tensor) -> MemoryOutput:
        """z: [B, T, R, D] -> MemoryOutput(surprise [B, T, R], readout [B, M, mem_dim])."""
        b, t, r, _ = z.shape
        if r != self.num_regions:
            raise ValueError(f"expected R={self.num_regions} regions, got {r}")
        if self.scene_keys is None or self.scene_keys.shape[0] != b or self.scene_keys.device != z.device:
            self.reset(b, z.device, self.proj.weight.dtype)
        q_all = F.normalize(self.proj(z.to(self.proj.weight.dtype)), dim=-1)  # [B, T, R, m]
        surprises, novs, changes, matches, bests = [], [], [], [], []
        for ti in range(t):
            q = q_all[:, ti]
            s, nov, chg, fam, best = self._frame(q)
            ro = self._readout(q, s)
            if self.readout_state is None:
                self.readout_state = ro
            else:
                self.readout_state = F.normalize(
                    self.readout_decay * self.readout_state.detach() + (1 - self.readout_decay) * ro, dim=-1
                )
            surprises.append(s)
            novs.append(nov.detach())
            changes.append(chg.detach())
            matches.append(fam)
            bests.append(best.detach())
        self.last_appearance_novelty = torch.stack(novs, dim=1)
        self.last_scene_change = torch.stack(changes, dim=1)
        self.last_scene_match = torch.stack(matches, dim=1)
        self.last_best_sim = torch.stack(bests, dim=1)
        return MemoryOutput(surprise=torch.stack(surprises, dim=1), readout=self.readout_state)

    forward = step_chunk


__all__ = ["SceneConditionedMemory"]
