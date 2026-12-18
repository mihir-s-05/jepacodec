"""Causal JEPA temporal predictor over peripheral region latents.

``z_pred[t] = z[t-1] + delta_net(z[:t])`` where ``delta_net``'s output head is
zero-initialised, so an untrained predictor is an exact persistence baseline
(``z_pred[t] == z[t-1]``) and Day-1 pilot diagnostics already yield sensible
prediction errors (they reduce to frame-to-frame latent change).

Architecture: ``num_layers`` factorised blocks, each = causal temporal
self-attention (per region, over frames) + spatial self-attention (per frame,
over regions) + MLP. Spatial mixing within frame ``s`` only uses ``z_s``, so the
output at sequence position ``s`` depends on ``z_{<=s}`` and is used to predict
``z_{s+1}`` -> strictly causal.

Cross-chunk context: pass ``prev_z`` as ``[B, R, D]`` (last frame of the
previous chunk) or ``[B, Tp, R, D]`` (several history frames). Without any
history, frame 0 has no prediction target context; we set ``z_pred[:, 0] =
z[:, 0]`` (error 0) and leave first-frame novelty to the memory module.

``persistence_only`` (default ``PeripheralConfig.persistence_only = True``): the
untrained predictor *is* exact persistence, so :meth:`forward` skips ``delta_net``
entirely (zero transformer matmuls) and returns ``z_pred[t] = z[t-1]``.
:meth:`loss` always runs the full ``delta_net`` path so a predictor can still be
trained; set ``persistence_only=False`` to use the trained delta at inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import GridConfig, PeripheralConfig


@dataclass
class PredictorOutput:
    z_pred: Tensor  # [B, T, R, D]
    error: Tensor  # [B, T, R]


def prediction_error(z_pred: Tensor, z: Tensor, metric: str = "cosine", eps: float = 1e-6) -> Tensor:
    """Per-region error [..., D] -> [...]."""
    if metric == "cosine":
        return 1.0 - F.cosine_similarity(z_pred, z, dim=-1, eps=eps)
    if metric == "l2":
        return (z_pred - z).pow(2).mean(dim=-1)
    if metric == "nmse":
        return (z_pred - z).pow(2).sum(-1) / (z.pow(2).sum(-1) + eps)
    raise ValueError(f"unknown error metric {metric!r}")


class _FactorisedBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm_t = nn.LayerNorm(dim)
        self.attn_t = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_s = nn.LayerNorm(dim)
        self.attn_s = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_m = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: Tensor, causal_mask: Tensor) -> Tensor:
        b, t, r, d = x.shape
        # temporal causal attention, per region
        xt = x.permute(0, 2, 1, 3).reshape(b * r, t, d)
        h = self.norm_t(xt)
        xt = xt + self.attn_t(h, h, h, attn_mask=causal_mask, need_weights=False)[0]
        x = xt.view(b, r, t, d).permute(0, 2, 1, 3)
        # spatial attention, per frame
        xs = x.reshape(b * t, r, d)
        h = self.norm_s(xs)
        xs = xs + self.attn_s(h, h, h, need_weights=False)[0]
        xs = xs + self.mlp(self.norm_m(xs))
        return xs.view(b, t, r, d)


class JEPATemporalPredictor(nn.Module):
    def __init__(
        self,
        cfg: PeripheralConfig | None = None,
        grid: GridConfig | None = None,
        max_len: int = 128,
        error_metric: str = "cosine",
        persistence_blend: bool = True,
        persistence_only: bool | None = None,
    ):
        super().__init__()
        self.cfg = cfg or PeripheralConfig()
        self.grid = grid or GridConfig()
        if persistence_only is None:
            persistence_only = getattr(self.cfg, "persistence_only", True)
        self.persistence_only = bool(persistence_only)
        d = self.cfg.embed_dim
        heads = self.cfg.predictor_heads if d % self.cfg.predictor_heads == 0 else 1
        self.dim = d
        self.max_len = max_len
        self.error_metric = error_metric
        self.persistence_blend = persistence_blend
        self.in_norm = nn.LayerNorm(d)
        self.time_embed = nn.Parameter(torch.zeros(max_len, d))
        self.region_embed = nn.Parameter(torch.zeros(self.grid.num_regions, d))
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        nn.init.trunc_normal_(self.region_embed, std=0.02)
        self.blocks = nn.ModuleList([_FactorisedBlock(d, heads) for _ in range(self.cfg.predictor_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, d)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def delta_net(self, ctx: Tensor) -> Tensor:
        """ctx [B, L, R, D] -> per-position delta [B, L, R, D] (causal in L)."""
        b, l, r, d = ctx.shape
        if l > self.max_len:
            raise ValueError(f"context length {l} exceeds max_len {self.max_len}")
        x = self.in_norm(ctx) + self.time_embed[:l].view(1, l, 1, d) + self.region_embed[:r].view(1, 1, r, d)
        mask = torch.triu(torch.ones(l, l, dtype=torch.bool, device=ctx.device), diagonal=1)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.out_norm(x))

    def forward(self, z: Tensor, prev_z: Tensor | None = None) -> PredictorOutput:
        """z: [B, T, R, D]; prev_z: optional [B, R, D] or [B, Tp, R, D] history."""
        if self.persistence_only:
            return self._forward_persistence(z, prev_z)
        return self._forward_net(z, prev_z)

    def _forward_persistence(self, z: Tensor, prev_z: Tensor | None = None) -> PredictorOutput:
        """Exact persistence baseline ``z_pred[t] = z[t-1]`` without touching ``delta_net``."""
        z_pred = torch.empty_like(z)
        if prev_z is not None:
            last = prev_z if prev_z.dim() == 3 else prev_z[:, -1]
            z_pred[:, 0] = last.to(z)
        else:
            z_pred[:, 0] = z[:, 0]
        if z.shape[1] > 1:
            z_pred[:, 1:] = z[:, :-1]
        error = prediction_error(z_pred, z, self.error_metric)
        if prev_z is None:
            error = torch.cat([torch.zeros_like(error[:, :1]), error[:, 1:]], dim=1)
        return PredictorOutput(z_pred=z_pred, error=error)

    def _forward_net(self, z: Tensor, prev_z: Tensor | None = None) -> PredictorOutput:
        """Full causal transformer path: ``z_pred = z[t-1] + delta_net(z[:t])``."""
        b, t, r, d = z.shape
        if prev_z is not None:
            hist = prev_z.unsqueeze(1) if prev_z.dim() == 3 else prev_z
            hist = hist.to(z)
            ctx = torch.cat([hist, z[:, :-1]], dim=1)  # position i predicts frame i - Tp + 1
            if ctx.shape[1] > self.max_len:
                ctx = ctx[:, -self.max_len :]
            delta = self.delta_net(ctx)[:, -t:]
            base = ctx[:, -t:]
            z_pred = base + delta if self.persistence_blend else delta
        else:
            z_pred_rest = z[:, :0]
            if t > 1:
                ctx = z[:, :-1]
                if ctx.shape[1] > self.max_len:
                    ctx = ctx[:, -self.max_len :]
                delta = self.delta_net(ctx)
                z_pred_rest = ctx + delta if self.persistence_blend else delta
            z_pred = torch.cat([z[:, :1], z_pred_rest], dim=1)
        error = prediction_error(z_pred, z, self.error_metric)
        if prev_z is None:
            error = torch.cat([torch.zeros_like(error[:, :1]), error[:, 1:]], dim=1)
        return PredictorOutput(z_pred=z_pred, error=error)

    def loss(self, z: Tensor, prev_z: Tensor | None = None, target: Tensor | None = None) -> Tensor:
        """JEPA training loss (smooth L1 vs. stop-grad target latents, frames with context only)."""
        out = self._forward_net(z, prev_z)  # always train the delta net
        tgt = (z if target is None else target).detach()
        start = 0 if prev_z is not None else 1
        if out.z_pred.shape[1] <= start:
            return z.new_zeros(())
        return F.smooth_l1_loss(out.z_pred[:, start:], tgt[:, start:])


__all__ = ["PredictorOutput", "JEPATemporalPredictor", "prediction_error"]
