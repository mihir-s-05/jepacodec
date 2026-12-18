"""Arm E: Titans-style Memory-As-Context (MAC) neural associative memory.

A per-batch-item 2-layer MLP fast-weight memory

    M(k) = W2 . silu(W1 k + b1) + b2,        k, M(k) in R^{mem_dim}

is written at test time, frame by frame, by gradient descent with momentum and
a forget gate on the associative loss ``l_{t,r} = 1/2 ||M(k_{t,r}) - v_{t,r}||^2``:

    S_t = eta * S_{t-1} - theta * clip(mean_r grad_M l_{t,r})
    M_t = (1 - alpha) * M_{t-1} + S_t                    (forget_to_init=False)
    M_t = M_0 + (1 - alpha) * (M_{t-1} - M_0) + S_t      (forget_to_init=True, default)

The default applies the forget gate to the *written delta* rather than to the
whole memory: decaying towards zero erases the random-feature first layer of the
initial memory ``M_0`` (||h1|| roughly halves in ~30 frames at alpha=0.02), which
collapses capacity on long streams. Both variants are exact to the formula above.

Keys are *relational* and translation-invariant (``use_ring_context=True``):
``k_{t,r} = normalize(W_k [ring_{t,r} ; scene_t])`` where ``ring_{t,r}`` is the
mean latent of the 3x3 spatial neighbours of region ``r`` (centre excluded,
normalised by the actual neighbour count at borders) and ``scene_t`` is the
frame-mean latent. Values are content: ``v_{t,r} = normalize(W_v z_{t,r})``.
The memory therefore learns "what belongs *here*, given the surroundings and the
scene", so a familiar object that relocates is surprising, unlike the purely
content-addressed :class:`~jepacodec.memory.cosine_bank.CosineNoveltyBank`.

Surprise is the exact per-region Frobenius norm of the memory gradient, computed
in closed form from rank-1 structure (no ``[B, T, R, out, in]`` tensor):

    d2 = M(k) - v,  h1 = silu(a1),  d1 = (d2 W2) * silu'(a1)
    ||grad_W2||_F^2 = ||d2||^2 ||h1||^2      ||grad_b2||^2 = ||d2||^2
    ||grad_W1||_F^2 = ||d1||^2 ||k||^2       ||grad_b1||^2 = ||d1||^2
    s[b, t, r] = sqrt(sum + 1e-12)

Surprise for frame ``t`` is measured against the memory *before* it is written
with frame ``t`` (predictive surprise). The MAC readout queries the updated
memory with ``normalize(queries + P_s scene_t)`` -> ``[B, num_readout_tokens, mem_dim]``.

Fast-weight state is detached between frames (test-time learning); keys, values,
surprise and readout stay differentiable w.r.t. ``W_k``, ``W_v``, the readout
queries / scene projection and the meta-learned memory initialisation for the
first frame of a fresh state.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import GridConfig, MemoryConfig
from .cosine_bank import MemoryOutput, _semi_orthogonal_


def _silu_and_grad(a: Tensor) -> tuple[Tensor, Tensor]:
    """silu(a) and its exact derivative sigmoid(a) * (1 + a * (1 - sigmoid(a)))."""
    sig = torch.sigmoid(a)
    return a * sig, sig * (1.0 + a * (1.0 - sig))


class TitansMACMemory(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        mem_dim: int = 256,
        hidden_dim: int = 512,
        grid_h: int = 8,
        grid_w: int = 8,
        num_readout_tokens: int = 8,
        lr: float = 0.015,
        momentum: float = 0.5,
        forget: float = 0.005,
        use_ring_context: bool = True,
        grad_clip: float = 5.0,
        seed: int = 0,
        forget_to_init: bool = True,
        w1_init_scale: float = 2.5,
        w2_init_scale: float = 0.05,
        b1_init_bias: float = -2.5,
        pos_weight: float = 0.65,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.mem_dim = mem_dim
        self.hidden_dim = hidden_dim
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.num_regions = grid_h * grid_w
        self.num_readout = num_readout_tokens
        self.lr = lr
        self.momentum = momentum
        self.forget = forget
        self.use_ring_context = use_ring_context
        self.grad_clip = grad_clip
        self.forget_to_init = forget_to_init
        self.pos_weight = float(pos_weight)

        # key: decorrelated [centered_ring ; scene] + smooth spatial basis -> mem_dim; value: content -> mem_dim
        self.W_k = nn.Linear(2 * embed_dim, mem_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, mem_dim, bias=False)
        self.scene_proj = nn.Linear(embed_dim, mem_dim, bias=False)
        _semi_orthogonal_(self.W_k.weight, seed)
        _semi_orthogonal_(self.W_v.weight, seed + 1)
        _semi_orthogonal_(self.scene_proj.weight, seed + 2)
        with torch.no_grad():
            self.scene_proj.weight.mul_(0.5)
        q = torch.empty(num_readout_tokens, mem_dim)
        _semi_orthogonal_(q, seed + 3) if num_readout_tokens <= mem_dim else nn.init.normal_(q)
        self.readout_queries = nn.Parameter(F.normalize(q, dim=-1))

        # Per-slot orthogonal spatial basis decorrelates uniform wall/floor regions inside a room.
        pos = torch.empty(self.num_regions, mem_dim)
        _semi_orthogonal_(pos, seed + 5) if self.num_regions <= mem_dim else nn.init.normal_(pos)
        self.pos_embed = nn.Parameter(F.normalize(pos, dim=-1))

        # meta-learned initial memory M_0: sparse-distributed SiLU (w1_scale=2.5, b1=-2.5) activates
        # ~15-20% selective hidden units per key, preventing catastrophic interference across scenes.
        gen = torch.Generator().manual_seed(seed + 4)
        self.W1_init = nn.Parameter(torch.randn(hidden_dim, mem_dim, generator=gen) * w1_init_scale)
        self.b1_init = nn.Parameter(torch.full((hidden_dim,), float(b1_init_bias)))
        self.W2_init = nn.Parameter(torch.randn(mem_dim, hidden_dim, generator=gen) * (w2_init_scale / math.sqrt(hidden_dim)))
        self.b2_init = nn.Parameter(torch.zeros(mem_dim))

        # runtime state (not persistent): per-batch fast weights and momentum
        self.W1: Tensor | None = None  # [B, H, m]
        self.b1: Tensor | None = None  # [B, H]
        self.W2: Tensor | None = None  # [B, m, H]
        self.b2: Tensor | None = None  # [B, m]
        self.S: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        ones = torch.ones(1, 1, grid_h, grid_w)
        cnt = F.avg_pool2d(ones, kernel_size=3, stride=1, padding=1, count_include_pad=True) * 9.0 - 1.0
        self.register_buffer("_ring_inv_cnt", 1.0 / cnt.clamp_min(1.0), persistent=False)

    @classmethod
    def from_config(cls, cfg: MemoryConfig, embed_dim: int, grid: GridConfig | None = None, **kw) -> "TitansMACMemory":
        grid = grid or GridConfig()
        return cls(
            embed_dim=embed_dim,
            mem_dim=cfg.mem_dim,
            hidden_dim=cfg.hidden_dim,
            grid_h=grid.grid_h,
            grid_w=grid.grid_w,
            num_readout_tokens=cfg.num_readout_tokens,
            lr=cfg.titans_lr,
            momentum=cfg.titans_momentum,
            forget=cfg.titans_forget,
            use_ring_context=cfg.use_ring_context,
            **kw,
        )

    # ------------------------------------------------------------------ state
    def reset(self, batch_size: int, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> None:
        """Start every batch item from the (learnable) initial memory with zero momentum."""
        device = torch.device(device) if device is not None else self.W1_init.device
        dtype = dtype or self.W1_init.dtype

        def tile(p: Tensor) -> Tensor:
            return p.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, *p.shape)

        # Keep the graph to the init params so outer training can reach them via frame 0.
        self.W1, self.b1 = tile(self.W1_init), tile(self.b1_init)
        self.W2, self.b2 = tile(self.W2_init), tile(self.b2_init)
        self.S = tuple(torch.zeros_like(x, requires_grad=False) for x in (self.W1, self.b1, self.W2, self.b2))  # type: ignore[assignment]

    def _ensure_state(self, b: int, device: torch.device) -> None:
        if self.W1 is None or self.W1.shape[0] != b or self.W1.device != device:
            self.reset(b, device)

    # ------------------------------------------------------- keys and values
    def ring_context(self, z: Tensor) -> Tensor:
        """Mean of the 3x3 spatial neighbours (centre excluded). z: [..., R, D] -> [..., R, D]."""
        lead = z.shape[:-2]
        r, d = z.shape[-2:]
        gh, gw = self.grid_h, self.grid_w
        if r != gh * gw:
            raise ValueError(f"expected R={gh * gw} regions on a {gh}x{gw} grid, got {r}")
        x = z.reshape(-1, gh, gw, d).permute(0, 3, 1, 2)  # [N, D, gh, gw]
        # avg_pool with zero padding (count_include_pad=True) gives 3x3 sum / 9
        nb_sum = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1, count_include_pad=True) * 9.0 - x
        ring = nb_sum * self._ring_inv_cnt.to(device=z.device, dtype=z.dtype)
        return ring.permute(0, 2, 3, 1).reshape(*lead, r, d)

    def keys_values(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """z: [B, T, R, D] -> (k [B, T, R, m], v [B, T, R, m], scene [B, T, D])."""
        scene = z.mean(dim=-2)  # [B, T, D]
        scene_exp = scene.unsqueeze(-2).expand_as(z)
        if self.use_ring_context:
            ring = self.ring_context(z)
            # Center ring relative to scene so all regions in a room do not collapse to one cone.
            ctx = F.normalize(ring - scene_exp, dim=-1)
            scene_n = F.normalize(scene_exp, dim=-1)
            key_raw = self.W_k(torch.cat([ctx, scene_n], dim=-1))
            if self.pos_weight > 0.0:
                key_raw = key_raw + self.pos_weight * self.pos_embed.to(key_raw.dtype).view(1, 1, self.num_regions, -1)
        else:
            key_raw = self.W_k(torch.cat([z, scene_exp], dim=-1))
        k = F.normalize(key_raw, dim=-1)
        v = F.normalize(self.W_v(z), dim=-1)
        return k, v, scene

    # ------------------------------------------------------------- memory MLP
    def memory_forward(self, k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """k: [B, N, m] -> (out [B, N, m], h1 [B, N, H], silu'(a1) [B, N, H]) with the current state."""
        assert self.W1 is not None and self.b1 is not None and self.W2 is not None and self.b2 is not None
        a1 = torch.baddbmm(self.b1.unsqueeze(1), k, self.W1.transpose(1, 2))
        h1, dh1 = _silu_and_grad(a1)
        out = torch.baddbmm(self.b2.unsqueeze(1), h1, self.W2.transpose(1, 2))
        return out, h1, dh1

    def _deltas(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Backprop signals of l = 1/2||M(k)-v||^2: (d2 [B,N,m], h1 [B,N,H], d1 [B,N,H])."""
        assert self.W2 is not None
        out, h1, dh1 = self.memory_forward(k)
        d2 = out - v
        d1 = torch.bmm(d2, self.W2) * dh1
        return d2, h1, d1

    def compute_per_region_grad_norm(self, k: Tensor, v: Tensor) -> Tensor:
        """Exact per-region ||grad_{W1,b1,W2,b2} 1/2||M(k)-v||^2||_F. k, v: [B, N, m] -> [B, N]."""
        d2, h1, d1 = self._deltas(k, v)
        return self._grad_norm_from_deltas(k, d2, h1, d1)

    @staticmethod
    def _grad_norm_from_deltas(k: Tensor, d2: Tensor, h1: Tensor, d1: Tensor) -> Tensor:
        d2_sq = d2.pow(2).sum(-1)
        d1_sq = d1.pow(2).sum(-1)
        norm_sq = d2_sq * h1.pow(2).sum(-1) + d1_sq * k.pow(2).sum(-1) + d2_sq + d1_sq
        return torch.sqrt(norm_sq + 1e-12)

    @torch.no_grad()
    def _write(self, k: Tensor, v: Tensor, deltas: tuple[Tensor, Tensor, Tensor] | None = None) -> None:
        """One momentum + forget-gate step on the mean (over regions) associative loss."""
        assert self.S is not None
        n = k.shape[1]
        d2, h1, d1 = self._deltas(k, v) if deltas is None else deltas
        g_w2 = torch.bmm(d2.transpose(1, 2), h1) / n  # [B, m, H]
        g_b2 = d2.mean(dim=1)  # [B, m]
        g_w1 = torch.bmm(d1.transpose(1, 2), k) / n  # [B, H, m]
        g_b1 = d1.mean(dim=1)  # [B, H]
        grads = (g_w1, g_b1, g_w2, g_b2)
        if self.grad_clip is not None and self.grad_clip > 0:
            total = torch.sqrt(sum(g.pow(2).flatten(1).sum(-1) for g in grads))  # [B]
            scale = (self.grad_clip / (total + 1e-6)).clamp(max=1.0)
            grads = tuple(g * scale.view(-1, *([1] * (g.dim() - 1))) for g in grads)
        params = (self.W1, self.b1, self.W2, self.b2)
        new_s = tuple(self.momentum * s - self.lr * g for s, g in zip(self.S, grads))
        if self.forget_to_init:  # forget gate on the written delta: M_t - M_0 = (1-a)(M_{t-1} - M_0) + S_t
            inits = tuple(x.to(params[0]).detach() for x in (self.W1_init, self.b1_init, self.W2_init, self.b2_init))
            new_p = tuple(m0 + (1.0 - self.forget) * (p.detach() - m0) + s for p, m0, s in zip(params, inits, new_s))
        else:
            new_p = tuple((1.0 - self.forget) * p.detach() + s for p, s in zip(params, new_s))
        self.S = new_s  # type: ignore[assignment]
        self.W1, self.b1, self.W2, self.b2 = new_p

    def readout(self, scene: Tensor) -> Tensor:
        """scene: [B, D] -> MAC context tokens [B, num_readout_tokens, mem_dim] from the current memory."""
        q = F.normalize(self.readout_queries.to(scene.dtype).unsqueeze(0) + self.scene_proj(scene).unsqueeze(1), dim=-1)
        out, _, _ = self.memory_forward(q)
        return out

    # ---------------------------------------------------------------- chunk API
    def step_chunk(self, z: Tensor) -> MemoryOutput:
        """z: [B, T, R, D] -> MemoryOutput(surprise [B, T, R], readout [B, M, mem_dim])."""
        b, t, r, _ = z.shape
        self._ensure_state(b, z.device)
        z = z.to(self.W_k.weight.dtype)
        k_all, v_all, scene = self.keys_values(z)  # batched over T and R
        surprises = []
        for ti in range(t):  # frame-by-frame recurrence only; R is fully batched
            k, v = k_all[:, ti], v_all[:, ti]
            d2, h1, d1 = self._deltas(k, v)
            surprises.append(self._grad_norm_from_deltas(k, d2, h1, d1))
            self._write(k.detach(), v.detach(), deltas=(d2.detach(), h1.detach(), d1.detach()))
        return MemoryOutput(surprise=torch.stack(surprises, dim=1), readout=self.readout(scene[:, -1]))

    forward = step_chunk


__all__ = ["MemoryOutput", "TitansMACMemory"]
