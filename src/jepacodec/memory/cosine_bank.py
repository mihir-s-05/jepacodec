"""Arm E-lite: Cosine Novelty Bank.

A per-batch-element bank of L2-normalised prototypes in ``mem_dim``.
For each frame (in temporal order, so familiarity builds up *within* a chunk):

* ``surprise[b, t, r] = 1 - max_j cos(proj(z[b, t, r]), bank[b, j])``
  (1.0 when the bank is empty),
* novel entries (surprise > ``insert_threshold``, intra-frame de-duplicated)
  are written FIFO; familiar entries EMA-refresh their best-matching prototype,
* a slot readout ``[B, M, mem_dim]`` is pooled with surprise-weighted slot
  attention and smoothed with an EMA over frames.

The bank is purely content-addressed: it has no notion of *where* a pattern
appears, so a familiar object that relocates is (by design) NOT surprising here.
Titans MAC (Arm E) adds relational keys to catch that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import MemoryConfig


@dataclass
class MemoryOutput:
    surprise: Tensor  # [B, T, R]
    readout: Tensor  # [B, M, mem_dim]


def _semi_orthogonal_(weight: Tensor, seed: int) -> None:
    out_f, in_f = weight.shape
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(max(out_f, in_f), min(out_f, in_f), generator=gen)
    q, _ = torch.linalg.qr(a)
    w = q if out_f >= in_f else q.t()
    with torch.no_grad():
        weight.copy_(w[:out_f, :in_f])


class CosineNoveltyBank(nn.Module):
    def __init__(
        self,
        cfg: MemoryConfig | None = None,
        in_dim: int = 384,
        insert_threshold: float = 0.05,
        dedup_threshold: float = 0.05,
        ema_decay: float = 0.9,
        readout_decay: float = 0.8,
        readout_temp: float = 0.1,
        seed: int = 0,
    ):
        super().__init__()
        self.cfg = cfg or MemoryConfig(kind="cosine")
        m = self.cfg.mem_dim
        self.in_dim = in_dim
        self.mem_dim = m
        self.bank_size = self.cfg.bank_size
        self.num_readout = self.cfg.num_readout_tokens
        self.insert_threshold = insert_threshold
        self.dedup_threshold = dedup_threshold
        self.ema_decay = ema_decay
        self.readout_decay = readout_decay
        self.readout_temp = readout_temp
        self.proj = nn.Linear(in_dim, m, bias=False)
        _semi_orthogonal_(self.proj.weight, seed)
        slots = torch.empty(self.num_readout, m)
        _semi_orthogonal_(slots, seed + 1) if self.num_readout <= m else nn.init.normal_(slots)
        self.slots = nn.Parameter(F.normalize(slots, dim=-1))
        # runtime state (not persistent)
        self.bank: Tensor | None = None  # [B, N + 1, m]  (last row = dummy scatter sink)
        self.valid: Tensor | None = None  # [B, N + 1] bool
        self.ptr: Tensor | None = None  # [B] long
        self._filled: int = 0  # high-water mark of populated bank rows (avoids scanning empty slots)
        self.readout_state: Tensor | None = None  # [B, M, m]

    # ------------------------------------------------------------------ state
    def reset(self, batch_size: int, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> None:
        device = torch.device(device) if device is not None else self.proj.weight.device
        dtype = dtype or self.proj.weight.dtype
        n = self.bank_size
        self.bank = torch.zeros(batch_size, n + 1, self.mem_dim, device=device, dtype=dtype)
        self.valid = torch.zeros(batch_size, n + 1, dtype=torch.bool, device=device)
        self.ptr = torch.zeros(batch_size, dtype=torch.long, device=device)
        self._filled = 0
        self.readout_state = None

    @property
    def num_entries(self) -> Tensor:
        assert self.valid is not None
        return self.valid[:, : self.bank_size].sum(dim=-1)

    # ---------------------------------------------------------------- per frame
    def _frame(self, q: Tensor) -> Tensor:
        """q: [B, R, m] normalised queries for one frame -> surprise [B, R]; updates bank."""
        assert self.bank is not None and self.valid is not None and self.ptr is not None
        b, r, m = q.shape
        n = self.bank_size
        bank, valid = self.bank, self.valid
        active = self._filled
        if active > 0:
            sims = torch.einsum("brm,bnm->brn", q, bank[:, :active].to(q.dtype))
            sims = sims.masked_fill(~valid[:, None, :active], -float("inf"))
            max_sim, best = sims.max(dim=-1)  # [B, R]
            empty = ~valid[:, :active].any(dim=-1)  # [B]
            max_sim = torch.where(empty[:, None], torch.zeros_like(max_sim), max_sim)
            surprise = (1.0 - max_sim).clamp(0.0, 2.0)
            surprise = torch.where(empty[:, None], torch.ones_like(surprise), surprise)
        else:
            best = torch.zeros(b, r, dtype=torch.long, device=q.device)
            empty = torch.ones(b, dtype=torch.bool, device=q.device)
            surprise = torch.ones(b, r, dtype=q.dtype, device=q.device)

        with torch.no_grad():
            qd = q.detach().to(bank.dtype)
            s = surprise.detach()
            novel = s > self.insert_threshold  # [B, R]
            # intra-frame de-dup: drop r if an earlier novel r' in this frame is near-identical
            pair = torch.einsum("brm,bsm->brs", qd, qd)
            earlier = torch.ones(r, r, dtype=torch.bool, device=q.device).tril(-1)  # s < r
            dup = ((pair > 1.0 - self.dedup_threshold) & earlier[None] & novel[:, None, :]).any(dim=-1)
            insert = novel & ~dup
            # FIFO insertion via cumsum positions; non-inserted rows go to the dummy sink row n.
            rank = insert.long().cumsum(dim=-1) - 1
            pos = (self.ptr[:, None] + rank) % n
            pos = torch.where(insert, pos, torch.full_like(pos, n))
            # familiar rows EMA-refresh their matched prototype (averaged per matched slot to avoid overshoot)
            familiar = ~novel & ~empty[:, None]
            upd_idx = torch.where(familiar, best, torch.full_like(best, n))
            fam_f = familiar.to(bank.dtype)
            counts = torch.zeros(b, n + 1, dtype=bank.dtype, device=q.device).scatter_add(1, upd_idx, fam_f)
            delta = (1.0 - self.ema_decay) * (qd - torch.gather(bank, 1, upd_idx[..., None].expand(-1, -1, m)))
            delta = delta * fam_f[..., None]
            sum_delta = torch.zeros_like(bank).scatter_add(1, upd_idx[..., None].expand(-1, -1, m), delta)
            new_bank = bank + sum_delta / counts.clamp_min(1.0)[..., None]
            touched = counts > 0
            new_bank = torch.where(touched[..., None], F.normalize(new_bank, dim=-1), new_bank)
            new_bank = new_bank.scatter(1, pos[..., None].expand(-1, -1, m), qd)
            new_valid = valid.scatter(1, pos, insert)
            new_valid[:, n] = False
            n_ins = insert.sum(dim=-1)
            self.bank = new_bank
            self.valid = new_valid
            self._filled = min(n, self._filled + int(n_ins.max().item()))
            self.ptr = (self.ptr + n_ins) % n
        return surprise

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
        if self.bank is None or self.bank.shape[0] != b or self.bank.device != z.device:
            self.reset(b, z.device, z.dtype)
        q_all = F.normalize(self.proj(z.to(self.proj.weight.dtype)), dim=-1)  # [B, T, R, m]
        surprises = []
        for ti in range(t):
            q = q_all[:, ti]
            s = self._frame(q)
            ro = self._readout(q, s)
            if self.readout_state is None:
                self.readout_state = ro
            else:
                self.readout_state = F.normalize(
                    self.readout_decay * self.readout_state.detach() + (1 - self.readout_decay) * ro, dim=-1
                )
            surprises.append(s)
        return MemoryOutput(surprise=torch.stack(surprises, dim=1), readout=self.readout_state)

    forward = step_chunk


__all__ = ["MemoryOutput", "CosineNoveltyBank"]
_ = math  # keep import for downstream monkeypatching convenience
