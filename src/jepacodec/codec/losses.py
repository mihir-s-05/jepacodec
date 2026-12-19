"""Normalised, region-stratified losses and evaluation metrics for the Phase 2 codec.

All distances are computed in FP32 on features normalised by a frozen per-stream RMS
scale (:func:`compute_stream_scales`), so the 4 streams (final merged + 3 DeepStack levels)
contribute on comparable footing regardless of their raw magnitudes.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "CodecLoss",
    "EVAL_CATEGORIES",
    "compute_stream_scales",
    "feature_distance",
    "periph_change",
    "stratified_eval_metrics",
]

EVAL_CATEGORIES = (
    "currently_observed",
    "prev_obs_unchanged",
    "prev_obs_moved_or_changed",
    "never_observed",
    "post_cut",
    "overall_valid_unobserved",
    "overall_valid",
)


# --------------------------------------------------------------------------- primitives
@torch.no_grad()
def compute_stream_scales(teacher_streams_list: Sequence[Tensor], eps: float = 1e-6, *,
                          stream_dim: int | None = None) -> Tensor:
    """Frozen per-stream RMS scale ``[S]`` (FP32).

    ``stream_dim=None``: ``teacher_streams_list[s]`` holds stream ``s``'s features (any shape).
    Otherwise every tensor carries the streams along ``stream_dim`` (e.g. ``2`` for
    ``[B, T, S, H_m, W_m, D]`` clips) and the RMS is accumulated over the whole list.
    """
    if stream_dim is None:
        out = [x.detach().double().pow(2).mean().sqrt() for x in teacher_streams_list]
        return torch.stack(out).float().clamp_min(eps)
    sq: Tensor | None = None
    n = 0
    for x in teacher_streams_list:
        x = x.detach().double().movedim(stream_dim, 0)
        s = x.reshape(x.shape[0], -1).pow(2).sum(1)
        sq = s if sq is None else sq + s.to(sq.device)
        n += x[0].numel()
    if sq is None:
        raise ValueError("teacher_streams_list is empty")
    return (sq / max(n, 1)).sqrt().float().clamp_min(eps)


def _scale_view(scale: Tensor, pred: Tensor) -> Tensor:
    """Broadcast ``scale`` against ``pred[..., 0]``: ``[S]`` is placed on the stream axis of a
    ``[..., S, H_m, W_m, D]`` tensor; scalars / pre-shaped scales pass through."""
    s = scale.to(device=pred.device, dtype=torch.float32)
    if s.dim() == 1 and s.numel() > 1:
        if pred.dim() < 4 or pred.shape[-4] != s.numel():
            raise ValueError(f"cannot place scale [{s.numel()}] on pred {tuple(pred.shape)} (expected [..., S, H, W, D])")
        return s.view(-1, 1, 1)
    return s.reshape(()) if s.numel() == 1 else s


def feature_distance(
    pred: Tensor,
    target: Tensor,
    scale: Tensor,
    *,
    cos_weight: float = 0.25,
    norm_weight: float = 0.05,
    huber_delta: float = 1.0,
    eps: float = 1e-6,
) -> Tensor:
    """Per-token distance ``[...]`` (last dim reduced), FP32:
    ``Huber((p - t) / scale) + cos_weight (1 - cos) + norm_weight |log(|p| / |t|)|``."""
    p, t = pred.float(), target.float()
    s = _scale_view(scale, p)[..., None] + eps
    hub = F.huber_loss(p / s, t / s, reduction="none", delta=huber_delta).mean(-1)
    cos = F.cosine_similarity(p, t, dim=-1, eps=eps)
    lnorm = torch.log((p.norm(dim=-1) + eps) / (t.norm(dim=-1) + eps)).abs()
    return hub + cos_weight * (1.0 - cos) + norm_weight * lnorm


def periph_change(periph: Tensor) -> Tensor:
    """``[B, T, H, W, D_p] -> [B, T, H, W]`` cosine change ``1 - cos(z_t, z_{t-1})`` (0 at t=0)."""
    c = 1.0 - F.cosine_similarity(periph[:, 1:].float(), periph[:, :-1].float(), dim=-1, eps=1e-6)
    return torch.cat([torch.zeros_like(c[:, :1]), c], dim=1)


def _ever_observed_before(obs: Tensor, is_cut: Tensor | None) -> Tensor:
    """``[B, T, H, W]`` bool: observed at some earlier frame since the last cut (exclusive)."""
    B, T = obs.shape[:2]
    out = torch.zeros_like(obs)
    seen = torch.zeros_like(obs[:, 0])
    for t in range(T):
        if is_cut is not None:
            seen = seen & ~is_cut[:, t].view(B, 1, 1)
        out[:, t] = seen
        seen = seen | obs[:, t]
    return out


def _post_cut(obs: Tensor, is_cut: Tensor) -> Tensor:
    """Tokens at / after a cut that have not been observed since that cut (exclusive of t)."""
    B, T = obs.shape[:2]
    out = torch.zeros_like(obs)
    active = torch.zeros_like(obs[:, 0])
    for t in range(T):
        c = is_cut[:, t].view(B, 1, 1)
        active = torch.where(c, torch.ones_like(active), active)
        out[:, t] = active
        active = active & ~obs[:, t]
    return out


def _bt_valid(valid_grid: Tensor | None, obs: Tensor) -> Tensor:
    if valid_grid is None:
        return torch.ones_like(obs)
    v = valid_grid.to(obs.device).bool()
    if v.dim() == 2:
        v = v[None, None]
    elif v.dim() == 3:
        v = v[:, None]
    return v.expand_as(obs)


def _masked_mean(x: Tensor, m: Tensor) -> Tensor:
    m = m.to(x.dtype)
    return (x * m).sum() / m.sum().clamp_min(1.0)


def _detect_cuts(periph: Tensor, valid: Tensor, thresh: float = 0.45) -> Tensor:
    ch = periph_change(periph)  # [B, T, H, W]
    v = valid
    med = torch.where(v, ch, torch.full_like(ch, float("nan"))).flatten(2).nanmedian(dim=-1).values
    return torch.nan_to_num(med, nan=0.0) > thresh


# --------------------------------------------------------------------------- training loss
class CodecLoss(nn.Module):
    """Region-stratified normalised codec loss.

    ``1.0 L_missing + 0.5 L_observed + 0.25 L_prior_innovation + 0.20 L_past_only
    + 0.10 L_confidence + contrastive_weight L_contrastive``, where ``L_missing`` averages all
    valid unobserved tokens and adds ``high_detail_weight`` x the high-detail / changed subset
    and ``padding_weight`` x the padding tokens.
    """

    def __init__(
        self,
        stream_scales: Tensor,
        *,
        stream_weights: Sequence[float] | None = None,
        w_missing: float = 1.0,
        w_observed: float = 0.5,
        w_prior: float = 0.25,
        w_past: float = 0.20,
        w_conf: float = 0.10,
        contrastive_weight: float = 0.05,
        high_detail_weight: float = 0.5,
        padding_weight: float = 0.05,
        change_thresh: float = 0.15,
        sobel_quantile: float = 0.75,
        contrastive_temp: float = 0.1,
        contrastive_max_tokens: int = 512,
        cos_weight: float = 0.25,
        norm_weight: float = 0.05,
        huber_delta: float = 1.0,
    ) -> None:
        super().__init__()
        scales = torch.as_tensor(stream_scales, dtype=torch.float32).flatten()
        S = scales.numel()
        if stream_weights is None:
            stream_weights = (1.0,) if S == 1 else ((0.5,) + (0.5 / (S - 1),) * (S - 1))
        sw = torch.as_tensor(stream_weights, dtype=torch.float32)
        if sw.numel() != S:
            raise ValueError(f"stream_weights has {sw.numel()} entries for S={S}")
        self.register_buffer("scale", scales)
        self.register_buffer("stream_weights", sw / sw.sum())
        self.w = dict(missing=w_missing, observed=w_observed, prior=w_prior, past=w_past, conf=w_conf,
                      contrastive=contrastive_weight)
        self.high_detail_weight = high_detail_weight
        self.padding_weight = padding_weight
        self.change_thresh = change_thresh
        self.sobel_quantile = sobel_quantile
        self.temp = contrastive_temp
        self.max_tokens = contrastive_max_tokens
        self.dist_kw = dict(cos_weight=cos_weight, norm_weight=norm_weight, huber_delta=huber_delta)

    def _dist(self, pred: Tensor, target: Tensor) -> Tensor:
        """``[B, T, S, H, W]`` per-stream distance -> stream-weighted ``[B, T, H, W]``."""
        d = feature_distance(pred, target, self.scale, **self.dist_kw)
        return (d * self.stream_weights.view(-1, 1, 1)).sum(-3)

    def _contrastive(self, rec: Tensor, target: Tensor, sel: Tensor, changed: Tensor | None) -> Tensor:
        """InfoNCE on stream 0: reconstructed token vs its teacher (positive) and the teacher
        at the 4 spatial neighbours (+ previous frame when the token changed) as negatives."""
        idx = torch.nonzero(sel, as_tuple=False)  # [N, 4] (b, t, y, x)
        if idx.shape[0] == 0:
            return rec.new_zeros(())
        if idx.shape[0] > self.max_tokens:
            g = torch.Generator().manual_seed(0)
            idx = idx[torch.randperm(idx.shape[0], generator=g)[: self.max_tokens].to(idx.device)]
        b, t, y, x = idx.unbind(-1)
        _, T, _, H, W, _ = rec.shape
        a = F.normalize(rec[b, t, 0, y, x].float(), dim=-1)
        tgt0 = target[:, :, 0].float()
        cand = [(t, y, x)]
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cand.append((t, (y + dy).clamp(0, H - 1), (x + dx).clamp(0, W - 1)))
        cand.append(((t - 1).clamp_min(0), y, x))
        keys = torch.stack([F.normalize(tgt0[b, ct, cy, cx], dim=-1) for ct, cy, cx in cand], 1)  # [N, 6, D]
        ok = torch.ones(keys.shape[:2], dtype=torch.bool, device=keys.device)
        for j, (ct, cy, cx) in enumerate(cand[1:], start=1):
            ok[:, j] = (ct != t) | (cy != y) | (cx != x)
        tmp_ok = t > 0
        if changed is not None:
            tmp_ok = tmp_ok & changed[b, t, y, x]
        ok[:, -1] = ok[:, -1] & tmp_ok
        logits = (keys * a[:, None]).sum(-1) / self.temp
        logits = logits.masked_fill(~ok, float("-inf"))
        return F.cross_entropy(logits, torch.zeros_like(b))

    def forward(
        self,
        out: Any,
        target: Tensor,
        obs_mask_grid: Tensor,
        *,
        valid_grid: Tensor | None = None,
        periph: Tensor | None = None,
        sobel_grid: Tensor | None = None,
        is_cut: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """``out``: :class:`~jepacodec.codec.models.CodecOutput`; ``target``: dense teacher
        ``[B, T, S, H_m, W_m, D_vis]``; masks ``[B, T, H_m, W_m]``. Returns (loss, metrics)."""
        rec = out.reconstructed
        obs = obs_mask_grid.to(rec.device).bool()
        valid = _bt_valid(valid_grid, obs)
        if is_cut is None and isinstance(getattr(out, "aux", None), dict):
            is_cut = out.aux.get("is_cut")
        ever = _ever_observed_before(obs, is_cut)
        m_obs = obs & valid
        m_miss = ~obs & valid
        m_hist = m_miss & ever
        m_nohist = m_miss & ~ever
        changed = None
        hd = torch.zeros_like(obs)
        if periph is not None:
            changed = periph_change(periph.to(rec.device)) > self.change_thresh
            hd = hd | changed
        if sobel_grid is not None:
            sob = sobel_grid.to(rec.device).float().reshape(obs.shape)
            ref = sob[valid] if bool(valid.any()) else sob.flatten()
            thr = torch.quantile(ref, self.sobel_quantile) if ref.numel() else sob.new_tensor(float("inf"))
            hd = hd | ((sob >= thr) & (sob > 0))
        m_hd = m_miss & hd
        m_pad = ~valid

        d = self._dist(rec, target)  # [B, T, H, W]
        L_obs = _masked_mean(d, m_obs)
        L_miss = (_masked_mean(d, m_miss) + self.high_detail_weight * _masked_mean(d, m_hd)
                  + self.padding_weight * _masked_mean(d, m_pad))
        d_prior = self._dist(out.prior_pred, target)
        L_prior = _masked_mean(d_prior, valid)

        L_past = rec.new_zeros(())
        hp = out.aux.get("hidden_post") if isinstance(getattr(out, "aux", None), dict) else None
        if out.past_only_pred is not None and hp is not None and rec.shape[1] > 1:
            cos = F.cosine_similarity(out.past_only_pred[:, 1:].float(), hp[:, 1:].detach().float(), dim=-1)
            L_past = _masked_mean(1.0 - cos, valid[:, 1:])

        L_conf = rec.new_zeros(())
        if out.confidence is not None and bool((out.confidence != 0).any()):
            m_conf = m_hist & (out.confidence > 0)  # slots where the gate was allowed to open
            c =out.confidence.float().clamp(1e-4, 1 - 1e-4)
            tgt = torch.exp(-d_prior.detach())
            bce = F.binary_cross_entropy(c, tgt, reduction="none")
            L_conf = _masked_mean(bce, m_conf)

        L_con = rec.new_zeros(())
        if self.w["contrastive"] > 0:
            L_con = self._contrastive(rec, target, m_hd & valid, changed)

        total = (self.w["missing"] * L_miss + self.w["observed"] * L_obs + self.w["prior"] * L_prior
                 + self.w["past"] * L_past + self.w["conf"] * L_conf + self.w["contrastive"] * L_con)

        metrics: dict[str, float] = {
            "loss/total": float(total.detach()),
            "loss/missing": float(L_miss.detach()),
            "loss/observed": float(L_obs.detach()),
            "loss/prior_innovation": float(L_prior.detach()),
            "loss/past_only": float(L_past.detach()),
            "loss/confidence": float(L_conf.detach()),
            "loss/contrastive": float(L_con.detach()),
        }
        with torch.no_grad():
            cos0 = F.cosine_similarity(rec[:, :, 0].float(), target[:, :, 0].float(), dim=-1, eps=1e-6)
            for name, m in (("observed", m_obs), ("missing_with_history", m_hist), ("missing_no_history", m_nohist),
                            ("high_detail_changed", m_hd), ("padding", m_pad)):
                n = int(m.sum())
                metrics[f"{name}/n"] = float(n)
                metrics[f"{name}/dist"] = float(_masked_mean(d, m)) if n else float("nan")
                metrics[f"{name}/cos_s0"] = float(_masked_mean(cos0, m)) if n else float("nan")
        return total, metrics


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def stratified_eval_metrics(
    pred: Tensor,
    target: Tensor,
    obs_mask_grid: Tensor,
    valid_grid: Tensor | None,
    periph: Tensor,
    scale: Tensor,
    *,
    is_cut: Tensor | None = None,
    change_thresh: float = 0.15,
    cut_threshold: float = 0.45,
) -> dict[str, float]:
    """Normalised error / cosine per reviewer category.

    Returns for each category ``c`` in :data:`EVAL_CATEGORIES`: ``c/n`` (token count),
    ``c/nmse`` (mean of ``((p - t) / scale)^2``), ``c/rel_l2`` (``|p - t| / |t|``), ``c/cos``
    (mean over streams) and ``c/cos_s{s}``. Empty categories report ``nan``. History resets
    at cuts (``is_cut [B, T]``; detected from ``periph`` when not given).
    """
    obs = obs_mask_grid.to(pred.device).bool()
    valid = _bt_valid(valid_grid, obs)
    periph = periph.to(pred.device)
    if is_cut is None:
        is_cut = _detect_cuts(periph, valid, cut_threshold)
    is_cut = is_cut.to(pred.device).bool().clone()
    is_cut[:, 0] = False
    ever = _ever_observed_before(obs, is_cut)
    changed = periph_change(periph) > change_thresh
    miss = ~obs & valid
    cats = {
        "currently_observed": obs & valid,
        "prev_obs_unchanged": miss & ever & ~changed,
        "prev_obs_moved_or_changed": miss & ever & changed,
        "never_observed": miss & ~ever,
        "post_cut": miss & _post_cut(obs, is_cut),
        "overall_valid_unobserved": miss,
        "overall_valid": valid,
    }
    p, t = pred.float(), target.float()
    s = _scale_view(scale, p)[..., None] + 1e-6
    nmse = ((p - t) / s).pow(2).mean(-1)  # [B, T, S, H, W]
    rel = (p - t).norm(dim=-1) / (t.norm(dim=-1) + 1e-6)
    cos = F.cosine_similarity(p, t, dim=-1, eps=1e-6)
    S = p.shape[2]
    res: dict[str, float] = {}
    for name, m in cats.items():
        n = int(m.sum())
        res[f"{name}/n"] = float(n)
        ms = m[:, :, None].expand_as(nmse)
        if n == 0:
            for k in ("nmse", "rel_l2", "cos"):
                res[f"{name}/{k}"] = float("nan")
            for si in range(S):
                res[f"{name}/cos_s{si}"] = float("nan")
            continue
        res[f"{name}/nmse"] = float(_masked_mean(nmse, ms))
        res[f"{name}/rel_l2"] = float(_masked_mean(rel, ms))
        res[f"{name}/cos"] = float(_masked_mean(cos, ms))
        for si in range(S):
            res[f"{name}/cos_s{si}"] = float(_masked_mean(cos[:, :, si], m))
    return res
