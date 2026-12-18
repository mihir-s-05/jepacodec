"""First-order Taylor oracle: how much would the teacher loss degrade if region ``(t, r)``
were *downgraded* from foveal (native-resolution) tokens to peripheral tokens?

For a teacher loss ``L(F)`` over the dense foveal tokens ``F [B, T, R, 4, D_fov]`` and the
peripheral sub-patch latents projected into foveal space ``P = Proj(S) [B, T, R, 4, D_fov]``,
replacing region ``(t, r)`` changes the loss by, to first order::

    dL[t, r] ~= sum_{j, d} g[t, r, j, d] * (P[t, r, j, d] - F[t, r, j, d]),   g = dL/dF

computed for *all* regions with a single backward pass.  By default the sum runs over the
4 merged tokens *and* the channels before clipping at zero (the exact first-order change of
swapping the whole region; ``clamp_after_sum=False`` keeps the legacy per-token clamp).  A
region scores high only when it is both **loss-sensitive** (large ``g``) and **poorly
approximated** by the peripheral stream (large ``P - F``), which is exactly what the
router should learn to foveate.

``Proj`` must be pre-fitted (``fit_projector``) before computing the impact: with random
weights ``P - F`` is dominated by projector noise and the oracle ranks garbage.

``router_distillation_loss`` distils the oracle ranking into the router scores with a
ListNet / softmax-KL objective over the ``T * R`` regions of each chunk.

``run_taylor_intervention_validation`` checks the oracle against *measured* counterfactual
region swaps (Spearman correlation, top-quartile lift, and a pass/fail gate versus the raw
feature-residual baseline).
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "PeripheralToFovealProjector",
    "fit_projector",
    "compute_taylor_loss_impact",
    "router_distillation_loss",
    "spearman_corr",
    "InterventionReport",
    "run_taylor_intervention_validation",
    "mrope_position_ids_from_coords",
    "sort_visual_tokens_raster",
    "Qwen3VLTaylorOracle",
]


# --------------------------------------------------------------------------------------
# Peripheral -> foveal projector
# --------------------------------------------------------------------------------------


class PeripheralToFovealProjector(nn.Module):
    """Map each peripheral sub-patch latent 1-to-1 onto a merged foveal token.

    ``[B, T, R, 4, D_periph] -> [B, T, R, 4, D_fov]`` (any leading shape works): the 2x2
    peripheral sub-patches of a region (TL, TR, BL, BR) align with the 2x2 merged foveal
    tokens of the same region, so the projection is token-wise:
    ``LayerNorm -> Linear -> GELU -> Linear``.
    """

    def __init__(self, periph_dim: int, foveal_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = int(hidden_dim) if hidden_dim is not None else max(periph_dim, foveal_dim)
        self.periph_dim = int(periph_dim)
        self.foveal_dim = int(foveal_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(periph_dim),
            nn.Linear(periph_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, foveal_dim),
        )

    def forward(self, subpatch_latents: Tensor) -> Tensor:
        if subpatch_latents.shape[-1] != self.periph_dim:
            raise ValueError(
                f"expected last dim {self.periph_dim}, got {tuple(subpatch_latents.shape)}"
            )
        return self.net(subpatch_latents)


def _projection_loss(pred: Tensor, target: Tensor, cos_weight: float) -> Tensor:
    mse = F.mse_loss(pred, target)
    if cos_weight <= 0:
        return mse
    cos = F.cosine_similarity(pred, target, dim=-1).mean()
    return mse + cos_weight * (1.0 - cos)


def fit_projector(
    projector: PeripheralToFovealProjector,
    subpatch_latents: Tensor,
    dense_foveal_tokens: Tensor,
    steps: int = 100,
    lr: float = 1e-2,
    cos_weight: float = 1.0,
    weight_decay: float = 0.0,
) -> list[float]:
    """Pre-fit ``projector`` so that ``projector(S) ~= F`` (MSE + cosine loss, Adam).

    Args:
        projector: the module to fit (updated in place).
        subpatch_latents: ``[..., 4, D_periph]`` peripheral sub-patch latents.
        dense_foveal_tokens: ``[..., 4, D_fov]`` matching dense foveal merged tokens.
        steps: full-batch optimisation steps.
        lr: Adam learning rate.
        cos_weight: weight of the ``1 - cos`` term added to the MSE.

    Returns:
        Per-step loss history (the loss *before* each update).  The projector is left in
        ``eval`` mode.
    """
    if subpatch_latents.shape[:-1] != dense_foveal_tokens.shape[:-1]:
        raise ValueError(
            f"shape mismatch: {tuple(subpatch_latents.shape)} vs {tuple(dense_foveal_tokens.shape)}"
        )
    x = subpatch_latents.detach().clone()
    y = dense_foveal_tokens.detach().clone()
    param = next(projector.parameters())
    x = x.to(device=param.device, dtype=param.dtype)
    y = y.to(device=param.device, dtype=param.dtype)
    projector.train()
    opt = torch.optim.Adam(projector.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[float] = []
    with torch.enable_grad():
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            loss = _projection_loss(projector(x), y, cos_weight)
            loss.backward()
            opt.step()
            history.append(float(loss.detach()))
    projector.eval()
    return history


# --------------------------------------------------------------------------------------
# Taylor impact
# --------------------------------------------------------------------------------------


def compute_taylor_loss_impact(
    foveal_tokens: Tensor,
    projected_periph_tokens: Tensor,
    loss_fn: Callable[[Tensor], Tensor],
    *,
    clamp_after_sum: bool = True,
) -> Tensor:
    """First-order loss degradation of downgrading each region to peripheral tokens.

    Args:
        foveal_tokens: ``[B, T, R, 4, D_fov]`` dense foveal merged tokens.
        projected_periph_tokens: ``[B, T, R, 4, D_fov]`` ``Proj(peripheral sub-patches)``.
        loss_fn: maps foveal tokens ``[B, T, R, 4, D_fov]`` to the teacher loss (a scalar;
            non-scalar outputs are summed).
        clamp_after_sum: ``True`` (default): the exact first-order *region-level* change
            ``relu(sum_{j, d} g * (P - F))`` - opposite-sign contributions of the 4 tokens of a
            region cancel, as they do when the whole region is swapped.  ``False``: the
            legacy per-token clamp ``sum_j relu(sum_d g * (P - F))`` (ablation; it can only
            over-estimate the region-level change).

    Returns:
        ``[B, T, R]`` non-negative, detached impact with ``g = dL/dF`` (one backward pass).
    """
    if foveal_tokens.shape != projected_periph_tokens.shape:
        raise ValueError(
            f"shape mismatch: {tuple(foveal_tokens.shape)} vs {tuple(projected_periph_tokens.shape)}"
        )
    if foveal_tokens.dim() != 5:
        raise ValueError(f"expected [B, T, R, 4, D], got {tuple(foveal_tokens.shape)}")
    fov = foveal_tokens.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        loss = loss_fn(fov)
        if loss.dim() > 0:
            loss = loss.sum()
        (g,) = torch.autograd.grad(loss, fov, allow_unused=True)
    if g is None:  # loss independent of the foveal tokens
        g = torch.zeros_like(fov)
    delta = projected_periph_tokens.detach().to(g.dtype) - fov.detach()
    contrib = g.detach() * delta
    if clamp_after_sum:
        return F.relu(contrib.sum(dim=(-1, -2)))
    return F.relu(contrib.sum(dim=-1)).sum(dim=-1)


# --------------------------------------------------------------------------------------
# Counterfactual intervention validation
# --------------------------------------------------------------------------------------


def _rankdata(x: Tensor) -> Tensor:
    """Average ranks (ties share their mean rank), 0-based, float64."""
    x = x.detach().double().flatten()
    n = x.numel()
    order = torch.argsort(x, stable=True)
    ranks = torch.empty(n, dtype=torch.float64)
    xs = x[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman_corr(a: Tensor | Any, b: Tensor | Any) -> float:
    """Spearman rank correlation (average ranks for ties; pure PyTorch, no scipy).

    Returns ``0.0`` when either input is constant (no ranking information) or has < 2 items.
    """
    a = torch.as_tensor(a).detach().cpu().double().flatten()
    b = torch.as_tensor(b).detach().cpu().double().flatten()
    if a.numel() != b.numel():
        raise ValueError(f"size mismatch: {a.numel()} vs {b.numel()}")
    if a.numel() < 2:
        return 0.0
    ra, rb = _rankdata(a), _rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = float(ra.norm() * rb.norm())
    if denom <= 1e-12:
        return 0.0
    return float((ra * rb).sum()) / denom


@dataclass
class InterventionReport:
    """Taylor oracle vs measured counterfactual interventions.

    Attributes:
        spearman_taylor: Spearman(Taylor ``clamp_after_sum=True`` score, measured ``delta_loss``).
        spearman_taylor_token_clamp: same for the per-token clamped Taylor score.
        spearman_residual: Spearman(``||P - F||_2``, ``delta_loss``) - the "no teacher" baseline.
        spearman_sobel: Spearman(Sobel score, ``delta_loss``) when Sobel scores were given.
        top_quartile_lift: ``mean(delta_loss[top Taylor quartile]) / mean(delta_loss[random])``.
        mean_delta_top_quartile / mean_delta_random: the two terms of the lift.
        num_interventions: total number of measured interventions.
        loss_before: unperturbed loss.
        indices: ``[M, 3]`` ``(b, t, r)`` of each intervention.
        strata: stratum of each intervention (``"taylor"``, ``"residual"``, ``"sobel"``, ``"random"``).
        delta_loss / taylor_at / taylor_token_clamp_at / residual_at: ``[M]`` per intervention.
        taylor_scores / taylor_token_clamp_scores / residual_scores: ``[B, T, R]`` full maps.
        passed_gate: ``spearman_taylor >= min_spearman and top_quartile_lift >= min_lift and
            spearman_taylor - spearman_residual >= min_margin``.
    """

    spearman_taylor: float
    spearman_taylor_token_clamp: float
    spearman_residual: float
    spearman_sobel: float | None
    top_quartile_lift: float
    mean_delta_top_quartile: float
    mean_delta_random: float
    num_interventions: int
    loss_before: float
    indices: Tensor
    strata: list[str]
    delta_loss: Tensor
    taylor_at: Tensor
    taylor_token_clamp_at: Tensor
    residual_at: Tensor
    taylor_scores: Tensor
    taylor_token_clamp_scores: Tensor
    residual_scores: Tensor
    passed_gate: bool
    min_spearman: float = 0.30
    min_lift: float = 2.0
    min_margin: float = 0.10

    def summary(self) -> dict[str, Any]:
        """JSON-friendly scalar summary."""
        return {
            "spearman_taylor": self.spearman_taylor,
            "spearman_taylor_token_clamp": self.spearman_taylor_token_clamp,
            "spearman_residual": self.spearman_residual,
            "spearman_sobel": self.spearman_sobel,
            "taylor_minus_residual": self.spearman_taylor - self.spearman_residual,
            "top_quartile_lift": self.top_quartile_lift,
            "mean_delta_top_quartile": self.mean_delta_top_quartile,
            "mean_delta_random": self.mean_delta_random,
            "num_interventions": self.num_interventions,
            "loss_before": self.loss_before,
            "passed_gate": self.passed_gate,
            "gate": {"min_spearman": self.min_spearman, "min_lift": self.min_lift, "min_margin": self.min_margin},
        }


def _scalar_loss(loss_fn: Callable[[Tensor], Tensor], x: Tensor) -> float:
    loss = loss_fn(x)
    if loss.dim() > 0:
        loss = loss.sum()
    return float(loss.detach().double())


@torch.no_grad()
def run_taylor_intervention_validation(
    foveal_tokens: Tensor,
    projected_periph_tokens: Tensor,
    loss_fn: Callable[[Tensor], Tensor],
    *,
    sobel_scores: Tensor | None = None,
    num_interventions: int = 16,
    seed: int = 0,
    min_spearman: float = 0.30,
    min_lift: float = 2.0,
    min_margin: float = 0.10,
) -> InterventionReport:
    """Validate the Taylor oracle against *actual* counterfactual region swaps.

    For every example, ``num_interventions`` regions are drawn, stratified across the
    Taylor-high, residual-high, Sobel-high (if ``sobel_scores`` is given) and random strata
    (a region is never drawn twice; leftover slots go to the random stratum).  Each selected
    region ``(t, r)`` of example ``b`` is replaced in ``foveal_tokens`` by
    ``projected_periph_tokens`` (every other token unchanged) and the exact
    ``delta_loss = loss_fn(F') - loss_fn(F)`` is measured.

    The report gives Spearman correlations of the Taylor score (region-level and per-token
    clamp), of the raw feature residual ``||P - F||_2`` and of Sobel with the measured
    ``delta_loss`` (pooled over all interventions), and the top-quartile lift
    ``mean(delta_loss | Taylor score in the top quartile of the measured set) /
    mean(delta_loss | random stratum)``.

    Args:
        foveal_tokens / projected_periph_tokens: ``[B, T, R, 4, D]``.
        loss_fn: as for :func:`compute_taylor_loss_impact` (called on full ``[B, ...]`` batches).
        sobel_scores: optional ``[B, T, R]`` saliency baseline.
        num_interventions: interventions per example (capped at ``T * R``).
        seed: seed of the random stratum.
    """
    if foveal_tokens.shape != projected_periph_tokens.shape or foveal_tokens.dim() != 5:
        raise ValueError(
            f"expected matching [B, T, R, 4, D] tensors, got {tuple(foveal_tokens.shape)} / "
            f"{tuple(projected_periph_tokens.shape)}"
        )
    fov = foveal_tokens.detach()
    proj = projected_periph_tokens.detach().to(fov.dtype)
    B, T, R = fov.shape[:3]
    N = T * R
    taylor = compute_taylor_loss_impact(fov, proj, loss_fn, clamp_after_sum=True)
    taylor_tok = compute_taylor_loss_impact(fov, proj, loss_fn, clamp_after_sum=False)
    residual = (proj - fov).flatten(3).norm(dim=-1)  # [B, T, R]
    if sobel_scores is not None and tuple(sobel_scores.shape) != (B, T, R):
        raise ValueError(f"sobel_scores must be [B, T, R] = {(B, T, R)}, got {tuple(sobel_scores.shape)}")

    strata_scores: list[tuple[str, Tensor]] = [("taylor", taylor), ("residual", residual)]
    if sobel_scores is not None:
        strata_scores.append(("sobel", sobel_scores.detach().to(fov.device).float()))
    n_per = min(int(num_interventions), N)
    n_strata = len(strata_scores) + 1  # + random
    base = n_per // n_strata
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    picks: list[tuple[int, int, str]] = []  # (b, flat region, stratum)
    for b in range(B):
        chosen: set[int] = set()
        for name, sc in strata_scores:
            order = torch.argsort(sc[b].flatten().float().cpu(), descending=True, stable=True).tolist()
            taken = 0
            for i in order:
                if taken >= base:
                    break
                if i not in chosen:
                    chosen.add(i)
                    picks.append((b, i, name))
                    taken += 1
        remaining = n_per - len(chosen)
        for i in torch.randperm(N, generator=gen).tolist():
            if remaining <= 0:
                break
            if i not in chosen:
                chosen.add(i)
                picks.append((b, i, "random"))
                remaining -= 1

    loss_before = _scalar_loss(loss_fn, fov)
    deltas: list[float] = []
    for b, i, _ in picks:
        t, r = divmod(i, R)
        x = fov.clone()
        x[b, t, r] = proj[b, t, r]
        deltas.append(_scalar_loss(loss_fn, x) - loss_before)

    idx = torch.tensor([[b, i // R, i % R] for b, i, _ in picks], dtype=torch.long).reshape(-1, 3)
    strata = [s for _, _, s in picks]
    delta = torch.tensor(deltas, dtype=torch.float64)

    def at(score: Tensor) -> Tensor:
        if idx.numel() == 0:
            return torch.zeros(0, dtype=torch.float64)
        s = score.detach().cpu().double()
        return s[idx[:, 0], idx[:, 1], idx[:, 2]]

    tay_at, tok_at, res_at = at(taylor), at(taylor_tok), at(residual)
    sp_tay = spearman_corr(tay_at, delta)
    sp_tok = spearman_corr(tok_at, delta)
    sp_res = spearman_corr(res_at, delta)
    sp_sob = spearman_corr(at(strata_scores[2][1]), delta) if sobel_scores is not None else None

    eps = 1e-12
    if delta.numel():
        q = max(1, int(math.ceil(delta.numel() / 4)))
        top = torch.argsort(tay_at, descending=True, stable=True)[:q]
        mean_top = float(delta[top].mean())
    else:
        mean_top = 0.0
    rand_mask = torch.tensor([s == "random" for s in strata], dtype=torch.bool)
    mean_rand = float(delta[rand_mask].mean()) if bool(rand_mask.any()) else float(delta.mean()) if delta.numel() else 0.0
    if mean_rand > eps:
        lift = mean_top / mean_rand
    else:  # random swaps do not hurt: lift is unbounded if Taylor's picks do, else undefined -> 0
        lift = float("inf") if mean_top > eps else 0.0

    passed = bool(sp_tay >= min_spearman and lift >= min_lift and (sp_tay - sp_res) >= min_margin)
    return InterventionReport(
        spearman_taylor=sp_tay,
        spearman_taylor_token_clamp=sp_tok,
        spearman_residual=sp_res,
        spearman_sobel=sp_sob,
        top_quartile_lift=float(lift),
        mean_delta_top_quartile=mean_top,
        mean_delta_random=mean_rand,
        num_interventions=len(picks),
        loss_before=loss_before,
        indices=idx,
        strata=strata,
        delta_loss=delta,
        taylor_at=tay_at,
        taylor_token_clamp_at=tok_at,
        residual_at=res_at,
        taylor_scores=taylor.detach().cpu(),
        taylor_token_clamp_scores=taylor_tok.detach().cpu(),
        residual_scores=residual.detach().cpu(),
        passed_gate=passed,
        min_spearman=float(min_spearman),
        min_lift=float(min_lift),
        min_margin=float(min_margin),
    )


# --------------------------------------------------------------------------------------
# Router distillation
# --------------------------------------------------------------------------------------


def router_distillation_loss(
    router_scores: Tensor,
    oracle_impact: Tensor,
    temperature: float = 1.0,
    *,
    scale_invariant: bool = False,
    eps: float = 1e-12,
) -> Tensor:
    """ListNet / softmax-KL ranking loss over the ``T * R`` regions of each chunk.

    ``KL(softmax(oracle / temperature) || softmax(router_scores))`` averaged over the batch
    rows whose oracle carries signal.  Rows where the oracle is (numerically) all zero have no
    ranking information and are excluded; if every row is empty the loss is an exact zero
    that still depends on ``router_scores`` (so ``backward()`` works and yields zero grads).

    Args:
        router_scores: ``[B, T, R]`` (or ``[B, N]``) router scores (logits).
        oracle_impact: same shape, Taylor impact (treated as a constant target).
        temperature: softmax temperature of the target distribution.
        scale_invariant: divide each oracle row by its max |value| first, so ``temperature``
            does not depend on the arbitrary scale of the teacher loss.
    """
    if router_scores.shape != oracle_impact.shape:
        raise ValueError(
            f"shape mismatch: {tuple(router_scores.shape)} vs {tuple(oracle_impact.shape)}"
        )
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    B = router_scores.shape[0]
    s = router_scores.reshape(B, -1)
    o = oracle_impact.detach().reshape(B, -1).to(s.dtype)
    o = torch.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0)
    row_max = o.abs().amax(dim=-1, keepdim=True)
    valid = row_max.squeeze(-1) > eps
    if scale_invariant:
        o = o / row_max.clamp_min(eps)
    target = torch.softmax(o / temperature, dim=-1)
    log_p = torch.log_softmax(s, dim=-1)
    # KL(target || p) = sum target * (log target - log p); xlogy handles target == 0.
    kl = (torch.special.xlogy(target, target) - target * log_p).sum(dim=-1)
    if not bool(valid.any()):
        return s.sum() * 0.0
    w = valid.to(kl.dtype)
    return (kl * w).sum() / w.sum()


# --------------------------------------------------------------------------------------
# Optional real teacher: Qwen3-VL
# --------------------------------------------------------------------------------------


def mrope_position_ids_from_coords(
    visual_mask: Tensor,
    coords_tyx: Tensor,
    tokens_per_region: int = 4,
) -> Tensor:
    """3D M-RoPE position ids for a prompt whose visual tokens are region-major foveal tokens.

    Text tokens get identical ``(t, h, w)`` positions (``0, 1, 2, ...``).  The visual block
    starting at text position ``s`` gets ``(s + t, s + y, s + x)`` where ``t`` is the time
    slot and ``(y, x)`` the token's cell on the *merged* token grid (region ``(ry, rx)``,
    token ``j`` of its ``side x side`` merge grid -> ``y = ry*side + j // side``,
    ``x = rx*side + j % side``), i.e. the coordinates Qwen3-VL's own ``get_rope_index`` gives
    a dense grid - but valid for any sparse subset and any token order.  Text after the block
    resumes at ``s + max(extent_t, extent_h, extent_w)``.

    Args:
        visual_mask: ``[B, L]`` bool, exactly one contiguous block of
            ``K * tokens_per_region`` visual positions per row (or none).
        coords_tyx: ``[K, 3]`` or ``[B, K, 3]`` ``(t, region_row, region_col)``.
        tokens_per_region: merged tokens per region (a square number).

    Returns:
        ``[3, B, L]`` long position ids.
    """
    if visual_mask.dim() != 2:
        raise ValueError(f"visual_mask must be [B, L], got {tuple(visual_mask.shape)}")
    B, L = visual_mask.shape
    device = visual_mask.device
    side = int(round(math.sqrt(tokens_per_region)))
    if side * side != tokens_per_region:
        raise ValueError(f"tokens_per_region must be a square number, got {tokens_per_region}")
    coords = coords_tyx.to(device).long()
    if coords.dim() == 2:
        coords = coords.unsqueeze(0).expand(B, -1, -1)
    j = torch.arange(tokens_per_region, device=device)
    tt = coords[..., 0:1].expand(-1, -1, tokens_per_region).reshape(B, -1)
    yy = (coords[..., 1:2] * side + j // side).reshape(B, -1)
    xx = (coords[..., 2:3] * side + j % side).reshape(B, -1)
    pos = torch.zeros(3, B, L, dtype=torch.long, device=device)
    for b in range(B):
        vis = visual_mask[b].nonzero().flatten()
        if vis.numel() == 0:
            pos[:, b] = torch.arange(L, device=device)
            continue
        if vis.numel() != tt.shape[1]:
            raise ValueError(f"{vis.numel()} visual positions but {tt.shape[1]} coordinate tokens")
        start, end = int(vis[0]), int(vis[-1]) + 1
        if end - start != vis.numel():
            raise ValueError("visual positions must form one contiguous block")
        pos[:, b, :start] = torch.arange(start, device=device)
        pos[0, b, start:end] = start + tt[b]
        pos[1, b, start:end] = start + yy[b]
        pos[2, b, start:end] = start + xx[b]
        extent = int(max(tt[b].max(), yy[b].max(), xx[b].max())) + 1
        resume = start + extent
        pos[:, b, end:] = resume + torch.arange(L - end, device=device)
    return pos


def sort_visual_tokens_raster(
    coords_tyx: Tensor,
    tokens_per_region: int = 4,
) -> tuple[Tensor, Tensor]:
    """Expand region-major ``coords_tyx [K, 3]`` into merged-grid ``(t, y, x)`` tokens sorted in
    native raster order (top-to-bottom, left-to-right within each frame).

    Qwen3-VL's causal LLM expects visual tokens of each frame in raster ``(y, x)`` order (matching
    pretraining and ensuring multi-region text reads left-to-right).  At full keep this produces the
    exact native token order of ``Qwen3VLForConditionalGeneration``.

    Returns:
        ``(perm [K * tpr], token_coords_tyx [K * tpr, 3])`` where ``perm`` reorders flattened
        region-major visual (and DeepStack) tokens into raster order and ``token_coords_tyx`` holds
        the per-token merged-grid ``(t, y, x)`` positions (pass to
        :func:`mrope_position_ids_from_coords` with ``tokens_per_region=1``).
    """
    side = int(round(math.sqrt(tokens_per_region)))
    if side * side != tokens_per_region:
        raise ValueError(f"tokens_per_region must be a square number, got {tokens_per_region}")
    coords = coords_tyx.long()
    if coords.dim() == 3:
        if coords.shape[0] != 1:
            raise ValueError(f"sort_visual_tokens_raster expects [K, 3] or [1, K, 3], got {tuple(coords.shape)}")
        coords = coords[0]
    device = coords.device
    j = torch.arange(tokens_per_region, device=device)
    tt = coords[:, 0:1].expand(-1, tokens_per_region).reshape(-1)
    yy = (coords[:, 1:2] * side + j // side).reshape(-1)
    xx = (coords[:, 2:3] * side + j % side).reshape(-1)
    token_coords = torch.stack([tt, yy, xx], dim=-1)  # [N, 3]
    if token_coords.shape[0] == 0:
        return torch.zeros(0, dtype=torch.long, device=device), token_coords
    max_y = int(yy.max().item()) + 1
    max_x = int(xx.max().item()) + 1
    key = tt * (max_y * max_x) + yy * max_x + xx
    perm = torch.argsort(key, stable=True)
    return perm, token_coords[perm]


def _flatten_visual(x: Tensor) -> Tensor:
    """``[1, ..., D]`` / ``[..., D]`` visual tokens -> ``[N, D]`` (batch size 1 only)."""
    if x.dim() >= 4 and x.shape[0] != 1:
        raise ValueError(f"only batch size 1 is supported here, got {tuple(x.shape)}")
    return x.reshape(-1, x.shape[-1])


class Qwen3VLTaylorOracle:  # pragma: no cover - needs transformers + a model download (GPU)
    """Build a teacher ``loss_fn`` for ``compute_taylor_loss_impact`` from Qwen3-VL.

    The foveal tokens ``[B, T, R, 4, D]`` must already live in the LLM embedding space,
    i.e. be the output of Qwen3-VL's own patch merger (``SparseFovealViT`` with
    ``backbone="qwen3_vl_4b"`` gives exactly that; ``D = out_hidden_size``, 2560 for the 4B
    model).  ``loss_fn`` flattens them in ``(t, r, token)`` order, writes them into the
    ``<|image_pad|>`` placeholder positions of a chat prompt and returns the answer NLL.

    Native multimodal conditioning (each falls back cleanly when unavailable):

    * **M-RoPE**: with ``coords_tyx`` (``FovealOutput.coords_tyx``) visual tokens get their
      3D ``(t, h, w)`` positions from :func:`mrope_position_ids_from_coords` (valid for
      sparse, region-major tokens).  With only ``grid_thw`` the tokens are assumed to be in
      Qwen's native order and ``model.model.get_rope_index`` is used.  Neither -> 1D text
      positions (the legacy behaviour).
    * **DeepStack**: ``deepstack_tokens`` (``FovealOutput.deepstack_tokens``) are added to
      the visual positions of the first decoder layers through the text model's
      ``visual_pos_masks`` / ``deepstack_visual_embeds`` arguments.  They are held fixed
      (the Taylor gradient is taken w.r.t. the main merged tokens only).

    Example::

        oracle = Qwen3VLTaylorOracle(device="cuda").load()
        out = vit.forward_dense(frames)                      # qwen3_vl_4b backbone
        fov = out.region_tokens.view(1, S, R, 4, -1)
        loss_fn = oracle.make_loss_fn("What does the LED show?", "7", fov[0].numel() // fov.shape[-1],
                                      deepstack_tokens=out.deepstack_tokens, coords_tyx=out.coords_tyx[0])
        impact = compute_taylor_loss_impact(fov, proj(periph.subpatch_latents), loss_fn)
    """

    DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
    IMAGE_PAD = "<|image_pad|>"
    ANSWER_PREFIX = "Answer: "
    MCQ_INSTRUCTION = "Answer with the option's letter from the given choices directly."

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        load: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.dtype = dtype
        self.model: Any = None
        self.processor: Any = None
        if load:
            self.load()

    def load(self) -> "Qwen3VLTaylorOracle":
        if self.model is not None:
            return self
        try:
            import transformers  # noqa: PLC0415
        except ImportError as e:
            raise ImportError("Qwen3VLTaylorOracle needs `pip install jepacodec[hf]`") from e
        cls = getattr(transformers, "Qwen3VLForConditionalGeneration", None) or getattr(
            transformers, "AutoModelForImageTextToText"
        )
        model = cls.from_pretrained(self.model_id, torch_dtype=self.dtype)
        model.to(self.device).eval().requires_grad_(False)
        self.model = model
        self.processor = transformers.AutoProcessor.from_pretrained(self.model_id)
        return self

    @property
    def hidden_size(self) -> int:
        self.load()
        cfg = self.model.config
        text_cfg = getattr(cfg, "text_config", cfg)
        return int(text_cfg.hidden_size)

    # ------------------------------------------------------------------ prompt
    def _tokenize_prompt(self, prompt: str, num_visual_tokens: int) -> tuple[Tensor, Tensor]:
        tok = self.processor.tokenizer
        ids = torch.tensor([tok(prompt, add_special_tokens=False).input_ids], device=self.device)
        visual_mask = ids == tok.convert_tokens_to_ids(self.IMAGE_PAD)
        if int(visual_mask.sum()) != int(num_visual_tokens):
            raise RuntimeError("image placeholder tokenisation mismatch")
        return ids, visual_mask

    def _user_prompt(self, question: str, num_visual_tokens: int) -> str:
        vision = (
            "<|vision_start|>" + self.IMAGE_PAD * int(num_visual_tokens) + "<|vision_end|>"
            if num_visual_tokens > 0 else ""
        )
        return "<|im_start|>user\n" + vision + question + "<|im_end|>\n<|im_start|>assistant\n"

    def build_inputs(self, question: str, answer: str, num_visual_tokens: int) -> dict[str, Tensor]:
        """Tokenise a single-turn chat with ``num_visual_tokens`` image placeholders."""
        self.load()
        tok = self.processor.tokenizer
        prompt = self._user_prompt(question, num_visual_tokens)
        prompt_ids = tok(prompt, add_special_tokens=False).input_ids
        answer_ids = tok(answer + "<|im_end|>", add_special_tokens=False).input_ids
        input_ids = torch.tensor([prompt_ids + answer_ids], device=self.device)
        labels = torch.tensor([[-100] * len(prompt_ids) + answer_ids], device=self.device)
        pad_id = tok.convert_tokens_to_ids(self.IMAGE_PAD)
        visual_mask = input_ids == pad_id
        if int(visual_mask.sum()) != int(num_visual_tokens):
            raise RuntimeError("image placeholder tokenisation mismatch")
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
            "visual_mask": visual_mask,
        }

    # ------------------------------------------------------------- positions
    def position_ids(
        self,
        input_ids: Tensor,
        visual_mask: Tensor,
        *,
        grid_thw: Tensor | None = None,
        coords_tyx: Tensor | None = None,
        tokens_per_region: int = 4,
    ) -> Tensor | None:
        """``[3, B, L]`` M-RoPE positions, or ``None`` (1D text positions) when unavailable."""
        if not bool(visual_mask.any()):
            return None
        if coords_tyx is not None:
            return mrope_position_ids_from_coords(visual_mask, coords_tyx, tokens_per_region)
        inner = getattr(self.model, "model", None)
        get_rope_index = getattr(inner, "get_rope_index", None)
        if grid_thw is None or get_rope_index is None:
            return None
        grid = grid_thw.to(input_ids.device).long().reshape(-1, 3)[:1]
        params = inspect.signature(get_rope_index).parameters
        kw: dict[str, Any] = {"image_grid_thw": grid, "attention_mask": torch.ones_like(input_ids)}
        if "mm_token_type_ids" in params:  # transformers >= 5
            kw["mm_token_type_ids"] = visual_mask.to(torch.int32)
        try:
            pos, _ = get_rope_index(input_ids, **kw)
        except Exception:  # noqa: BLE001 - grid / placeholder mismatch -> 1D fallback
            return None
        return pos

    # ------------------------------------------------------------------ forward
    def _hidden_states(
        self,
        emb: Tensor,
        attention_mask: Tensor,
        position_ids: Tensor | None,
        visual_mask: Tensor,
        deepstack: list[Tensor] | None,
    ) -> Tensor:
        """Decoder hidden states, with DeepStack injection when the text model supports it."""
        model = self.model
        lm = getattr(getattr(model, "model", None), "language_model", None)
        if lm is not None:
            kw: dict[str, Any] = {"inputs_embeds": emb, "attention_mask": attention_mask}
            if position_ids is not None:
                kw["position_ids"] = position_ids
            params = inspect.signature(lm.forward).parameters
            if deepstack and "deepstack_visual_embeds" in params and bool(visual_mask.any()):
                kw["visual_pos_masks"] = visual_mask
                kw["deepstack_visual_embeds"] = [d.to(emb.device, emb.dtype) for d in deepstack]
            return lm(**kw).last_hidden_state
        out = model(
            inputs_embeds=emb, attention_mask=attention_mask, position_ids=position_ids, output_hidden_states=True
        )
        return out.hidden_states[-1]

    def _logits_at(self, hidden: Tensor, positions: Tensor) -> Tensor:
        """Next-token logits at ``positions`` only (avoids full-vocab logits for every token)."""
        head = self.model.get_output_embeddings() if hasattr(self.model, "get_output_embeddings") else self.model.lm_head
        return head(hidden[:, positions]).float()

    def _embed(self, input_ids: Tensor, visual_mask: Tensor, vis: Tensor | None) -> Tensor:
        emb = self.model.get_input_embeddings()(input_ids)
        if vis is not None and vis.numel():
            mask = visual_mask.unsqueeze(-1).expand_as(emb)
            emb = emb.masked_scatter(mask, vis.to(device=emb.device, dtype=emb.dtype))
        return emb

    def make_loss_fn(
        self,
        question: str,
        answer: str,
        num_visual_tokens: int,
        *,
        deepstack_tokens: Sequence[Tensor] | None = None,
        grid_thw: Tensor | None = None,
        coords_tyx: Tensor | None = None,
        tokens_per_region: int = 4,
        raster_order: bool = True,
    ) -> Callable[[Tensor], Tensor]:
        """Return ``loss_fn(foveal_tokens [B, T, R, 4, D]) -> scalar answer NLL``.

        ``deepstack_tokens`` (list of ``[1, K, 4, D]`` or ``[N, D]``), ``grid_thw`` and
        ``coords_tyx`` enable native DeepStack / M-RoPE conditioning (see class docstring).
        When ``raster_order=True`` (default) and ``coords_tyx`` is provided, tokens are permuted
        into native ``(t, y, x)`` raster order inside the LLM forward (differentiably, so Taylor
        gradients scatter back to the caller's region-major layout).
        """
        inputs = self.build_inputs(question, answer, num_visual_tokens)
        labels = inputs["labels"]
        # Logits at position i predict token i + 1.
        tgt_pos = (labels[0, 1:] != -100).nonzero().flatten()
        tgt_ids = labels[0, 1:][tgt_pos]
        perm: Tensor | None = None
        pos_coords = coords_tyx
        pos_tpr = tokens_per_region
        if raster_order and coords_tyx is not None and tokens_per_region > 1:
            perm, pos_coords = sort_visual_tokens_raster(coords_tyx.to(self.device), tokens_per_region)
            pos_tpr = 1
        pos_ids = self.position_ids(
            inputs["input_ids"], inputs["visual_mask"], grid_thw=grid_thw, coords_tyx=pos_coords,
            tokens_per_region=pos_tpr,
        )
        ds = [_flatten_visual(d) for d in deepstack_tokens] if deepstack_tokens else None
        if ds is not None and perm is not None:
            ds = [d[perm.to(d.device)] for d in ds]

        def loss_fn(foveal_tokens: Tensor) -> Tensor:
            B, D = foveal_tokens.shape[0], foveal_tokens.shape[-1]
            vis = foveal_tokens.reshape(B, -1, D)
            if vis.shape[1] != num_visual_tokens:
                raise ValueError(f"expected {num_visual_tokens} visual tokens, got {vis.shape[1]}")
            if perm is not None:
                vis = vis[:, perm.to(vis.device)]
            ids = inputs["input_ids"].expand(B, -1)
            vmask = inputs["visual_mask"].expand(B, -1)
            emb = self._embed(ids, vmask, vis)
            pos = pos_ids.expand(-1, B, -1) if pos_ids is not None else None
            ds_b = [d.repeat(B, 1) for d in ds] if ds else None
            hidden = self._hidden_states(emb, inputs["attention_mask"].expand(B, -1), pos, vmask, ds_b)
            logits = self._logits_at(hidden, tgt_pos)  # [B, n_tgt, V]
            return F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), tgt_ids.repeat(B), reduction="mean"
            )

        return loss_fn

    # --------------------------------------------------------------------- MCQ
    @torch.no_grad()
    def score_mcq_choices(
        self,
        foveal_tokens: Tensor | None = None,
        deepstack_tokens: Sequence[Tensor] | None = None,
        question: str | None = None,
        choices: Sequence[str] | None = None,
        *,
        grid_thw: Tensor | None = None,
        coords_tyx: Tensor | None = None,
        text_only: bool = False,
        tokens_per_region: int = 4,
        visual_tokens: Tensor | None = None,
        raster_order: bool = True,
    ) -> dict[str, Any]:
        """Score multiple-choice answers by exact conditional log-likelihood of their letter.

        The prompt lists the options as ``"A. ..."``, ``"B. ..."``; the assistant turn starts
        with the fixed prefix ``"Answer: "`` and each candidate letter's (summed, multi-token
        safe) log-probability is read off the teacher.  ``text_only=True`` (or no visual
        tokens) drops the vision block entirely (blind baseline).  Batch size 1.
        ``visual_tokens`` is a keyword alias of ``foveal_tokens``.

        Returns:
            ``{"letters", "logprobs", "pred_idx", "pred_letter", "margin"}`` where ``margin``
            is top-1 minus top-2 log-probability (``inf`` for a single choice).
        """
        self.load()
        if foveal_tokens is None:
            foveal_tokens = visual_tokens
        if question is None:
            raise ValueError("question is required")
        if not choices:
            raise ValueError("choices must be non-empty")
        letters = [chr(ord("A") + i) for i in range(len(choices))]
        options = "\n".join(f"{l}. {c}" for l, c in zip(letters, choices))
        text = f"{question}\n{options}\n{self.MCQ_INSTRUCTION}"
        use_vis = (not text_only) and foveal_tokens is not None
        vis = _flatten_visual(foveal_tokens) if use_vis else None
        n_vis = int(vis.shape[0]) if vis is not None else 0
        prefix = self._user_prompt(text, n_vis) + self.ANSWER_PREFIX
        prefix_ids, vmask = self._tokenize_prompt(prefix, n_vis)
        tok = self.processor.tokenizer
        letter_ids = [tok(l, add_special_tokens=False).input_ids for l in letters]
        ds = [_flatten_visual(d) for d in deepstack_tokens] if (use_vis and deepstack_tokens) else None
        pos_coords = coords_tyx
        pos_tpr = tokens_per_region
        if use_vis and raster_order and coords_tyx is not None and tokens_per_region > 1 and vis is not None:
            perm, pos_coords = sort_visual_tokens_raster(coords_tyx.to(self.device), tokens_per_region)
            vis = vis[perm.to(vis.device)]
            if ds is not None:
                ds = [d[perm.to(d.device)] for d in ds]
            pos_tpr = 1

        def run(ids: Tensor) -> Tensor:
            m = torch.zeros_like(ids, dtype=torch.bool)
            m[:, : vmask.shape[1]] = vmask
            pos = self.position_ids(
                ids, m, grid_thw=grid_thw if use_vis else None, coords_tyx=pos_coords if use_vis else None,
                tokens_per_region=pos_tpr,
            )
            emb = self._embed(ids, m, vis)
            return self._hidden_states(emb, torch.ones_like(ids), pos, m, ds)

        L0 = prefix_ids.shape[1]
        if all(len(t) == 1 for t in letter_ids):
            hidden = run(prefix_ids)
            logp = torch.log_softmax(self._logits_at(hidden, torch.tensor([L0 - 1], device=self.device))[0, 0], -1)
            scores = [float(logp[t[0]]) for t in letter_ids]
        else:
            scores = []
            for t in letter_ids:
                ids = torch.cat([prefix_ids, torch.tensor([t], device=self.device)], dim=1)
                hidden = run(ids)
                pos = torch.arange(L0 - 1, L0 - 1 + len(t), device=self.device)
                logp = torch.log_softmax(self._logits_at(hidden, pos)[0], -1)
                scores.append(float(logp[torch.arange(len(t)), torch.tensor(t, device=self.device)].sum()))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        margin = scores[order[0]] - scores[order[1]] if len(scores) > 1 else float("inf")
        return {
            "letters": letters,
            "logprobs": scores,
            "pred_idx": order[0],
            "pred_letter": letters[order[0]],
            "margin": margin,
        }
