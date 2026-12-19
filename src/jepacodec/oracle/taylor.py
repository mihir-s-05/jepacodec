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
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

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
    "region_mask_to_native_visual_keep_mask",
    "reorder_sparse_region_tokens_for_hf_scaffold",
    "Qwen3VLTaylorOracle",
    "SCORING_PROTOCOLS",
    "DEFAULT_SCORING_PROTOCOL",
    "scoring_prefix_and_candidates",
    "verify_continuation_tokenization",
    "extract_choice_letter",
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
    *,
    fixed_grid_thw: tuple[int, int, int] | Sequence[int] | Tensor | None = None,
) -> Tensor:
    """3D M-RoPE position ids for a prompt whose visual tokens are region-major foveal tokens.

    Text tokens get identical ``(t, h, w)`` positions (``0, 1, 2, ...``).  The visual block
    starting at text position ``s`` gets ``(s + t, s + y, s + x)`` where ``t`` is the time
    slot and ``(y, x)`` the token's cell on the *merged* token grid (region ``(ry, rx)``,
    token ``j`` of its ``side x side`` merge grid -> ``y = ry*side + j // side``,
    ``x = rx*side + j % side``), i.e. the coordinates Qwen3-VL's own ``get_rope_index`` gives
    a dense grid - but valid for any sparse subset and any token order.  Text after the block
    resumes at ``s + max(extent_t, extent_h, extent_w)``.

    By default the extents are those of the *selected* tokens, so a sparse subset that omits the
    last frame (or the bottom / right border) pulls the following text positions earlier than
    the dense prompt.  ``fixed_grid_thw = (T_grid, H_merged, W_merged)`` pins the extents to the
    full candidate grid (merged-token units): text then resumes at
    ``s + max(T_grid, H_merged, W_merged, extent_t, extent_h, extent_w)`` - exactly where the
    dense prompt resumes - for any sparse subset.

    Args:
        visual_mask: ``[B, L]`` bool, exactly one contiguous block of
            ``K * tokens_per_region`` visual positions per row (or none).
        coords_tyx: ``[K, 3]`` or ``[B, K, 3]`` ``(t, region_row, region_col)``.
        tokens_per_region: merged tokens per region (a square number).
        fixed_grid_thw: optional full candidate grid ``(T_grid, H_merged, W_merged)`` (merged
            tokens) that fixes the text resume offset; ``None`` (default) keeps the legacy
            selected-extent behaviour bit-for-bit.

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
    fixed_extent: int | None = None
    if fixed_grid_thw is not None:
        grid = [int(v) for v in (fixed_grid_thw.flatten().tolist() if isinstance(fixed_grid_thw, Tensor)
                                 else fixed_grid_thw)]
        if len(grid) != 3:
            raise ValueError(f"fixed_grid_thw must be (T_grid, H_merged, W_merged), got {fixed_grid_thw!r}")
        fixed_extent = max(grid)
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
        if fixed_extent is None:
            extent = int(max(tt[b].max(), yy[b].max(), xx[b].max())) + 1
        else:
            extent = max(
                fixed_extent, int(tt[b].max()) + 1, int(yy[b].max()) + 1, int(xx[b].max()) + 1
            )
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


def region_mask_to_native_visual_keep_mask(
    region_mask: Tensor,
    grid_h: int,
    grid_w: int,
    tokens_per_region: int = 4,
) -> Tensor:
    """Region keep-mask -> keep-mask over HF's native video visual tokens (raster order).

    HF Qwen3-VL emits the merged tokens of a video in ``(t, y, x)`` raster order over the merged
    grid ``[T_g, grid_h * side, grid_w * side]`` (``side = sqrt(tokens_per_region)``).  Region
    ``(t, gy, gx)`` owns the ``side x side`` merged tokens ``(t, gy * side + jy, gx * side + jx)``.

    Args:
        region_mask: ``[T_g, grid_h * grid_w]`` or ``[T_g, grid_h, grid_w]`` (bool / 0-1).
        grid_h, grid_w: region grid.
        tokens_per_region: merged tokens per region (a square number).

    Returns:
        ``[T_g * (grid_h * side) * (grid_w * side)]`` bool on ``region_mask.device`` (pass as
        ``keep_visual_mask`` to :meth:`Qwen3VLTaylorOracle.score_mcq_from_hf_scaffold`);
        ``keep.sum() == region_mask.sum() * tokens_per_region``.
    """
    side = int(round(math.sqrt(tokens_per_region)))
    if side * side != tokens_per_region:
        raise ValueError(f"tokens_per_region must be a square number, got {tokens_per_region}")
    gh, gw = int(grid_h), int(grid_w)
    if region_mask.dim() == 3:
        if tuple(region_mask.shape[1:]) != (gh, gw):
            raise ValueError(f"region_mask [T_g, H, W] must have H, W = {gh}, {gw}, got {tuple(region_mask.shape)}")
    elif region_mask.dim() == 2:
        if region_mask.shape[1] != gh * gw:
            raise ValueError(f"region_mask [T_g, R] must have R = {gh * gw}, got {tuple(region_mask.shape)}")
    else:
        raise ValueError(f"region_mask must be [T_g, R] or [T_g, H, W], got {tuple(region_mask.shape)}")
    rm = region_mask.bool().reshape(region_mask.shape[0], gh, gw)
    keep = rm.repeat_interleave(side, dim=1).repeat_interleave(side, dim=2)
    return keep.reshape(-1)


def reorder_sparse_region_tokens_for_hf_scaffold(
    region_tokens: Tensor,
    deepstack_tokens: Sequence[Tensor] | None,
    coords_tyx: Tensor,
    tokens_per_region: int = 4,
) -> tuple[Tensor, list[Tensor] | None]:
    """Region-major sparse foveal tokens -> HF native raster order (scaffold visual slots).

    Flattens ``K`` selected regions of ``tokens_per_region`` merged tokens each and permutes them
    with :func:`sort_visual_tokens_raster`, giving the order of the ``True`` entries of
    :func:`region_mask_to_native_visual_keep_mask` - i.e. the kept visual slots of a sparsified HF
    scaffold.

    Args:
        region_tokens: ``[1, K, tpr, D]`` or ``[K, tpr, D]``.
        deepstack_tokens: ``None`` or a list of tensors shaped like ``region_tokens``.
        coords_tyx: ``[1, K, 3]`` or ``[K, 3]`` ``(t, gy, gx)`` of each region.
        tokens_per_region: merged tokens per region (a square number).

    Returns:
        ``(vis [K * tpr, D], deepstack list of [K * tpr, D] | None)``.
    """
    coords = coords_tyx
    if coords.dim() == 3:
        if coords.shape[0] != 1:
            raise ValueError(f"coords_tyx must be [K, 3] or [1, K, 3], got {tuple(coords.shape)}")
        coords = coords[0]
    if coords.dim() != 2 or coords.shape[-1] != 3:
        raise ValueError(f"coords_tyx must be [K, 3] or [1, K, 3], got {tuple(coords_tyx.shape)}")
    K = int(coords.shape[0])
    n = K * int(tokens_per_region)

    def flat(x: Tensor, name: str) -> Tensor:
        if x.dim() == 4:
            if x.shape[0] != 1:
                raise ValueError(f"{name} must be [1, K, tpr, D] or [K, tpr, D], got {tuple(x.shape)}")
            x = x[0]
        if x.dim() != 3 or x.shape[0] != K or x.shape[1] != tokens_per_region:
            raise ValueError(
                f"{name} must be [K={K}, tpr={tokens_per_region}, D] (optionally with a leading 1), got {tuple(x.shape)}"
            )
        return x.reshape(n, x.shape[-1])

    vis = flat(region_tokens, "region_tokens")
    ds = [flat(d, "deepstack_tokens[i]") for d in deepstack_tokens] if deepstack_tokens else None
    if n == 0:
        return vis, ds
    perm, _ = sort_visual_tokens_raster(coords, tokens_per_region)
    vis = vis[perm.to(vis.device)]
    if ds is not None:
        ds = [d[perm.to(d.device)] for d in ds]
    return vis, ds


# --------------------------------------------------------------------------------------
# MCQ scoring protocols (continuation tokenisation)
# --------------------------------------------------------------------------------------

#: ``"answer_colon_space"`` (default): prefix ``"Answer:"``, candidates ``" A"``, ``" B"``, ... -
#: the natural BPE split of ``"Answer: A"`` (``[..., ":", " A"]``).
#: ``"no_prefix"``: empty assistant prefix, candidates ``"A"``, ``"B"``, ...
#: ``"legacy_split_space"``: prefix ``"Answer: "``, candidates ``"A"``, ... - the historical protocol:
#: on Qwen tokenizers the trailing space becomes its own token (``220``) and the bare letter is an
#: unnatural continuation, so almost no probability mass lands on the letters.  Reproducibility only.
SCORING_PROTOCOLS: tuple[str, ...] = ("answer_colon_space", "no_prefix", "legacy_split_space")
DEFAULT_SCORING_PROTOCOL = "answer_colon_space"


def scoring_prefix_and_candidates(letters: Sequence[str], scoring_protocol: str) -> tuple[str, list[str]]:
    """``(assistant prefix, candidate continuation strings)`` of an MCQ ``scoring_protocol``."""
    letters = [str(l) for l in letters]
    if scoring_protocol == "answer_colon_space":
        return "Answer:", [f" {l}" for l in letters]
    if scoring_protocol == "no_prefix":
        return "", list(letters)
    if scoring_protocol == "legacy_split_space":
        return "Answer: ", list(letters)
    raise ValueError(f"unknown scoring_protocol {scoring_protocol!r}; expected one of {SCORING_PROTOCOLS}")


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    """``tokenizer(text, add_special_tokens=False).input_ids`` as a flat ``list[int]``."""
    out = tokenizer(text, add_special_tokens=False)
    ids = getattr(out, "input_ids", None)
    if ids is None:
        ids = out["input_ids"]
    if isinstance(ids, Tensor):
        ids = ids.reshape(-1).tolist()
    return [int(i) for i in ids]


def verify_continuation_tokenization(
    tokenizer: Any, full_prefix_text: str, candidate_strings: Sequence[str]
) -> dict[str, Any]:
    """Check that scoring ``prefix_ids + cand_ids`` equals tokenising ``prefix + candidate`` jointly.

    Conditional log-likelihood scoring feeds ``tokenizer(prefix)`` and reads the probability of
    ``tokenizer(candidate)``; that is only the probability of the *text* ``prefix + candidate`` if
    no BPE merge crosses the boundary.

    Returns:
        ``{"valid": bool, "mismatches": [{"candidate", "diverge_at", "split_ids", "joint_ids"}, ...],
        "prefix_ids": list[int], "candidate_ids": list[list[int]]}`` where ``split_ids`` /
        ``joint_ids`` are the two tokenisations from the first differing token on.
    """
    prefix_ids = _token_ids(tokenizer, full_prefix_text)
    cand_all: list[list[int]] = []
    mismatches: list[dict[str, Any]] = []
    for c in candidate_strings:
        cand = _token_ids(tokenizer, c)
        joint = _token_ids(tokenizer, full_prefix_text + c)
        cand_all.append(cand)
        split = prefix_ids + cand
        if split != joint:
            k = 0
            while k < min(len(split), len(joint)) and split[k] == joint[k]:
                k += 1
            mismatches.append({
                "candidate": c,
                "diverge_at": k,
                "prefix_len": len(prefix_ids),
                "split_ids": split[k:],
                "joint_ids": joint[k:],
            })
    return {"valid": not mismatches, "mismatches": mismatches, "prefix_ids": prefix_ids, "candidate_ids": cand_all}


_ANSWER_LETTER_RE = re.compile(r"(?i:answer)\s*(?:is)?\s*[:\uff1a]?\s*\(?\s*([A-Z])\b")
_LEADING_LETTER_RE = re.compile(r"^\W*\(?([A-Z])(?:[).:,\]\s]|$)")
_STANDALONE_LETTER_RE = re.compile(r"\b([A-Z])\b")


def extract_choice_letter(text: str, letters: Sequence[str]) -> str | None:
    """First valid choice letter of a generated answer: ``"Answer: X"``, a leading standalone
    letter (``"B"``, ``"(C) ..."``, ``"D."``) or else the first standalone valid letter; ``None``."""
    valid = set(letters)
    s = str(text).strip()
    for rx in (_ANSWER_LETTER_RE, _LEADING_LETTER_RE):
        m = rx.search(s)
        if m and m.group(1) in valid:
            return m.group(1)
    for m in _STANDALONE_LETTER_RE.finditer(s):
        if m.group(1) in valid:
            return m.group(1)
    return None


def _fp32_linear(h: Tensor, head: nn.Module) -> Tensor:
    """LM-head projection in float32: ``F.linear(h.float(), W.float(), b.float())``."""
    bias = getattr(head, "bias", None)
    return F.linear(h.float(), head.weight.float(), bias.float() if bias is not None else None)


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
    VIDEO_PAD = "<|video_pad|>"
    ANSWER_PREFIX = "Answer: "  # legacy_split_space prefix (kept for reproducibility; see SCORING_PROTOCOLS)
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
        fixed_grid_thw: tuple[int, int, int] | None = None,
    ) -> Tensor | None:
        """``[3, B, L]`` M-RoPE positions, or ``None`` (1D text positions) when unavailable.

        ``fixed_grid_thw`` (coords path only): see :func:`mrope_position_ids_from_coords`.
        """
        if not bool(visual_mask.any()):
            return None
        if coords_tyx is not None:
            return mrope_position_ids_from_coords(
                visual_mask, coords_tyx, tokens_per_region, fixed_grid_thw=fixed_grid_thw
            )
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

    def _lm_head(self) -> nn.Module:
        head = self.model.get_output_embeddings() if hasattr(self.model, "get_output_embeddings") else None
        return head if head is not None else self.model.lm_head

    def _logits_at(self, hidden: Tensor, positions: Tensor, *, fp32_head: bool = False) -> Tensor:
        """Next-token logits at ``positions`` only (avoids full-vocab logits for every token).

        ``fp32_head=True`` projects the selected hidden states in float32 (no bf16 head rounding).
        """
        head = self._lm_head()
        h = hidden[:, positions]
        if fp32_head:
            return _fp32_linear(h, head)
        return head(h).float()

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
        scoring_protocol: str = DEFAULT_SCORING_PROTOCOL,
        verify_tokenization: bool = True,
        fp32_head: bool = False,
        fixed_grid_thw: tuple[int, int, int] | None = None,
    ) -> dict[str, Any]:
        """Score multiple-choice answers by exact conditional log-likelihood of their letter.

        The prompt lists the options as ``"A. ..."``, ``"B. ..."``; the assistant turn starts
        with the prefix of ``scoring_protocol`` (see :func:`scoring_prefix_and_candidates`) and
        each candidate continuation's (summed, multi-token safe) log-probability is read off the
        teacher.  The default ``"answer_colon_space"`` scores ``"Answer:" + " A"`` - the natural
        BPE split of ``"Answer: A"``; ``"legacy_split_space"`` reproduces the historical (broken)
        ``"Answer: " + "A"`` split.  With ``verify_tokenization`` (default) the continuation
        boundary is checked against the joint tokenisation (:func:`verify_continuation_tokenization`)
        and a ``RuntimeError`` is raised on mismatch (never for the legacy protocol).
        ``text_only=True`` (or no visual tokens) drops the vision block entirely (blind baseline).
        Batch size 1.  ``visual_tokens`` is a keyword alias of ``foveal_tokens``.  ``fp32_head``
        computes the LM-head projection of the scored positions in float32.

        ``tokens_per_region=1`` with per-token ``coords_tyx [N_vis, 3]`` (e.g.
        ``SparseFovealViT.forward_rectangular_dense``) skips the region expansion / raster
        permutation: the tokens are used in the given order with M-RoPE positions taken directly
        from the per-token coordinates.

        ``fixed_grid_thw = (T_grid, H_merged, W_merged)`` (with ``coords_tyx``) makes the text after
        the visual block resume at the full candidate grid's offset even when the sparse selection
        omits the last frame / border rows (:func:`mrope_position_ids_from_coords`).

        Returns:
            ``{"letters", "logprobs", "pred_idx", "pred_letter", "margin", "num_visual_tokens",
            "scoring_protocol", "candidate_prob_mass", "centered_logprobs", "is_tie",
            "tied_indices", "candidate_token_ids", "total_seq_len"}`` where ``margin`` is top-1
            minus top-2 log-probability (``inf`` for a single choice) and ``total_seq_len`` the
            prompt length (incl. the assistant prefix, excl. candidate tokens).
        """
        self.load()
        if foveal_tokens is None:
            foveal_tokens = visual_tokens
        ctx = self._custom_mcq_context(
            question, choices, foveal_tokens, deepstack_tokens, grid_thw=grid_thw, coords_tyx=coords_tyx,
            text_only=text_only, tokens_per_region=tokens_per_region, raster_order=raster_order,
            scoring_protocol=scoring_protocol, fixed_grid_thw=fixed_grid_thw,
        )
        cand_ids = self._candidate_ids(ctx["prefix_text"], ctx["candidates"], scoring_protocol, verify_tokenization)
        scores = self._score_candidates(ctx["run"], ctx["prefix_ids"], cand_ids, fp32_head=fp32_head)
        res = self._mcq_result(
            ctx["letters"], scores, ctx["n_vis"], scoring_protocol=scoring_protocol, candidate_token_ids=cand_ids
        )
        res["total_seq_len"] = int(ctx["prefix_ids"].shape[1])
        return res

    # ------------------------------------------------------------ MCQ helpers
    def _mcq_text(self, question: str | None, choices: Sequence[str] | None) -> tuple[list[str], str]:
        if question is None:
            raise ValueError("question is required")
        if not choices:
            raise ValueError("choices must be non-empty")
        letters = [chr(ord("A") + i) for i in range(len(choices))]
        options = "\n".join(f"{l}. {c}" for l, c in zip(letters, choices))
        return letters, f"{question}\n{options}\n{self.MCQ_INSTRUCTION}"

    def _custom_mcq_context(
        self,
        question: str | None,
        choices: Sequence[str] | None,
        foveal_tokens: Tensor | None,
        deepstack_tokens: Sequence[Tensor] | None,
        *,
        grid_thw: Tensor | None,
        coords_tyx: Tensor | None,
        text_only: bool,
        tokens_per_region: int,
        raster_order: bool,
        scoring_protocol: str,
        fixed_grid_thw: tuple[int, int, int] | None = None,
    ) -> dict[str, Any]:
        """Prompt ids + a ``run(ids) -> hidden`` closure for the custom (pre-expanded pad) path.

        ``run`` accepts ``prefix_ids`` optionally extended by continuation tokens (text tokens
        appended after the prompt get the next M-RoPE text positions).
        """
        letters, text = self._mcq_text(question, choices)
        prefix_str, candidates = scoring_prefix_and_candidates(letters, scoring_protocol)
        use_vis = (not text_only) and foveal_tokens is not None
        vis = _flatten_visual(foveal_tokens) if use_vis else None
        n_vis = int(vis.shape[0]) if vis is not None else 0
        prefix_text = self._user_prompt(text, n_vis) + prefix_str
        prefix_ids, vmask = self._tokenize_prompt(prefix_text, n_vis)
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
                tokens_per_region=pos_tpr, fixed_grid_thw=fixed_grid_thw,
            )
            emb = self._embed(ids, m, vis)
            return self._hidden_states(emb, torch.ones_like(ids), pos, m, ds)

        return {
            "letters": letters,
            "candidates": candidates,
            "prefix_text": prefix_text,
            "prefix_ids": prefix_ids,
            "n_vis": n_vis,
            "run": run,
        }

    def _candidate_ids(
        self, prefix_text: str, candidates: Sequence[str], scoring_protocol: str, verify_tokenization: bool
    ) -> list[list[int]]:
        """Token ids of each candidate continuation (boundary-verified unless legacy / disabled)."""
        tok = self.processor.tokenizer
        if verify_tokenization and scoring_protocol != "legacy_split_space":
            res = verify_continuation_tokenization(tok, prefix_text, candidates)
            if not res["valid"]:
                raise RuntimeError(
                    f"scoring protocol {scoring_protocol!r}: candidate continuations do not tokenise "
                    f"independently of the prefix (prefix_ids + cand_ids != joint ids): {res['mismatches'][:3]}"
                )
            ids = [list(t) for t in res["candidate_ids"]]
        else:
            ids = [_token_ids(tok, c) for c in candidates]
        for c, t in zip(candidates, ids):
            if not t:
                raise ValueError(f"candidate {c!r} tokenises to an empty sequence")
        return ids

    def _score_candidates(
        self,
        run: Callable[[Tensor], Tensor],
        prefix_ids: Tensor,
        cand_ids: Sequence[Sequence[int]],
        *,
        fp32_head: bool = False,
    ) -> list[float]:
        """Summed log-probability of each candidate continuation after ``prefix_ids``.

        Single-token candidates share one forward pass; otherwise every candidate is appended to
        the prefix and teacher-forced (positions ``L0 - 1 .. L0 - 2 + len(t)`` predict it).
        """
        L0 = int(prefix_ids.shape[1])
        dev = prefix_ids.device
        if all(len(t) == 1 for t in cand_ids):
            hidden = run(prefix_ids)
            logits = self._logits_at(hidden, torch.tensor([L0 - 1], device=dev), fp32_head=fp32_head)
            logp = torch.log_softmax(logits[0, 0], -1)
            return [float(logp[t[0]]) for t in cand_ids]
        scores: list[float] = []
        for t in cand_ids:
            ext = torch.tensor([list(t)], device=dev, dtype=prefix_ids.dtype)
            hidden = run(torch.cat([prefix_ids, ext], dim=1))
            pos = torch.arange(L0 - 1, L0 - 1 + len(t), device=dev)
            logp = torch.log_softmax(self._logits_at(hidden, pos, fp32_head=fp32_head)[0], -1)
            idx = torch.tensor(list(t), device=logp.device)
            scores.append(float(logp[torch.arange(len(t), device=logp.device), idx].sum()))
        return scores

    @staticmethod
    def _mcq_result(
        letters: list[str],
        scores: list[float],
        n_vis: int,
        *,
        scoring_protocol: str = DEFAULT_SCORING_PROTOCOL,
        candidate_token_ids: Sequence[Sequence[int]] | None = None,
    ) -> dict[str, Any]:
        scores = [float(s) for s in scores]
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        margin = scores[order[0]] - scores[order[1]] if len(scores) > 1 else float("inf")
        max_s = scores[order[0]]
        mean_lp = sum(scores) / len(scores)
        return {
            "letters": letters,
            "logprobs": scores,
            "pred_idx": order[0],
            "pred_letter": letters[order[0]],
            "margin": margin,
            "num_visual_tokens": int(n_vis),
            "scoring_protocol": str(scoring_protocol),
            "candidate_prob_mass": float(sum(math.exp(lp) for lp in scores)),
            "centered_logprobs": [float(lp - mean_lp) for lp in scores],
            "is_tie": bool(len(scores) > 1 and margin <= 1e-6),
            "tied_indices": [i for i, s in enumerate(scores) if max_s - s <= 1e-6],
            "candidate_token_ids": [[int(x) for x in t] for t in (candidate_token_ids or [])],
        }

    # ------------------------------------------------- native HF parity scorer
    def _processor_token_ids(self) -> tuple[int | None, int | None]:
        """``(image_token_id, video_token_id)`` of the processor / tokenizer."""
        proc = self.processor
        tok = proc.tokenizer
        image_id = getattr(proc, "image_token_id", None)
        video_id = getattr(proc, "video_token_id", None)
        if image_id is None:
            image_id = tok.convert_tokens_to_ids(self.IMAGE_PAD)
        if video_id is None:
            video_id = tok.convert_tokens_to_ids(self.VIDEO_PAD)
        return image_id, video_id

    def _native_rope_index(
        self, inputs: dict[str, Any], input_ids: Tensor, image_id: int | None, video_id: int | None
    ) -> tuple[Tensor, str]:
        """``[3, 1, L]`` M-RoPE positions exactly as HF's forward computes them (or 1D fallback)."""
        L = int(input_ids.shape[1])
        fallback = torch.arange(L, device=input_ids.device).view(1, 1, L).expand(3, 1, L).clone()
        inner = getattr(self.model, "model", None)
        fn = getattr(inner, "get_rope_index", None)
        if fn is None:
            return fallback, "fallback_1d"
        params = inspect.signature(fn).parameters
        cand: dict[str, Any] = {"attention_mask": inputs.get("attention_mask")}
        for key in ("image_grid_thw", "video_grid_thw"):
            if isinstance(inputs.get(key), Tensor):
                cand[key] = inputs[key].clone()  # some versions edit the grid in place
        if "mm_token_type_ids" in params:  # transformers >= 5
            mm = inputs.get("mm_token_type_ids")
            if not isinstance(mm, Tensor):
                mm = torch.zeros_like(input_ids, dtype=torch.int32)
                if image_id is not None:
                    mm[input_ids == image_id] = 1
                if video_id is not None:
                    mm[input_ids == video_id] = 2
            cand["mm_token_type_ids"] = mm
        if isinstance(inputs.get("second_per_grid_ts"), Tensor):
            cand["second_per_grid_ts"] = inputs["second_per_grid_ts"]
        kw = {k: v for k, v in cand.items() if k in params and v is not None}
        try:
            pos, _ = fn(input_ids, **kw)
        except Exception:  # noqa: BLE001 - incompatible signature / grid mismatch -> 1D fallback
            return fallback, "fallback_1d"
        return pos.to(input_ids.device).long(), "get_rope_index"

    @torch.no_grad()
    def prepare_native_hf_mcq_inputs(
        self,
        frames: Tensor,
        question: str,
        choices: Sequence[str],
        *,
        timestamps_sec: Sequence[float] | None = None,
        fps: float = 2.0,
        native_video_mode: bool = True,
        scoring_protocol: str = DEFAULT_SCORING_PROTOCOL,
        verify_tokenization: bool = True,
        video_prompt_style: str = "canonical",
    ) -> dict[str, Any]:
        """Stage 1 scaffold: the exact HF processor inputs of an MCQ prompt + derived tensors.

        Frames go through ``self.processor`` with ``do_resize=False`` (video mode: one video with
        ``do_sample_frames=False`` and ``video_metadata`` from :func:`_video_metadata`, so the
        per-frame ``<t seconds>`` text tokens carry the real ``timestamps_sec`` when given).

        ``video_prompt_style`` (video mode only):

        * ``"canonical"`` (default): the user turn holds a bare ``<|video_pad|>``, which the
          processor expands to Qwen3-VL's native layout
          ``<t0 seconds><|vision_start|>pads<|vision_end|><t1 seconds><|vision_start|>...`` on every
          transformers version (4.57 replaced the chat template's whole
          ``<|vision_start|><|video_pad|><|vision_end|>`` block with exactly this).
        * ``"chat_template"``: the chat template's ``<|vision_start|><|video_pad|><|vision_end|>``
          verbatim; transformers >= 5 only replaces the pad token, so the per-frame blocks end up
          nested inside one extra outer ``<|vision_start|>`` / ``<|vision_end|>`` pair.

        Returns:
            ``{"inputs"`` (HF model kwargs on ``self.device``, floats in the model dtype),
            ``"input_ids" [1, L]``, ``"attention_mask" [1, L]``, ``"position_ids" [3, 1, L]``
            (``model.model.get_rope_index``), ``"visual_mask" [1, L]`` (image / video pad tokens),
            ``"grid_thw"``, ``"letters"``, ``"candidate_strings"``, ``"candidate_token_ids"``,
            ``"num_visual_tokens"``, ``"scoring_protocol"``, ``"prompt"``,
            ``"position_ids_source"`` (``"get_rope_index"`` or ``"fallback_1d"``),
            ``"native_video_mode"``, ``"video_metadata"``, ``"video_prompt_style"``}.
        """
        if video_prompt_style not in ("canonical", "chat_template"):
            raise ValueError(f"video_prompt_style must be 'canonical' or 'chat_template', got {video_prompt_style!r}")
        self.load()
        letters, text = self._mcq_text(question, choices)
        prefix_str, candidates = scoring_prefix_and_candidates(letters, scoring_protocol)
        video = _frames_to_uint8(frames)  # [T, 3, H, W] uint8 (CPU)
        T = int(video.shape[0])
        pil = _uint8_to_pil(video)
        proc = self.processor
        if native_video_mode:
            vtok = getattr(proc, "video_token", self.VIDEO_PAD)
            vision = vtok if video_prompt_style == "canonical" else "<|vision_start|>" + vtok + "<|vision_end|>"
        else:
            itok = getattr(proc, "image_token", self.IMAGE_PAD)
            vision = ("<|vision_start|>" + itok + "<|vision_end|>") * T
        prompt = "<|im_start|>user\n" + vision + text + "<|im_end|>\n<|im_start|>assistant\n" + prefix_str
        cand_ids = self._candidate_ids(prompt, candidates, scoring_protocol, verify_tokenization)
        kw: dict[str, Any] = {"text": [prompt], "return_tensors": "pt", "do_resize": False}
        meta = None
        if native_video_mode:
            meta = _video_metadata(T, fps, timestamps_sec)
            kw["videos"] = [pil]
            kw["video_metadata"] = [meta]
            kw["do_sample_frames"] = False
        else:
            kw["images"] = pil
        inputs = dict(proc(**kw))
        inputs.pop("video_metadata", None)
        model_dtype = next(self.model.parameters()).dtype
        for k, v in list(inputs.items()):
            if isinstance(v, Tensor):
                v = v.to(self.device)
                if v.is_floating_point():
                    v = v.to(model_dtype)
                inputs[k] = v
        ids = inputs["input_ids"]
        if ids.dim() != 2 or ids.shape[0] != 1:
            raise RuntimeError(f"expected a single [1, L] prompt, got {tuple(ids.shape)}")
        attention_mask = inputs.get("attention_mask")
        if not isinstance(attention_mask, Tensor):
            attention_mask = torch.ones_like(ids)
        image_id, video_id = self._processor_token_ids()
        visual_mask = torch.zeros_like(ids, dtype=torch.bool)
        for i in (image_id, video_id):
            if i is not None:
                visual_mask |= ids == i
        position_ids, pos_src = self._native_rope_index(inputs, ids, image_id, video_id)
        grid = inputs.get("video_grid_thw") if native_video_mode else inputs.get("image_grid_thw")
        return {
            "inputs": inputs,
            "input_ids": ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "visual_mask": visual_mask,
            "grid_thw": grid,
            "letters": letters,
            "candidate_strings": list(candidates),
            "candidate_token_ids": cand_ids,
            "num_visual_tokens": int(visual_mask.sum()),
            "scoring_protocol": scoring_protocol,
            "prompt": prompt,
            "position_ids_source": pos_src,
            "native_video_mode": bool(native_video_mode),
            "video_metadata": meta,
            "video_prompt_style": video_prompt_style if native_video_mode else None,
        }

    @torch.no_grad()
    def score_mcq_native_hf(
        self,
        frames: Tensor,
        question: str,
        choices: Sequence[str],
        *,
        fps: float = 2.0,
        native_video_mode: bool = True,
        timestamps_sec: Sequence[float] | None = None,
        scoring_protocol: str = DEFAULT_SCORING_PROTOCOL,
        verify_tokenization: bool = True,
        fp32_head: bool = False,
        video_prompt_style: str = "canonical",
    ) -> dict[str, Any]:
        """Score the same MCQ through the *unmodified* HF ``AutoProcessor`` + model forward.

        Parity reference (Stage 1) for the custom dense / sparse paths: the inputs come from
        :meth:`prepare_native_hf_mcq_inputs` and go through the full ``self.model(**inputs)``
        forward (HF's own vision tower, DeepStack injection and ``get_rope_index`` M-RoPE).  The
        user turn is built like :meth:`score_mcq_choices` (same question / options / instruction
        text and ``scoring_protocol`` prefix), with the processor's native placeholder in place of
        the pre-expanded pad tokens.

        Args:
            frames: ``[T, 3, H, W]`` (or ``[1, T, 3, H, W]``) float in ``[0, 1]`` or uint8 in
                ``[0, 255]``; ``H, W`` divisible by ``patch_size * merge_size`` (32 for Qwen3-VL).
                Float frames are quantised to uint8 (``round(x * 255)``), as any real decoder would.
            fps: sampling rate of the given frames (video-mode timestamps ``i / fps``) when
                ``timestamps_sec`` is not given.
            native_video_mode: ``True``: one video (``videos=[frames]``, consecutive frame pairs
                form temporal patches, per-frame timestamp tokens); ``False``: ``T`` separate
                images (``images=frames``).
            timestamps_sec: true sample times of the frames (seconds) for the timestamp tokens.
            fp32_head: run the decoder through ``model.model`` and apply the LM head in float32
                (instead of HF's own ``lm_head`` in the model dtype).
            video_prompt_style: see :meth:`prepare_native_hf_mcq_inputs`.

        Returns:
            Same schema as :meth:`score_mcq_choices`; ``num_visual_tokens`` counts the
            processor's expanded image / video pad tokens and ``total_seq_len`` is the
            processor prompt length.
        """
        sc = self.prepare_native_hf_mcq_inputs(
            frames, question, choices, timestamps_sec=timestamps_sec, fps=fps, native_video_mode=native_video_mode,
            scoring_protocol=scoring_protocol, verify_tokenization=verify_tokenization,
            video_prompt_style=video_prompt_style,
        )
        inputs = sc["inputs"]
        ids = sc["input_ids"]
        cand_ids = sc["candidate_token_ids"]
        fwd_params = inspect.signature(self.model.forward).parameters
        inner = getattr(self.model, "model", None)
        use_fp32 = bool(fp32_head) and inner is not None

        def logits_for(extra: list[int], n_keep: int) -> Tensor:
            """Logits of the last ``n_keep`` positions of ``prefix + extra``."""
            run = dict(inputs)
            if extra:
                ext = torch.tensor([extra], device=self.device, dtype=ids.dtype)
                run["input_ids"] = torch.cat([ids, ext], dim=1)
                for key in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
                    if key in run and isinstance(run[key], Tensor):
                        fill = 1 if key == "attention_mask" else 0
                        run[key] = torch.cat([run[key], torch.full_like(ext, fill).to(run[key].dtype)], dim=1)
            run["use_cache"] = False
            if use_fp32:
                hidden = inner(**run).last_hidden_state[:, -n_keep:]
                return _fp32_linear(hidden, self._lm_head())[0]
            if "logits_to_keep" in fwd_params:
                run["logits_to_keep"] = n_keep
            out = self.model(**run)
            return out.logits[0, -n_keep:].float()

        if all(len(t) == 1 for t in cand_ids):
            logp = torch.log_softmax(logits_for([], 1)[-1], -1)
            scores = [float(logp[t[0]]) for t in cand_ids]
        else:
            scores = []
            for t in cand_ids:
                # Positions L0-1 .. L0-2+len(t) predict the candidate's tokens.
                lg = logits_for(list(t), len(t) + 1)[: len(t)]
                logp = torch.log_softmax(lg, -1)
                scores.append(float(logp[torch.arange(len(t)), torch.tensor(list(t), device=logp.device)].sum()))
        res = self._mcq_result(
            sc["letters"], scores, sc["num_visual_tokens"], scoring_protocol=scoring_protocol,
            candidate_token_ids=cand_ids,
        )
        res["total_seq_len"] = int(ids.shape[1])
        return res

    # --------------------------------------- scaffold-preserving custom scoring
    @torch.no_grad()
    def extract_hf_visual_features(self, scaffold: Mapping[str, Any]) -> tuple[Tensor, list[Tensor] | None]:
        """Stage 2: HF's own vision tower on the scaffold's pixels.

        Runs ``model.model.visual(pixel_values, grid_thw=grid_thw)`` on ``scaffold["inputs"]``
        (``pixel_values_videos`` / ``video_grid_thw`` or ``pixel_values`` / ``image_grid_thw``).

        Returns:
            ``(merged [N_vis, D], deepstack list of [N_vis, D] | None)`` in the processor's token
            order (exactly what ``Qwen3VLModel.forward`` scatters into the pad positions).
        """
        self.load()
        inputs = scaffold["inputs"]
        if isinstance(inputs.get("pixel_values_videos"), Tensor):
            pv, grid = inputs["pixel_values_videos"], inputs.get("video_grid_thw")
        elif isinstance(inputs.get("pixel_values"), Tensor):
            pv, grid = inputs["pixel_values"], inputs.get("image_grid_thw")
        else:
            raise ValueError("scaffold['inputs'] holds neither pixel_values_videos nor pixel_values")
        if grid is None:
            raise ValueError("scaffold['inputs'] is missing the grid_thw of its pixels")
        inner = getattr(self.model, "model", self.model)
        visual = getattr(inner, "visual", None) or getattr(self.model, "visual", None)
        if visual is None:
            raise AttributeError("model has no `.model.visual` / `.visual` vision tower")
        vdtype = getattr(visual, "dtype", None) or next(visual.parameters()).dtype
        out = visual(pv.to(vdtype), grid_thw=grid)
        merged: Tensor
        deepstack: list[Tensor] | None
        if getattr(out, "pooler_output", None) is not None:  # transformers >= 5
            merged = out.pooler_output
            ds = getattr(out, "deepstack_features", None)
            deepstack = list(ds) if ds else None
        elif isinstance(out, (tuple, list)):  # transformers 4.x: (merged, deepstack_features)
            merged = out[0]
            deepstack = list(out[1]) if len(out) > 1 and out[1] is not None else None
        else:
            merged, deepstack = out, None
        if isinstance(merged, (tuple, list)):
            merged = torch.cat(list(merged), dim=0)
        return merged.reshape(-1, merged.shape[-1]), (
            [d.reshape(-1, d.shape[-1]) for d in deepstack] if deepstack else None
        )

    def sparsify_hf_scaffold(
        self, scaffold: Mapping[str, Any], keep_visual_mask: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Drop the visual tokens with ``keep_visual_mask == False`` from the HF scaffold.

        Every text token (incl. ``<|vision_start|>`` / ``<|vision_end|>`` and per-frame timestamp
        tokens) is kept, and every retained token keeps its exact HF 3D M-RoPE position.

        Args:
            keep_visual_mask: ``[N_vis]`` bool over the scaffold's visual tokens (sequence order);
                ``None`` keeps all.

        Returns:
            ``{"input_ids" [1, L'], "attention_mask" [1, L'], "position_ids" [3, 1, L'],
            "visual_mask" [1, L'], "keep_seq" [L], "keep_visual_mask" [N_vis]}``.
        """
        dev = self.device
        input_ids = scaffold["input_ids"].to(dev)
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"scaffold input_ids must be [1, L], got {tuple(input_ids.shape)}")
        L = int(input_ids.shape[1])
        am = scaffold.get("attention_mask")
        attention_mask = am.to(dev) if isinstance(am, Tensor) else torch.ones_like(input_ids)
        position_ids = scaffold["position_ids"].to(dev)
        if position_ids.dim() == 2:
            position_ids = position_ids.unsqueeze(1)
        if position_ids.dim() != 3 or position_ids.shape[1] != 1 or position_ids.shape[2] != L:
            raise ValueError(f"scaffold position_ids must be [3, 1, {L}], got {tuple(position_ids.shape)}")
        visual_mask = scaffold["visual_mask"].to(dev).bool().reshape(1, L)
        vis_pos = visual_mask[0].nonzero().flatten()
        n_full = int(vis_pos.numel())
        if keep_visual_mask is None:
            keep = torch.ones(n_full, dtype=torch.bool, device=dev)
        else:
            keep = keep_visual_mask.to(dev).bool().flatten()
            if keep.numel() != n_full:
                raise ValueError(f"keep_visual_mask has {keep.numel()} entries, scaffold has {n_full} visual tokens")
        keep_seq = torch.ones(L, dtype=torch.bool, device=dev)
        keep_seq[vis_pos] = keep
        return {
            "input_ids": input_ids[:, keep_seq],
            "attention_mask": attention_mask[:, keep_seq],
            "position_ids": position_ids[:, :, keep_seq],
            "visual_mask": visual_mask[:, keep_seq],
            "keep_seq": keep_seq,
            "keep_visual_mask": keep,
        }

    def _scaffold_runner(
        self,
        scaffold: Mapping[str, Any],
        visual_embeds: Tensor,
        deepstack_embeds: Sequence[Tensor] | None,
        keep_visual_mask: Tensor | None,
    ) -> tuple[Callable[[Tensor], Tensor], Tensor, int]:
        """``(run(ids) -> hidden, prefix_ids [1, L'], n_visual_kept)`` on the (sparsified) scaffold."""
        sp = self.sparsify_hf_scaffold(scaffold, keep_visual_mask)
        input_ids, attention_mask = sp["input_ids"], sp["attention_mask"]
        position_ids, visual_mask = sp["position_ids"], sp["visual_mask"]
        keep = sp["keep_visual_mask"]
        n_full, n_vis = int(keep.numel()), int(visual_mask.sum())
        vis = _flatten_visual(visual_embeds)
        ds = [_flatten_visual(d) for d in deepstack_embeds] if deepstack_embeds else None
        if n_vis != n_full:  # full-length features (main and / or DeepStack): select the kept ones
            if vis.shape[0] == n_full:
                vis = vis[keep.to(vis.device)]
            if ds is not None:
                ds = [d[keep.to(d.device)] if d.shape[0] == n_full else d for d in ds]
        if vis.shape[0] != n_vis:
            raise ValueError(f"visual_embeds has {vis.shape[0]} tokens, the (sparse) scaffold has {n_vis} visual slots")
        if ds is not None:
            for d in ds:
                if d.shape[0] != n_vis:
                    raise ValueError(f"deepstack embeds have {d.shape[0]} tokens, expected {n_vis}")
        L = int(input_ids.shape[1])
        next_pos = int(position_ids.max()) + 1 if L else 0

        def run(ids: Tensor) -> Tensor:
            n_ext = int(ids.shape[1]) - L
            if n_ext < 0 or not torch.equal(ids[:, :L], input_ids):
                raise ValueError("run() expects the scaffold ids optionally followed by continuation tokens")
            pos, m, am = position_ids, visual_mask, attention_mask
            if n_ext:
                ext_pos = (next_pos + torch.arange(n_ext, device=ids.device)).to(pos.dtype)
                pos = torch.cat([pos, ext_pos.view(1, 1, -1).expand(pos.shape[0], 1, -1)], dim=2)
                m = torch.cat([m, torch.zeros(1, n_ext, dtype=torch.bool, device=ids.device)], dim=1)
                am = torch.cat([am, torch.ones(1, n_ext, dtype=am.dtype, device=ids.device)], dim=1)
            emb = self._embed(ids, m, vis)
            return self._hidden_states(emb, am, pos, m, ds)

        return run, input_ids, n_vis

    @torch.no_grad()
    def score_mcq_from_hf_scaffold(
        self,
        scaffold: Mapping[str, Any],
        visual_embeds: Tensor,
        deepstack_embeds: Sequence[Tensor] | None = None,
        *,
        keep_visual_mask: Tensor | None = None,
        fp32_head: bool = False,
    ) -> dict[str, Any]:
        """Stages 2-4: custom LLM scoring on the EXACT HF processor scaffold.

        The prompt ids, attention mask, 3D M-RoPE ``position_ids`` and visual slots come from
        :meth:`prepare_native_hf_mcq_inputs`; ``visual_embeds`` (``[N, D]`` or any ``[1, ..., D]``)
        and ``deepstack_embeds`` are scattered into the visual slots in sequence order.

        * Stage 2: ``visual_embeds`` from :meth:`extract_hf_visual_features` (HF tower replay).
        * Stage 3: custom vision features (e.g. ``SparseFovealViT.forward_native_dense`` re-ordered
          to raster order with :func:`sort_visual_tokens_raster`).
        * Stage 4: ``keep_visual_mask [N_vis]`` drops visual tokens (:meth:`sparsify_hf_scaffold`):
          all text / timestamp / vision-delimiter tokens and the exact positions of every retained
          token are preserved.  ``visual_embeds`` may hold either the kept tokens only or all
          ``N_vis`` tokens (then the kept ones are selected).  All-``True`` == Stage 3 bit-for-bit.

        Partial masks may drop whole temporal groups (first, intermediate or final) or every
        visual token: the text continuing after the visual blocks keeps its dense HF positions, so
        the last prompt token holds ``position_ids.max()`` and continuation tokens resume exactly
        where the dense scaffold would.

        Returns:
            Same schema as :meth:`score_mcq_choices` (``num_visual_tokens`` = retained tokens,
            ``total_seq_len`` = sparsified prompt length ``L - dropped visual tokens``).
        """
        self.load()
        run, prefix_ids, n_vis = self._scaffold_runner(scaffold, visual_embeds, deepstack_embeds, keep_visual_mask)
        cand_ids = [list(t) for t in scaffold["candidate_token_ids"]]
        scores = self._score_candidates(run, prefix_ids, cand_ids, fp32_head=fp32_head)
        res = self._mcq_result(
            list(scaffold["letters"]), scores, n_vis,
            scoring_protocol=scaffold.get("scoring_protocol", DEFAULT_SCORING_PROTOCOL),
            candidate_token_ids=cand_ids,
        )
        res["total_seq_len"] = int(prefix_ids.shape[1])
        return res

    # ------------------------------------------------------------ generation
    def _stop_token_ids(self) -> set[int]:
        tok = self.processor.tokenizer
        stop: set[int] = set()
        eos = getattr(tok, "eos_token_id", None)
        if isinstance(eos, int):
            stop.add(eos)
        unk = getattr(tok, "unk_token_id", None)
        for t in ("<|im_end|>", "<|endoftext|>"):
            try:
                i = tok.convert_tokens_to_ids(t)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(i, int) and i != unk:
                stop.add(i)
        return stop

    def _greedy_decode(
        self, run: Callable[[Tensor], Tensor], prefix_ids: Tensor, max_new_tokens: int
    ) -> list[int]:
        """Greedy decoding without KV cache (full re-forward per step, exact conditioning)."""
        stop = self._stop_token_ids()
        ids = prefix_ids
        new: list[int] = []
        for _ in range(int(max_new_tokens)):
            hidden = run(ids)
            logits = self._logits_at(hidden, torch.tensor([ids.shape[1] - 1], device=ids.device))[0, 0]
            nxt = int(torch.argmax(logits))
            if nxt in stop:
                break
            new.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device, dtype=ids.dtype)], dim=1)
        return new

    @torch.no_grad()
    def generate_mcq_answer(
        self,
        question: str,
        choices: Sequence[str],
        foveal_tokens: Tensor | None = None,
        deepstack_tokens: Sequence[Tensor] | None = None,
        *,
        coords_tyx: Tensor | None = None,
        tokens_per_region: int = 4,
        text_only: bool = False,
        scoring_protocol: str = "no_prefix",
        max_new_tokens: int = 16,
        scaffold: Mapping[str, Any] | None = None,
        keep_visual_mask: Tensor | None = None,
        fixed_grid_thw: tuple[int, int, int] | None = None,
    ) -> dict[str, Any]:
        """Greedy-decode an answer under the same prompt + visual conditioning as the scorers.

        * ``scaffold`` given: decodes after the scaffold's own prompt (built with *its*
          ``scoring_protocol``; prepare it with ``scoring_protocol="no_prefix"`` for a free answer)
          with ``foveal_tokens`` / ``deepstack_tokens`` as visual embeds (HF's own features from
          :meth:`extract_hf_visual_features` when ``foveal_tokens`` is ``None``) and optional
          ``keep_visual_mask`` - exactly the conditioning of :meth:`score_mcq_from_hf_scaffold`.
        * otherwise: the custom pre-expanded-pad prompt of :meth:`score_mcq_choices` with the
          ``scoring_protocol`` prefix (default ``"no_prefix"``: the assistant turn is empty);
          ``fixed_grid_thw`` as in :meth:`score_mcq_choices`.

        The first valid choice letter is extracted from ``"Answer: X"``, a leading standalone
        letter, or the first standalone valid letter.

        Returns:
            ``{"text", "pred_letter" (str | None), "pred_idx" (-1 if none), "scoring_protocol",
            "generated_token_ids"}``.
        """
        self.load()
        letters, _ = self._mcq_text(question, choices)
        if scaffold is not None:
            if foveal_tokens is None:
                foveal_tokens, deepstack_tokens = self.extract_hf_visual_features(scaffold)
            run, prefix_ids, _ = self._scaffold_runner(scaffold, foveal_tokens, deepstack_tokens, keep_visual_mask)
            protocol = str(scaffold.get("scoring_protocol", scoring_protocol))
        else:
            ctx = self._custom_mcq_context(
                question, choices, foveal_tokens, deepstack_tokens, grid_thw=None, coords_tyx=coords_tyx,
                text_only=text_only, tokens_per_region=tokens_per_region, raster_order=True,
                scoring_protocol=scoring_protocol, fixed_grid_thw=fixed_grid_thw,
            )
            run, prefix_ids = ctx["run"], ctx["prefix_ids"]
            protocol = scoring_protocol
        new = self._greedy_decode(run, prefix_ids, max_new_tokens)
        text = self.processor.tokenizer.decode(new, skip_special_tokens=True)
        pred = extract_choice_letter(text, letters)
        return {
            "text": text,
            "pred_letter": pred,
            "pred_idx": letters.index(pred) if pred is not None else -1,
            "scoring_protocol": protocol,
            "generated_token_ids": new,
        }


def _frames_to_uint8(frames: Tensor) -> Tensor:
    """``[T, 3, H, W]`` (or ``[1, T, 3, H, W]``) float ``[0, 1]`` / uint8 -> CPU uint8 ``[T, 3, H, W]``."""
    if frames.dim() == 5:
        if frames.shape[0] != 1:
            raise ValueError(f"only batch size 1 is supported, got {tuple(frames.shape)}")
        frames = frames[0]
    if frames.dim() != 4 or frames.shape[1] != 3:
        raise ValueError(f"frames must be [T, 3, H, W], got {tuple(frames.shape)}")
    frames = frames.detach().cpu()
    if frames.dtype == torch.uint8:
        return frames.contiguous()
    return (frames.float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).contiguous()


def _uint8_to_pil(video: Tensor) -> list[Any]:
    """``[T, 3, H, W]`` uint8 -> list of RGB ``PIL.Image`` (falls back to HWC uint8 arrays)."""
    arrs = [f.permute(1, 2, 0).numpy() for f in video]
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        return arrs
    return [Image.fromarray(a) for a in arrs]


def _video_metadata(num_frames: int, fps: float, timestamps_sec: Sequence[float] | None = None) -> Any:
    """``VideoMetadata`` for pre-sampled frames (dict if ``VideoMetadata`` is unavailable).

    Without ``timestamps_sec`` the frames are ``0..T-1`` at ``fps`` (timestamps ``i / fps``).  With
    ``timestamps_sec`` (``T >= 2`` true sample times, increasing overall) the frames are placed on a
    10 Hz source grid - ``frames_indices = round(t * 10)`` (made non-decreasing), ``fps = 10`` - so
    HF's ``Qwen3VLProcessor`` renders the real ``<t seconds>`` tokens (``idx / fps``, averaged per
    temporal patch, printed with 0.1 s resolution).
    """
    n = int(num_frames)
    meta: dict[str, Any] | None = None
    if timestamps_sec is not None:
        ts = [float(t) for t in timestamps_sec]
        if len(ts) != n:
            raise ValueError(f"timestamps_sec has {len(ts)} entries for {n} frames")
        if len(ts) >= 2 and ts[-1] > ts[0]:
            src_fps = 10.0
            idx: list[int] = []
            prev = 0
            for t in ts:
                i = max(prev, max(0, int(round(t * src_fps))))
                idx.append(i)
                prev = i
            total = max(idx[-1] + 1, n)
            meta = {
                "total_num_frames": int(total),
                "fps": src_fps,
                "duration": max(float(ts[-1]), total / src_fps),
                "frames_indices": idx,
            }
    if meta is None:
        meta = {
            "total_num_frames": n,
            "fps": float(fps),
            "duration": float(n) / float(fps),
            "frames_indices": list(range(n)),
        }
    try:
        from transformers.video_utils import VideoMetadata  # noqa: PLC0415

        params = inspect.signature(VideoMetadata).parameters
        return VideoMetadata(**{k: v for k, v in meta.items() if k in params})
    except Exception:  # noqa: BLE001 - older transformers: plain dict metadata
        return meta
