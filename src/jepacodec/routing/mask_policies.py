"""P1.5 mask policies, the lambda-blend semantic router and spatial-coherence diagnostics.

Every policy is pure PyTorch, deterministic (seeded policies use a local
``torch.Generator``) and returns a ``[T, R]`` bool mask with **exactly** ``k`` True
entries, where ``R = grid_h * grid_w`` and region ``r = gy * grid_w + gx``.

``valid_mask`` (optional) marks the real-image cells of a letterboxed frame; it may be
``[R]`` (same for every frame) or ``[T, R]``. Policies draw from valid cells first and only
spill into padding cells when ``k`` exceeds the number of valid cells.

Tie-breaking everywhere is "earliest flat index ``t * R + r`` wins".
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import torch
from torch import Tensor

__all__ = [
    "within_frame_rank",
    "chunk_rank",
    "robust_sobel_outlier",
    "coverage_cells_valid",
    "select_topk_constrained",
    "mask_uniform",
    "mask_regular_lattice",
    "mask_contiguous_blocks",
    "overlapping_block_marginals",
    "mask_disjoint_blocks",
    "mask_center_prior_independent",
    "mask_sobel_b",
    "mask_sobel_b_blocks",
    "mask_sobel_outlier",
    "mask_sobel_fixed_per_frame",
    "mask_spatially_shuffled",
    "mask_translated_coherent",
    "mask_blended_semantic_sobel",
    "mask_matched_quota_disjoint_blocks",
    "aggregate_temporal_pairs",
    "pack_mask_hex",
    "unpack_mask_hex",
    "compute_mask_diagnostics",
    "MASK_POLICIES",
]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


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


def _valid_tr(valid_mask: Tensor | None, T: int, R: int, device: torch.device | None = None) -> Tensor | None:
    """Broadcast ``valid_mask`` (``[R]``, ``[gh, gw]`` or ``[T, R]``) to ``[T, R]`` bool."""
    if valid_mask is None:
        return None
    v = valid_mask.to(device=device) if device is not None else valid_mask
    v = v.bool()
    if v.numel() == R:
        return v.reshape(1, R).expand(T, R)
    if v.shape == (T, R):
        return v
    raise ValueError(f"valid_mask must have R={R} or [T={T}, R={R}] elements, got {tuple(valid_mask.shape)}")


def _check_k(k: int, T: int, R: int) -> int:
    k = int(k)
    if not 1 <= k <= T * R:
        raise ValueError(f"k must be in [1, T*R={T * R}], got {k}")
    return k


def _check_scores(scores: Tensor) -> tuple[int, int]:
    if scores.dim() != 2:
        raise ValueError(f"scores must be [T, R], got {tuple(scores.shape)}")
    return int(scores.shape[0]), int(scores.shape[1])


def _balanced_quotas(T: int, k: int) -> list[int]:
    """``k // T`` per frame, +1 for the first ``k % T`` frames."""
    base, extra = divmod(int(k), int(T))
    return [base + (1 if t < extra else 0) for t in range(T)]


def _capacity_quotas(k: int, valid_caps: list[int], R: int, priority: list[int]) -> list[int]:
    """Water-filling per-frame quotas summing to ``k``.

    Each round gives +1 to every frame with spare valid capacity (a partial last round goes
    to frames in ``priority`` order); padding capacity (up to ``R`` per frame) is only used
    once all valid cells are allocated. With equal capacities this is the balanced split
    ``k // T`` (+1 on the first ``k % T`` frames of ``priority``).
    """
    T = len(valid_caps)
    q = [0] * T
    remaining = int(k)
    for caps in (valid_caps, [R] * T):
        while remaining > 0:
            avail = [t for t in priority if q[t] < caps[t]]
            if not avail:
                break
            for t in avail[: min(remaining, len(avail))]:
                q[t] += 1
            remaining -= min(remaining, len(avail))
    return q


def _valid_caps(valid: Tensor | None, T: int, R: int) -> list[int]:
    return [R] * T if valid is None else [int(c) for c in valid.sum(1).tolist()]


def _ordinal_rank(values: Tensor, valid: Tensor, rank_invalid: bool = False) -> Tensor:
    """1-D: valid entries -> rank in [0, 1] (higher value -> higher rank; equal values: the
    earlier index ranks higher); invalid entries -> -1, or with ``rank_invalid`` their own
    ordinal rank mapped into ``[-2, -1]`` (still strictly below every valid entry). float64."""
    n = values.numel()
    out = torch.full((n,), -1.0, dtype=torch.float64, device=values.device)
    if rank_invalid and not bool(valid.all()):
        out = _ordinal_rank(values, ~valid) - 2.0  # invalid -> [-2, -1]; valid -> -3 (overwritten)
    idx = torch.nonzero(valid, as_tuple=False).flatten()
    m = idx.numel()
    if m == 0:
        return out
    v = torch.nan_to_num(values[idx].double(), nan=-math.inf)
    # Ascending by value, ties: later index first (so the earliest index ranks highest).
    order = torch.arange(m - 1, -1, -1, device=values.device)
    order = order[torch.sort(v[order], stable=True).indices]
    ranks = torch.empty(m, dtype=torch.float64, device=values.device)
    ranks[order] = torch.arange(m, dtype=torch.float64, device=values.device) / max(1, m - 1)
    if m == 1:
        ranks.fill_(1.0)
    out[idx] = ranks
    return out


def _order_cells(cells: list[int], t: int, T: int, phase: int) -> list[int]:
    """Spatially spread permutation of ``cells`` for frame ``t`` (coprime stride, rotating)."""
    n = len(cells)
    if n == 0:
        return []
    step = _coprime_step(n)
    offset = max(1, n // max(1, T))
    start = (t * offset + phase) % n
    return [cells[(j * step + start) % n] for j in range(n)]


def _spread_pick(items: list[int], m: int, phase: int = 0) -> list[int]:
    """``m`` evenly spaced elements of ``items`` (``m <= len(items)``), rotated by ``phase``."""
    L = len(items)
    if m >= L:
        return list(items)
    picks = [(int((i + 0.5) * L / m) + phase) % L for i in range(m)]
    return [items[p] for p in sorted(picks)]


def _mask_from_cells(cells: list[tuple[int, int]], T: int, R: int, device: torch.device | None = None) -> Tensor:
    m = torch.zeros(T, R, dtype=torch.bool, device=device)
    if cells:
        tt = torch.tensor([c[0] for c in cells], dtype=torch.long, device=device)
        rr = torch.tensor([c[1] for c in cells], dtype=torch.long, device=device)
        m[tt, rr] = True
    return m


def _fill_per_frame(order_per_frame: list[list[int]], quotas: list[int], R: int, device=None) -> Tensor:
    T = len(quotas)
    m = torch.zeros(T, R, dtype=torch.bool, device=device)
    for t, q in enumerate(quotas):
        if q > 0:
            m[t, torch.tensor(order_per_frame[t][:q], dtype=torch.long, device=device)] = True
    return m


def _valid_first_order(t: int, R: int, valid: Tensor | None, perm: list[int]) -> list[int]:
    """``perm`` (an ordering of range(R)) with frame ``t``'s valid cells moved first (stable)."""
    if valid is None:
        return perm
    vrow = valid[t].tolist()
    return [r for r in perm if vrow[r]] + [r for r in perm if not vrow[r]]


# --------------------------------------------------------------------------------------
# score transforms
# --------------------------------------------------------------------------------------


def within_frame_rank(scores: Tensor, valid_mask: Tensor | None = None) -> Tensor:
    """``[T, R]`` scores -> within-frame percentile ranks in ``[0, 1]`` (float64).

    Higher score -> higher rank; equal scores are broken deterministically (the earlier
    region ranks higher). Padding cells (``~valid_mask``) get ``-1`` so every valid cell
    ranks above every padding cell.
    """
    T, R = _check_scores(scores)
    valid = _valid_tr(valid_mask, T, R, scores.device)
    out = torch.empty(T, R, dtype=torch.float64, device=scores.device)
    for t in range(T):
        vt = valid[t] if valid is not None else torch.ones(R, dtype=torch.bool, device=scores.device)
        out[t] = _ordinal_rank(scores[t], vt)
    return out


def chunk_rank(scores: Tensor, valid_mask: Tensor | None = None) -> Tensor:
    """``[T, R]`` scores -> chunk-level (flattened ``T * R``) percentile ranks in ``[0, 1]``.

    Valid cells are ranked in ``[0, 1]``; padding cells are ranked among themselves in
    ``[-2, -1]`` (strictly below every valid cell). Within each group the ranks are
    order-isomorphic to ``scores`` (earliest-flat-index tie-break), so valid-first Top-K on
    the ranks equals valid-first Top-K on the raw scores, while cross-frame differences are
    preserved.
    """
    T, R = _check_scores(scores)
    valid = _valid_tr(valid_mask, T, R, scores.device)
    vflat = valid.reshape(-1) if valid is not None else torch.ones(T * R, dtype=torch.bool, device=scores.device)
    return _ordinal_rank(scores.reshape(-1), vflat, rank_invalid=True).view(T, R)


def robust_sobel_outlier(sobel: Tensor, valid_mask: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    """Per-frame positive MAD z-score ``relu((x - median) / (1.4826 * MAD + eps))``.

    Median and MAD are taken over the frame's valid cells (all cells if ``valid_mask`` is
    ``None`` or a frame has no valid cell). Returns float64 ``[T, R]``.
    """
    T, R = _check_scores(sobel)
    valid = _valid_tr(valid_mask, T, R, sobel.device)
    x = torch.nan_to_num(sobel.double(), nan=0.0)
    out = torch.empty_like(x)
    for t in range(T):
        vals = x[t]
        if valid is not None and bool(valid[t].any()):
            vals = vals[valid[t]]
        med = vals.median()
        mad = (vals - med).abs().median()
        out[t] = torch.relu((x[t] - med) / (1.4826 * mad + eps))
    return out


# --------------------------------------------------------------------------------------
# coverage + constrained Top-K
# --------------------------------------------------------------------------------------


def coverage_cells_valid(
    T: int, grid_h: int, grid_w: int, n: int, phase: int = 0, valid_mask: Tensor | None = None
) -> list[tuple[int, int]]:
    """``n`` deterministic coverage cells ``(t, r)`` spread over space and time.

    Round-robin across frames: each round gives one more cell to every frame that still has
    an unused valid cell; a final partial round (and the ``n < T`` case) uses evenly spaced
    frames over ``[0, T)``. Within a frame, valid cells follow a coprime-stride permutation
    rotating with ``t`` and ``phase``. Padding cells are only used once every valid cell of
    the chunk is taken (``n > T * valid_count``).
    """
    R = int(grid_h) * int(grid_w)
    T = int(T)
    n = int(n)
    if n <= 0:
        return []
    if n > T * R:
        raise ValueError(f"n={n} > T*R={T * R}")
    valid = _valid_tr(valid_mask, T, R)
    valid_orders: list[list[int]] = []
    invalid_orders: list[list[int]] = []
    for t in range(T):
        if valid is None:
            v_cells, i_cells = list(range(R)), []
        else:
            vrow = valid[t].tolist()
            v_cells = [r for r in range(R) if vrow[r]]
            i_cells = [r for r in range(R) if not vrow[r]]
        valid_orders.append(_order_cells(v_cells, t, T, phase))
        invalid_orders.append(_order_cells(i_cells, t, T, phase))

    out: list[tuple[int, int]] = []
    for orders in (valid_orders, invalid_orders):
        j = 0
        while len(out) < n:
            avail = [t for t in range(T) if len(orders[t]) > j]
            if not avail:
                break
            need = n - len(out)
            frames = avail if need >= len(avail) else _spread_pick(avail, need, phase)
            out.extend((t, orders[t][j]) for t in frames)
            j += 1
        if len(out) >= n:
            break
    return out


def select_topk_constrained(
    scores: Tensor,
    k: int,
    *,
    reserve: float = 0.0,
    phase: int = 0,
    grid_h: int = 8,
    grid_w: int = 8,
    valid_mask: Tensor | None = None,
    max_per_frame: int | None = None,
) -> Tensor:
    """``[T, R]`` bool mask with exactly ``k`` True entries.

    1. ``k_cov = int(round(reserve * k))`` coverage cells from :func:`coverage_cells_valid`.
    2. The remaining ``k - k_cov`` slots go by descending ``scores`` (ties: earliest
       ``t * R + r``), valid cells first, padding cells only if needed to reach ``k``.
    3. ``max_per_frame`` is a hard per-frame cap whenever ``max_per_frame * T >= k``
       (otherwise it is relaxed only as much as needed to reach ``k``).
    """
    T, R = _check_scores(scores)
    k = _check_k(k, T, R)
    if not 0.0 <= float(reserve) <= 1.0:
        raise ValueError(f"reserve must be in [0, 1], got {reserve}")
    if grid_h * grid_w != R:
        raise ValueError(f"grid {grid_h}x{grid_w} != R={R}")
    device = scores.device
    valid = _valid_tr(valid_mask, T, R)
    k_cov = min(k, int(round(float(reserve) * k)))
    cap = int(max_per_frame) if max_per_frame is not None else None
    if cap is not None and cap < 0:
        raise ValueError("max_per_frame must be >= 0")

    sel = torch.zeros(T * R, dtype=torch.bool)
    counts = [0] * T
    enforce_cap = cap is not None and cap * T >= k
    taken = 0
    for t, r in coverage_cells_valid(T, grid_h, grid_w, k_cov, phase, valid):
        if enforce_cap and counts[t] >= cap:
            continue  # over-cap coverage slot -> handed to the score-ordered fill
        sel[t * R + r] = True
        counts[t] += 1
        taken += 1
    remaining = k - taken
    if remaining > 0:
        flat = torch.nan_to_num(scores.detach().reshape(-1).double().cpu(), nan=-math.inf)
        order = torch.sort(-flat, stable=True).indices.tolist()  # desc, ties -> earliest index
        vflat = valid.reshape(-1).cpu().tolist() if valid is not None else None
        sel_l = sel.tolist()
        # (require valid?, enforce cap?): valid first throughout; the cap is relaxed last.
        if vflat is not None:
            passes: list[tuple[bool | None, bool]] = [(True, True), (False, True), (True, False), (False, False)]
        else:
            passes = [(None, True), (None, False)]
        for need_valid, use_cap in passes:
            if remaining == 0:
                break
            if not use_cap and cap is None:
                continue  # already covered by the capped pass(es)
            for i in order:
                if remaining == 0:
                    break
                if sel_l[i]:
                    continue
                if need_valid is not None and bool(vflat[i]) != need_valid:
                    continue
                t = i // R
                if use_cap and cap is not None and counts[t] >= cap:
                    continue
                sel_l[i] = True
                counts[t] += 1
                remaining -= 1
        sel = torch.tensor(sel_l, dtype=torch.bool)
    assert int(sel.sum()) == k
    return sel.view(T, R).to(device)


# --------------------------------------------------------------------------------------
# policies
# --------------------------------------------------------------------------------------


def mask_uniform(T: int, R: int, k: int, seed: int = 0, valid_mask: Tensor | None = None) -> Tensor:
    """Balanced per-frame random mask: ``k // T`` (+1 on ``k % T`` random frames) per frame,
    drawn uniformly from the frame's valid cells first. With a ``[T, R]`` valid mask of
    uneven per-frame capacity the quotas water-fill valid capacity before any padding."""
    k = _check_k(k, T, R)
    g = torch.Generator().manual_seed(int(seed))
    valid = _valid_tr(valid_mask, T, R)
    quotas = _capacity_quotas(k, _valid_caps(valid, T, R), R, torch.randperm(T, generator=g).tolist())
    orders = [_valid_first_order(t, R, valid, torch.randperm(R, generator=g).tolist()) for t in range(T)]
    return _fill_per_frame(orders, quotas, R)


def mask_regular_lattice(
    T: int, grid_h: int, grid_w: int, k: int, phase: int = 0, valid_mask: Tensor | None = None
) -> Tensor:
    """Deterministic spatially strided lattice rotating across frames over valid cells."""
    R = grid_h * grid_w
    k = _check_k(k, T, R)
    return _mask_from_cells(coverage_cells_valid(T, grid_h, grid_w, k, phase, valid_mask), T, R)


def mask_contiguous_blocks(
    T: int,
    grid_h: int,
    grid_w: int,
    k: int,
    block_h: int = 2,
    block_w: int = 2,
    seed: int = 0,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Random contiguous ``block_h x block_w`` macro-region blocks per frame.

    Each frame gets a balanced quota (``k // T``, +1 on ``k % T`` random frames; water-filled
    against per-frame valid capacity for a ``[T, R]`` valid mask). Blocks fully
    inside the valid area are drawn (in random order) until the quota is met; the last block
    is trimmed in raster order to hit the quota exactly. Any shortfall is topped up with
    random valid cells, then random padding cells.
    """
    R = grid_h * grid_w
    k = _check_k(k, T, R)
    bh, bw = max(1, min(int(block_h), grid_h)), max(1, min(int(block_w), grid_w))
    g = torch.Generator().manual_seed(int(seed))
    valid = _valid_tr(valid_mask, T, R)
    quotas = _capacity_quotas(k, _valid_caps(valid, T, R), R, torch.randperm(T, generator=g).tolist())
    positions = [(y, x) for y in range(grid_h - bh + 1) for x in range(grid_w - bw + 1)]
    out = torch.zeros(T, R, dtype=torch.bool)
    for t in range(T):
        q = quotas[t]
        vrow = valid[t].tolist() if valid is not None else [True] * R
        chosen: list[int] = []
        chosen_set: set[int] = set()
        perm = torch.randperm(len(positions), generator=g).tolist()
        for pi in perm:
            if len(chosen) >= q:
                break
            y, x = positions[pi]
            cells = [(y + dy) * grid_w + (x + dx) for dy in range(bh) for dx in range(bw)]
            if not all(vrow[c] for c in cells):
                continue
            for c in cells:
                if len(chosen) >= q:
                    break
                if c not in chosen_set:
                    chosen.append(c)
                    chosen_set.add(c)
        if len(chosen) < q:  # top-up: valid cells first, then padding
            fill = _valid_first_order(t, R, valid, torch.randperm(R, generator=g).tolist())
            for c in fill:
                if len(chosen) >= q:
                    break
                if c not in chosen_set:
                    chosen.append(c)
                    chosen_set.add(c)
        if chosen:
            out[t, torch.tensor(chosen, dtype=torch.long)] = True
    return out


def _block_size(block_h: int, block_w: int, grid_h: int, grid_w: int) -> tuple[int, int]:
    return max(1, min(int(block_h), grid_h)), max(1, min(int(block_w), grid_w))


def _valid_row(valid: Tensor | None, t: int, R: int) -> list[bool]:
    return valid[t].cpu().tolist() if valid is not None else [True] * R


def _valid_bbox(vrow: list[bool], grid_h: int, grid_w: int) -> tuple[int, int, int, int]:
    """Half-open bounding box ``(y0, y1, x0, x1)`` of the valid cells (whole grid if none)."""
    cells = [r for r, v in enumerate(vrow) if v]
    if not cells:
        return 0, grid_h, 0, grid_w
    ys = [r // grid_w for r in cells]
    xs = [r % grid_w for r in cells]
    return min(ys), max(ys) + 1, min(xs), max(xs) + 1


def _block_cells(y: int, x: int, bh: int, bw: int, grid_w: int) -> list[int]:
    return [(y + dy) * grid_w + (x + dx) for dy in range(bh) for dx in range(bw)]


def _disjoint_tiles(vrow: list[bool], grid_h: int, grid_w: int, bh: int, bw: int) -> list[list[int]]:
    """Fully-valid non-overlapping ``bh x bw`` tiles aligned to the valid bounding box origin
    (raster order of tile origins); each tile is its cells in raster order."""
    y0, y1, x0, x1 = _valid_bbox(vrow, grid_h, grid_w)
    tiles = []
    for y in range(y0, y1 - bh + 1, bh):
        for x in range(x0, x1 - bw + 1, bw):
            cells = _block_cells(y, x, bh, bw, grid_w)
            if all(vrow[c] for c in cells):
                tiles.append(cells)
    return tiles


def _topup(chosen: list[int], chosen_set: set[int], q: int, order: list[int]) -> None:
    for c in order:
        if len(chosen) >= q:
            break
        if c not in chosen_set:
            chosen.append(c)
            chosen_set.add(c)


def overlapping_block_marginals(
    grid_h: int, grid_w: int, block_h: int = 2, block_w: int = 2, valid_mask: Tensor | None = None
) -> Tensor:
    """Per-cell marginal of a uniformly drawn fully-valid overlapping ``bh x bw`` block.

    Returns a ``[R]`` float64 probability vector (sums to 1 over valid cells, 0 on invalid
    cells): cell ``r``'s weight is the number of fully-valid blocks ``(y, x)`` with
    ``0 <= y <= grid_h - bh``, ``0 <= x <= grid_w - bw`` that contain it. Without any
    fully-valid block it falls back to uniform over the valid cells (all cells if none valid).
    This is the centre prior :func:`mask_contiguous_blocks` induces (on a 4x8 valid band with
    2x2 blocks, interior cells are 4x as likely as the corners).
    """
    R = int(grid_h) * int(grid_w)
    bh, bw = _block_size(block_h, block_w, grid_h, grid_w)
    if valid_mask is None:
        vrow = [True] * R
    else:
        v = valid_mask.bool().reshape(-1).cpu()
        if v.numel() != R:
            raise ValueError(f"valid_mask must have R={R} elements, got {tuple(valid_mask.shape)}")
        vrow = v.tolist()
    w = torch.zeros(R, dtype=torch.float64)
    for y in range(grid_h - bh + 1):
        for x in range(grid_w - bw + 1):
            cells = _block_cells(y, x, bh, bw, grid_w)
            if all(vrow[c] for c in cells):
                w[cells] += 1.0
    if float(w.sum()) <= 0.0:
        w = torch.tensor([1.0 if v else 0.0 for v in vrow], dtype=torch.float64)
        if float(w.sum()) <= 0.0:
            w = torch.ones(R, dtype=torch.float64)
    return w / w.sum()


def mask_disjoint_blocks(
    T: int,
    grid_h: int,
    grid_w: int,
    k: int,
    block_h: int = 2,
    block_w: int = 2,
    seed: int = 0,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Random non-overlapping ``bh x bw`` tiles: spatial coherence with **equal marginals**.

    Per frame, the fully-valid tiles of a disjoint tiling aligned to the valid bounding box
    are drawn uniformly without replacement until the balanced quota is met (last tile
    trimmed in raster order); a shortfall is topped up with random valid, then padding cells.
    On a 4x8 valid band (2x2 tiles) the 8 tiles cover each valid cell exactly once, so every
    valid cell has the same inclusion probability (``1/8`` at 4 cells per frame), unlike
    :func:`mask_contiguous_blocks`'s centre-heavy overlapping blocks.
    """
    R = grid_h * grid_w
    k = _check_k(k, T, R)
    bh, bw = _block_size(block_h, block_w, grid_h, grid_w)
    g = torch.Generator().manual_seed(int(seed))
    valid = _valid_tr(valid_mask, T, R)
    quotas = _capacity_quotas(k, _valid_caps(valid, T, R), R, torch.randperm(T, generator=g).tolist())
    out = torch.zeros(T, R, dtype=torch.bool)
    for t in range(T):
        q = quotas[t]
        vrow = _valid_row(valid, t, R)
        tiles = _disjoint_tiles(vrow, grid_h, grid_w, bh, bw)
        chosen: list[int] = []
        chosen_set: set[int] = set()
        if tiles:
            for ti in torch.randperm(len(tiles), generator=g).tolist():
                if len(chosen) >= q:
                    break
                _topup(chosen, chosen_set, q, tiles[ti])
        if len(chosen) < q:
            _topup(chosen, chosen_set, q, _valid_first_order(t, R, valid, torch.randperm(R, generator=g).tolist()))
        if chosen:
            out[t, torch.tensor(chosen, dtype=torch.long)] = True
    return out


def mask_center_prior_independent(
    T: int,
    grid_h: int,
    grid_w: int,
    k: int,
    block_h: int = 2,
    block_w: int = 2,
    seed: int = 0,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Independent cells drawn from :func:`overlapping_block_marginals` (centre prior, no
    contiguity): matches :func:`mask_contiguous_blocks`'s per-cell marginals without its
    ``bh x bw`` coherence. Balanced per-frame quotas as the block policies; cells are drawn
    without replacement (``torch.multinomial``); any shortfall is topped up valid-first."""
    R = grid_h * grid_w
    k = _check_k(k, T, R)
    bh, bw = _block_size(block_h, block_w, grid_h, grid_w)
    g = torch.Generator().manual_seed(int(seed))
    valid = _valid_tr(valid_mask, T, R)
    quotas = _capacity_quotas(k, _valid_caps(valid, T, R), R, torch.randperm(T, generator=g).tolist())
    out = torch.zeros(T, R, dtype=torch.bool)
    prob_cache: dict[tuple[bool, ...], Tensor] = {}
    for t in range(T):
        q = quotas[t]
        if q <= 0:
            continue
        vrow = _valid_row(valid, t, R)
        key = tuple(vrow)
        if key not in prob_cache:
            vm = None if valid is None else torch.tensor(vrow, dtype=torch.bool)
            prob_cache[key] = overlapping_block_marginals(grid_h, grid_w, bh, bw, vm)
        probs = prob_cache[key]
        n_draw = min(q, int((probs > 0).sum()))
        chosen = torch.multinomial(probs, num_samples=n_draw, replacement=False, generator=g).tolist() if n_draw else []
        chosen_set = set(chosen)
        if len(chosen) < q:
            _topup(chosen, chosen_set, q, _valid_first_order(t, R, valid, torch.randperm(R, generator=g).tolist()))
        out[t, torch.tensor(chosen, dtype=torch.long)] = True
    return out


def _global_sobel_z(sobel: Tensor, valid: Tensor | None) -> Tensor:
    """Chunk-level z-score of ``sobel`` (mean / std over the valid cells), float64."""
    x = torch.nan_to_num(sobel.double(), nan=0.0)
    ref = x[valid] if valid is not None and bool(valid.any()) else x.reshape(-1)
    std = ref.std(unbiased=False) if ref.numel() > 1 else torch.tensor(1.0, dtype=x.dtype, device=x.device)
    return (x - ref.mean()) / (std + 1e-6)


def mask_sobel_b(sobel: Tensor, k: int, *, valid_mask: Tensor | None = None) -> Tensor:
    """Global (chunk-level) z-scored Sobel Top-K, no coverage reserve."""
    T, R = _check_scores(sobel)
    valid = _valid_tr(valid_mask, T, R, sobel.device)
    z = _global_sobel_z(sobel, valid)
    return select_topk_constrained(z, k, reserve=0.0, grid_h=1, grid_w=R, valid_mask=valid)


def mask_sobel_b_blocks(
    sobel: Tensor,
    k: int,
    block_h: int = 2,
    block_w: int = 2,
    valid_mask: Tensor | None = None,
    *,
    grid_h: int | None = None,
    grid_w: int | None = None,
) -> Tensor:
    """Sobel-B on disjoint ``bh x bw`` tiles: content-driven spatial coherence.

    Uses the same chunk-level z-score as :func:`mask_sobel_b`; each fully-valid disjoint tile
    (aligned to its frame's valid bounding box) scores the mean z of its cells and tiles are
    taken globally across ``(t, tile)`` by descending score (ties: earliest ``(t, tile)``).
    If ``k`` is not a multiple of ``bh * bw`` the final tile keeps only its highest-scoring
    cells; if the tiles run out, the remainder is filled by cell z-score, valid cells first.
    ``grid_h`` / ``grid_w`` default to a square grid (``R`` must then be a perfect square).
    """
    T, R = _check_scores(sobel)
    k = _check_k(k, T, R)
    if grid_h is None or grid_w is None:
        side = int(round(math.sqrt(R)))
        if side * side != R:
            raise ValueError(f"R={R} is not square; pass grid_h / grid_w")
        grid_h, grid_w = side, side
    if grid_h * grid_w != R:
        raise ValueError(f"grid {grid_h}x{grid_w} != R={R}")
    bh, bw = _block_size(block_h, block_w, grid_h, grid_w)
    valid = _valid_tr(valid_mask, T, R)
    z = _global_sobel_z(sobel.detach().cpu(), valid).cpu()
    zl = z.tolist()
    cand: list[tuple[float, int, int, list[int]]] = []  # (-score, t, tile_idx, cells)
    for t in range(T):
        for i, cells in enumerate(_disjoint_tiles(_valid_row(valid, t, R), grid_h, grid_w, bh, bw)):
            cand.append((-sum(zl[t][c] for c in cells) / len(cells), t, i, cells))
    cand.sort(key=lambda c: (c[0], c[1], c[2]))
    sel = torch.zeros(T, R, dtype=torch.bool)
    remaining = k
    for _, t, _, cells in cand:
        if remaining <= 0:
            break
        take = cells if len(cells) <= remaining else sorted(cells, key=lambda c: (-zl[t][c], c))[:remaining]
        sel[t, torch.tensor(take, dtype=torch.long)] = True
        remaining -= len(take)
    if remaining > 0:  # tiles exhausted: valid-first by cell z-score (ties -> earliest flat index)
        flat = z.reshape(-1)
        order = torch.sort(-flat, stable=True).indices.tolist()
        vflat = valid.reshape(-1).cpu().tolist() if valid is not None else [True] * (T * R)
        sflat = sel.reshape(-1)
        for need in (True, False):
            for i in order:
                if remaining <= 0:
                    break
                if not sflat[i] and vflat[i] == need:
                    sflat[i] = True
                    remaining -= 1
        sel = sflat.view(T, R)
    assert int(sel.sum()) == k
    return sel.to(sobel.device)


def mask_sobel_outlier(
    sobel: Tensor,
    k: int,
    *,
    reserve: float = 0.25,
    phase: int = 0,
    grid_h: int = 8,
    grid_w: int = 8,
    valid_mask: Tensor | None = None,
    max_per_frame: int | None = None,
    rank_norm: bool = False,
) -> Tensor:
    """Top-K on :func:`robust_sobel_outlier` with a proportional coverage reserve.

    ``rank_norm=True`` replaces the outlier scores by their :func:`chunk_rank`; since that
    rank is order-isomorphic within the valid and within the padding cells (same tie-break)
    and selection is valid-first, the mask is bit-for-bit identical either way (also when
    ``k`` exceeds the valid cells), and identical to
    ``mask_blended_semantic_sobel(..., lam=0.0)`` (chunk scope).
    """
    score = robust_sobel_outlier(sobel, valid_mask)
    if rank_norm:
        score = chunk_rank(score, valid_mask)
    return select_topk_constrained(
        score, k, reserve=reserve, phase=phase, grid_h=grid_h, grid_w=grid_w,
        valid_mask=valid_mask, max_per_frame=max_per_frame,
    )


def mask_sobel_fixed_per_frame(
    sobel: Tensor, k: int, *, grid_h: int = 8, grid_w: int = 8, valid_mask: Tensor | None = None
) -> Tensor:
    """Exactly ``k // T`` (+1 for the first ``k % T`` frames) cells per frame, chosen by
    :func:`robust_sobel_outlier` (valid cells first, ties -> earliest region)."""
    T, R = _check_scores(sobel)
    k = _check_k(k, T, R)
    if grid_h * grid_w != R:
        raise ValueError(f"grid {grid_h}x{grid_w} != R={R}")
    score = robust_sobel_outlier(sobel, valid_mask).cpu()
    valid = _valid_tr(valid_mask, T, R)
    orders = []
    for t in range(T):
        perm = torch.sort(-score[t], stable=True).indices.tolist()
        orders.append(_valid_first_order(t, R, valid, perm))
    return _fill_per_frame(orders, _balanced_quotas(T, k), R).to(sobel.device)


def mask_spatially_shuffled(ref_mask: Tensor, seed: int = 0, valid_mask: Tensor | None = None) -> Tensor:
    """Same per-frame counts as ``ref_mask``, spatial positions drawn at random (valid first)."""
    T, R = _check_scores(ref_mask)
    counts = ref_mask.bool().sum(1).tolist()
    g = torch.Generator().manual_seed(int(seed))
    valid = _valid_tr(valid_mask, T, R)
    orders = [_valid_first_order(t, R, valid, torch.randperm(R, generator=g).tolist()) for t in range(T)]
    return _fill_per_frame(orders, [int(c) for c in counts], R).to(ref_mask.device)


def mask_translated_coherent(
    ref_mask: Tensor, grid_h: int, grid_w: int, seed: int = 0, valid_mask: Tensor | None = None
) -> Tensor:
    """Shift each frame's ``[grid_h, grid_w]`` mask by a random non-zero ``(dy, dx)``.

    A pure translation (preserving shape and connected components) is drawn uniformly among
    the shifts that keep every selected cell on a valid in-bounds cell. If none exists, the
    frame is shifted cyclically inside the bounding box of its valid cells (a bijection, so
    counts are preserved; selected cells outside that box stay put).
    """
    T, R = _check_scores(ref_mask)
    if grid_h * grid_w != R:
        raise ValueError(f"grid {grid_h}x{grid_w} != R={R}")
    g = torch.Generator().manual_seed(int(seed))
    valid = _valid_tr(valid_mask, T, R)
    ref = ref_mask.bool().cpu()
    out = torch.zeros(T, R, dtype=torch.bool)
    for t in range(T):
        cells = torch.nonzero(ref[t], as_tuple=False).flatten().tolist()
        if not cells:
            continue
        vrow = valid[t].cpu().tolist() if valid is not None else [True] * R
        ys = [c // grid_w for c in cells]
        xs = [c % grid_w for c in cells]
        feasible: list[tuple[int, int]] = []
        for dy in range(-(grid_h - 1), grid_h):
            for dx in range(-(grid_w - 1), grid_w):
                if dy == 0 and dx == 0:
                    continue
                ok = True
                for y, x in zip(ys, xs):
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < grid_h and 0 <= nx < grid_w) or not vrow[ny * grid_w + nx]:
                        ok = False
                        break
                if ok:
                    feasible.append((dy, dx))
        if feasible:
            dy, dx = feasible[int(torch.randint(len(feasible), (1,), generator=g))]
            new = [(y + dy) * grid_w + (x + dx) for y, x in zip(ys, xs)]
        else:
            vcells = [r for r in range(R) if vrow[r]] or list(range(R))
            y0, y1 = min(r // grid_w for r in vcells), max(r // grid_w for r in vcells)
            x0, x1 = min(r % grid_w for r in vcells), max(r % grid_w for r in vcells)
            bh, bw = y1 - y0 + 1, x1 - x0 + 1
            shifts = [(a, b) for a in range(bh) for b in range(bw) if (a, b) != (0, 0)]
            dy, dx = shifts[int(torch.randint(len(shifts), (1,), generator=g))] if shifts else (0, 0)
            new = []
            for y, x in zip(ys, xs):
                if y0 <= y <= y1 and x0 <= x <= x1:
                    new.append((y0 + (y - y0 + dy) % bh) * grid_w + (x0 + (x - x0 + dx) % bw))
                else:
                    new.append(y * grid_w + x)
        out[t, torch.tensor(new, dtype=torch.long)] = True
    assert torch.equal(out.sum(1), ref.sum(1))
    return out.to(ref_mask.device)


def mask_matched_quota_disjoint_blocks(
    ref_mask: Tensor,
    grid_h: int = 8,
    grid_w: int = 8,
    block_h: int = 2,
    block_w: int = 2,
    seed: int = 0,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Random disjoint ``bh x bw`` tiles at **exactly** ``ref_mask``'s per-frame counts.

    The spatial-coherence control for a content-routed mask (e.g. ``sobel_b_blocks``): frame
    ``t`` gets ``q_t = ref_mask[t].sum()`` cells, so the total count, the per-frame counts, the
    non-empty-frame count and therefore the (chunk-local) attention FLOPs all match the reference;
    only *which* tiles are kept is randomised.

    Per frame with ``q_t > 0``: the disjoint tiling of :func:`mask_disjoint_blocks` (aligned to the
    valid bounding box) is formed and its fully-valid tiles are shuffled with a local
    ``torch.Generator`` seeded by ``seed``. Whole tiles are taken while ``remaining >= bh * bw``; any remainder (``q_t`` not a multiple of ``bh * bw``, or
    tiles exhausted) is filled from the frame's unused valid cells in seeded random order, and only
    spills into padding cells when ``q_t`` exceeds the frame's valid capacity. Every valid cell of a
    tile-aligned valid area therefore has the same inclusion marginal across seeds.
    """
    T, R = _check_scores(ref_mask)
    if grid_h * grid_w != R:
        raise ValueError(f"grid {grid_h}x{grid_w} != R={R}")
    bh, bw = _block_size(block_h, block_w, grid_h, grid_w)
    tile_n = bh * bw
    g = torch.Generator().manual_seed(int(seed))
    valid = _valid_tr(valid_mask, T, R)
    quotas = [int(c) for c in ref_mask.bool().sum(1).tolist()]
    out = torch.zeros(T, R, dtype=torch.bool)
    for t in range(T):
        q = quotas[t]
        if q <= 0:
            continue
        vrow = _valid_row(valid, t, R)
        full = _disjoint_tiles(vrow, grid_h, grid_w, bh, bw)
        chosen: list[int] = []
        chosen_set: set[int] = set()
        for ti in torch.randperm(len(full), generator=g).tolist() if full else []:
            if q - len(chosen) < tile_n:
                break
            _topup(chosen, chosen_set, q, full[ti])
        if len(chosen) < q:  # remainder: unused valid cells (seeded), then padding only past capacity
            _topup(chosen, chosen_set, q, _valid_first_order(t, R, valid, torch.randperm(R, generator=g).tolist()))
        out[t, torch.tensor(chosen, dtype=torch.long)] = True
    assert out.sum(1).tolist() == quotas
    return out.to(ref_mask.device)


def aggregate_temporal_pairs(scores: Tensor, mode: str = "max") -> Tensor:
    """Per-frame scores ``[T, R]`` (or ``[B, T, R]``) -> per temporal group ``[ceil(T/2), R]``.

    Matches Qwen3-VL ``native_video_mode`` temporal patching: group ``g`` covers frames
    ``(2g, 2g + 1)``; an odd ``T`` is padded by repeating the last frame. ``mode`` is ``"max"``
    (default) or ``"mean"``.
    """
    if mode not in ("max", "mean"):
        raise ValueError(f"mode must be 'max' or 'mean', got {mode!r}")
    if scores.dim() not in (2, 3):
        raise ValueError(f"scores must be [T, R] or [B, T, R], got {tuple(scores.shape)}")
    x = scores if scores.dim() == 3 else scores[None]
    if x.shape[1] % 2:
        x = torch.cat([x, x[:, -1:]], 1)
    B, T2, R = x.shape
    pairs = x.reshape(B, T2 // 2, 2, R)
    if mode == "max":
        out = pairs.amax(2)
    else:
        out = pairs.mean(2) if pairs.is_floating_point() else pairs.float().mean(2)
    return out if scores.dim() == 3 else out[0]


def mask_blended_semantic_sobel(
    sobel: Tensor,
    semantic: Tensor,
    k: int,
    *,
    lam: float = 0.25,
    reserve: float = 0.25,
    phase: int = 0,
    grid_h: int = 8,
    grid_w: int = 8,
    valid_mask: Tensor | None = None,
    max_per_frame: int | None = None,
    rank_scope: str = "chunk",
) -> Tensor:
    """Fair lambda-blend of rank-normalised Sobel-outlier and semantic scores.

    ``score = (1 - lam) * rank(robust_sobel_outlier(sobel)) + lam * rank(semantic)`` with
    the same bounded rank transform for both signals:

    * ``rank_scope="chunk"`` (default): percentile rank over the flattened ``T * R`` chunk,
      which keeps cross-frame (temporal) reallocation. At ``lam == 0`` the mask is
      bit-for-bit identical to :func:`mask_sobel_outlier` (with or without ``rank_norm``).
    * ``rank_scope="frame"``: within-frame percentile ranks (every frame spans ``[0, 1]``,
      so temporal allocation then comes only from the coverage reserve / ``max_per_frame``).
    """
    T, R = _check_scores(sobel)
    if tuple(semantic.shape) != (T, R):
        raise ValueError(f"semantic must be [T={T}, R={R}], got {tuple(semantic.shape)}")
    lam = float(lam)
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    if rank_scope == "chunk":
        rank = chunk_rank
    elif rank_scope == "frame":
        rank = within_frame_rank
    else:
        raise ValueError(f"rank_scope must be 'chunk' or 'frame', got {rank_scope!r}")
    s_sobel = rank(robust_sobel_outlier(sobel, valid_mask), valid_mask)
    s_sem = rank(semantic.to(sobel.device), valid_mask)
    score = (1.0 - lam) * s_sobel + lam * s_sem
    return select_topk_constrained(
        score, k, reserve=reserve, phase=phase, grid_h=grid_h, grid_w=grid_w,
        valid_mask=valid_mask, max_per_frame=max_per_frame,
    )


# --------------------------------------------------------------------------------------
# serialisation + diagnostics
# --------------------------------------------------------------------------------------


def pack_mask_hex(mask: Tensor) -> str:
    """Row-major bit-pack (MSB first, zero-padded to whole bytes) as a hex string."""
    bits = mask.bool().reshape(-1).cpu().to(torch.uint8)
    pad = (-bits.numel()) % 8
    if pad:
        bits = torch.cat([bits, torch.zeros(pad, dtype=torch.uint8)])
    weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.int64)
    by = (bits.view(-1, 8).to(torch.int64) * weights).sum(1)
    return bytes(by.tolist()).hex()


def unpack_mask_hex(hex_str: str, T: int, R: int) -> Tensor:
    """Inverse of :func:`pack_mask_hex` -> ``[T, R]`` bool."""
    raw = bytes.fromhex(hex_str)
    n = int(T) * int(R)
    if len(raw) * 8 < n:
        raise ValueError(f"hex string holds {len(raw) * 8} bits < T*R={n}")
    by = torch.tensor(list(raw), dtype=torch.int64)
    shifts = torch.arange(7, -1, -1, dtype=torch.int64)
    bits = ((by.view(-1, 1) >> shifts) & 1).reshape(-1)[:n]
    return bits.bool().view(int(T), int(R))


def _components(cells: set[int], grid_h: int, grid_w: int) -> int:
    seen: set[int] = set()
    n = 0
    for c in cells:
        if c in seen:
            continue
        n += 1
        seen.add(c)
        q = deque([c])
        while q:
            u = q.popleft()
            y, x = divmod(u, grid_w)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < grid_h and 0 <= nx < grid_w:
                    v = ny * grid_w + nx
                    if v in cells and v not in seen:
                        seen.add(v)
                        q.append(v)
    return n


def compute_mask_diagnostics(
    mask: Tensor, grid_h: int = 8, grid_w: int = 8, valid_mask: Tensor | None = None
) -> dict[str, Any]:
    """Spatial-coherence / allocation diagnostics of a ``[T, R]`` bool mask.

    Keys: ``num_selected``, ``counts_per_frame``, ``frame_entropy`` (normalised Shannon
    entropy of the per-frame counts, in ``[0, 1]``), ``num_connected_components`` (mean per
    active frame, 4-connectivity), ``mean_selected_neighbors`` (mean number of selected
    4-neighbours of a selected cell), ``padding_fraction`` (selected cells on padding),
    ``temporal_persistence`` (fraction of selected ``(t >= 1, r)`` also selected at ``t - 1``),
    ``even_frame_fraction`` (selected cells on even ``t``) and ``packed_mask_hex``.
    """
    T, R = _check_scores(mask)
    if grid_h * grid_w != R:
        raise ValueError(f"grid {grid_h}x{grid_w} != R={R}")
    m = mask.bool().cpu()
    total = int(m.sum())
    counts = [int(c) for c in m.sum(1).tolist()]

    if total > 0 and T > 1:
        p = torch.tensor(counts, dtype=torch.float64) / total
        p = p[p > 0]
        entropy = float(-(p * p.log()).sum() / math.log(T))
    else:
        entropy = 0.0 if total == 0 else 1.0

    comps: list[int] = []
    nb_total = 0
    for t in range(T):
        cells = set(torch.nonzero(m[t], as_tuple=False).flatten().tolist())
        if not cells:
            continue
        comps.append(_components(cells, grid_h, grid_w))
        for c in cells:
            y, x = divmod(c, grid_w)
            nb_total += sum(
                1
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1))
                if 0 <= ny < grid_h and 0 <= nx < grid_w and (ny * grid_w + nx) in cells
            )

    valid = _valid_tr(valid_mask, T, R)
    padding = float((m & ~valid.cpu()).sum()) / total if valid is not None and total > 0 else 0.0
    later = int(m[1:].sum()) if T > 1 else 0
    persistence = float((m[1:] & m[:-1]).sum()) / later if later > 0 else 0.0
    even = float(m[0::2].sum()) / total if total > 0 else 0.0
    return {
        "num_selected": total,
        "counts_per_frame": counts,
        "frame_entropy": entropy,
        "num_connected_components": float(sum(comps) / len(comps)) if comps else 0.0,
        "mean_selected_neighbors": nb_total / total if total > 0 else 0.0,
        "padding_fraction": padding,
        "temporal_persistence": persistence,
        "even_frame_fraction": even,
        "packed_mask_hex": pack_mask_hex(m),
    }


MASK_POLICIES: tuple[str, ...] = (
    "uniform",
    "regular_lattice",
    "contiguous_blocks",
    "disjoint_blocks",
    "center_prior_independent",
    "sobel_b",
    "sobel_b_blocks",
    "sobel_outlier",
    "sobel_fixed_per_frame",
    "spatially_shuffled",
    "translated_coherent",
    "blended_semantic_sobel",
    "matched_quota_disjoint_blocks",
)
