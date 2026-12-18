"""GPU motion-compensated Y-channel Sobel change sensor.

Pipeline per consecutive frame pair (t-1, t):

1. RGB [0,1] -> BT.601 luma Y.
2. Global translation (dx, dy) via Hann-windowed FFT phase correlation on a
   downsampled Y (coarse), followed by a full-resolution residual phase
   correlation on a centre crop (refine). Sub-pixel peak via parabolic fit.
   Shifts are clamped to ``max_shift_ratio`` of the frame size.
3. Warp Y_{t-1} by (dx, dy) with ``grid_sample`` (border padding) and build a
   valid-overlap mask (eroded so that Sobel taps never touch padded pixels),
   so newly exposed borders during a pan do not produce false change spikes.
4. Energy = |sobel(Y_t) - sobel(warp(Y_{t-1}))| masked to the valid overlap,
   mean-pooled per macro-region on the (grid_h, grid_w) grid -> [B, T, R].

Shift convention: ``shifts[b, t] = (dx, dy)`` such that
``Y_t(x, y) ~= Y_{t-1}(x - dx, y - dy)`` (content moved by +dx, +dy pixels).
A camera panning right therefore yields negative dx.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_BT601 = (0.299, 0.587, 0.114)


@dataclass
class SobelOutput:
    energy: Tensor  # [B, T, R]
    shifts: Tensor  # [B, T, 2]  (dx, dy) in pixels


def rgb_to_luma(frames: Tensor) -> Tensor:
    """[..., 3, H, W] RGB in [0,1] -> [..., 1, H, W] BT.601 luma. 1-channel input passes through."""
    if frames.shape[-3] == 1:
        return frames
    if frames.shape[-3] != 3:
        raise ValueError(f"expected 1 or 3 channels, got shape {tuple(frames.shape)}")
    r, g, b = frames.unbind(dim=-3)
    y = _BT601[0] * r + _BT601[1] * g + _BT601[2] * b
    return y.unsqueeze(-3)


_HANN_CACHE: dict[tuple[int, int, str, torch.dtype], Tensor] = {}
_GRID_CACHE: dict[tuple[int, int, str, torch.dtype], Tensor] = {}


def _hann2d(h: int, w: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    key = (h, w, str(device), dtype)
    win = _HANN_CACHE.get(key)
    if win is None:
        wy = torch.hann_window(h, periodic=False, device=device, dtype=dtype)
        wx = torch.hann_window(w, periodic=False, device=device, dtype=dtype)
        win = wy[:, None] * wx[None, :]
        if len(_HANN_CACHE) < 32:
            _HANN_CACHE[key] = win
    return win


def phase_correlation(prev: Tensor, cur: Tensor, eps: float = 1e-8) -> Tensor:
    """Estimate translation d with cur(x) ~= prev(x - d).

    Args:
        prev, cur: [N, h, w] real tensors.
    Returns:
        [N, 2] (dx, dy) in units of the input grid, sub-pixel via parabolic fit.
    """
    n, h, w = cur.shape
    work_dtype = torch.float32 if cur.dtype in (torch.float16, torch.bfloat16) else cur.dtype
    prev = prev.to(work_dtype)
    cur = cur.to(work_dtype)
    win = _hann2d(h, w, cur.device, work_dtype)
    prev = (prev - prev.mean(dim=(-2, -1), keepdim=True)) * win
    cur = (cur - cur.mean(dim=(-2, -1), keepdim=True)) * win
    fp = torch.fft.rfft2(prev)
    fc = torch.fft.rfft2(cur)
    cross = fc * fp.conj()
    cross = cross / (cross.abs() + eps)
    corr = torch.fft.irfft2(cross, s=(h, w))  # [N, h, w]

    flat_idx = corr.reshape(n, -1).argmax(dim=-1)
    py = torch.div(flat_idx, w, rounding_mode="floor")
    px = flat_idx - py * w
    ar = torch.arange(n, device=cur.device)

    def at(yy: Tensor, xx: Tensor) -> Tensor:
        return corr[ar, yy % h, xx % w]

    c0 = at(py, px)
    cxm, cxp = at(py, px - 1), at(py, px + 1)
    cym, cyp = at(py - 1, px), at(py + 1, px)

    def parabolic(m: Tensor, c: Tensor, p: Tensor) -> Tensor:
        denom = m - 2.0 * c + p
        off = 0.5 * (m - p) / torch.where(denom.abs() < 1e-12, torch.full_like(denom, -1e-12), denom)
        return off.clamp(-0.5, 0.5)

    sub_x = parabolic(cxm, c0, cxp)
    sub_y = parabolic(cym, c0, cyp)
    dx = px.to(work_dtype)
    dy = py.to(work_dtype)
    dx = torch.where(dx > w / 2, dx - w, dx) + sub_x
    dy = torch.where(dy > h / 2, dy - h, dy) + sub_y
    return torch.stack([dx, dy], dim=-1)


def _shift_grid(n: int, h: int, w: int, shifts: Tensor) -> Tensor:
    """Sampling grid so that out(x) = in(x - d) for d = shifts [N, 2] in pixels."""
    device, dtype = shifts.device, shifts.dtype
    key = (h, w, str(device), dtype)
    base = _GRID_CACHE.get(key)
    if base is None:
        ys = (torch.arange(h, device=device, dtype=dtype) * 2 + 1) / h - 1
        xs = (torch.arange(w, device=device, dtype=dtype) * 2 + 1) / w - 1
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        if len(_GRID_CACHE) < 32:
            _GRID_CACHE[key] = base
    offs = torch.stack([2.0 * shifts[:, 0] / w, 2.0 * shifts[:, 1] / h], dim=-1)
    return base.expand(n, h, w, 2) - offs[:, None, None, :]


def warp_translate(img: Tensor, shifts: Tensor) -> tuple[Tensor, Tensor]:
    """Translate img [N, C, H, W] by shifts [N, 2] (dx, dy).

    Returns (warped, valid) where valid [N, 1, H, W] is 1 where the sample lies
    fully inside the source frame (bilinear footprint entirely in-bounds).
    """
    n, _, h, w = img.shape
    grid = _shift_grid(n, h, w, shifts.to(img.dtype))
    warped = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)
    # Analytic validity: source pixel coordinate x - dx must lie in [0, W-1].
    xs = torch.arange(w, device=img.device, dtype=img.dtype)
    ys = torch.arange(h, device=img.device, dtype=img.dtype)
    sx = xs[None, :] - shifts[:, 0:1].to(img.dtype)  # [N, W]
    sy = ys[None, :] - shifts[:, 1:2].to(img.dtype)  # [N, H]
    vx = (sx >= -1e-4) & (sx <= w - 1 + 1e-4)
    vy = (sy >= -1e-4) & (sy <= h - 1 + 1e-4)
    valid = (vy[:, :, None] & vx[:, None, :]).unsqueeze(1).to(img.dtype)
    return warped, valid


class MotionCompensatedSobelSensor(nn.Module):
    """Global-motion-compensated Sobel edge-change energy per macro-region."""

    def __init__(
        self,
        grid_h: int = 8,
        grid_w: int = 8,
        align_downsample: int = 64,
        max_shift_ratio: float = 0.25,
        refine: bool = True,
        refine_crop: int = 128,
        mask_erode: int = 1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.align_downsample = align_downsample
        self.max_shift_ratio = max_shift_ratio
        self.refine = refine
        self.refine_crop = refine_crop
        self.mask_erode = mask_erode
        self.eps = eps
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        ky = kx.t().contiguous()
        self.register_buffer("sobel_kernel", torch.stack([kx, ky]).unsqueeze(1), persistent=False)
        self._prev_y: Tensor | None = None

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self._prev_y = None

    # --------------------------------------------------------------- helpers
    def sobel_magnitude(self, y: Tensor) -> Tensor:
        """[N, 1, H, W] -> [N, 1, H, W] gradient magnitude (replicate padding)."""
        k = self.sobel_kernel.to(dtype=y.dtype, device=y.device)
        g = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), k)
        return torch.sqrt(g.pow(2).sum(dim=1, keepdim=True) + self.eps * self.eps)

    @torch.no_grad()
    def estimate_shift(self, prev_y: Tensor, cur_y: Tensor) -> Tensor:
        """prev_y, cur_y: [N, 1, H, W] -> [N, 2] (dx, dy) in full-res pixels."""
        n, _, h, w = cur_y.shape
        dh = min(self.align_downsample, h)
        dw = min(self.align_downsample, w)
        if (dh, dw) != (h, w):
            p_small = F.interpolate(prev_y.float(), size=(dh, dw), mode="area")
            c_small = F.interpolate(cur_y.float(), size=(dh, dw), mode="area")
        else:
            p_small, c_small = prev_y.float(), cur_y.float()
        coarse = phase_correlation(p_small[:, 0], c_small[:, 0])
        # Scale by Python scalars (no host->device tensor upload on CUDA).
        coarse = torch.stack([coarse[:, 0] * (w / dw), coarse[:, 1] * (h / dh)], dim=-1)
        shifts = self._clamp(coarse, h, w)

        if self.refine and (dh, dw) != (h, w):
            base = shifts.round()
            warped, _ = warp_translate(prev_y.float(), base)
            ch, cw = min(self.refine_crop, h), min(self.refine_crop, w)
            y0, x0 = (h - ch) // 2, (w - cw) // 2
            pc = warped[:, 0, y0 : y0 + ch, x0 : x0 + cw]
            cc = cur_y.float()[:, 0, y0 : y0 + ch, x0 : x0 + cw]
            resid = phase_correlation(pc, cc)
            # Residual should be small (coarse grid error); reject wild peaks.
            lim = 2.0 * max(w / dw, h / dh)
            ok = (resid.abs() <= lim).all(dim=-1, keepdim=True)
            shifts = self._clamp(torch.where(ok, base + resid, shifts), h, w)
        return shifts.to(cur_y.dtype)

    def _clamp(self, s: Tensor, h: int, w: int) -> Tensor:
        mx = self.max_shift_ratio * w
        my = self.max_shift_ratio * h
        return torch.stack([s[:, 0].clamp(-mx, mx), s[:, 1].clamp(-my, my)], dim=-1)

    def pair_energy(self, prev_y: Tensor, cur_y: Tensor, compensate: bool = True) -> tuple[Tensor, Tensor]:
        """Energy for frame pairs. prev_y, cur_y: [N, 1, H, W] -> ([N, R], [N, 2])."""
        n, _, h, w = cur_y.shape
        if compensate:
            shifts = self.estimate_shift(prev_y, cur_y)
            warped, valid = warp_translate(prev_y, shifts)
        else:
            shifts = torch.zeros(n, 2, device=cur_y.device, dtype=cur_y.dtype)
            warped, valid = prev_y, torch.ones_like(cur_y)
        if self.mask_erode > 0:
            k = 2 * self.mask_erode + 1
            # max_pool2d pads with -inf, so only *exposed* (invalid) borders erode the mask;
            # true frame edges stay valid (both images share the same replicate padding there).
            # Erosion guarantees the 3x3 Sobel taps of the warped frame never read padded pixels.
            valid = -F.max_pool2d(-valid, kernel_size=k, stride=1, padding=self.mask_erode)
        delta = (self.sobel_magnitude(cur_y) - self.sobel_magnitude(warped)).abs() * valid
        num = F.adaptive_avg_pool2d(delta, (self.grid_h, self.grid_w))
        den = F.adaptive_avg_pool2d(valid, (self.grid_h, self.grid_w))
        energy = num / (den + self.eps)
        energy = torch.where(den > 1e-3, energy, torch.zeros_like(energy))
        return energy.flatten(1), shifts

    # --------------------------------------------------------------- forward
    def forward(self, frames: Tensor, prev_frame: Tensor | None = None, compensate: bool = True) -> SobelOutput:
        """
        Args:
            frames: [B, T, 3, H, W] RGB in [0, 1] (1-channel luma also accepted).
            prev_frame: optional [B, 3|1, H, W] last frame of the previous chunk. If None,
                the internally cached last frame from the previous call is used (if its
                shape matches). Frame 0 without any history gets zero energy / shift.
            compensate: disable to get the raw (non motion-compensated) Sobel delta.
        Returns:
            SobelOutput(energy [B, T, R], shifts [B, T, 2]).
        """
        if frames.dim() != 5:
            raise ValueError(f"frames must be [B, T, C, H, W], got {tuple(frames.shape)}")
        b, t, _, h, w = frames.shape
        y = rgb_to_luma(frames)  # [B, T, 1, H, W]

        prev_y: Tensor | None
        if prev_frame is not None:
            prev_y = rgb_to_luma(prev_frame.to(device=y.device, dtype=y.dtype))
        else:
            prev_y = self._prev_y
            if prev_y is not None and (prev_y.shape != (b, 1, h, w) or prev_y.device != y.device):
                prev_y = None
            if prev_y is not None:
                prev_y = prev_y.to(y.dtype)

        r = self.grid_h * self.grid_w
        energy = y.new_zeros(b, t, r)
        shifts = y.new_zeros(b, t, 2)

        if prev_y is not None:
            prevs = torch.cat([prev_y.unsqueeze(1), y[:, :-1]], dim=1)  # [B, T, 1, H, W]
            e, s = self.pair_energy(prevs.flatten(0, 1), y.flatten(0, 1), compensate=compensate)
            energy = e.view(b, t, r)
            shifts = s.view(b, t, 2)
        elif t > 1:
            e, s = self.pair_energy(y[:, :-1].flatten(0, 1), y[:, 1:].flatten(0, 1), compensate=compensate)
            energy[:, 1:] = e.view(b, t - 1, r)
            shifts[:, 1:] = s.view(b, t - 1, 2)

        self._prev_y = y[:, -1].detach()
        return SobelOutput(energy=energy, shifts=shifts)


# --------------------------------------------------------------------------------------
# Stateless GPU-capable sensor ablations (P1.5-A)
# --------------------------------------------------------------------------------------
#
# All three run entirely on ``frames.device`` (no host syncs), compute in float32 and
# return ``[B, T, grid_h * grid_w]`` region energies, pooled with the same
# ``adaptive_avg_pool2d`` macro-grid as :class:`MotionCompensatedSobelSensor`.  They use
# the same 3x3 Sobel kernels (``/ 8``), replicate padding and ``eps`` as the sensor.

_SOBEL_EPS = 1e-6
_SOBEL_KERNEL_CACHE: dict[tuple[str, torch.dtype], Tensor] = {}


def _sobel_kernel(device: torch.device, dtype: torch.dtype) -> Tensor:
    key = (str(device), dtype)
    k = _SOBEL_KERNEL_CACHE.get(key)
    if k is None:
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=dtype) / 8.0
        k = torch.stack([kx, kx.t().contiguous()]).unsqueeze(1).to(device)
        if len(_SOBEL_KERNEL_CACHE) < 16:
            _SOBEL_KERNEL_CACHE[key] = k
    return k


def _sobel_mag(y: Tensor, eps: float = _SOBEL_EPS) -> Tensor:
    """``[N, 1, H, W] -> [N, 1, H, W]`` Sobel gradient magnitude (same as the sensor's)."""
    k = _sobel_kernel(y.device, y.dtype)
    g = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), k)
    return torch.sqrt(g.pow(2).sum(dim=1, keepdim=True) + eps * eps)


def _check_frames(frames: Tensor) -> tuple[int, int, int, int]:
    if frames.dim() != 5:
        raise ValueError(f"frames must be [B, T, C, H, W], got {tuple(frames.shape)}")
    b, t, _, h, w = frames.shape
    return b, t, h, w


def _pool_regions(x: Tensor, b: int, t: int, grid_h: int, grid_w: int) -> Tensor:
    """``[b*t, 1, H, W] -> [b, t, grid_h * grid_w]`` region means."""
    return F.adaptive_avg_pool2d(x, (grid_h, grid_w)).reshape(b, t, grid_h * grid_w)


def _pairwise_with_zero_first(per_pair: Tensor, b: int, t: int, r: int) -> Tensor:
    """``[b*(t-1), ...]`` pair energies -> ``[b, t, r]`` with zeros at ``t = 0``."""
    out = per_pair.new_zeros(b, t, r)
    if t > 1:
        out[:, 1:] = per_pair.reshape(b, t - 1, r)
    return out


def compute_static_sobel_magnitude(frames: Tensor, grid_h: int = 8, grid_w: int = 8) -> Tensor:
    """Per-frame luma Sobel gradient magnitude, mean-pooled per macro-region.

    No temporal differencing: measures static edge / text density.

    Args:
        frames: ``[B, T, 3, H, W]`` RGB in ``[0, 1]`` (1-channel luma also accepted), any device.
    Returns:
        ``[B, T, grid_h * grid_w]`` float32 on ``frames.device``.
    """
    b, t, h, w = _check_frames(frames)
    y = rgb_to_luma(frames.float()).reshape(b * t, 1, h, w)
    return _pool_regions(_sobel_mag(y), b, t, grid_h, grid_w)


def compute_raw_frame_diff(frames: Tensor, grid_h: int = 8, grid_w: int = 8) -> Tensor:
    """Per-region mean absolute RGB difference ``|I_t - I_{t-1}|`` (``0`` at ``t = 0``).

    The channel-mean absolute pixel difference, pooled per macro-region: the "no Sobel
    transform, no motion compensation" ablation.

    Returns:
        ``[B, T, grid_h * grid_w]`` float32 on ``frames.device``.
    """
    b, t, h, w = _check_frames(frames)
    r = grid_h * grid_w
    x = frames.float()
    if t < 2:
        return x.new_zeros(b, t, r)
    d = (x[:, 1:] - x[:, :-1]).abs().mean(dim=2, keepdim=True)  # [B, T-1, 1, H, W]
    e = F.adaptive_avg_pool2d(d.reshape(b * (t - 1), 1, h, w), (grid_h, grid_w))
    return _pairwise_with_zero_first(e, b, t, r)


def compute_uncompensated_sobel_diff(frames: Tensor, grid_h: int = 8, grid_w: int = 8) -> Tensor:
    """Per-region mean ``|Sobel(Y_t) - Sobel(Y_{t-1})|`` WITHOUT global-motion alignment.

    Same Sobel transform as :class:`MotionCompensatedSobelSensor` but no phase-correlation
    warp (``0`` at ``t = 0``): the "no motion compensation" ablation.  A pure camera pan
    lights up every textured region here while the compensated sensor stays near zero.

    Returns:
        ``[B, T, grid_h * grid_w]`` float32 on ``frames.device``.
    """
    b, t, h, w = _check_frames(frames)
    r = grid_h * grid_w
    if t < 2:
        return frames.new_zeros(b, t, r, dtype=torch.float32)
    y = rgb_to_luma(frames.float())  # [B, T, 1, H, W]
    mag = _sobel_mag(y.reshape(b * t, 1, h, w)).reshape(b, t, 1, h, w)
    d = (mag[:, 1:] - mag[:, :-1]).abs()
    e = F.adaptive_avg_pool2d(d.reshape(b * (t - 1), 1, h, w), (grid_h, grid_w))
    return _pairwise_with_zero_first(e, b, t, r)



__all__ = [
    "SobelOutput",
    "MotionCompensatedSobelSensor",
    "rgb_to_luma",
    "phase_correlation",
    "warp_translate",
    "compute_static_sobel_magnitude",
    "compute_raw_frame_diff",
    "compute_uncompensated_sobel_diff",
]
