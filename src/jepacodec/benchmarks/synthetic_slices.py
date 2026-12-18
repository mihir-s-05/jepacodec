"""4-Slice Synthetic Diagnostic Benchmark for the Phase 0 foveal router.

Each slice isolates one failure mode of naive token-reduction baselines:

1. ``micro_events``      - tiny LEDs / 7-segment digits flipping for 1-2 frames
                           (< 0.5 s @ 4 FPS). 1 FPS striding misses most flips and
                           coarse downsampling blurs them; a Y-channel Sobel
                           tripwire catches them.
2. ``handheld_foliage``  - panning / jittering handheld camera; ~40% of the frame is
                           phase-drifting high-frequency foliage / water shimmer
                           (distractors). One coherent foreground object appears and
                           moves anomalously -> only it is ground truth.
3. ``recurring_cuts``    - Room A -> Room B -> cut back to A -> cut back to B (+ one
                           small localized change in the last act). Re-foveating a
                           familiar room on a cut is WASTED compute.
4. ``relocated_object``  - Object X sits at ``r_old`` in Room A, cut to Room B, return
                           to Room A with the *same* Object X moved to ``r_new``.
                           Patch appearance is familiar (fools a marginal cosine
                           bank) but the ``(scene, ring_context) -> patch``
                           association changed (the Titans discriminator).

All generators are deterministic given a seed, pure PyTorch, and fast on CPU.
Region index convention: ``r = row * grid_w + col`` (row-major macro-grid).
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

SLICE_IDS: tuple[str, ...] = (
    "micro_events",
    "handheld_foliage",
    "recurring_cuts",
    "relocated_object",
)

_SENSOR_NOISE = 0.01

# 7-segment encoding: a=top, b=upper-right, c=lower-right, d=bottom,
# e=lower-left, f=upper-left, g=middle.
_DIGIT_SEGMENTS: dict[int, str] = {
    0: "abcdef",
    1: "bc",
    2: "abged",
    3: "abgcd",
    4: "fgbc",
    5: "afgcd",
    6: "afgedc",
    7: "abc",
    8: "abcdefg",
    9: "abcdfg",
}


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class DiagnosticClip:
    """One synthetic diagnostic clip.

    Attributes:
        name: unique clip name, e.g. ``"micro_events_00"``.
        slice_id: one of :data:`SLICE_IDS`.
        frames: ``[T, 3, H, W]`` float32 in ``[0, 1]``.
        gt_mask: ``[T, R]`` bool, ground-truth salient ``(t, r)`` cells that SHOULD
            be foveated.
        familiar_cut_mask: ``[T]`` bool, hard cuts back into an already-seen scene
            (foveating there is wasted compute, except on ``gt_mask`` cells).
        metadata: free-form dict (events list, region ids, schedule, ...).
        distractor_mask: ``[T, R]`` bool, cells dominated by distractor texture
            (foliage / water shimmer in Slice 2; all-False elsewhere).
    """

    name: str
    slice_id: str
    frames: Tensor
    gt_mask: Tensor
    familiar_cut_mask: Tensor
    metadata: dict[str, Any] = field(default_factory=dict)
    distractor_mask: Tensor | None = None

    def __post_init__(self) -> None:
        if self.slice_id not in SLICE_IDS:
            raise ValueError(f"slice_id={self.slice_id!r} not in {SLICE_IDS}")
        if self.frames.ndim != 4 or self.frames.shape[1] != 3:
            raise ValueError(f"frames must be [T,3,H,W], got {tuple(self.frames.shape)}")
        t = self.frames.shape[0]
        if self.gt_mask.ndim != 2 or self.gt_mask.shape[0] != t:
            raise ValueError(f"gt_mask must be [T,R], got {tuple(self.gt_mask.shape)}")
        if self.familiar_cut_mask.shape != (t,):
            raise ValueError(
                f"familiar_cut_mask must be [T], got {tuple(self.familiar_cut_mask.shape)}"
            )
        if self.distractor_mask is None:
            self.distractor_mask = torch.zeros_like(self.gt_mask, dtype=torch.bool)

    @property
    def num_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def num_regions(self) -> int:
        return int(self.gt_mask.shape[1])

    @property
    def image_size(self) -> tuple[int, int]:
        return int(self.frames.shape[-2]), int(self.frames.shape[-1])

    def to(self, device: torch.device | str) -> "DiagnosticClip":
        return DiagnosticClip(
            name=self.name,
            slice_id=self.slice_id,
            frames=self.frames.to(device),
            gt_mask=self.gt_mask.to(device),
            familiar_cut_mask=self.familiar_cut_mask.to(device),
            metadata=dict(self.metadata),
            distractor_mask=None if self.distractor_mask is None else self.distractor_mask.to(device),
        )


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------


def _gen(seed: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) & 0x7FFF_FFFF_FFFF_FFFF)
    return g


def _u(g: torch.Generator, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo + (hi - lo) * float(torch.rand((), generator=g))


def _randint(g: torch.Generator, lo: int, hi: int) -> int:
    """Uniform integer in ``[lo, hi)``."""
    if hi <= lo:
        return lo
    return int(torch.randint(lo, hi, (), generator=g))


def _choice(g: torch.Generator, seq: list[Any]) -> Any:
    return seq[_randint(g, 0, len(seq))]


def _hsv(h: float, s: float, v: float) -> tuple[float, float, float]:
    return colorsys.hsv_to_rgb(h % 1.0, min(max(s, 0.0), 1.0), min(max(v, 0.0), 1.0))


def _rgb(color: tuple[float, float, float]) -> Tensor:
    return torch.tensor(color, dtype=torch.float32).view(3, 1, 1)


def _cell_bounds(r: int, h: int, w: int, gh: int, gw: int) -> tuple[int, int, int, int]:
    row, col = divmod(r, gw)
    y0, y1 = (row * h) // gh, ((row + 1) * h) // gh
    x0, x1 = (col * w) // gw, ((col + 1) * w) // gw
    return y0, y1, x0, x1


def _fill(img: Tensor, y0: int, y1: int, x0: int, x1: int, color: tuple[float, float, float]) -> None:
    """In-place rectangle fill on ``[3,H,W]`` or ``[N,3,H,W]`` (clipped)."""
    h, w = img.shape[-2], img.shape[-1]
    y0, y1 = max(0, int(y0)), min(h, int(y1))
    x0, x1 = max(0, int(x0)), min(w, int(x1))
    if y1 <= y0 or x1 <= x0:
        return
    img[..., :, y0:y1, x0:x1] = _rgb(color).to(img.dtype)


def _outlined_rect(
    img: Tensor,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    color: tuple[float, float, float],
    outline: tuple[float, float, float] | None = None,
    th: int = 1,
) -> None:
    if outline is None:
        outline = tuple(c * 0.45 for c in color)  # type: ignore[assignment]
    _fill(img, y0, y1, x0, x1, outline)  # type: ignore[arg-type]
    _fill(img, y0 + th, y1 - th, x0 + th, x1 - th, color)


def _draw_digit(
    img: Tensor, y: int, x: int, h: int, w: int, digit: int, color: tuple[float, float, float], th: int
) -> None:
    half = h // 2
    seg = {
        "a": (y, y + th, x, x + w),
        "b": (y, y + half + th, x + w - th, x + w),
        "c": (y + half, y + h, x + w - th, x + w),
        "d": (y + h - th, y + h, x, x + w),
        "e": (y + half, y + h, x, x + th),
        "f": (y, y + half + th, x, x + th),
        "g": (y + half - th // 2, y + half - th // 2 + th, x, x + w),
    }
    for s in _DIGIT_SEGMENTS[int(digit) % 10]:
        _fill(img, *seg[s], color)


def _add_sensor_noise(frames: Tensor, g: torch.Generator, sigma: float = _SENSOR_NOISE) -> Tensor:
    noise = torch.randn(frames.shape, generator=g, dtype=torch.float32) * sigma
    return (frames + noise).clamp_(0.0, 1.0)


def _cell_fraction(mask: Tensor, gh: int, gw: int) -> Tensor:
    """``mask [T,H,W]`` bool -> per-cell fraction ``[T, gh*gw]``."""
    t, h, w = mask.shape
    out = torch.empty(t, gh * gw, dtype=torch.float32)
    m = mask.float()
    for r in range(gh * gw):
        y0, y1, x0, x1 = _cell_bounds(r, h, w, gh, gw)
        out[:, r] = m[:, y0:y1, x0:x1].mean(dim=(-1, -2))
    return out


def _act_length(num_frames: int, chunk_frames: int) -> int:
    """Length of one 'act' for the 4-act room slices (== one chunk by default)."""
    if num_frames >= 4 * chunk_frames:
        return chunk_frames
    return max(2, num_frames // 4)


def _check_args(num_frames: int, image_size: int, grid_h: int, grid_w: int) -> None:
    if num_frames < 8:
        raise ValueError("num_frames must be >= 8")
    if image_size % grid_h or image_size % grid_w:
        raise ValueError(f"image_size={image_size} must be divisible by grid ({grid_h}x{grid_w})")
    if image_size // max(grid_h, grid_w) < 16:
        raise ValueError("cells must be at least 16 px (increase image_size or reduce grid)")


def _base_metadata(
    seed: int, num_frames: int, image_size: int, grid_h: int, grid_w: int, chunk_frames: int, fps: float
) -> dict[str, Any]:
    return {
        "seed": int(seed),
        "num_frames": int(num_frames),
        "image_size": int(image_size),
        "grid_h": int(grid_h),
        "grid_w": int(grid_w),
        "chunk_frames": int(chunk_frames),
        "fps": float(fps),
        "events": [],
    }


# ---------------------------------------------------------------------------
# Slice 1: micro events
# ---------------------------------------------------------------------------


def _draw_widget(
    img: Tensor,
    r: int,
    gh: int,
    gw: int,
    led_color: tuple[float, float, float],
    digit_color: tuple[float, float, float],
    digits: tuple[int, int],
) -> None:
    h, w = img.shape[-2], img.shape[-1]
    y0, y1, x0, x1 = _cell_bounds(r, h, w, gh, gw)
    cs = min(y1 - y0, x1 - x0)
    led = max(2, cs // 10)
    dh = max(5, int(cs * 0.32))
    dw = max(3, int(cs * 0.2))
    th = max(1, cs // 32)
    ly, lx = y0 + cs // 6, x0 + cs // 6
    _fill(img, ly, ly + led, lx, lx + led, led_color)
    dy = y0 + cs // 2
    dx = x0 + cs // 6
    _draw_digit(img, dy, dx, dh, dw, digits[0], digit_color, th)
    _draw_digit(img, dy, dx + dw + 2 * th, dh, dw, digits[1], digit_color, th)


def generate_micro_events_clip(
    seed: int,
    num_frames: int = 32,
    image_size: int = 256,
    grid_h: int = 8,
    grid_w: int = 8,
    chunk_frames: int = 8,
    fps: float = 4.0,
    name: str | None = None,
) -> DiagnosticClip:
    """Slice 1: studio/UI dashboard with tiny LEDs + 7-seg digits flipping for 1-2 frames."""
    _check_args(num_frames, image_size, grid_h, grid_w)
    g = _gen(seed)
    H = W = image_size
    R = grid_h * grid_w
    stride_1fps = max(1, int(round(fps)))  # frames between samples of a 1 FPS baseline

    # Static dashboard background: dark vertical gradient + panel frame lines.
    yy = torch.linspace(0.0, 1.0, H).view(1, H, 1)
    base = _hsv(_u(g, 0.55, 0.7), 0.35, 0.10)
    bg = _rgb(base) * (0.8 + 0.4 * yy).expand(3, H, W)
    bg = bg.clone()
    panel_color = tuple(min(1.0, c * 2.2 + 0.05) for c in base)
    cell_h, cell_w = H // grid_h, W // grid_w
    for k in range(0, grid_h + 1, 2):
        y = min(H - 1, k * cell_h)
        _fill(bg, y, y + 1, 0, W, panel_color)  # type: ignore[arg-type]
    for k in range(0, grid_w + 1, 2):
        x = min(W - 1, k * cell_w)
        _fill(bg, 0, H, x, x + 1, panel_color)  # type: ignore[arg-type]

    # Static widgets in ~55% of cells (dim LED + dim digits).
    dim_led = (0.10, 0.24, 0.10)
    dim_digit = (0.24, 0.28, 0.34)
    widget_cells = [r for r in range(R) if _u(g) < 0.55]
    if len(widget_cells) < 2:
        widget_cells = list(range(min(R, 4)))
    static_digits: dict[int, tuple[int, int]] = {}
    for r in widget_cells:
        static_digits[r] = (_randint(g, 0, 10), _randint(g, 0, 10))
        _draw_widget(bg, r, grid_h, grid_w, dim_led, dim_digit, static_digits[r])

    frames = bg.unsqueeze(0).repeat(num_frames, 1, 1, 1)
    gt = torch.zeros(num_frames, R, dtype=torch.bool)

    # 1-2 event regions; 4-6 short flips scheduled mostly between 1 FPS samples.
    n_regions = 1 + int(_u(g) < 0.5)
    perm = torch.randperm(len(widget_cells), generator=g).tolist()
    event_regions = [widget_cells[i] for i in perm[:n_regions]]
    n_events = _randint(g, 4, 7)
    bright_leds = [(1.0, 0.12, 0.08), (1.0, 0.85, 0.05), (0.15, 1.0, 0.25)]
    bright_digit = (0.97, 0.97, 1.0)
    events: list[dict[str, Any]] = []
    busy: dict[int, list[int]] = {r: [] for r in event_regions}
    attempts = 0
    while len(events) < n_events and attempts < 200:
        attempts += 1
        r = _choice(g, event_regions)
        dur = 1 + int(_u(g) < 0.4)
        t0 = _randint(g, 1, num_frames - dur + 1)
        # Mostly avoid frames sampled by a 1 FPS baseline (t % stride == 0).
        if any((t0 + k) % stride_1fps == 0 for k in range(dur)) and _u(g) > 0.15:
            continue
        if any(abs(t0 - tb) < 3 for tb in busy[r]):
            continue
        busy[r].append(t0)
        d_static = static_digits[r]
        d_new = ((d_static[0] + _randint(g, 1, 10)) % 10, (d_static[1] + _randint(g, 1, 10)) % 10)
        led = _choice(g, bright_leds)
        cells = []
        for k in range(dur):
            t = t0 + k
            _draw_widget(frames[t], r, grid_h, grid_w, led, bright_digit, d_new)
            gt[t, r] = True
            cells.append((t, r))
        events.append({"type": "micro_flip", "region": r, "t0": t0, "duration": dur, "cells": cells})

    frames = _add_sensor_noise(frames, g)
    meta = _base_metadata(seed, num_frames, image_size, grid_h, grid_w, chunk_frames, fps)
    meta.update(
        {
            "events": events,
            "event_regions": event_regions,
            "widget_cells": widget_cells,
            "stride_1fps": stride_1fps,
        }
    )
    return DiagnosticClip(
        name=name or f"micro_events_s{seed}",
        slice_id="micro_events",
        frames=frames.contiguous(),
        gt_mask=gt,
        familiar_cut_mask=torch.zeros(num_frames, dtype=torch.bool),
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Slice 2: handheld foliage / water shimmer + coherent anomaly
# ---------------------------------------------------------------------------


def generate_handheld_foliage_clip(
    seed: int,
    num_frames: int = 32,
    image_size: int = 256,
    grid_h: int = 8,
    grid_w: int = 8,
    chunk_frames: int = 8,
    fps: float = 4.0,
    name: str | None = None,
) -> DiagnosticClip:
    """Slice 2: panning handheld camera, ~40% shimmering texture, one coherent anomaly."""
    _check_args(num_frames, image_size, grid_h, grid_w)
    g = _gen(seed)
    H = W = image_size
    T = num_frames
    R = grid_h * grid_w
    cs = H // grid_h
    scale = image_size / 256.0  # keep texture periods resolution-relative

    # Smooth handheld trajectory: drift + low-frequency sway + small jitter.
    t = torch.arange(T, dtype=torch.float32)
    speed = (0.010 + 0.006 * _u(g)) * W * (1.0 if _u(g) < 0.5 else -1.0)
    pan_x = (
        speed * t
        + 0.02 * W * torch.sin(2 * math.pi * t / _u(g, 9.0, 15.0) + _u(g, 0, 6.28))
        + 0.35 * scale * torch.randn(T, generator=g)
    )
    pan_y = 0.015 * H * torch.sin(2 * math.pi * t / _u(g, 6.0, 11.0) + _u(g, 0, 6.28)) + 0.35 * scale * torch.randn(
        T, generator=g
    )

    yy = torch.arange(H, dtype=torch.float32).view(1, H, 1)
    xx = torch.arange(W, dtype=torch.float32).view(1, 1, W)
    X = xx + pan_x.view(T, 1, 1)  # [T,1,W]
    Y = yy + pan_y.view(T, 1, 1)  # [T,H,1]
    X = X.expand(T, H, W)
    Y = Y.expand(T, H, W)

    # Smooth background (sky/wall), world-anchored.
    top = _rgb(_hsv(_u(g, 0.5, 0.65), 0.35, 0.85)).view(1, 3, 1, 1)
    bot = _rgb(_hsv(_u(g, 0.05, 0.15), 0.30, 0.60)).view(1, 3, 1, 1)
    a = (Y / H).clamp(0, 1).unsqueeze(1)
    blobs = 0.06 * torch.sin(2 * math.pi * X / (0.8 * W) + _u(g, 0, 6.28)) * torch.sin(
        2 * math.pi * Y / (0.9 * H) + _u(g, 0, 6.28)
    )
    frames = top * (1 - a) + bot * a + blobs.unsqueeze(1)

    # A few world-anchored vertical poles (coherent panning edges).
    pole_color = _rgb((0.25, 0.17, 0.10)).view(1, 3, 1, 1)
    for _ in range(3):
        xp = _u(g, -0.2, 1.4) * W
        pw = _u(g, 0.015, 0.03) * W
        pole = ((X - xp).abs() < pw / 2).unsqueeze(1)
        frames = torch.where(pole, pole_color.expand_as(frames), frames)

    # Shimmer zone (~40% of frame, bottom), world-anchored wavy boundary.
    horizon = 0.6 * H + 0.04 * H * torch.sin(2 * math.pi * X / (0.45 * W) + _u(g, 0, 6.28))
    shimmer = Y > horizon  # [T,H,W]
    tex = torch.zeros(T, H, W)
    n_gratings = 6
    tt = t.view(T, 1, 1)
    for _ in range(n_gratings):
        period = _u(g, 3.0, 7.0) * scale
        theta = _u(g, 0, math.pi)
        omega = _u(g, 0.8, 2.5) * (1.0 if _u(g) < 0.5 else -1.0)
        phi = _u(g, 0, 6.28)
        tex = tex + torch.sin(
            (2 * math.pi / period) * (X * math.cos(theta) + Y * math.sin(theta)) + phi + omega * tt
        )
    tex = tex / math.sqrt(n_gratings / 2.0)
    tex = tex + 0.6 * torch.randn(T, H, W, generator=g)  # per-frame shimmer
    is_water = _u(g) < 0.35
    if is_water:
        s_base, s_amp = (0.10, 0.25, 0.45), (0.10, 0.13, 0.16)
    else:
        s_base, s_amp = (0.12, 0.38, 0.12), (0.09, 0.15, 0.08)
    shimmer_img = _rgb(s_base).view(1, 3, 1, 1) + _rgb(s_amp).view(1, 3, 1, 1) * tex.unsqueeze(1)
    frames = torch.where(shimmer.unsqueeze(1), shimmer_img, frames)

    # Coherent anomalous foreground object (screen-anchored, ignores camera motion).
    obj_color = _choice(g, [(0.95, 0.10, 0.85), (1.0, 0.55, 0.05), (0.05, 0.90, 0.95), (0.95, 0.95, 0.10)])
    t_on = _randint(g, max(1, chunk_frames // 2), max(2, T - 8))
    dur = min(T - t_on, _randint(g, 6, 11))
    t_move = t_on + _randint(g, 2, max(3, dur - 1))
    row0 = _randint(g, 1, grid_h - 1)
    col0 = _randint(g, 1, grid_w - 1)
    d_row, d_col = _choice(g, [(0, 1), (0, -1), (1, 0), (-1, 0)])
    r0 = row0 * grid_w + col0
    r1 = (row0 + d_row) * grid_w + (col0 + d_col)
    t_off = t_on + dur  # first frame without the object (may be == T)
    size = max(6, int(0.55 * cs))
    th = max(1, cs // 32)
    occupied = torch.zeros(T, R, dtype=torch.bool)
    for ti in range(t_on, min(T, t_off)):
        r = r0 if (ti < t_move) else r1
        y0, y1, x0, x1 = _cell_bounds(r, H, W, grid_h, grid_w)
        oy = y0 + (y1 - y0 - size) // 2
        ox = x0 + (x1 - x0 - size) // 2
        _outlined_rect(frames[ti], oy, oy + size, ox, ox + size, obj_color, (0.05, 0.05, 0.05), th)
        _fill(frames[ti], oy + size // 3, oy + size // 3 + max(1, size // 6), ox + th, ox + size - th, (1, 1, 1))
        occupied[ti, r] = True

    gt = torch.zeros(T, R, dtype=torch.bool)
    events: list[dict[str, Any]] = []
    gt[t_on, r0] = True
    events.append({"type": "object_appear", "region": r0, "t0": t_on, "cells": [(t_on, r0)]})
    if t_move < min(T, t_off):
        gt[t_move, r0] = True
        gt[t_move, r1] = True
        events.append(
            {"type": "object_move", "region": r1, "t0": t_move, "cells": [(t_move, r0), (t_move, r1)]}
        )
    if t_off < T:
        r_last = r1 if t_move < t_off else r0
        gt[t_off, r_last] = True
        events.append({"type": "object_vanish", "region": r_last, "t0": t_off, "cells": [(t_off, r_last)]})

    frac = _cell_fraction(shimmer, grid_h, grid_w)
    distractor = (frac >= 0.5) & ~gt & ~occupied

    frames = _add_sensor_noise(frames.clamp(0, 1), g)
    meta = _base_metadata(seed, num_frames, image_size, grid_h, grid_w, chunk_frames, fps)
    meta.update(
        {
            "events": events,
            "texture": "water" if is_water else "foliage",
            "shimmer_fraction": float(shimmer.float().mean()),
            "object_regions": [r0, r1],
            "t_on": t_on,
            "t_move": t_move,
            "t_off": t_off,
            "pan_x": pan_x.tolist(),
            "pan_y": pan_y.tolist(),
        }
    )
    return DiagnosticClip(
        name=name or f"handheld_foliage_s{seed}",
        slice_id="handheld_foliage",
        frames=frames.contiguous(),
        gt_mask=gt,
        familiar_cut_mask=torch.zeros(T, dtype=torch.bool),
        metadata=meta,
        distractor_mask=distractor,
    )


# ---------------------------------------------------------------------------
# Slices 3 & 4: structured rooms
# ---------------------------------------------------------------------------


@dataclass
class _Room:
    image: Tensor  # [3,H,W]
    hue: float
    floor_y: int


def _render_room(g: torch.Generator, hue: float, H: int, W: int) -> _Room:
    img = torch.empty(3, H, W)
    wall = _hsv(hue, _u(g, 0.35, 0.55), _u(g, 0.62, 0.82))
    floor = _hsv(hue + _u(g, 0.05, 0.15), _u(g, 0.35, 0.5), _u(g, 0.32, 0.45))
    floor_y = int(H * _u(g, 0.6, 0.7))
    img[:] = _rgb(wall)
    # Room-specific wall pattern: vertical stripes or a dot lattice.
    xx = torch.arange(W, dtype=torch.float32).view(1, W)
    yy = torch.arange(H, dtype=torch.float32).view(H, 1)
    period = _u(g, 8.0, 20.0) * W / 256.0
    if _u(g) < 0.5:
        pattern = 0.035 * torch.sign(torch.sin(2 * math.pi * xx / period)).expand(H, W)
    else:
        pattern = 0.04 * ((torch.sin(2 * math.pi * xx / period) > 0.8) & (torch.sin(2 * math.pi * yy / period) > 0.8)).float()
    img[:, :floor_y] += pattern[:floor_y]
    img[:, floor_y:] = _rgb(floor)
    plank = max(4, H // 20)
    for y in range(floor_y, H, plank):
        _fill(img, y, y + max(1, H // 256), 0, W, tuple(c * 0.75 for c in floor))  # type: ignore[arg-type]
    _fill(img, floor_y - max(1, H // 128), floor_y + max(1, H // 128), 0, W, tuple(c * 0.6 for c in wall))  # type: ignore[arg-type]

    # Window with mullions.
    ww, wh = int(W * _u(g, 0.18, 0.28)), int(H * _u(g, 0.22, 0.3))
    wx, wy = int(W * _u(g, 0.08, 0.62)), int(H * _u(g, 0.08, 0.2))
    fr = max(2, W // 96)
    _fill(img, wy - fr, wy + wh + fr, wx - fr, wx + ww + fr, (0.93, 0.93, 0.9))
    sky = torch.linspace(0.0, 1.0, wh).view(1, wh, 1)
    img[:, wy : wy + wh, wx : wx + ww] = _rgb((0.45, 0.68, 0.95)) * (1 - sky) + _rgb((0.8, 0.9, 1.0)) * sky
    _fill(img, wy, wy + wh, wx + ww // 2 - fr // 2, wx + ww // 2 + fr - fr // 2, (0.93, 0.93, 0.9))
    _fill(img, wy + wh // 2 - fr // 2, wy + wh // 2 + fr - fr // 2, wx, wx + ww, (0.93, 0.93, 0.9))

    # Picture frame on the wall.
    px, py = int(W * _u(g, 0.65, 0.85)), int(H * _u(g, 0.12, 0.3))
    pw, ph = int(W * 0.1), int(H * 0.12)
    _outlined_rect(img, py, py + ph, px, px + pw, _hsv(hue + 0.5, 0.7, 0.8), (0.2, 0.12, 0.05), max(2, W // 128))

    # Furniture blocks standing on the floor.
    th = max(1, W // 128)
    for _ in range(_randint(g, 3, 5)):
        bw, bh = int(W * _u(g, 0.12, 0.3)), int(H * _u(g, 0.12, 0.35))
        bx = int(W * _u(g, 0.0, 1.0)) - bw // 2
        by1 = int(floor_y + H * _u(g, 0.02, 0.2))
        color = _hsv(hue + _u(g, 0.2, 0.8), _u(g, 0.4, 0.8), _u(g, 0.35, 0.8))
        _outlined_rect(img, by1 - bh, by1, bx, bx + bw, color, None, th)
        _fill(img, by1 - bh + th, by1 - bh + th + max(2, bh // 6), bx + th, bx + bw - th, tuple(min(1.0, c * 1.25) for c in color))  # type: ignore[arg-type]
    return _Room(image=img.clamp(0, 1), hue=hue, floor_y=floor_y)


def _distinct_hues(g: torch.Generator, n: int) -> list[float]:
    h0 = _u(g)
    step = 1.0 / n
    return [(h0 + i * step + _u(g, -0.05, 0.05)) % 1.0 for i in range(n)]


def _paste_centered(img: Tensor, patch: Tensor, r: int, gh: int, gw: int) -> None:
    H, W = img.shape[-2], img.shape[-1]
    y0, y1, x0, x1 = _cell_bounds(r, H, W, gh, gw)
    ph, pw = patch.shape[-2], patch.shape[-1]
    oy = y0 + (y1 - y0 - ph) // 2
    ox = x0 + (x1 - x0 - pw) // 2
    img[:, oy : oy + ph, ox : ox + pw] = patch


def _make_small_object(g: torch.Generator, cs: int, frac: float, checker: bool) -> Tensor:
    size = max(6, int(frac * cs))
    c1 = _hsv(_u(g), _u(g, 0.75, 1.0), _u(g, 0.8, 1.0))
    c2 = _hsv(_u(g), _u(g, 0.6, 1.0), _u(g, 0.15, 0.4))
    patch = torch.empty(3, size, size)
    if checker:
        n = 4
        idx = torch.arange(size)
        cy = (idx * n // size).view(size, 1)
        cx = (idx * n // size).view(1, size)
        board = ((cy + cx) % 2 == 0).float()
        patch[:] = _rgb(c1) * board + _rgb(c2) * (1 - board)
    else:
        patch[:] = _rgb(c1)
        _fill(patch, size // 4, size // 4 + max(1, size // 6), 0, size, c2)
    th = max(1, cs // 32)
    border = torch.zeros(3, size, size)
    border[:, th:-th, th:-th] = patch[:, th:-th, th:-th]
    return border


def generate_recurring_cuts_clip(
    seed: int,
    num_frames: int = 32,
    image_size: int = 256,
    grid_h: int = 8,
    grid_w: int = 8,
    chunk_frames: int = 8,
    fps: float = 4.0,
    num_rooms: int = 2,
    name: str | None = None,
    cut_phase_offset: int = 0,
) -> DiagnosticClip:
    """Slice 3: A -> B -> cut back to A -> cut back to B (+ small change in the last act).

    ``cut_phase_offset`` (taken modulo the act length) shifts every room cut by that many
    frames: act ``a >= 1`` starts at ``a * act + offset`` instead of ``a * act``, so the first
    act is longer. With the default ``0`` cuts coincide with chunk boundaries (legacy layout,
    bit-identical output); a non-zero offset moves them inside chunks so fixed-phase strided
    baselines cannot exploit the alignment.
    """
    _check_args(num_frames, image_size, grid_h, grid_w)
    if num_rooms < 2:
        raise ValueError("num_rooms must be >= 2")
    g = _gen(seed)
    H = W = image_size
    T = num_frames
    R = grid_h * grid_w
    cs = H // grid_h
    act = _act_length(T, chunk_frames)
    offset = int(cut_phase_offset) % act
    # Act a covers [starts[a], starts[a + 1]); with offset == 0 this is [a * act, (a + 1) * act).
    starts = [0] + [a * act + offset for a in range(1, math.ceil(T / act) + 1) if a * act + offset < T]
    n_acts = len(starts)
    bounds = [(starts[a], starts[a + 1] if a + 1 < n_acts else T) for a in range(n_acts)]

    rooms = [_render_room(g, h, H, W) for h in _distinct_hues(g, num_rooms)]
    schedule = [a % num_rooms for a in range(n_acts)]
    change_act = min(3, n_acts - 1)

    frames = torch.empty(T, 3, H, W)
    gt = torch.zeros(T, R, dtype=torch.bool)
    familiar = torch.zeros(T, dtype=torch.bool)
    events: list[dict[str, Any]] = []
    seen: set[int] = set()
    for a in range(n_acts):
        t0, t1 = bounds[a]
        room = schedule[a]
        frames[t0:t1] = rooms[room].image
        if room in seen:
            familiar[t0] = True
        else:
            gt[t0, :] = True
            events.append({"type": "novel_room", "room": room, "t0": t0, "cells": [(t0, r) for r in range(R)]})
            seen.add(room)

    # Small localized change in the change act (persists until the end of that act).
    a0, a1 = bounds[change_act]
    t_c = min(a1 - 1, a0 + _randint(g, 2, max(3, act - 1)))
    r_c = _randint(g, 0, R)
    obj = _make_small_object(g, cs, 0.45, checker=False)
    for ti in range(t_c, a1):
        _paste_centered(frames[ti], obj, r_c, grid_h, grid_w)
    gt[t_c, r_c] = True
    events.append({"type": "local_change", "region": r_c, "t0": t_c, "cells": [(t_c, r_c)]})

    frames = _add_sensor_noise(frames, g)
    meta = _base_metadata(seed, num_frames, image_size, grid_h, grid_w, chunk_frames, fps)
    meta.update(
        {
            "events": events,
            "act_length": act,
            "room_schedule": schedule,
            "num_rooms": num_rooms,
            "change_region": r_c,
            "change_t": t_c,
            "familiar_cut_frames": familiar.nonzero().flatten().tolist(),
            "cut_phase_offset": offset,
            "cut_frames": [b[0] for b in bounds[1:]],
        }
    )
    return DiagnosticClip(
        name=name or f"recurring_cuts_s{seed}",
        slice_id="recurring_cuts",
        frames=frames.contiguous(),
        gt_mask=gt,
        familiar_cut_mask=familiar,
        metadata=meta,
    )


def generate_relocated_object_clip(
    seed: int,
    num_frames: int = 32,
    image_size: int = 256,
    grid_h: int = 8,
    grid_w: int = 8,
    chunk_frames: int = 8,
    fps: float = 4.0,
    relocation_span: int = 2,
    name: str | None = None,
) -> DiagnosticClip:
    """Slice 4: Object X at ``r_old`` in Room A, cut to Room B, return with X at ``r_new``."""
    _check_args(num_frames, image_size, grid_h, grid_w)
    g = _gen(seed)
    H = W = image_size
    T = num_frames
    R = grid_h * grid_w
    cs = H // grid_h
    act = _act_length(T, chunk_frames)
    n_acts = math.ceil(T / act)

    hue_a, hue_b = _distinct_hues(g, 2)
    room_a = _render_room(g, hue_a, H, W)
    room_b = _render_room(g, hue_b, H, W)
    obj = _make_small_object(g, cs, 0.6, checker=True)  # the SAME pixels at both locations

    old_rows = list(range(1, min(3, grid_h)))
    old_cols = list(range(0, min(3, grid_w)))
    new_rows = list(range(max(0, grid_h - 2), grid_h))
    new_cols = list(range(max(0, grid_w - 3), grid_w))
    r_old = _choice(g, old_rows) * grid_w + _choice(g, old_cols)
    r_new = _choice(g, new_rows) * grid_w + _choice(g, new_cols)
    if r_new == r_old:  # degenerate tiny grids
        r_new = (r_old + R // 2) % R

    a_before = room_a.image.clone()
    _paste_centered(a_before, obj, r_old, grid_h, grid_w)
    a_after = room_a.image.clone()
    _paste_centered(a_after, obj, r_new, grid_h, grid_w)

    frames = torch.empty(T, 3, H, W)
    gt = torch.zeros(T, R, dtype=torch.bool)
    familiar = torch.zeros(T, dtype=torch.bool)
    relocation = torch.zeros(T, R, dtype=torch.bool)
    events: list[dict[str, Any]] = []
    schedule: list[str] = []
    for a in range(n_acts):
        t0, t1 = a * act, min(T, (a + 1) * act)
        if a < 2:
            frames[t0:t1] = a_before
            schedule.append("A")
        elif a == 2:
            frames[t0:t1] = room_b.image
            schedule.append("B")
        else:
            frames[t0:t1] = a_after
            schedule.append("A'")
        if a == 0 or a == 2:
            gt[t0, :] = True
            events.append(
                {"type": "novel_room", "room": schedule[-1], "t0": t0, "cells": [(t0, r) for r in range(R)]}
            )
        if a == 3:
            familiar[t0] = True
            cells = []
            for ti in range(t0, min(t1, t0 + relocation_span)):
                for r in (r_new, r_old):
                    gt[ti, r] = True
                    relocation[ti, r] = True
                    cells.append((ti, r))
            events.append({"type": "relocation", "region": r_new, "r_old": r_old, "t0": t0, "cells": cells})

    frames = _add_sensor_noise(frames, g)
    meta = _base_metadata(seed, num_frames, image_size, grid_h, grid_w, chunk_frames, fps)
    meta.update(
        {
            "events": events,
            "act_length": act,
            "room_schedule": schedule,
            "r_old": r_old,
            "r_new": r_new,
            "relocation_mask": relocation,
            "relocation_span": relocation_span,
            "familiar_cut_frames": familiar.nonzero().flatten().tolist(),
        }
    )
    return DiagnosticClip(
        name=name or f"relocated_object_s{seed}",
        slice_id="relocated_object",
        frames=frames.contiguous(),
        gt_mask=gt,
        familiar_cut_mask=familiar,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Decomposed S3 (recurring cuts) diagnostics
# ---------------------------------------------------------------------------


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else float("nan")


def compute_s3_decomposed_metrics(clip: DiagnosticClip, selected_mask: Tensor) -> dict[str, float]:
    """Split the recurring-cuts (S3) score into five separately interpretable diagnostics.

    A single "GT recall" on S3 mixes behaviours that pull in opposite directions (cover novel
    rooms vs. skip familiar ones), so we report them apart:

    * ``cold_start_coverage``: fraction of regions selected on frame 0.
    * ``novel_cut_coverage``: fraction of regions selected on the first frame of every later
      novel room (``t > 0`` with all ``R`` cells ground truth).
    * ``familiar_return_coverage``: fraction of non-GT cells selected on ``familiar_cut_mask``
      frames (lower is better: re-foveating a known room is wasted compute).
    * ``local_change_recall_exact`` / ``local_change_recall_tol2``: recall of
      ``"local_change"`` events at the onset frame ``t_c`` / anywhere in ``[t_c, t_c + 2]``.
    * ``redundant_budget_share``: familiar-return non-GT selections over every selection in
      the clip (the share of the foveal budget actually wasted on familiar cuts).

    Undefined quantities (e.g. no later novel room) are ``nan``.

    Args:
        clip: a diagnostic clip (any slice; S3 is the intended one).
        selected_mask: ``[T, R]`` (or ``[1, T, R]``) bool mask of the routed cells.
    """
    sel = selected_mask.detach().to("cpu")
    if sel.dim() == 3:
        if sel.shape[0] != 1:
            raise ValueError(f"batched selected_mask must have B=1, got {tuple(sel.shape)}")
        sel = sel[0]
    sel = sel.bool()
    gt = clip.gt_mask.to("cpu").bool()
    fam = clip.familiar_cut_mask.to("cpu").bool()
    if sel.shape != gt.shape:
        raise ValueError(f"selected_mask {tuple(sel.shape)} != gt_mask {tuple(gt.shape)}")
    T, R = gt.shape

    cold = float(sel[0].float().mean())

    novel_t = [t for t in range(1, T) if bool(gt[t].all())]
    novel = _ratio(sum(int(sel[t].sum()) for t in novel_t), len(novel_t) * R)

    fam_cells = fam.view(T, 1) & ~gt
    fam_sel = int((sel & fam_cells).sum())
    familiar = _ratio(fam_sel, int(fam_cells.sum()))

    exact = tol = 0
    n_events = 0
    for ev in clip.metadata.get("events", []):
        if ev.get("type") != "local_change":
            continue
        cells = ev.get("cells") or [(ev["t0"], ev["region"])]
        for t_c, r_c in cells:
            n_events += 1
            exact += int(bool(sel[t_c, r_c]))
            tol += int(bool(sel[t_c : min(T, t_c + 3), r_c].any()))

    total = int(sel.sum())
    return {
        "cold_start_coverage": cold,
        "novel_cut_coverage": novel,
        "familiar_return_coverage": familiar,
        "local_change_recall_exact": _ratio(exact, n_events),
        "local_change_recall_tol2": _ratio(tol, n_events),
        "redundant_budget_share": _ratio(fam_sel, total) if total > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------

_GENERATORS = {
    "micro_events": generate_micro_events_clip,
    "handheld_foliage": generate_handheld_foliage_clip,
    "recurring_cuts": generate_recurring_cuts_clip,
    "relocated_object": generate_relocated_object_clip,
}


def generate_slice(
    slice_id: str,
    seed: int = 42,
    num_clips: int = 3,
    num_frames: int = 32,
    image_size: int = 256,
    grid_h: int = 8,
    grid_w: int = 8,
    chunk_frames: int = 8,
    fps: float = 4.0,
) -> list[DiagnosticClip]:
    if slice_id not in _GENERATORS:
        raise ValueError(f"unknown slice_id {slice_id!r}; expected one of {SLICE_IDS}")
    s_idx = SLICE_IDS.index(slice_id)
    clips = []
    for i in range(num_clips):
        clip_seed = int(seed) * 10_007 + s_idx * 1_009 + i * 101 + 1
        clips.append(
            _GENERATORS[slice_id](
                seed=clip_seed,
                num_frames=num_frames,
                image_size=image_size,
                grid_h=grid_h,
                grid_w=grid_w,
                chunk_frames=chunk_frames,
                fps=fps,
                name=f"{slice_id}_{i:02d}",
            )
        )
    return clips


def generate_diagnostic_suite(
    seed: int = 42,
    num_clips_per_slice: int = 3,
    num_frames: int = 32,
    image_size: int = 256,
    grid_h: int = 8,
    grid_w: int = 8,
    chunk_frames: int = 8,
    fps: float = 4.0,
    slices: tuple[str, ...] | list[str] = SLICE_IDS,
) -> list[DiagnosticClip]:
    """Generate the full deterministic 4-slice diagnostic suite."""
    out: list[DiagnosticClip] = []
    for sid in slices:
        out.extend(
            generate_slice(
                sid,
                seed=seed,
                num_clips=num_clips_per_slice,
                num_frames=num_frames,
                image_size=image_size,
                grid_h=grid_h,
                grid_w=grid_w,
                chunk_frames=chunk_frames,
                fps=fps,
            )
        )
    return out


__all__ = [
    "SLICE_IDS",
    "DiagnosticClip",
    "generate_micro_events_clip",
    "generate_handheld_foliage_clip",
    "generate_recurring_cuts_clip",
    "generate_relocated_object_clip",
    "generate_slice",
    "generate_diagnostic_suite",
    "compute_s3_decomposed_metrics",
]
