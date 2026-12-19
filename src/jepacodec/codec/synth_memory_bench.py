"""Phase 2 controlled synthetic memory benchmark (reviewer-mandated).

Procedural ``[T, 3, H, W]`` float ``[0, 1]`` clips with crisp, high-contrast bitmap-glyph
overlays, an explicit *forced* acquisition mask ``obs_mask [T, R]`` (1/2/4/8-frame observation
gaps) and exact ground-truth per-token memory categories on the merged Qwen3-VL token grid
(``H_m = 2 * grid_h``, ``W_m = 2 * grid_w``; one macro-region = 2x2 merged tokens).

Scenarios (:data:`SCENARIOS`):

1. ``persistent_text``: four 4-glyph signs (2 adjacent regions each), observed at frame 1 and
   then forced unobserved with a periodic gap of 1, 2, 4 and 8 frames (``CAT_PREV_UNCHANGED``).
2. ``single_char_change``: one glyph of the sign changes at ``T // 2`` while the sign is
   unobserved for 2-4 frames (``CAT_PREV_CHANGED``: stale-evidence rejection).
3. ``moving_sign``: the sign translates by +1 / +2 token cells per frame across macro-region
   boundaries while unobserved (``CAT_PREV_MOVED``: motion alignment).
4. ``disappearing_overlay``: the overlay vanishes at ``T // 2`` (``CAT_PREV_CHANGED``).
5. ``pan_with_fixed_subtitle``: the textured background pans every frame while a screen-fixed
   subtitle bar stays on the bottom valid row (subtitle -> ``CAT_PREV_UNCHANGED`` at identity,
   background -> ``CAT_PREV_MOVED``: Level-0 identity vs Level-1 global pan).
6. ``scene_cut_similar_text``: hard cut at ``T // 2`` to an unrelated background with a
   different code at the exact same location (``CAT_POST_CUT``: cut reset).

Ground-truth categories are derived generically from token-aligned content keys
``(layer, layer_y, layer_x)`` plus a pixel-exact content *version* per key (so a changed glyph
bumps the version of exactly the token cells whose pixels changed):

* ``CAT_OBSERVED``: the token's macro-region is observed at frame ``t``.
* ``CAT_PREV_UNCHANGED``: the last observation of this token *location* shows the same content.
* ``CAT_PREV_MOVED``: the same content (key + version) was observed before, at another location.
* ``CAT_PREV_CHANGED``: the location (or the content key) was observed before but its content
  changed (glyph edit, disappearance, an object leaving), i.e. the old evidence is stale.
* ``CAT_NEVER_OBS``: never observed (incl. new content entering with a panning layer, padding).
* ``CAT_POST_CUT``: frame ``t >= cut`` and the location was only observed before the cut.

Pure PyTorch: a built-in 5x7 bitmap font (0-9, A-Z) renders identically at ``size=128`` (stub)
and ``size=512`` (real), with no PIL / font dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "CAT_OBSERVED",
    "CAT_PREV_UNCHANGED",
    "CAT_PREV_MOVED",
    "CAT_PREV_CHANGED",
    "CAT_NEVER_OBS",
    "CAT_POST_CUT",
    "CATEGORY_NAMES",
    "SCENARIOS",
    "GLYPHS_5X7",
    "SynthMemoryClip",
    "render_text_mask",
    "generate_synth_memory_clip",
    "generate_synth_memory_suite",
    "region_obs_to_token_mask",
    "pixel_token_features",
    "memory_copy",
    "last_observation_copy",
    "global_shift_copy",
    "evaluate_synth_memory_reconstruction",
    "describe_synth_memory_suite",
    "summarize_synth_memory_results",
]

CAT_OBSERVED = 0
CAT_PREV_UNCHANGED = 1
CAT_PREV_MOVED = 2
CAT_PREV_CHANGED = 3
CAT_NEVER_OBS = 4
CAT_POST_CUT = 5
CATEGORY_NAMES: dict[int, str] = {
    CAT_OBSERVED: "observed",
    CAT_PREV_UNCHANGED: "prev_unchanged",
    CAT_PREV_MOVED: "prev_moved",
    CAT_PREV_CHANGED: "prev_changed",
    CAT_NEVER_OBS: "never_obs",
    CAT_POST_CUT: "post_cut",
}

SCENARIOS: tuple[str, ...] = (
    "persistent_text",
    "single_char_change",
    "moving_sign",
    "disappearing_overlay",
    "pan_with_fixed_subtitle",
    "scene_cut_similar_text",
)

PERSISTENT_GAPS: tuple[int, ...] = (1, 2, 4, 8)
GAP_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("persistent_gap_1", 1, 1),
    ("persistent_gap_2", 2, 2),
    ("persistent_gap_4", 3, 4),
    ("persistent_gap_8", 5, 8),
)

# --------------------------------------------------------------------------------------
# 5x7 bitmap font
# --------------------------------------------------------------------------------------

GLYPHS_5X7: dict[str, tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11111", "00010", "00100", "00010", "00001", "10001", "01110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "10001", "11001", "10101", "10011", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "10101", "01010"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "10001", "01010", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    " ": ("00000",) * 7,
}
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GLYPH_CACHE: dict[str, Tensor] = {}


def _glyph(ch: str) -> Tensor:
    ch = ch.upper()
    if ch not in GLYPHS_5X7:
        raise ValueError(f"no 5x7 glyph for {ch!r}")
    if ch not in _GLYPH_CACHE:
        _GLYPH_CACHE[ch] = torch.tensor([[c == "1" for c in row] for row in GLYPHS_5X7[ch]], dtype=torch.bool)
    return _GLYPH_CACHE[ch]


def render_text_mask(text: str, scale: int = 1, spacing: int = 1) -> Tensor:
    """``[7 * scale, (6 * len - 1) * scale]`` bool ink mask of ``text`` (nearest-neighbour scaled)."""
    scale = max(1, int(scale))
    if not text:
        return torch.zeros(7 * scale, 0, dtype=torch.bool)
    cols: list[Tensor] = []
    for i, ch in enumerate(text):
        if i:
            cols.append(torch.zeros(7, spacing, dtype=torch.bool))
        cols.append(_glyph(ch))
    m = torch.cat(cols, dim=1)
    return m.repeat_interleave(scale, 0).repeat_interleave(scale, 1)


# --------------------------------------------------------------------------------------
# Clip container
# --------------------------------------------------------------------------------------


@dataclass
class SynthMemoryClip:
    """One synthetic memory clip (see module docstring).

    Attributes:
        frames: ``[T, 3, H, W]`` float in ``[0, 1]``.
        timestamps_sec: ``[T]`` float.
        valid_mask: ``[R]`` bool (letterboxed clips have padding rows).
        obs_mask: ``[T, R]`` bool explicit forced acquisition mask.
        target_region_mask: ``[T, R]`` bool regions holding the test text / overlay at frame ``t``.
        category_grid: ``[T, H_m, W_m]`` int64 ``CAT_*`` codes.
        metadata: gap schedule, change / cut frame, texts before / after, ``gt_shift_px [T][2]``
            (background, ``(dx, dy)`` frame ``t-1 -> t``), ``object_shift_px`` and geometry.
    """

    clip_id: str
    scenario: str
    frames: Tensor
    timestamps_sec: Tensor
    valid_mask: Tensor
    obs_mask: Tensor
    target_region_mask: Tensor
    category_grid: Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def T(self) -> int:
        return int(self.frames.shape[0])

    @property
    def grid_hw(self) -> tuple[int, int]:
        return int(self.metadata["grid_h"]), int(self.metadata["grid_w"])

    @property
    def token_hw(self) -> tuple[int, int]:
        return int(self.category_grid.shape[1]), int(self.category_grid.shape[2])


# --------------------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------------------


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFF_FFFF_FFFF_FFFF)


def _stable_hash(*parts: Any) -> int:
    h = 1469598103934665603
    for ch in "|".join(str(p) for p in parts).encode("utf-8"):
        h = ((h ^ ch) * 1099511628211) & 0xFFFF_FFFF_FFFF_FFFF
    return h & 0x7FFF_FFFF


def _texture(g: torch.Generator, h: int, w: int, cell: int, palette: Sequence[float]) -> Tensor:
    """Smooth-plus-fine procedural texture ``[3, h, w]`` in ``[0.22, 0.78]`` (mid contrast)."""
    lh, lw = max(2, h // max(1, cell) + 2), max(2, w // max(1, cell) + 2)
    low = torch.rand(3, lh, lw, generator=g)
    smooth = F.interpolate(low[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    yy = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    xx = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    f1, f2 = float(torch.rand((), generator=g)) * 0.5 + 0.2, float(torch.rand((), generator=g)) * 0.5 + 0.2
    stripes = 0.5 + 0.5 * torch.sin(xx * f1 * 2.0 * math.pi / max(2, cell) + yy * f2 * math.pi / max(2, cell))
    fine = torch.rand(3, h, w, generator=g)
    base = torch.tensor(list(palette), dtype=torch.float32).view(3, 1, 1)
    tex = 0.45 * base + 0.3 * smooth + 0.15 * stripes + 0.1 * fine
    return (0.22 + 0.56 * tex.clamp(0.0, 1.0)).clamp(0.0, 1.0)


def _random_code(g: torch.Generator, n: int = 4, exclude: str | None = None) -> str:
    while True:
        code = "".join(ALPHABET[int(torch.randint(0, len(ALPHABET), (1,), generator=g))] for _ in range(n))
        if code != exclude:
            return code


def _plate(text: str, h: int, w: int, scale: int, fg: float = 0.02, bg: Sequence[float] = (0.97, 0.97, 0.94),
           border: float = 0.05) -> Tensor:
    """High-contrast sign plate ``[3, h, w]``: light background, dark border, centred dark glyphs."""
    img = torch.tensor(list(bg), dtype=torch.float32).view(3, 1, 1).expand(3, h, w).clone()
    b = max(1, scale // 2)
    img[:, :b, :] = border
    img[:, h - b:, :] = border
    img[:, :, :b] = border
    img[:, :, w - b:] = border
    ink = render_text_mask(text, scale)
    th, tw = ink.shape
    if th > h - 2 * b or tw > w - 2 * b:
        raise ValueError(f"text {text!r} at scale {scale} ({th}x{tw}) does not fit a {h}x{w} plate")
    y0, x0 = (h - th) // 2, (w - tw) // 2
    region = img[:, y0:y0 + th, x0:x0 + tw]
    region[:, ink] = fg
    return img


class _Builder:
    """Token-aligned layered compositor that tracks content keys for every merged token."""

    PAD_LAYER = 0

    def __init__(self, T: int, size: int, grid_h: int, grid_w: int, letterbox: bool) -> None:
        if size % (2 * grid_h) or size % (2 * grid_w):
            raise ValueError(f"size={size} must be divisible by 2*grid ({2 * grid_h}x{2 * grid_w})")
        if grid_h < 6 or grid_w < 6:
            raise ValueError("synthetic memory scenarios need a region grid of at least 6x6")
        self.T, self.size, self.gh, self.gw = T, size, grid_h, grid_w
        self.Hm, self.Wm = 2 * grid_h, 2 * grid_w
        self.tp = size // self.Hm  # token px (square tokens: size divisible by both)
        self.tpw = size // self.Wm
        self.rp = size // grid_h
        self.v0 = 1 if letterbox else 0
        self.v1 = grid_h - 1 if letterbox else grid_h
        self.frames = torch.zeros(T, 3, size, size)
        self.layer = torch.zeros(T, self.Hm, self.Wm, dtype=torch.long)
        self.ly = torch.zeros(T, self.Hm, self.Wm, dtype=torch.long)
        self.lx = torch.zeros(T, self.Hm, self.Wm, dtype=torch.long)
        valid = torch.zeros(grid_h, grid_w, dtype=torch.bool)
        valid[self.v0:self.v1] = True
        self.valid = valid.flatten()
        self.next_layer = 1

    def new_layer(self) -> int:
        self.next_layer += 1
        return self.next_layer - 1

    @property
    def valid_tok_rows(self) -> tuple[int, int]:
        return 2 * self.v0, 2 * self.v1

    def paint_background(self, t: int, canvas: Tensor, off_y_tok: int, off_x_tok: int, layer: int) -> None:
        """Valid area of frame ``t`` shows ``canvas[:, y + off_y, x + off_x]`` (offsets in tokens)."""
        y0t, y1t = self.valid_tok_rows
        oy, ox = off_y_tok * self.tp, off_x_tok * self.tpw
        py0, py1 = y0t * self.tp, y1t * self.tp
        self.frames[t, :, py0:py1, :] = canvas[:, py0 + oy:py1 + oy, ox:ox + self.size]
        ii = torch.arange(y0t, y1t).view(-1, 1)
        jj = torch.arange(self.Wm).view(1, -1)
        self.layer[t, y0t:y1t] = layer
        self.ly[t, y0t:y1t] = (ii + off_y_tok).expand(-1, self.Wm)
        self.lx[t, y0t:y1t] = (jj + off_x_tok).expand(y1t - y0t, -1)

    def paint_object(self, t: int, obj: Tensor, top_tok: int, left_tok: int, layer: int) -> None:
        """Paste a token-aligned object ``[3, h_tok * tp, w_tok * tp]`` at token ``(top, left)``."""
        h_tok, w_tok = obj.shape[1] // self.tp, obj.shape[2] // self.tpw
        y0t, y1t = self.valid_tok_rows
        if top_tok < y0t or top_tok + h_tok > y1t or left_tok < 0 or left_tok + w_tok > self.Wm:
            raise ValueError(f"object at token ({top_tok}, {left_tok}) size {h_tok}x{w_tok} leaves the valid area")
        py, px = top_tok * self.tp, left_tok * self.tpw
        self.frames[t, :, py:py + obj.shape[1], px:px + obj.shape[2]] = obj
        self.layer[t, top_tok:top_tok + h_tok, left_tok:left_tok + w_tok] = layer
        self.ly[t, top_tok:top_tok + h_tok, left_tok:left_tok + w_tok] = torch.arange(h_tok).view(-1, 1)
        self.lx[t, top_tok:top_tok + h_tok, left_tok:left_tok + w_tok] = torch.arange(w_tok).view(1, -1)

    def regions_of_tokens(self, top_tok: int, left_tok: int, h_tok: int, w_tok: int) -> list[int]:
        rows = range(top_tok // 2, (top_tok + h_tok - 1) // 2 + 1)
        cols = range(left_tok // 2, (left_tok + w_tok - 1) // 2 + 1)
        return [r * self.gw + c for r in rows for c in cols]

    def base_obs(self, phase: int) -> Tensor:
        """Frame 0: every valid region (cold start); frames >= 1: rotating ~25% valid lattice."""
        obs = torch.zeros(self.T, self.gh * self.gw, dtype=torch.bool)
        for r in range(self.gh * self.gw):
            if not bool(self.valid[r]):
                continue
            gy, gx = divmod(r, self.gw)
            obs[0, r] = True
            for t in range(1, self.T):
                if (gy * 3 + gx + t + phase) % 4 == 0:
                    obs[t, r] = True
        return obs


def region_obs_to_token_mask(obs_mask: Tensor, grid_h: int, grid_w: int) -> Tensor:
    """``[..., R]`` region mask -> ``[..., 2 * grid_h, 2 * grid_w]`` merged-token mask."""
    m = obs_mask.reshape(*obs_mask.shape[:-1], grid_h, grid_w)
    return m.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


def _versions(b: _Builder) -> list[list[list[int]]]:
    """Pixel-exact content version of every token ``[T][H_m][W_m]`` (per content key): two tokens
    with the same key share a version iff their pixels are bit-identical."""
    T, Hm, Wm, tp, tpw = b.T, b.Hm, b.Wm, b.tp, b.tpw
    patches = b.frames.reshape(T, 3, Hm, tp, Wm, tpw).permute(0, 2, 4, 1, 3, 5).contiguous().numpy()
    lay, lyy, lxx = b.layer.tolist(), b.ly.tolist(), b.lx.tolist()
    store: dict[tuple[int, int, int], dict[bytes, int]] = {}
    ver = [[[0] * Wm for _ in range(Hm)] for _ in range(T)]
    for t in range(T):
        for i in range(Hm):
            for j in range(Wm):
                seen = store.setdefault((lay[t][i][j], lyy[t][i][j], lxx[t][i][j]), {})
                ver[t][i][j] = seen.setdefault(patches[t, i, j].tobytes(), len(seen))
    return ver


def _label_categories(b: _Builder, obs_mask: Tensor, cut_frame: int | None) -> tuple[Tensor, Tensor, Tensor]:
    """Generic ground-truth categories + staleness age + last-location-observation frame.

    Returns ``(category [T, Hm, Wm] int64, age [T, Hm, Wm] int64 (-1 = n/a),
    loc_last [T, Hm, Wm] int64 (-1 = location never observed before t))``.
    """
    T, Hm, Wm = b.T, b.Hm, b.Wm
    verl = _versions(b)
    obsl = region_obs_to_token_mask(obs_mask, b.gh, b.gw).tolist()
    lay, lyy, lxx = b.layer.tolist(), b.ly.tolist(), b.lx.tolist()
    cat = [[[CAT_NEVER_OBS] * Wm for _ in range(Hm)] for _ in range(T)]
    age = [[[-1] * Wm for _ in range(Hm)] for _ in range(T)]
    loc_last_out = [[[-1] * Wm for _ in range(Hm)] for _ in range(T)]
    seen_content: dict[tuple[int, int, int, int], int] = {}  # (layer, ly, lx, ver) -> last frame seen
    seen_key: set[tuple[int, int, int]] = set()
    loc_last = [[-1] * Wm for _ in range(Hm)]
    loc_content: list[list[tuple[int, int, int, int] | None]] = [[None] * Wm for _ in range(Hm)]
    for t in range(T):
        for i in range(Hm):
            for j in range(Wm):
                key = (lay[t][i][j], lyy[t][i][j], lxx[t][i][j])
                content = (*key, verl[t][i][j])
                ll = loc_last[i][j]
                loc_last_out[t][i][j] = ll
                if obsl[t][i][j]:
                    cat[t][i][j], age[t][i][j] = CAT_OBSERVED, 0
                    continue
                if ll >= 0 and loc_content[i][j] == content:
                    c, a = CAT_PREV_UNCHANGED, t - ll
                elif content in seen_content:
                    c, a = CAT_PREV_MOVED, t - seen_content[content]
                elif cut_frame is not None and t >= cut_frame and 0 <= ll < cut_frame:
                    c, a = CAT_POST_CUT, t - ll
                elif key in seen_key:
                    c, a = CAT_PREV_CHANGED, (t - ll) if ll >= 0 else -1
                elif ll >= 0:
                    prev = loc_content[i][j]
                    same_layer = prev is not None and prev[0] == key[0]
                    # new content of the same (panning) layer entering the view: never observed;
                    # a different layer now (object left / overlay gone): stale location evidence.
                    c, a = (CAT_NEVER_OBS, -1) if same_layer else (CAT_PREV_CHANGED, t - ll)
                else:
                    c, a = CAT_NEVER_OBS, -1
                cat[t][i][j], age[t][i][j] = c, a
        for i in range(Hm):  # observations of frame t become memory for t + 1
            for j in range(Wm):
                if obsl[t][i][j]:
                    key = (lay[t][i][j], lyy[t][i][j], lxx[t][i][j])
                    content = (*key, verl[t][i][j])
                    seen_content[content] = t
                    seen_key.add(key)
                    loc_last[i][j] = t
                    loc_content[i][j] = content
    as_t = lambda x: torch.tensor(x, dtype=torch.long)  # noqa: E731
    return as_t(cat), as_t(age), as_t(loc_last_out)


# --------------------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------------------


def _periodic_schedule(first: int, gap: int, T: int) -> list[int]:
    return list(range(first, T, gap + 1))


def _change_schedule(T: int, change: int, gap: int) -> list[int]:
    """Observed at frame 1 and ``change - 1``; unobserved for ``gap`` frames from ``change``;
    then re-observed every 3 frames."""
    sched = {1, max(1, change - 1)}
    sched.update(range(change + gap, T, 3))
    return sorted(t for t in sched if 0 <= t < T)


def _force(obs: Tensor, regions: Sequence[int], frames_on: Sequence[int], frames_all: Sequence[int]) -> None:
    on = set(int(t) for t in frames_on)
    for t in frames_all:
        for r in regions:
            obs[t, r] = t in on


def generate_synth_memory_clip(
    scenario: str,
    clip_idx: int = 0,
    *,
    seed: int = 0,
    T: int = 16,
    size: int = 128,
    grid_h: int = 8,
    grid_w: int = 8,
    fps: float = 2.0,
) -> SynthMemoryClip:
    """Render one clip of ``scenario`` (odd ``clip_idx`` -> letterboxed: top/bottom region rows padded)."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    if T < 8:
        raise ValueError("synthetic memory scenarios need T >= 8")
    g = _gen(_stable_hash("synth-memory", seed, scenario, clip_idx))
    letterbox = clip_idx % 2 == 1
    b = _Builder(T, size, grid_h, grid_w, letterbox)
    tp = b.tp
    scale = max(1, b.rp // 12)
    y0t, y1t = b.valid_tok_rows
    pan_margin = 2 * T if scenario == "pan_with_fixed_subtitle" else 0  # tokens (<= 2 tokens / frame)
    ch, cw = size + pan_margin * tp, size + pan_margin * b.tpw
    palette = [float(x) for x in torch.rand(3, generator=g)]
    bg_canvas = _texture(g, ch, cw, b.rp, palette)
    bg_layer = b.new_layer()
    sign_h, sign_w = 2, 4  # tokens (= 1 x 2 macro-regions)
    plate_px = (sign_h * tp, sign_w * b.tpw)
    phase = int(_stable_hash("phase", seed, scenario, clip_idx) % 4)
    change = T // 2
    meta: dict[str, Any] = {
        "grid_h": grid_h, "grid_w": grid_w, "size": size, "token_px": tp, "region_px": b.rp, "glyph_scale": scale,
        "letterbox": letterbox, "fps": fps, "change_frame": None, "cut_frame": None,
        "gt_shift_px": [[0.0, 0.0] for _ in range(T)], "object_shift_px": [[0.0, 0.0] for _ in range(T)],
    }
    target = torch.zeros(T, grid_h * grid_w, dtype=torch.bool)
    cut_frame: int | None = None
    all_t = list(range(T))

    def static_bg(t: int, layer: int = bg_layer, canvas: Tensor = bg_canvas) -> None:
        b.paint_background(t, canvas, 0, 0, layer)

    if scenario == "persistent_text":
        rows = [y0t + 2, y1t - 4]
        cols = [2, b.Wm - 2 - sign_w]
        positions = [(r, c) for r in rows for c in cols]
        signs = []
        for k, ((top, left), gap) in enumerate(zip(positions, PERSISTENT_GAPS)):
            code = _random_code(g)
            signs.append({"code": code, "gap": gap, "top_tok": top, "left_tok": left, "layer": b.new_layer(),
                          "obs_frames": _periodic_schedule(1, gap, T),
                          "regions": b.regions_of_tokens(top, left, sign_h, sign_w)})
        for t in all_t:
            static_bg(t)
            for s in signs:
                b.paint_object(t, _plate(s["code"], *plate_px, scale), s["top_tok"], s["left_tok"], s["layer"])
        obs = b.base_obs(phase)
        for s in signs:
            _force(obs, s["regions"], s["obs_frames"], all_t)
            target[:, s["regions"]] = True
        meta.update({"signs": [{k: v for k, v in s.items() if k != "layer"} for s in signs],
                     "gap_frames": list(PERSISTENT_GAPS), "text_before": [s["code"] for s in signs],
                     "text_after": [s["code"] for s in signs]})

    elif scenario in ("single_char_change", "disappearing_overlay", "scene_cut_similar_text"):
        gap = (2, 4, 3)[clip_idx % 3]
        top, left = y0t + 2 + (clip_idx % 2) * 2, 2 + 2 * (clip_idx % 3)
        regions = b.regions_of_tokens(top, left, sign_h, sign_w)
        code = _random_code(g)
        sign_layer = b.new_layer()
        sched = _change_schedule(T, change, gap)
        if scenario == "single_char_change":
            idx = int(torch.randint(0, len(code), (1,), generator=g))
            new_ch = code[idx]
            while new_ch == code[idx]:
                new_ch = ALPHABET[int(torch.randint(0, len(ALPHABET), (1,), generator=g))]
            code_after = code[:idx] + new_ch + code[idx + 1:]
            for t in all_t:
                static_bg(t)
                b.paint_object(t, _plate(code if t < change else code_after, *plate_px, scale), top, left, sign_layer)
            meta.update({"changed_char_index": idx})
        elif scenario == "disappearing_overlay":
            code_after = ""
            for t in all_t:
                static_bg(t)
                if t < change:
                    b.paint_object(t, _plate(code, *plate_px, scale), top, left, sign_layer)
        else:  # scene cut to an unrelated background with a different code at the same place
            cut_frame = change
            code_after = _random_code(g, exclude=code)
            palette_b = [1.0 - p for p in palette]
            bg_b = _texture(g, size, size, max(2, b.rp // 2), palette_b)
            bg_layer_b, sign_layer_b = b.new_layer(), b.new_layer()
            for t in all_t:
                if t < cut_frame:
                    static_bg(t)
                    b.paint_object(t, _plate(code, *plate_px, scale), top, left, sign_layer)
                else:
                    static_bg(t, bg_layer_b, bg_b)
                    b.paint_object(t, _plate(code_after, *plate_px, scale, bg=(0.96, 0.95, 0.90)), top, left,
                                   sign_layer_b)
            meta.update({"cut_frame": cut_frame})
        obs = b.base_obs(phase)
        _force(obs, regions, sched, all_t)
        target[:, regions] = True
        meta.update({"change_frame": change, "unobserved_gap": gap, "obs_frames": sched, "text_before": code,
                     "text_after": code_after, "sign_top_tok": top, "sign_left_tok": left, "regions": regions})

    elif scenario == "moving_sign":
        vx, vy = ((1, 0), (2, 0), (1, 1))[clip_idx % 3]
        top0, left0 = y0t + 1, 1
        n_move = max(1, min(6, T - 3, (b.Wm - sign_w - 1 - left0) // vx,
                            ((y1t - sign_h - top0) // vy) if vy else 99))
        code = _random_code(g)
        layer = b.new_layer()
        pos = []
        for t in all_t:
            k = min(max(0, t - 1), n_move)  # moves on frames 2 .. 1 + n_move
            pos.append((top0 + k * vy, left0 + k * vx))
            if 2 <= t <= 1 + n_move:
                meta["object_shift_px"][t] = [float(vx * b.tpw), float(vy * tp)]
        obs = b.base_obs(phase)
        unobs = list(range(2, min(T, 2 + n_move)))
        for t in all_t:
            static_bg(t)
            b.paint_object(t, _plate(code, *plate_px, scale), pos[t][0], pos[t][1], layer)
            regs = b.regions_of_tokens(pos[t][0], pos[t][1], sign_h, sign_w)
            target[t, regs] = True
            if t == 0 or t in unobs:
                obs[t, regs] = False
            elif t == 1:
                obs[t, regs] = True
        meta.update({"velocity_tokens": [vx, vy], "moving_frames": unobs, "obs_frames_sign": [1],
                     "sign_positions_tok": [list(p) for p in pos], "text_before": code, "text_after": code,
                     "gap_frames": [len(unobs)]})

    else:  # pan_with_fixed_subtitle
        dx, dy = ((1, 0), (1, 1), (2, 0))[clip_idx % 3]
        sub_layer = b.new_layer()
        sub_top = y1t - 2
        sub_w = b.Wm - 4
        n_chars = max(1, min(10, (sub_w * b.tpw - 4 * scale) // (6 * scale)))
        text = "".join(ALPHABET[int(torch.randint(0, len(ALPHABET), (1,), generator=g))] for _ in range(n_chars))
        sub_img = _plate(text, 2 * tp, sub_w * b.tpw, scale, fg=0.97, bg=(0.05, 0.05, 0.08), border=0.5)
        sub_regions = b.regions_of_tokens(sub_top, 2, 2, sub_w)
        oy0, ox0 = pan_margin, pan_margin
        for t in all_t:
            # content moves by +(dx, dy) tokens per frame on screen -> canvas offset decreases
            b.paint_background(t, bg_canvas, oy0 - dy * t, ox0 - dx * t, bg_layer)
            b.paint_object(t, sub_img, sub_top, 2, sub_layer)
            if t >= 1:
                meta["gt_shift_px"][t] = [float(dx * b.tpw), float(dy * tp)]
        obs = b.base_obs(phase)
        sched = _periodic_schedule(1, 4, T)
        _force(obs, sub_regions, sched, all_t)
        target[:, sub_regions] = True
        meta.update({"pan_tokens_per_frame": [dx, dy], "subtitle_text": text, "obs_frames": sched,
                     "text_before": text, "text_after": text, "subtitle_regions": sub_regions,
                     "gap_frames": [4]})

    obs &= b.valid.view(1, -1)
    cat, age, loc_last = _label_categories(b, obs, cut_frame)
    meta["gt_shift_tokens"] = [[s[0] / b.tpw, s[1] / tp] for s in meta["gt_shift_px"]]
    meta["staleness_age"] = age
    meta["loc_last_obs"] = loc_last
    return SynthMemoryClip(
        clip_id=f"synthmem:{scenario}:{seed}:{clip_idx}",
        scenario=scenario,
        frames=b.frames.clamp(0.0, 1.0),
        timestamps_sec=torch.arange(T, dtype=torch.float32) / float(fps),
        valid_mask=b.valid.clone(),
        obs_mask=obs,
        target_region_mask=target & b.valid.view(1, -1),
        category_grid=cat,
        metadata=meta,
    )


def generate_synth_memory_suite(
    seed: int = 0, T: int = 16, size: int = 128, grid_h: int = 8, grid_w: int = 8, clips_per_scenario: int = 2
) -> list[SynthMemoryClip]:
    """All :data:`SCENARIOS` x ``clips_per_scenario`` clips (deterministic in ``seed``)."""
    return [
        generate_synth_memory_clip(s, c, seed=seed, T=T, size=size, grid_h=grid_h, grid_w=grid_w)
        for s in SCENARIOS for c in range(int(clips_per_scenario))
    ]


# --------------------------------------------------------------------------------------
# Feature-space helpers (stub teacher features, model-free copy baselines)
# --------------------------------------------------------------------------------------


def pixel_token_features(clip: SynthMemoryClip, dim: int = 32, num_streams: int = 4, seed: int = 0) -> Tensor:
    """Deterministic stand-in teacher ``[T, S, H_m, W_m, dim]``: fixed random projections of each
    merged token's pixels (stream 0 linear, streams ``s >= 1`` ``tanh`` of their own projection),
    so identical pixels -> identical features and changed pixels -> different features."""
    T, _, H, W = clip.frames.shape
    Hm, Wm = clip.token_hw
    th, tw = H // Hm, W // Wm
    x = clip.frames.reshape(T, 3, Hm, th, Wm, tw).permute(0, 2, 4, 1, 3, 5).reshape(T, Hm, Wm, -1)
    x = x - 0.5
    outs = []
    for s in range(num_streams):
        w = torch.randn(x.shape[-1], dim, generator=_gen(_stable_hash("pix-feat", seed, s))) / math.sqrt(x.shape[-1])
        y = x @ w
        outs.append(y if s == 0 else torch.tanh(2.0 * y))
    return torch.stack(outs, dim=1)


def _as_streams(x: Tensor) -> Tensor:
    """``[T, H_m, W_m, D]`` -> ``[T, 1, H_m, W_m, D]``; ``[T, S, H_m, W_m, D]`` unchanged."""
    if x.dim() == 4:
        return x.unsqueeze(1)
    if x.dim() != 5:
        raise ValueError(f"expected [T, S, H_m, W_m, D] or [T, H_m, W_m, D], got {tuple(x.shape)}")
    return x


def _translate(x: Tensor, dy: int, dx: int) -> Tensor:
    """Shift the last-but-one two spatial dims ``[..., H, W, D]`` by ``(dy, dx)`` with zero fill
    (content at ``(y, x)`` moves to ``(y + dy, x + dx)``)."""
    if dy == 0 and dx == 0:
        return x
    H, W = x.shape[-3], x.shape[-2]
    out = torch.zeros_like(x)
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    if abs(dy) < H and abs(dx) < W:
        out[..., yd, xd, :] = x[..., ys, xs, :]
    return out


def memory_copy(target_streams: Tensor, obs_tok: Tensor, shifts_tokens: Tensor | None = None) -> Tensor:
    """Model-free memory propagation on the token grid.

    Args:
        target_streams: ``[T, S, H_m, W_m, D]`` (observed slots are copied verbatim).
        obs_tok: ``[T, H_m, W_m]`` bool observed tokens.
        shifts_tokens: optional ``[T, 2]`` ``(dx, dy)`` global motion ``t-1 -> t`` in tokens (rounded
            with a residual accumulator); ``None`` = identity (last-observation copy).

    Returns:
        ``[T, S, H_m, W_m, D]``: observed tokens = target; unobserved = (shifted) memory, zero
        before the first observation.
    """
    x = _as_streams(target_streams)
    T, S, Hm, Wm, D = x.shape
    mem = torch.zeros(S, Hm, Wm, D, dtype=x.dtype, device=x.device)
    have = torch.zeros(Hm, Wm, 1, dtype=torch.bool, device=x.device)
    out = torch.empty_like(x)
    acc = [0.0, 0.0]
    for t in range(T):
        if shifts_tokens is not None and t > 0:
            acc[0] += float(shifts_tokens[t, 0])
            acc[1] += float(shifts_tokens[t, 1])
            mx, my = int(round(acc[0])), int(round(acc[1]))
            acc[0] -= mx
            acc[1] -= my
            mem = _translate(mem, my, mx)
            have = _translate(have, my, mx)
        o = obs_tok[t].to(x.device).view(1, Hm, Wm, 1)
        mem = torch.where(o, x[t], mem)
        have = have | o[0]
        out[t] = torch.where(o, x[t], torch.where(have.unsqueeze(0), mem, torch.zeros_like(mem)))
    return out


def last_observation_copy(target_streams: Tensor, clip: SynthMemoryClip) -> Tensor:
    """Level-0 identity copy of the teacher at each token's last observation."""
    gh, gw = clip.grid_hw
    return memory_copy(target_streams, region_obs_to_token_mask(clip.obs_mask, gh, gw))


def global_shift_copy(target_streams: Tensor, clip: SynthMemoryClip) -> Tensor:
    """Level-1 copy: memory translated by the clip's ground-truth global (background) shift."""
    gh, gw = clip.grid_hw
    shifts = torch.tensor(clip.metadata["gt_shift_tokens"], dtype=torch.float32)
    return memory_copy(target_streams, region_obs_to_token_mask(clip.obs_mask, gh, gw), shifts)


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------


def _stats(cos: Tensor, nl2: Tensor, sel: Tensor) -> dict[str, Any]:
    n = int(sel.sum())
    if n == 0:
        return {"n_tokens": 0, "cos": None, "nl2": None, "cos_per_stream": None}
    c = cos[:, sel]  # [S, n]
    e = nl2[:, sel]
    return {"n_tokens": n, "cos": float(c.mean()), "nl2": float(e.mean()),
            "cos_per_stream": [float(v) for v in c.mean(1)]}


def evaluate_synth_memory_reconstruction(
    pred_streams: Tensor,
    target_streams: Tensor,
    clip: SynthMemoryClip,
    *,
    stale_ref_streams: Tensor | None = None,
) -> dict[str, Any]:
    """Per-category reconstruction quality + stale-persistence score of one clip.

    Args:
        pred_streams, target_streams: ``[T, S, H_m, W_m, D]`` (or ``[T, H_m, W_m, D]``).
        stale_ref_streams: the *old* target each changed token would persist (default:
            :func:`last_observation_copy` of ``target_streams``, i.e. the teacher at the token's
            last location observation).

    Returns:
        ``{"clip_id", "scenario", "categories": {name: stats}, "target_categories": {...},
        "persistent_gap_1/2/4/8", "changed", "moved", "post_cut", "stale_persistence"}`` where stats
        are ``{"n_tokens", "cos", "nl2", "cos_per_stream"}`` (``nl2 = ||pred - tgt|| / ||tgt||``),
        averaged over tokens and streams.  ``stale_persistence`` (lower is better): fraction of
        changed tokens (``CAT_PREV_CHANGED`` / ``CAT_POST_CUT`` with a previous location
        observation) where ``cos(pred, old) > cos(pred, new)`` on the concatenated streams.
    """
    pred = _as_streams(pred_streams).float()
    tgt = _as_streams(target_streams).float().to(pred.device)
    if pred.shape != tgt.shape:
        raise ValueError(f"pred {tuple(pred.shape)} != target {tuple(tgt.shape)}")
    T, S, Hm, Wm, D = tgt.shape
    if (T, Hm, Wm) != tuple(clip.category_grid.shape):
        raise ValueError(f"streams grid {(T, Hm, Wm)} != clip category grid {tuple(clip.category_grid.shape)}")
    gh, gw = clip.grid_hw
    cat = clip.category_grid.to(pred.device)
    valid_tok = region_obs_to_token_mask(clip.valid_mask.view(1, -1), gh, gw)[0].to(pred.device).expand(T, Hm, Wm)
    target_tok = region_obs_to_token_mask(clip.target_region_mask, gh, gw).to(pred.device) & valid_tok
    age = clip.metadata.get("staleness_age")
    age = age.to(pred.device) if isinstance(age, Tensor) else torch.full_like(cat, -1)

    p = pred.permute(1, 0, 2, 3, 4)  # [S, T, Hm, Wm, D]
    q = tgt.permute(1, 0, 2, 3, 4)
    cos = F.cosine_similarity(p, q, dim=-1, eps=1e-8)  # [S, T, Hm, Wm]
    nl2 = (p - q).norm(dim=-1) / (q.norm(dim=-1) + 1e-8)

    out: dict[str, Any] = {"clip_id": clip.clip_id, "scenario": clip.scenario, "categories": {},
                           "target_categories": {}}
    for code, name in CATEGORY_NAMES.items():
        sel = (cat == code) & valid_tok
        out["categories"][name] = _stats(cos, nl2, sel)
        out["target_categories"][name] = _stats(cos, nl2, sel & target_tok)
    unchanged_target = (cat == CAT_PREV_UNCHANGED) & target_tok
    for name, lo, hi in GAP_BUCKETS:
        out[name] = _stats(cos, nl2, unchanged_target & (age >= lo) & (age <= hi))
    out["changed"] = out["categories"]["prev_changed"]
    out["moved"] = out["categories"]["prev_moved"]
    out["post_cut"] = out["categories"]["post_cut"]

    loc_last = clip.metadata.get("loc_last_obs")
    has_prev = (loc_last.to(pred.device) >= 0) if isinstance(loc_last, Tensor) else torch.ones_like(valid_tok)
    changed = ((cat == CAT_PREV_CHANGED) | (cat == CAT_POST_CUT)) & valid_tok & has_prev
    old = _as_streams(stale_ref_streams).float().to(pred.device) if stale_ref_streams is not None else \
        last_observation_copy(tgt, clip)
    n_changed = int(changed.sum())
    if n_changed:
        pf = pred.permute(0, 2, 3, 1, 4).reshape(T, Hm, Wm, S * D)[changed]
        nf = tgt.permute(0, 2, 3, 1, 4).reshape(T, Hm, Wm, S * D)[changed]
        of = old.permute(0, 2, 3, 1, 4).reshape(T, Hm, Wm, S * D)[changed]
        c_old = F.cosine_similarity(pf, of, dim=-1, eps=1e-8)
        c_new = F.cosine_similarity(pf, nf, dim=-1, eps=1e-8)
        stale = (c_old > c_new + 1e-6).float()
        tsel = target_tok[changed]
        per_stream = []
        for s in range(S):
            co = F.cosine_similarity(pred[:, s][changed], old[:, s][changed], dim=-1, eps=1e-8)
            cn = F.cosine_similarity(pred[:, s][changed], tgt[:, s][changed], dim=-1, eps=1e-8)
            per_stream.append(float((co > cn + 1e-6).float().mean()))
        out["stale_persistence"] = {
            "n_tokens": n_changed, "rate": float(stale.mean()),
            "target_rate": float(stale[tsel].mean()) if bool(tsel.any()) else None,
            "n_target_tokens": int(tsel.sum()), "rate_per_stream": per_stream,
            "mean_cos_old": float(c_old.mean()), "mean_cos_new": float(c_new.mean()),
        }
    else:
        out["stale_persistence"] = {"n_tokens": 0, "rate": None, "target_rate": None, "n_target_tokens": 0,
                                    "rate_per_stream": None, "mean_cos_old": None, "mean_cos_new": None}
    return out


def describe_synth_memory_suite(clips: Sequence[SynthMemoryClip]) -> dict[str, Any]:
    """Per-scenario token counts per category (valid tokens) and observation budget."""
    out: dict[str, Any] = {}
    for c in clips:
        gh, gw = c.grid_hw
        T, Hm, Wm = c.category_grid.shape
        valid_tok = region_obs_to_token_mask(c.valid_mask.view(1, -1), gh, gw)[0].expand(T, Hm, Wm)
        target_tok = region_obs_to_token_mask(c.target_region_mask, gh, gw) & valid_tok
        row = out.setdefault(c.scenario, {"clips": 0, "obs_fraction": 0.0,
                                          "categories": {n: 0 for n in CATEGORY_NAMES.values()},
                                          "target_categories": {n: 0 for n in CATEGORY_NAMES.values()}})
        row["clips"] += 1
        row["obs_fraction"] += float(c.obs_mask[:, c.valid_mask].float().mean())
        for code, name in CATEGORY_NAMES.items():
            row["categories"][name] += int(((c.category_grid == code) & valid_tok).sum())
            row["target_categories"][name] += int(((c.category_grid == code) & target_tok).sum())
    for row in out.values():
        row["obs_fraction"] /= max(1, row["clips"])
    return out


def summarize_synth_memory_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Token-weighted means of :func:`evaluate_synth_memory_reconstruction` outputs per scenario
    and overall: ``{scope: {metric: {"n_tokens", "cos", "nl2"}, "stale_persistence": rate}}``."""
    keys = [*CATEGORY_NAMES.values()]
    extra = [name for name, _, _ in GAP_BUCKETS]

    def agg(rs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for k in keys + extra:
            items = [(r["categories"][k] if k in keys else r[k]) for r in rs]
            n = sum(i["n_tokens"] for i in items)
            row[k] = {"n_tokens": n,
                      "cos": (sum(i["cos"] * i["n_tokens"] for i in items if i["n_tokens"]) / n) if n else None,
                      "nl2": (sum(i["nl2"] * i["n_tokens"] for i in items if i["n_tokens"]) / n) if n else None}
        sp = [r["stale_persistence"] for r in rs if r["stale_persistence"]["n_tokens"]]
        n = sum(s["n_tokens"] for s in sp)
        row["stale_persistence"] = (sum(s["rate"] * s["n_tokens"] for s in sp) / n) if n else None
        return row

    out: dict[str, Any] = {"overall": agg(results)}
    for sc in SCENARIOS:
        rs = [r for r in results if r["scenario"] == sc]
        if rs:
            out[sc] = agg(rs)
    return out
