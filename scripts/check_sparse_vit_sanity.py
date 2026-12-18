#!/usr/bin/env python
"""Day-1 sparse foveal ViT sanity check.

Encodes a synthetic clip densely and with only a random subset of ``(t, r)`` regions kept
(keep ratios 1.0 / 0.5 / 0.25 / 0.21), then reports the cosine similarity between the
sparse and dense tokens of the kept regions (``evaluate_sparse_retention``). High retention
at 21-25% keep means the backbone tolerates sparse context, so routed foveation does not
corrupt the features it keeps.

Verdict: PASS if the merged-region cosine at the lowest keep ratio is >= ``--pass-threshold``
(0.90), WARN if >= ``--warn-threshold`` (0.80), FAIL otherwise. Keep 1.0 must reproduce the
dense pass (cosine ~1); anything else points at a packing / position bug.

Example::

    python scripts/check_sparse_vit_sanity.py --backbone stub --image-size 256 --device cpu
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

from jepacodec.benchmarks import SLICE_IDS, generate_slice  # noqa: E402
from jepacodec.config import FOVEAL_BACKBONES, FovealConfig, GridConfig  # noqa: E402
from jepacodec.foveal.sparse_vit import SparseFovealViT, evaluate_sparse_retention  # noqa: E402

KEEP_RATIOS = (1.0, 0.5, 0.25, 0.21)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="stub", choices=FOVEAL_BACKBONES)
    ap.add_argument("--model-id", default=None, help="override the HF model id")
    ap.add_argument("--image-size", type=int, default=256, help="native frame size fed to the foveal ViT")
    ap.add_argument("--patch-size", type=int, default=None,
                    help="default: 16 (stub: shrunk to region_px // 2 when regions are smaller than 32 px)")
    ap.add_argument("--grid", type=int, default=8, help="macro-region grid (grid x grid)")
    ap.add_argument("--num-frames", type=int, default=8)
    ap.add_argument("--slice", default="recurring_cuts", choices=SLICE_IDS, help="synthetic clip content")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cpu", "cuda"))
    layout = ap.add_mutually_exclusive_group()
    layout.add_argument("--per-frame-varlen", dest="per_frame_varlen", action="store_true", default=True,
                        help="per-frame block-diagonal attention (default)")
    layout.add_argument("--cross-frame", dest="per_frame_varlen", action="store_false",
                        help="joint attention across all kept tokens of the chunk (3D RoPE)")
    ap.add_argument("--attn-impl", default="mask", choices=("mask", "padded", "flash_varlen"))
    ap.add_argument("--embed-dim", type=int, default=192, help="stub width")
    ap.add_argument("--depth", type=int, default=4, help="stub depth")
    ap.add_argument("--num-heads", type=int, default=3, help="stub heads")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pass-threshold", type=float, default=0.90)
    ap.add_argument("--warn-threshold", type=float, default=0.80)
    ap.add_argument("--strict", action="store_true", help="exit 1 on FAIL")
    return ap.parse_args(argv)


def verdict(results: dict[float, dict[str, float]], pass_thr: float, warn_thr: float) -> tuple[str, list[str]]:
    notes: list[str] = []
    full = results.get(1.0)
    if full is not None and full["region_cos"] < 0.999:
        notes.append(f"keep=1.0 region cosine {full['region_cos']:.4f} < 0.999: sparse path does not reproduce dense")
        return "FAIL", notes
    lowest = min(results)
    cos = results[lowest]["region_cos"]
    if cos >= pass_thr:
        status = "PASS"
    elif cos >= warn_thr:
        status = "WARN"
    else:
        status = "FAIL"
    notes.append(f"region cosine at keep={lowest:.2f}: {cos:.4f} (PASS >= {pass_thr}, WARN >= {warn_thr})")
    return status, notes


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[sanity] CUDA requested but unavailable; falling back to CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    region_px = args.image_size // args.grid
    if args.patch_size is None:
        if args.backbone == "onevision_large":
            args.patch_size = 14
        elif args.backbone != "stub" or region_px >= 32:
            args.patch_size = 16
        else:
            args.patch_size = max(1, region_px // 2)
    if args.image_size % args.grid or region_px % (2 * args.patch_size):
        raise SystemExit(
            f"image size {args.image_size} / grid {args.grid} = {region_px}px regions must be a multiple of "
            f"2 x patch size ({2 * args.patch_size}) for the 2x2 merger"
        )
    grid = GridConfig(native_size=args.image_size, patch_size=args.patch_size, grid_h=args.grid, grid_w=args.grid,
                      chunk_frames=args.num_frames)
    if args.backbone == "stub":
        fcfg = FovealConfig(backbone="stub", embed_dim=args.embed_dim, depth=args.depth, num_heads=args.num_heads,
                            use_per_frame_varlen=args.per_frame_varlen)
    else:
        fcfg = FovealConfig(backbone=args.backbone, model_id=args.model_id, use_per_frame_varlen=args.per_frame_varlen)
    vit = SparseFovealViT(fcfg, grid, attn_impl=args.attn_impl).to(device).eval()

    clip = generate_slice(args.slice, seed=args.seed + 7, num_clips=1, num_frames=max(8, args.num_frames),
                          image_size=max(128, args.image_size), grid_h=args.grid, grid_w=args.grid)[0]
    frames = clip.frames[: args.num_frames].unsqueeze(0).to(device)

    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and args.backbone == "stub"
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        results = evaluate_sparse_retention(vit, frames, keep_ratios=KEEP_RATIOS, seed=args.seed)
    elapsed = time.perf_counter() - t0

    T, R = args.num_frames, args.grid * args.grid
    layout = "per-frame varlen" if args.per_frame_varlen else "cross-frame joint"
    print("Sparse foveal ViT retention check")
    print(f"backbone={args.backbone} | {args.image_size}px, {args.patch_size}px patches, {args.grid}x{args.grid} regions "
          f"({vit.patches_per_region} patches -> {vit.tokens_per_region} tokens/region) | T={T} ({T * R} regions) | "
          f"{layout} attention ({args.attn_impl}) | device={device}{' bf16' if use_amp else ''} | {elapsed:.2f}s")
    print()
    print("| keep ratio | K regions | region cos (mean) | region cos (min) | patch cos (mean) |")
    print("|---:|---:|---:|---:|---:|")
    for ratio in KEEP_RATIOS:
        r = results[float(ratio)]
        print(f"| {ratio:.2f} | {int(r['k'])} | {r['region_cos']:.4f} | {r['region_cos_min']:.4f} | {r['patch_cos']:.4f} |")
    status, notes = verdict(results, args.pass_threshold, args.warn_threshold)
    print()
    for n in notes:
        print(f"- {n}")
    if args.backbone == "stub":
        print("- stub backbone has random weights: this checks the sparse packing path, not pretrained robustness")
    print(f"VERDICT: {status}")
    return 1 if (args.strict and status == "FAIL") else 0


if __name__ == "__main__":
    raise SystemExit(main())
