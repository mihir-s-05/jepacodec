#!/usr/bin/env python
"""Split a JSONL manifest into strictly video-disjoint stratified train and eval JSONLs."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _extract_stratify_value(row: dict[str, Any], key: str) -> str:
    meta = row.get("metadata")
    if isinstance(meta, dict) and key in meta and meta.get(key) is not None:
        return str(meta[key])
    val = row.get(key)
    if val is not None:
        return str(val)
    return "unknown"


def _modal_bucket(values: Sequence[str]) -> str:
    """Return the modal bucket value, breaking ties by first occurrence."""
    counts = Counter(values)
    best_val = values[0]
    best_count = counts[best_val]
    for v in values:
        c = counts[v]
        if c > best_count:
            best_val = v
            best_count = c
    return best_val


def split_rows_by_video(
    rows: Sequence[dict[str, Any]],
    *,
    eval_frac: float = 0.30,
    stratify_key: str = "duration_group",
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Split manifest rows into strictly video-disjoint, stratified train and eval lists.

    Returns ``(train_rows, eval_rows, bucket_stats)``.
    """
    if not 0.0 < float(eval_frac) < 1.0:
        raise ValueError(f"eval_frac must be in (0, 1), got {eval_frac}")

    rows_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if "video_id" not in row or row["video_id"] is None:
            raise ValueError(f"manifest row missing video_id: {row!r}")
        rows_by_video[str(row["video_id"])].append(row)

    video_bucket: dict[str, str] = {}
    buckets: dict[str, list[str]] = defaultdict(list)
    for vid in sorted(rows_by_video):
        vals = [_extract_stratify_value(r, stratify_key) for r in rows_by_video[vid]]
        bucket = _modal_bucket(vals)
        video_bucket[vid] = bucket
        buckets[bucket].append(vid)

    rng = random.Random(int(seed))
    train_bucket_vids: dict[str, list[str]] = {}
    eval_bucket_vids: dict[str, list[str]] = {}

    for bucket in sorted(buckets):
        vids = list(buckets[bucket])
        rng.shuffle(vids)
        n_b = len(vids)
        if n_b == 1:
            n_eval_b = 0
        else:
            n_eval_b = round(n_b * float(eval_frac))
            n_eval_b = max(1, min(n_b - 1, n_eval_b))
        eval_bucket_vids[bucket] = vids[:n_eval_b]
        train_bucket_vids[bucket] = vids[n_eval_b:]

    total_vids = len(rows_by_video)
    if total_vids >= 2:
        n_eval_tot = sum(len(v) for v in eval_bucket_vids.values())
        n_train_tot = sum(len(v) for v in train_bucket_vids.values())
        if n_eval_tot == 0:
            largest = max(sorted(train_bucket_vids), key=lambda b: len(train_bucket_vids[b]))
            eval_bucket_vids[largest].append(train_bucket_vids[largest].pop())
        elif n_train_tot == 0:
            largest = max(sorted(eval_bucket_vids), key=lambda b: len(eval_bucket_vids[b]))
            train_bucket_vids[largest].append(eval_bucket_vids[largest].pop())

    train_vids = {v for vids in train_bucket_vids.values() for v in vids}
    eval_vids = {v for vids in eval_bucket_vids.values() for v in vids}
    assert not (train_vids & eval_vids), f"video_id leak between train and eval: {train_vids & eval_vids}"

    train_rows = [r for r in rows if str(r["video_id"]) in train_vids]
    eval_rows = [r for r in rows if str(r["video_id"]) in eval_vids]

    stats: dict[str, dict[str, int]] = {}
    for bucket in sorted(buckets):
        tr_vs = set(train_bucket_vids[bucket])
        ev_vs = set(eval_bucket_vids[bucket])
        stats[bucket] = {
            "train_videos": len(tr_vs),
            "eval_videos": len(ev_vs),
            "train_items": sum(len(rows_by_video[v]) for v in tr_vs),
            "eval_items": sum(len(rows_by_video[v]) for v in ev_vs),
        }
    return train_rows, eval_rows, stats


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=str, required=True, help="Input JSONL manifest path")
    ap.add_argument("--train-out", type=str, required=True, help="Output train JSONL path")
    ap.add_argument("--eval-out", type=str, required=True, help="Output eval JSONL path")
    ap.add_argument("--eval-frac", type=float, default=0.30, help="Target fraction of videos per bucket for eval")
    ap.add_argument("--stratify-key", type=str, default="duration_group", help="Metadata/row key to stratify by")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    in_path = Path(args.input)
    train_out = Path(args.train_out)
    eval_out = Path(args.eval_out)

    rows = _read_jsonl(in_path)
    train_rows, eval_rows, stats = split_rows_by_video(
        rows,
        eval_frac=float(args.eval_frac),
        stratify_key=str(args.stratify_key),
        seed=int(args.seed),
    )

    train_vids = {str(r["video_id"]) for r in train_rows}
    eval_vids = {str(r["video_id"]) for r in eval_rows}
    assert not (train_vids & eval_vids), "video_id overlap detected between train and eval"

    _write_jsonl(train_out, train_rows)
    _write_jsonl(eval_out, eval_rows)

    print(
        f"Split {len(rows)} items ({len(train_vids | eval_vids)} unique videos) by {args.stratify_key} "
        f"(eval_frac={args.eval_frac}, seed={args.seed}):",
        flush=True,
    )
    print(f"  train: {len(train_rows)} items, {len(train_vids)} videos -> {train_out}", flush=True)
    print(f"  eval:  {len(eval_rows)} items, {len(eval_vids)} videos -> {eval_out}", flush=True)
    for bucket, st in stats.items():
        print(
            f"  bucket={bucket}: train={st['train_items']} items/{st['train_videos']} vids | "
            f"eval={st['eval_items']} items/{st['eval_videos']} vids",
            flush=True,
        )


if __name__ == "__main__":
    main()
