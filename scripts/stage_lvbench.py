#!/usr/bin/env python
"""Stage ungated LVBench videos and stratified video-disjoint dev/confirm manifests.

Downloads:
* ``video_info.meta.jsonl`` from ``zai-org/LVBench`` (ungated HF dataset repo).
* Selected independent ``.zip`` video chunks (``video_chunks/videos_chunk_XXX.zip``, 1..14)
  from ``lmms-eval/LVBench`` (ungated HF dataset repo).

Supports ``--local-meta`` and ``--local-videos-dir`` for fully offline staging / unit tests.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any, Sequence

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jepacodec.benchmarks.real_video import LETTERS, VIDEO_EXTENSIONS  # noqa: E402
from jepacodec.sensors.targeted_decode import probe_video_meta  # noqa: E402

LVBENCH_META_REPO_ID = "zai-org/LVBench"
LVBENCH_META_FILE = "video_info.meta.jsonl"
LVBENCH_VIDEO_REPO_ID = "lmms-eval/LVBench"
LVBENCH_CHUNK_TEMPLATE = "video_chunks/videos_chunk_{chunk:03d}.zip"
GB = 1e9

_TS_RE = re.compile(r"^\s*(\d+):([0-5]?\d)(?::([0-5]?\d))?\s*$")
_CHOICE_SPLIT_RE = re.compile(r"(?:^|\n)\s*\(([A-D])\)\s*")
_LETTER_ANS_RE = re.compile(r"^\(?([A-D])\)?[\.\):,]?$")


def _load_stager() -> ModuleType:
    name = "_stage_real_datasets_for_lvbench"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _HERE / "stage_real_datasets.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


_srd = _load_stager()
free_gb = _srd.free_gb
hub_download = _srd.hub_download
hub_file_sizes = _srd.hub_file_sizes


# --------------------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------------------


def _parse_single_timestamp(raw: str) -> float | None:
    m = _TS_RE.match(raw)
    if not m:
        return None
    if m.group(3) is not None:
        h, mn, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if mn >= 60:
            return None
        return float(h * 3600 + mn * 60 + s)
    mn, s = int(m.group(1)), int(m.group(2))
    return float(mn * 60 + s)


def parse_time_reference(raw: Any) -> tuple[float, float] | None:
    """Parse ``MM:SS-MM:SS`` or ``HH:MM:SS-HH:MM:SS`` into ``(start_sec, end_sec)``.

    Returns ``None`` for missing values, strings containing ``None``, malformed tokens,
    or ranges where ``end_sec < start_sec``.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or "none" in s.lower():
        return None
    # Normalize en-dash / em-dash to ASCII hyphen
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    # Split on hyphen between two timestamp segments
    parts = [p.strip() for p in s.split("-")]
    if len(parts) != 2:
        return None
    start = _parse_single_timestamp(parts[0])
    end = _parse_single_timestamp(parts[1])
    if start is None or end is None or end < start:
        return None
    return float(start), float(end)


def parse_question_and_choices(raw_question: Any) -> tuple[str, list[str]] | None:
    """Split ``'<question>\\n(A) ...\\n(B) ...\\n(C) ...\\n(D) ...'`` into ``(question, [cA, cB, cC, cD])``."""
    if raw_question is None:
        return None
    text = str(raw_question).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return None

    matches = list(_CHOICE_SPLIT_RE.finditer(text))
    if len(matches) < 4:
        return None
    # Keep the trailing 4 ordered (A), (B), (C), (D) markers (handles rare '(A)' mentions inside question text).
    chosen_matches: list[re.Match[str]] | None = None
    for i in range(len(matches) - 3):
        labels = [m.group(1) for m in matches[i : i + 4]]
        if labels == ["A", "B", "C", "D"]:
            chosen_matches = matches[i : i + 4]
    if chosen_matches is None:
        return None

    q_text = text[: chosen_matches[0].start()].strip()
    if not q_text:
        return None
    choices: list[str] = []
    for i in range(4):
        c_start = chosen_matches[i].end()
        c_end = chosen_matches[i + 1].start() if i < 3 else len(text)
        choice = text[c_start:c_end].strip()
        if not choice:
            return None
        choices.append(choice)
    return q_text, choices


def parse_answer_letter(raw_answer: Any) -> int | None:
    """Map answer letter ``A``..``D`` to ``0``..``3``."""
    if raw_answer is None:
        return None
    s = str(raw_answer).strip().upper()
    m = _LETTER_ANS_RE.match(s)
    if not m:
        return None
    return ord(m.group(1)) - ord("A")


def parse_chunks_arg(raw: str) -> list[int]:
    """Parse comma-separated chunk numbers in ``[1, 14]``."""
    chunks: list[int] = []
    for tok in str(raw).split(","):
        tok = tok.strip()
        if not tok:
            continue
        c = int(tok)
        if not (1 <= c <= 14):
            raise ValueError(f"LVBench chunk number must be in 1..14, got {c}")
        if c not in chunks:
            chunks.append(c)
    return chunks


# --------------------------------------------------------------------------------------
# Archive extraction
# --------------------------------------------------------------------------------------


def _safe_flat_dest(dest_dir: Path, filename: str) -> Path:
    root = dest_dir.resolve()
    dest = (root / filename).resolve()
    if dest.parent != root:
        raise ValueError(f"unsafe extraction path {dest!r} outside {root!r}")
    return dest


def extract_lvbench_zip(
    zip_path: Path,
    videos_dir: Path,
    wanted_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Extract video files from an LVBench chunk zip into flat ``videos_dir``."""
    videos_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    skipped_existing = 0
    skipped_unwanted = 0
    nbytes = 0

    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            posix = PurePosixPath(info.filename.replace("\\", "/"))
            base = posix.name
            if not base or base.startswith("._") or posix.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            if wanted_keys is not None and posix.stem not in wanted_keys:
                skipped_unwanted += 1
                continue
            dest = _safe_flat_dest(videos_dir, f"{posix.stem}{posix.suffix.lower()}")
            if dest.exists() and dest.stat().st_size == info.file_size:
                skipped_existing += 1
                continue
            tmp = dest.with_name(f"{dest.name}.part")
            try:
                with zf.open(info) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                os.replace(tmp, dest)
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
            extracted += 1
            nbytes += int(info.file_size)

    return {
        "extracted": extracted,
        "skipped_existing": skipped_existing,
        "skipped_unwanted": skipped_unwanted,
        "bytes": nbytes,
    }


def _find_local_videos(videos_dir: Path) -> dict[str, Path]:
    """Map video stem -> path across ``videos_dir`` (flat or nested)."""
    found: dict[str, Path] = {}
    if not videos_dir.exists():
        return found
    for p in sorted(videos_dir.rglob("*")):
        if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in VIDEO_EXTENSIONS:
            found.setdefault(p.stem, p)
    return found


# --------------------------------------------------------------------------------------
# Record building & stratified video-disjoint split
# --------------------------------------------------------------------------------------


def load_lvbench_meta_entries(meta_path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with meta_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def stratified_video_split(
    video_to_category: dict[str, str],
    *,
    dev_video_frac: float = 0.5,
    seed: int = 42,
) -> tuple[set[str], set[str]]:
    """Deterministic video-disjoint stratified split by category."""
    by_cat: dict[str, list[str]] = defaultdict(list)
    for vid, cat in sorted(video_to_category.items()):
        by_cat[str(cat)].append(str(vid))

    rng = random.Random(int(seed))
    dev_vids: set[str] = set()
    confirm_vids: set[str] = set()

    for cat in sorted(by_cat):
        vids = sorted(by_cat[cat])
        rng.shuffle(vids)
        n = len(vids)
        if dev_video_frac <= 0.0:
            n_dev = 0
        elif dev_video_frac >= 1.0:
            n_dev = n
        elif n == 1:
            n_dev = 1 if dev_video_frac >= 0.5 else 0
        else:
            n_dev = max(1, min(n - 1, round(n * dev_video_frac)))
        dev_vids.update(vids[:n_dev])
        confirm_vids.update(vids[n_dev:])

    assert not (dev_vids & confirm_vids), f"video overlap between dev and confirm: {dev_vids & confirm_vids}"
    return dev_vids, confirm_vids


def build_lvbench_records(
    meta_entries: Sequence[dict[str, Any]],
    video_map: dict[str, Path],
    *,
    probe_fn: Any = probe_video_meta,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    """Parse LVBench meta entries for present videos into RealVideoExample-compatible dicts."""
    records: list[dict[str, Any]] = []
    video_to_cat: dict[str, str] = {}
    probe_cache: dict[str, dict[str, Any] | None] = {}
    probe_errors: list[dict[str, str]] = []

    skipped_missing_video = 0
    skipped_probe_error = 0
    skipped_bad_time_ref = 0
    skipped_bad_qa = 0

    for entry in meta_entries:
        key = str(entry.get("key") or entry.get("video_id") or "").strip()
        if not key:
            skipped_bad_qa += len(entry.get("qa") or [])
            continue
        video_path = video_map.get(key)
        if video_path is None:
            skipped_missing_video += 1
            continue

        if key not in probe_cache:
            try:
                probe_cache[key] = probe_fn(video_path)
            except Exception as exc:  # noqa: BLE001
                probe_cache[key] = None
                probe_errors.append({"video_id": key, "error": f"{type(exc).__name__}: {exc}"[:300]})
        meta = probe_cache[key]
        if meta is None:
            skipped_probe_error += 1
            continue

        duration_sec = float(meta["duration_sec"])
        orig_h = int(meta["height"])
        orig_w = int(meta["width"])
        codec = str(meta.get("codec", "unknown"))
        file_bytes = int(meta.get("file_bytes", 0))
        category = str(entry.get("type") or entry.get("category") or "unknown").strip()

        qa_list = entry.get("qa") or []
        kept_for_video = 0
        for q_idx, qa in enumerate(qa_list):
            if not isinstance(qa, dict):
                skipped_bad_qa += 1
                continue
            raw_tref = qa.get("time_reference")
            parsed_tref = parse_time_reference(raw_tref)
            if parsed_tref is None:
                skipped_bad_time_ref += 1
                continue

            parsed_q = parse_question_and_choices(qa.get("question"))
            ans_idx = parse_answer_letter(qa.get("answer"))
            if parsed_q is None or ans_idx is None:
                skipped_bad_qa += 1
                continue
            question, choices = parsed_q

            ref_start, ref_end = parsed_tref
            if duration_sec > 0.0:
                ref_start = min(duration_sec, max(0.0, ref_start))
                ref_end = min(duration_sec, max(ref_start, ref_end))
            else:
                ref_start = max(0.0, ref_start)
                ref_end = max(ref_start, ref_end)
            ref_duration = ref_end - ref_start
            ref_frac = ref_duration / max(duration_sec, 1e-6)
            short_ref = bool((ref_duration <= 60.0) or (ref_frac <= 0.05))

            raw_qtypes = qa.get("question_type")
            if raw_qtypes is None:
                raw_qtypes = qa.get("question_types")
            if isinstance(raw_qtypes, str):
                qtypes = [raw_qtypes.strip()] if raw_qtypes.strip() else []
            elif isinstance(raw_qtypes, list):
                qtypes = [str(qt).strip() for qt in raw_qtypes if str(qt).strip()]
            else:
                qtypes = []
            primary_qtype = qtypes[0] if qtypes else "unknown"

            uid = qa.get("uid", q_idx)
            example_id = f"lvbench_{key}_{uid}"
            records.append(
                {
                    "example_id": example_id,
                    "dataset": "lvbench",
                    "video_id": key,
                    "video_path": str(video_path),
                    "question": question,
                    "choices": choices,
                    "answer_idx": int(ans_idx),
                    "answer_letter": LETTERS[int(ans_idx)],
                    "direct": False,
                    "eval_method": "multiple_choice",
                    "task": primary_qtype,
                    "metadata": {
                        "category": category,
                        "question_types": qtypes,
                        "uid": uid,
                        "time_reference": str(raw_tref).strip(),
                        "ref_start_sec": float(ref_start),
                        "ref_end_sec": float(ref_end),
                        "ref_duration_sec": float(ref_duration),
                        "duration_sec": float(duration_sec),
                        "ref_frac": float(ref_frac),
                        "short_ref": short_ref,
                        "orig_h": orig_h,
                        "orig_w": orig_w,
                        "codec": codec,
                        "file_bytes": file_bytes,
                    },
                }
            )
            kept_for_video += 1

        if kept_for_video > 0:
            video_to_cat[key] = category

    records.sort(key=lambda r: (str(r["video_id"]), str(r["example_id"])))
    stats = {
        "skipped_missing_video": skipped_missing_video,
        "skipped_probe_error": skipped_probe_error,
        "skipped_bad_time_ref": skipped_bad_time_ref,
        "skipped_bad_qa": skipped_bad_qa,
        "probe_errors": probe_errors,
    }
    return records, video_to_cat, stats


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=str, required=True)
    ap.add_argument("--chunks", type=str, default="8,13", help="Comma-separated chunk numbers (1..14)")
    ap.add_argument("--delete-zips", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    ap.add_argument("--dev-video-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--local-meta", type=str, default=None, help="Offline path to video_info.meta.jsonl")
    ap.add_argument("--local-videos-dir", type=str, default=None, help="Offline directory containing .mp4 files")
    ap.add_argument("--skip-download", action="store_true", help="Only parse local metadata & videos on disk")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    data_root = Path(args.data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    if args.local_meta:
        meta_path = Path(args.local_meta)
        if not meta_path.exists():
            raise FileNotFoundError(f"local metadata file not found: {meta_path}")
    else:
        meta_path = data_root / LVBENCH_META_FILE
        if not meta_path.exists() and not args.skip_download:
            print(f"Downloading {LVBENCH_META_REPO_ID}/{LVBENCH_META_FILE}...", flush=True)
            meta_path = hub_download(LVBENCH_META_REPO_ID, LVBENCH_META_FILE, data_root)
        if not meta_path.exists():
            raise FileNotFoundError(f"metadata file not found: {meta_path}")

    meta_entries = load_lvbench_meta_entries(meta_path)
    wanted_keys = {
        str(e.get("key") or e.get("video_id") or "").strip()
        for e in meta_entries
        if str(e.get("key") or e.get("video_id") or "").strip()
    }
    print(f"Loaded {len(meta_entries)} LVBench video metadata entries from {meta_path}", flush=True)

    extract_reports: dict[str, Any] = {}
    if args.local_videos_dir:
        videos_dir = Path(args.local_videos_dir)
    else:
        videos_dir = data_root / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True)
        if not args.skip_download:
            chunks = parse_chunks_arg(args.chunks)
            chunk_files = [LVBENCH_CHUNK_TEMPLATE.format(chunk=c) for c in chunks]
            sizes = hub_file_sizes(LVBENCH_VIDEO_REPO_ID, chunk_files)
            for c, rel in zip(chunks, chunk_files):
                est_bytes = sizes.get(rel, 0)
                est_gb = est_bytes / GB
                avail_gb = free_gb(data_root)
                # Keep min_free_gb reserve plus worst-case zip + extracted video footprint
                need_gb = float(args.min_free_gb) + (2.0 * est_gb if est_gb > 0 else 0.0)
                if avail_gb < need_gb:
                    raise SystemExit(
                        f"insufficient disk space in {data_root}: {avail_gb:.1f} GB free, "
                        f"need >= {need_gb:.1f} GB (min_free_gb={args.min_free_gb:.1f}, est_chunk={est_gb:.1f})"
                    )
                print(f"Downloading {LVBENCH_VIDEO_REPO_ID}/{rel} (free={avail_gb:.1f} GB)...", flush=True)
                zip_path = hub_download(LVBENCH_VIDEO_REPO_ID, rel, data_root)
                print(f"Extracting {zip_path.name} into {videos_dir}...", flush=True)
                rep = extract_lvbench_zip(zip_path, videos_dir, wanted_keys=wanted_keys)
                extract_reports[rel] = rep
                print(
                    f"  extracted={rep['extracted']} skipped_existing={rep['skipped_existing']} "
                    f"skipped_unwanted={rep['skipped_unwanted']} ({rep['bytes'] / GB:.2f} GB)",
                    flush=True,
                )
                if args.delete_zips and zip_path.exists():
                    zip_path.unlink()
                    rep["zip_deleted"] = True
                    print(f"  deleted {zip_path.name}", flush=True)

    video_map = _find_local_videos(videos_dir)
    print(f"Found {len(video_map)} local video files under {videos_dir}", flush=True)

    records, video_to_cat, build_stats = build_lvbench_records(meta_entries, video_map)
    dev_vids, confirm_vids = stratified_video_split(
        video_to_cat, dev_video_frac=float(args.dev_video_frac), seed=int(args.seed)
    )
    assert not (dev_vids & confirm_vids)

    dev_recs: list[dict[str, Any]] = []
    confirm_recs: list[dict[str, Any]] = []
    all_recs: list[dict[str, Any]] = []
    for r in records:
        vid = str(r["video_id"])
        split = "dev" if vid in dev_vids else "confirm"
        r_out = {**r, "split": split}
        all_recs.append(r_out)
        if split == "dev":
            dev_recs.append(r_out)
        else:
            confirm_recs.append(r_out)

    assert not ({r["video_id"] for r in dev_recs} & {r["video_id"] for r in confirm_recs})

    all_path = data_root / "manifest_lvbench_all.jsonl"
    dev_path = data_root / "manifest_lvbench_dev.jsonl"
    confirm_path = data_root / "manifest_lvbench_confirm.jsonl"
    report_path = data_root / "lvbench_staging_report.json"

    _write_jsonl(all_path, all_recs)
    _write_jsonl(dev_path, dev_recs)
    _write_jsonl(confirm_path, confirm_recs)

    cat_counts_all = Counter(r["metadata"]["category"] for r in all_recs)
    cat_counts_dev = Counter(r["metadata"]["category"] for r in dev_recs)
    cat_counts_confirm = Counter(r["metadata"]["category"] for r in confirm_recs)
    task_counts_all = Counter(r["task"] for r in all_recs)
    short_ref_count = sum(1 for r in all_recs if bool(r["metadata"]["short_ref"]))

    report: dict[str, Any] = {
        "data_root": str(data_root),
        "meta_source": str(meta_path),
        "videos_dir": str(videos_dir),
        "chunks": None if args.local_videos_dir else parse_chunks_arg(args.chunks),
        "seed": int(args.seed),
        "dev_video_frac": float(args.dev_video_frac),
        "free_gb_after": round(free_gb(data_root), 2),
        "n_meta_videos": len(meta_entries),
        "n_local_videos": len(video_map),
        "n_staged_videos": len(video_to_cat),
        "n_dev_videos": len(dev_vids),
        "n_confirm_videos": len(confirm_vids),
        "n_questions_all": len(all_recs),
        "n_questions_dev": len(dev_recs),
        "n_questions_confirm": len(confirm_recs),
        "n_short_ref": short_ref_count,
        "short_ref_frac": (short_ref_count / len(all_recs)) if all_recs else 0.0,
        "video_id_overlap": 0,
        "categories_all": dict(sorted(cat_counts_all.items())),
        "categories_dev": dict(sorted(cat_counts_dev.items())),
        "categories_confirm": dict(sorted(cat_counts_confirm.items())),
        "tasks_all": dict(sorted(task_counts_all.items())),
        "extract": extract_reports,
        **build_stats,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Staged LVBench: all={len(all_recs)} Q ({len(video_to_cat)} V), "
        f"dev={len(dev_recs)} Q ({len(dev_vids)} V), "
        f"confirm={len(confirm_recs)} Q ({len(confirm_vids)} V), "
        f"short_ref={short_ref_count}, "
        f"skipped_bad_time_ref={build_stats['skipped_bad_time_ref']}, "
        f"skipped_bad_qa={build_stats['skipped_bad_qa']}",
        flush=True,
    )
    print(f"Wrote {dev_path}, {confirm_path}, {all_path}, {report_path}", flush=True)


if __name__ == "__main__":
    main()
