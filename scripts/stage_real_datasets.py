#!/usr/bin/env python
"""Stage MME-VideoOCR + MVBench for the P0/P1 real-video evaluation.

For every requested dataset:

1. Check free disk space (``shutil.disk_usage``) against ``--min-free-gb`` plus the size of
   the archives about to be downloaded.
2. Download the official annotations from the Hugging Face Hub
   (``DogNeverSleep/MME-VideoOCR_Dataset/dataset.json``, ``OpenGVLab/MVBench/json/*.json``).
3. Build the deterministic, video-disjoint dev/eval manifests *first*, so the exact list of
   needed video files is known before any archive is touched.
4. Download each needed archive (resumable ``hf_hub_download``), extract **only** the needed
   videos (path-sanitised streaming copy), and with ``--delete-zips`` delete the archive
   right after extraction to save SSD space.
5. Rebuild the manifests against the extracted files, drop questions whose video is missing,
   verify that a deterministic sample decodes, and write ``manifest_dev.jsonl``,
   ``manifest_eval.jsonl`` (per dataset and combined under ``--data-root``) plus
   ``staging_report.json``.

Layout::

    <data-root>/mme_videoocr/{dataset.json, Video.zip?, videos/<video_index>.mp4}
    <data-root>/mvbench/{json/<task>.json, video/<archive>.zip?, videos/<prefix>/<video>}

Example::

    python scripts/stage_real_datasets.py --data-root /home/ubuntu/data \\
        --datasets mme_videoocr,mvbench --min-free-gb 25 --delete-zips
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jepacodec.benchmarks.real_video import (  # noqa: E402
    MME_ANNOTATION_FILE,
    MME_REPO_ID,
    MME_VIDEO_ARCHIVE,
    MVBENCH_EVAL_TASKS,
    MVBENCH_REPO_ID,
    MVBENCH_TASK_SOURCES,
    VIDEO_EXTENSIONS,
    VideoQAExample,
    build_mme_videoocr_manifest,
    build_mvbench_manifest,
    check_split_disjoint,
    decode_video_frames,
    save_manifest,
)

GB = 1e9


# --------------------------------------------------------------------------------------
# Disk + Hub helpers
# --------------------------------------------------------------------------------------


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / GB


def hub_file_sizes(repo_id: str, paths: Sequence[str]) -> dict[str, int]:
    """Remote sizes in bytes (0 when unknown / offline)."""
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415

        infos = HfApi().get_paths_info(repo_id, list(paths), repo_type="dataset")
        return {i.path: int(getattr(i, "size", 0) or 0) for i in infos}
    except Exception as e:  # noqa: BLE001
        print(f"  [warn] could not query sizes for {repo_id}: {e}")
        return {p: 0 for p in paths}


def hub_download(repo_id: str, filename: str, local_dir: Path) -> Path:
    """Resumable dataset-file download into ``local_dir`` (keeps the repo-relative path)."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    local_dir.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id, filename, repo_type="dataset", local_dir=str(local_dir)))


# --------------------------------------------------------------------------------------
# Selective extraction
# --------------------------------------------------------------------------------------


def _norm(name: str) -> str:
    return str(PurePosixPath(name.replace("\\", "/"))).lstrip("/")


def _safe_dest(root: Path, rel: str) -> Path:
    """``root / rel`` refusing absolute paths and ``..`` escapes (zip-slip)."""
    rel_p = PurePosixPath(_norm(rel))
    if rel_p.is_absolute() or any(part in ("..", "") for part in rel_p.parts):
        raise ValueError(f"unsafe archive path {rel!r}")
    dest = (root / Path(*rel_p.parts)).resolve()
    if not str(dest).startswith(str(root.resolve())):
        raise ValueError(f"unsafe archive path {rel!r}")
    return dest


def match_members_by_suffix(names: Sequence[str], wanted_rel: Sequence[str]) -> dict[str, str]:
    """Map each wanted relative path to the archive member that equals it or ends with ``/<rel>``.

    Ties are broken by the shortest member name, then lexicographically (deterministic).
    """
    files = sorted((_norm(n) for n in names if not n.endswith("/")), key=lambda n: (len(n), n))
    out: dict[str, str] = {}
    for rel in wanted_rel:
        r = _norm(rel)
        for n in files:
            if n == r or n.endswith("/" + r):
                out[rel] = n
                break
    return out


def match_members_by_stem(names: Sequence[str], stems: Sequence[str]) -> dict[str, str]:
    """Map each wanted file stem (e.g. MME ``video_index``) to a video member with that stem."""
    by_stem: dict[str, str] = {}
    for n in sorted((_norm(n) for n in names if not n.endswith("/")), key=lambda n: (len(n), n)):
        p = PurePosixPath(n)
        if p.suffix.lower() in VIDEO_EXTENSIONS and not p.name.startswith("._"):
            by_stem.setdefault(p.stem, n)
    return {s: by_stem[s] for s in stems if s in by_stem}


def extract_members(zip_path: Path, mapping: dict[str, str], dest_root: Path,
                    dest_name: Callable[[str, str], str]) -> dict[str, Any]:
    """Stream-copy ``mapping`` (key -> member) to ``dest_root / dest_name(key, member)``.

    Already-extracted files of the right size are skipped (re-runs are cheap).
    """
    done = skipped = 0
    nbytes = 0
    with zipfile.ZipFile(zip_path) as zf:
        infos = {_norm(i.filename): i for i in zf.infolist()}
        for key, member in sorted(mapping.items()):
            info = infos[member]
            dest = _safe_dest(dest_root, dest_name(key, member))
            if dest.exists() and dest.stat().st_size == info.file_size:
                skipped += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with zf.open(info) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            os.replace(tmp, dest)
            done += 1
            nbytes += info.file_size
    return {"extracted": done, "already_present": skipped, "bytes": nbytes}


# --------------------------------------------------------------------------------------
# Per-dataset staging
# --------------------------------------------------------------------------------------


def _filter_existing(splits: dict[str, list[VideoQAExample]]) -> tuple[dict[str, list[VideoQAExample]], dict[str, int]]:
    missing: dict[str, int] = {}
    out: dict[str, list[VideoQAExample]] = {}
    for name, exs in splits.items():
        keep = [e for e in exs if Path(e.video_path).exists()]
        missing[name] = len(exs) - len(keep)
        out[name] = keep
    return out, missing


def _verify_decode(splits: dict[str, list[VideoQAExample]], n: int) -> dict[str, Any]:
    vids: list[VideoQAExample] = []
    seen: set[str] = set()
    for name in ("eval", "dev"):
        for e in splits.get(name, []):
            if e.video_id not in seen and len(vids) < n:
                seen.add(e.video_id)
                vids.append(e)
    ok, failures = 0, []
    for e in vids:
        try:
            frames, _ = decode_video_frames(e.video_path, num_frames=4, target_size=128)
            assert frames.shape == (4, 3, 128, 128)
            ok += 1
        except Exception as ex:  # noqa: BLE001
            failures.append({"video_id": e.video_id, "error": f"{type(ex).__name__}: {ex}"[:300]})
    return {"checked": len(vids), "ok": ok, "failures": failures}


def _ensure_space(label: str, root: Path, need_bytes: int, min_free_gb: float) -> None:
    have = free_gb(root)
    need = need_bytes / GB + min_free_gb
    print(f"  disk: {have:.1f} GB free at {root}, need {need:.1f} GB ({need_bytes / GB:.1f} GB {label} + {min_free_gb:g} GB reserve)")
    if have < need:
        raise SystemExit(f"[abort] not enough free disk for {label}: {have:.1f} GB < {need:.1f} GB")


def stage_mme(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    ds = root / "mme_videoocr"
    videos = ds / "videos"
    print(f"[mme_videoocr] -> {ds}")
    ann = ds / MME_ANNOTATION_FILE
    if not ann.exists():
        hub_download(MME_REPO_ID, MME_ANNOTATION_FILE, ds)
    splits = build_mme_videoocr_manifest(ann, videos)
    stems = sorted({e.metadata["video_stem"] for s in splits.values() for e in s})
    todo = [s for s in stems if not any((videos / f"{s}{x}").exists() for x in VIDEO_EXTENSIONS)]
    print(f"  manifest: dev={len(splits['dev'])} eval={len(splits['eval'])} questions, "
          f"{len(stems)} videos needed, {len(todo)} not yet extracted")
    report: dict[str, Any] = {"videos_needed": len(stems), "archive": MME_VIDEO_ARCHIVE}
    if todo and not args.skip_download:
        zip_path = ds / MME_VIDEO_ARCHIVE
        if not zip_path.exists():
            size = hub_file_sizes(MME_REPO_ID, [MME_VIDEO_ARCHIVE]).get(MME_VIDEO_ARCHIVE, 0)
            _ensure_space(MME_VIDEO_ARCHIVE, ds, 2 * size, args.min_free_gb)  # zip + worst-case extract
            t0 = time.time()
            zip_path = hub_download(MME_REPO_ID, MME_VIDEO_ARCHIVE, ds)
            report["download_s"] = round(time.time() - t0, 1)
        with zipfile.ZipFile(zip_path) as zf:
            mapping = match_members_by_stem(zf.namelist(), todo)
        report["unmatched_in_archive"] = sorted(set(todo) - set(mapping))[:50]
        report["extract"] = extract_members(
            zip_path, mapping, videos, lambda stem, member: f"{stem}{PurePosixPath(member).suffix.lower()}"
        )
        if args.delete_zips:
            zip_path.unlink(missing_ok=True)
            report["zip_deleted"] = True
    splits = build_mme_videoocr_manifest(ann, videos)  # re-resolve real extensions
    return _finish(ds, splits, report, args)


def stage_mvbench(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    ds = root / "mvbench"
    videos = ds / "videos"
    print(f"[mvbench] -> {ds}")
    tasks = MVBENCH_EVAL_TASKS
    for t in tasks:
        json_name = MVBENCH_TASK_SOURCES[t][0]
        if not (ds / "json" / json_name).exists():
            hub_download(MVBENCH_REPO_ID, f"json/{json_name}", ds)
    splits = build_mvbench_manifest(ds / "json", videos, eval_tasks=tasks)
    by_archive: dict[str, list[VideoQAExample]] = {}
    for e in splits["dev"] + splits["eval"]:
        by_archive.setdefault(e.metadata["archive"], []).append(e)
    report: dict[str, Any] = {"archives": {}}
    sizes = hub_file_sizes(MVBENCH_REPO_ID, [f"video/{a}" for a in sorted(by_archive)]) if not args.skip_download else {}
    for archive in sorted(by_archive):
        exs = by_archive[archive]
        prefix = exs[0].metadata["archive_prefix"]
        rels = sorted({e.metadata["video_rel"] for e in exs if not Path(e.video_path).exists()})
        rep: dict[str, Any] = {"videos_needed": len({e.video_id for e in exs}), "missing_before": len(rels)}
        print(f"  {archive}: {rep['videos_needed']} videos needed, {len(rels)} not yet extracted")
        if rels and not args.skip_download:
            zip_path = ds / "video" / archive
            if not zip_path.exists():
                size = sizes.get(f"video/{archive}", 0)
                _ensure_space(archive, ds, 2 * size, args.min_free_gb)
                t0 = time.time()
                zip_path = hub_download(MVBENCH_REPO_ID, f"video/{archive}", ds)
                rep["download_s"] = round(time.time() - t0, 1)
            with zipfile.ZipFile(zip_path) as zf:
                mapping = match_members_by_suffix(zf.namelist(), rels)
            rep["unmatched_in_archive"] = sorted(set(rels) - set(mapping))[:50]
            rep["extract"] = extract_members(zip_path, mapping, videos / prefix, lambda rel, member: rel)
            if args.delete_zips:
                zip_path.unlink(missing_ok=True)
                rep["zip_deleted"] = True
        report["archives"][archive] = rep
    return _finish(ds, splits, report, args)


def _finish(ds: Path, splits: dict[str, list[VideoQAExample]], report: dict[str, Any],
            args: argparse.Namespace) -> dict[str, Any]:
    full_counts = {k: len(v) for k, v in splits.items()}
    splits, missing = _filter_existing(splits)
    check_split_disjoint(splits)
    for name, exs in splits.items():
        save_manifest(exs, ds / f"manifest_{name}.jsonl")
    report.update({
        "questions_annotated": full_counts,
        "questions_staged": {k: len(v) for k, v in splits.items()},
        "videos_staged": {k: len({e.video_id for e in v}) for k, v in splits.items()},
        "dropped_missing_video": missing,
        "tasks": {k: sorted({e.task for e in v}) for k, v in splits.items()},
        "decode_check": _verify_decode(splits, args.verify_samples),
    })
    report["splits"] = splits  # popped before JSON serialisation
    print(f"  staged: {report['questions_staged']} questions, decode check "
          f"{report['decode_check']['ok']}/{report['decode_check']['checked']} ok")
    return report


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


STAGERS = {"mme_videoocr": stage_mme, "mvbench": stage_mvbench}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="/home/ubuntu/data")
    ap.add_argument("--datasets", default="mme_videoocr,mvbench")
    ap.add_argument("--min-free-gb", type=float, default=25.0, help="free space to keep after downloads")
    ap.add_argument("--delete-zips", action="store_true", help="delete each archive right after extraction")
    ap.add_argument("--skip-download", action="store_true",
                    help="never download archives; only (re)build manifests from what is on disk")
    ap.add_argument("--verify-samples", type=int, default=4, help="videos per dataset to decode as a check")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.data_root)
    names = [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = sorted(set(names) - set(STAGERS))
    if unknown:
        print(f"unknown datasets {unknown}; choose from {sorted(STAGERS)}")
        return 2
    print(f"Staging {names} under {root} ({free_gb(root):.1f} GB free)")
    if free_gb(root) < args.min_free_gb:
        print(f"[abort] less than --min-free-gb={args.min_free_gb:g} GB free")
        return 3
    reports: dict[str, Any] = {}
    combined: dict[str, list[VideoQAExample]] = {"dev": [], "eval": []}
    for name in names:
        rep = STAGERS[name](root, args)
        for split, exs in rep.pop("splits").items():
            combined[split].extend(exs)
        reports[name] = rep
    check_split_disjoint(combined)
    for split, exs in combined.items():
        save_manifest(exs, root / f"manifest_{split}.jsonl")
    out = {
        "data_root": str(root),
        "datasets": names,
        "free_gb_after": round(free_gb(root), 2),
        "combined_questions": {k: len(v) for k, v in combined.items()},
        "combined_videos": {k: len({e.video_id for e in v}) for k, v in combined.items()},
        "per_dataset": reports,
    }
    (root / "staging_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("combined_questions", "combined_videos", "free_gb_after")}))
    print(f"wrote {root / 'manifest_dev.jsonl'}, {root / 'manifest_eval.jsonl'}, {root / 'staging_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
