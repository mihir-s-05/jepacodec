#!/usr/bin/env python
"""Stage the fresh, untouched P1.5 Sprint E held-out sets.

Three manifests are written under ``--data-root``:

``manifest_holdout_mme_mcq.jsonl``
    MME-VideoOCR multiple-choice questions from every MCQ task that is **not** one of the
    preregistered dev / eval tasks (``MME_DEV_TASKS`` / ``MME_EVAL_TASKS``), i.e. whatever MCQ
    tasks remain (complex reasoning, multi-hop needle, subtitle, scrolling text, tables, math
    formulas, adversarial, named entities, AIGC, ...).
``manifest_holdout_mme_direct.jsonl``
    MME-VideoOCR open-ended direct-recognition items (``eval_method == "containment_match"``;
    location / attribute / handwriting recognition by default, ``--direct-tasks`` overrides),
    one JSON object per line with ``example_id, dataset, task, video_id, video_path, question,
    answer_text, eval_method="containment_match"``.
``manifest_holdout_mvbench_dyn.jsonl``
    MVBench dynamics tasks ``object_shuffle`` and ``action_count`` (200 Q each), videos
    selectively extracted from ``video/perception.zip``.

Every MME item must have ``duration <= --max-duration`` (60 s) and its video must be strictly
disjoint from the existing dev / eval manifests (``--prior-manifests``, default
``<data-root>/manifest_dev.jsonl,<data-root>/manifest_eval.jsonl``) *and* from the videos the
preregistered task split would select, so the held-out set is never contaminated even when the
prior manifests were filtered. Video IDs are compared canonically (a trailing video extension is
ignored: ``mme_videoocr:abc.mp4 == mme_videoocr:abc``). Videos shared by the MME MCQ and direct
holdout sets are reported (``mme_mcq_direct_shared_video_count`` / ``mme_mcq_direct_shared_videos``
in the staging report) and kept unless ``--disjoint-direct-from-mcq`` drops them from the direct set.

Archives are downloaded with a free-space guard (``--min-free-gb``), only the needed videos are
extracted (path-sanitised streaming copy, reusing :mod:`stage_real_datasets`), and
``--delete-zips`` removes each archive right after extraction. ``--skip-download`` never touches
the network for archives: manifests are (re)built from the annotation files on disk.

Example::

    python scripts/stage_p15_holdout.py --data-root /home/ubuntu/data --min-free-gb 25 --delete-zips
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any, Iterable, Sequence

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jepacodec.benchmarks.real_video import (  # noqa: E402
    LETTERS,
    MME_ANNOTATION_FILE,
    MME_DEV_TASKS,
    MME_EVAL_TASKS,
    MME_REPO_ID,
    MME_VIDEO_ARCHIVE,
    MVBENCH_REPO_ID,
    VIDEO_EXTENSIONS,
    VideoQAExample,
    build_mme_videoocr_manifest,
    save_manifest,
)


def _load_stager() -> ModuleType:
    """Import the sibling ``stage_real_datasets.py`` (scripts/ is not a package)."""
    name = "_stage_real_datasets_for_holdout"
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
match_members_by_stem = _srd.match_members_by_stem
match_members_by_suffix = _srd.match_members_by_suffix
extract_members = _srd.extract_members
ensure_space = _srd._ensure_space

MCQ_OUT = "manifest_holdout_mme_mcq.jsonl"
DIRECT_OUT = "manifest_holdout_mme_direct.jsonl"
MVBENCH_OUT = "manifest_holdout_mvbench_dyn.jsonl"
REPORT_OUT = "holdout_staging_report.json"
DIRECT_TASK_PATTERN = r"(location|attribute|handwrit)"
# task -> (annotation json, archive in ``video/``, extraction prefix of the official evaluation code)
MVBENCH_DYN_SOURCES: dict[str, tuple[str, str, str]] = {
    "object_shuffle": ("object_shuffle.json", "perception.zip", "perception/videos"),
    "action_count": ("action_count.json", "perception.zip", "perception/videos"),
}


# --------------------------------------------------------------------------------------
# Prior (dev / eval) videos
# --------------------------------------------------------------------------------------


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def canonical_video_id(video_id: Any) -> str:
    """Video ID without a trailing video-file extension (``mme_videoocr:abc.mp4`` ->
    ``mme_videoocr:abc``), so IDs written with and without the extension compare equal."""
    vid = str(video_id).strip()
    low = vid.lower()
    for ext in VIDEO_EXTENSIONS:
        if low.endswith(ext.lower()) and len(vid) > len(ext):
            return vid[: -len(ext)]
    return vid


def prior_video_ids(manifests: Iterable[str | Path]) -> tuple[set[str], dict[str, int]]:
    """Canonical (:func:`canonical_video_id`) video IDs of every existing manifest on disk
    (missing files are reported with count ``-1``)."""
    ids: set[str] = set()
    counts: dict[str, int] = {}
    for m in manifests:
        p = Path(m)
        if not p.exists():
            counts[str(p)] = -1
            continue
        rows = read_jsonl(p)
        ids |= {canonical_video_id(r["video_id"]) for r in rows}
        counts[str(p)] = len(rows)
    return ids, counts


# --------------------------------------------------------------------------------------
# MME-VideoOCR
# --------------------------------------------------------------------------------------


def _records(annotation: str | Path | list[dict[str, Any]]) -> list[dict[str, Any]]:
    recs = annotation if isinstance(annotation, list) else json.loads(Path(annotation).read_text(encoding="utf-8"))
    if isinstance(recs, dict):
        recs = recs.get("data") or recs.get("annotations") or list(recs.values())
    return list(recs)


def _duration(rec: dict[str, Any]) -> float | None:
    d = rec.get("duration")
    if d is None:
        return None
    try:
        return float(str(d).strip().rstrip("s"))
    except ValueError:
        m = re.fullmatch(r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", str(d).strip())  # [hh:]mm:ss
        if not m:
            return None
        return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _stem(rec: dict[str, Any]) -> tuple[str, str]:
    vidx = str(rec.get("video_index", rec.get("video", ""))).strip()
    stem = Path(vidx).stem if Path(vidx).suffix.lower() in VIDEO_EXTENSIONS else vidx
    return vidx, stem


def _find_video(root: Path, stem: str) -> Path:
    for ext in VIDEO_EXTENSIONS:
        p = root / f"{stem}{ext}"
        if p.exists():
            return p
    return root / f"{stem}.mp4"


def _letter_idx(answer: Any, n: int) -> int | None:
    a = str(answer).strip().upper().rstrip(".)").lstrip("(")
    return LETTERS.index(a) if len(a) == 1 and a in LETTERS[:n] else None


def build_mme_holdout(
    annotation: str | Path | list[dict[str, Any]],
    video_root: str | Path,
    banned_video_ids: set[str],
    max_duration: float = 60.0,
    direct_tasks: Sequence[str] | None = None,
) -> tuple[list[VideoQAExample], list[dict[str, Any]], dict[str, Any]]:
    """``(mcq_examples, direct_items, stats)`` for the MME-VideoOCR held-out sets.

    * duration must be known and ``<= max_duration``;
    * the video must not be in ``banned_video_ids`` nor used by the preregistered dev/eval split;
    * MCQ: ``eval_method == "multiple_choice"`` with a valid letter answer, task not in
      ``MME_DEV_TASKS`` / ``MME_EVAL_TASKS``;
    * direct: ``eval_method == "containment_match"`` and task in ``direct_tasks`` (default: tasks
      matching :data:`DIRECT_TASK_PATTERN`).
    """
    recs = _records(annotation)
    root = Path(video_root)
    pre = build_mme_videoocr_manifest(recs, root)
    banned = {canonical_video_id(v) for v in banned_video_ids} | {canonical_video_id(e.video_id)
                                                                   for s in pre.values() for e in s}
    used_tasks = set(MME_DEV_TASKS) | set(MME_EVAL_TASKS)
    stats: dict[str, Any] = {"annotations": len(recs), "banned_videos": len(banned), "dropped_long_or_unknown": 0,
                             "dropped_prior_video": 0, "dropped_invalid": 0, "dropped_other_task": 0}
    mcq: list[VideoQAExample] = []
    direct: list[dict[str, Any]] = []
    for i, rec in enumerate(recs):
        task = str(rec.get("task", ""))
        method = str(rec.get("eval_method", "multiple_choice"))
        if task in used_tasks and method == "multiple_choice":
            continue  # preregistered dev / eval task: never held out
        is_direct = method == "containment_match" and (
            task in direct_tasks if direct_tasks is not None else bool(re.search(DIRECT_TASK_PATTERN, task)))
        if method != "multiple_choice" and not is_direct:
            stats["dropped_other_task"] += 1
            continue
        dur = _duration(rec)
        if dur is None or dur > max_duration:
            stats["dropped_long_or_unknown"] += 1
            continue
        vidx, stem = _stem(rec)
        video_id = f"mme_videoocr:{stem}"
        if not stem:
            stats["dropped_invalid"] += 1
            continue
        if canonical_video_id(video_id) in banned:
            stats["dropped_prior_video"] += 1
            continue
        qid = rec.get("index", f"{stem}_{i}")
        meta = {"index": qid, "video_index": vidx, "video_stem": stem, "duration": dur, "task_type": rec.get("task_type"),
                "eval_method": method, "holdout": True}
        vpath = str(_find_video(root, stem))
        if is_direct:
            ans = rec.get("answer", "")
            alts = [str(a) for a in ans] if isinstance(ans, (list, tuple)) else [str(ans)]
            alts = [a for a in alts if a.strip()]
            if not alts:
                stats["dropped_invalid"] += 1
                continue
            direct.append({
                "example_id": f"mme_videoocr:{qid}", "dataset": "mme_videoocr", "task": task, "video_id": video_id,
                "video_path": vpath, "question": str(rec["question"]), "answer_text": alts[0],
                "eval_method": "containment_match", "split": "holdout",
                "metadata": {**meta, "holdout_set": "mme_direct", "answer_alternatives": alts[1:]},
            })
            continue
        options = [str(o) for o in (rec.get("option") or rec.get("options") or [])]
        idx = _letter_idx(rec.get("answer", ""), len(options)) if len(options) >= 2 else None
        if idx is None:
            stats["dropped_invalid"] += 1
            continue
        mcq.append(VideoQAExample(
            example_id=f"mme_videoocr:{qid}", dataset="mme_videoocr", task=task, video_id=video_id, video_path=vpath,
            question=str(rec["question"]), choices=options, answer_idx=idx, answer_letter=LETTERS[idx], split="eval",
            metadata={**meta, "holdout_set": "mme_mcq"},
        ))

    def key(e: Any) -> tuple[str, Any, str]:
        md = e.metadata if hasattr(e, "metadata") else e["metadata"]
        idx = md["index"]
        task = e.task if hasattr(e, "task") else e["task"]
        eid = e.example_id if hasattr(e, "example_id") else e["example_id"]
        return (task, (0, int(idx)) if str(idx).isdigit() else (1, str(idx)), eid)

    mcq.sort(key=key)
    direct.sort(key=key)
    stats.update({"mcq_questions": len(mcq), "direct_items": len(direct),
                  "mcq_tasks": sorted({e.task for e in mcq}), "direct_tasks": sorted({d["task"] for d in direct}),
                  "mcq_videos": len({e.video_id for e in mcq}), "direct_videos": len({d["video_id"] for d in direct})})
    assert not {canonical_video_id(v) for v in ({e.video_id for e in mcq} | {d["video_id"] for d in direct})} & banned
    return mcq, direct, stats


def mcq_direct_shared_videos(mcq: Sequence[VideoQAExample], direct: Sequence[dict[str, Any]]) -> list[str]:
    """Sorted canonical video IDs used by both the MME MCQ and the MME direct holdout sets."""
    return sorted({canonical_video_id(e.video_id) for e in mcq} & {canonical_video_id(d["video_id"]) for d in direct})


# --------------------------------------------------------------------------------------
# MVBench dynamics
# --------------------------------------------------------------------------------------


def build_mvbench_dyn_manifest(json_dir: str | Path, video_root: str | Path, banned_video_ids: set[str],
                               tasks: Sequence[str] = tuple(MVBENCH_DYN_SOURCES)) -> tuple[list[VideoQAExample], dict[str, Any]]:
    jdir, root = Path(json_dir), Path(video_root)
    out: list[VideoQAExample] = []
    banned = {canonical_video_id(v) for v in banned_video_ids}
    stats: dict[str, Any] = {"skipped_invalid": 0, "dropped_prior_video": 0}
    for task in tasks:
        json_name, archive, prefix = MVBENCH_DYN_SOURCES[task]
        recs = json.loads((jdir / json_name).read_text(encoding="utf-8"))
        for i, rec in enumerate(recs):
            cands = [str(c) for c in rec.get("candidates", [])]
            ans = str(rec.get("answer", ""))
            if len(cands) < 2 or ans not in cands:
                stats["skipped_invalid"] += 1
                continue
            rel = str(rec["video"]).replace("\\", "/").lstrip("/")
            vid = f"mvbench:{prefix}/{rel}"
            if canonical_video_id(vid) in banned:
                stats["dropped_prior_video"] += 1
                continue
            idx = cands.index(ans)
            out.append(VideoQAExample(
                example_id=f"mvbench:{task}:{i:04d}", dataset="mvbench", task=task, video_id=vid,
                video_path=str(root / prefix / rel), question=str(rec["question"]), choices=cands, answer_idx=idx,
                answer_letter=LETTERS[idx], split="eval",
                metadata={"index": i, "archive": archive, "archive_prefix": prefix, "video_rel": rel, "holdout": True,
                          "holdout_set": "mvbench_dyn", **{k: rec[k] for k in ("start", "end", "bound") if k in rec}},
            ))
    stats["questions"] = len(out)
    stats["per_task"] = {t: sum(e.task == t for e in out) for t in tasks}
    return out, stats


# --------------------------------------------------------------------------------------
# Staging
# --------------------------------------------------------------------------------------


def _drop_missing(rows: list[Any], path_of: Any) -> tuple[list[Any], int]:
    keep = [r for r in rows if Path(path_of(r)).exists()]
    return keep, len(rows) - len(keep)


def _ensure_annotation(repo: str, rel: str, local_dir: Path, offline: bool) -> Path:
    p = local_dir / rel
    if not p.exists():
        if offline:
            raise SystemExit(f"[abort] {p} missing and --offline-annotations set")
        hub_download(repo, rel, local_dir)
    return p


def stage_mme_holdout(root: Path, banned: set[str], args: argparse.Namespace) -> dict[str, Any]:
    ds = root / "mme_videoocr"
    videos = ds / "videos"
    print(f"[mme_videoocr holdout] -> {ds}")
    ann = _ensure_annotation(MME_REPO_ID, MME_ANNOTATION_FILE, ds, args.offline_annotations)
    direct_tasks = [t for t in args.direct_tasks.split(",") if t] if args.direct_tasks else None

    def build() -> tuple[list[VideoQAExample], list[dict[str, Any]], dict[str, Any]]:
        return build_mme_holdout(ann, videos, banned, args.max_duration, direct_tasks)

    mcq, direct, stats = build()
    stems = sorted({e.metadata["video_stem"] for e in mcq} | {d["metadata"]["video_stem"] for d in direct})
    todo = [s for s in stems if not any((videos / f"{s}{x}").exists() for x in VIDEO_EXTENSIONS)]
    print(f"  holdout: mcq={len(mcq)} direct={len(direct)} questions, {len(stems)} videos needed, {len(todo)} not yet extracted")
    report: dict[str, Any] = {"videos_needed": len(stems), "build": stats}
    if todo and not args.skip_download:
        zip_path = ds / MME_VIDEO_ARCHIVE
        if not zip_path.exists():
            size = hub_file_sizes(MME_REPO_ID, [MME_VIDEO_ARCHIVE]).get(MME_VIDEO_ARCHIVE, 0)
            ensure_space(MME_VIDEO_ARCHIVE, ds, 2 * size, args.min_free_gb)
            t0 = time.time()
            zip_path = hub_download(MME_REPO_ID, MME_VIDEO_ARCHIVE, ds)
            report["download_s"] = round(time.time() - t0, 1)
        report.update(_extract_mme(zip_path, todo, videos, args))
    mcq, direct, stats = build()  # re-resolve real extensions
    if _drop(args):
        mcq, n1 = _drop_missing(mcq, lambda e: e.video_path)
        direct, n2 = _drop_missing(direct, lambda d: d["video_path"])
        report["dropped_missing_video"] = {"mcq": n1, "direct": n2}
    # Cross-manifest audit: MCQ and direct items may share videos (reported, kept unless asked).
    shared = mcq_direct_shared_videos(mcq, direct)
    report["mme_mcq_direct_shared_video_count"] = len(shared)
    report["mme_mcq_direct_shared_videos"] = shared
    print(f"  mme_mcq_direct_shared_video_count={len(shared)}")
    if shared and getattr(args, "disjoint_direct_from_mcq", False):
        sh = set(shared)
        before = len(direct)
        direct = [d for d in direct if canonical_video_id(d["video_id"]) not in sh]
        report["dropped_direct_shared_with_mcq"] = before - len(direct)
        print(f"  --disjoint-direct-from-mcq: dropped {before - len(direct)} direct items on shared videos")
    save_manifest(mcq, root / MCQ_OUT)
    _write_jsonl(direct, root / DIRECT_OUT)
    report.update({"mcq_questions": len(mcq), "direct_items": len(direct),
                   "mcq_tasks": sorted({e.task for e in mcq}), "direct_tasks": sorted({d["task"] for d in direct})})
    return report


def _extract_mme(zip_path: Path, todo: Sequence[str], videos: Path, args: argparse.Namespace) -> dict[str, Any]:
    with zipfile.ZipFile(zip_path) as zf:
        mapping = match_members_by_stem(zf.namelist(), todo)
    rep: dict[str, Any] = {"unmatched_in_archive": sorted(set(todo) - set(mapping))[:50]}
    rep["extract"] = extract_members(zip_path, mapping, videos,
                                     lambda stem, member: f"{stem}{PurePosixPath(member).suffix.lower()}")
    if args.delete_zips:
        Path(zip_path).unlink(missing_ok=True)
        rep["zip_deleted"] = True
    return rep


def stage_mvbench_holdout(root: Path, banned: set[str], args: argparse.Namespace) -> dict[str, Any]:
    ds = root / "mvbench"
    videos = ds / "videos"
    print(f"[mvbench dynamics holdout] -> {ds}")
    for t in MVBENCH_DYN_SOURCES:
        _ensure_annotation(MVBENCH_REPO_ID, f"json/{MVBENCH_DYN_SOURCES[t][0]}", ds, args.offline_annotations)
    exs, stats = build_mvbench_dyn_manifest(ds / "json", videos, banned)
    report: dict[str, Any] = {"build": stats, "archives": {}}
    by_archive: dict[str, list[VideoQAExample]] = {}
    for e in exs:
        by_archive.setdefault(e.metadata["archive"], []).append(e)
    for archive in sorted(by_archive):
        group = by_archive[archive]
        prefix = group[0].metadata["archive_prefix"]
        rels = sorted({e.metadata["video_rel"] for e in group if not Path(e.video_path).exists()})
        rep: dict[str, Any] = {"videos_needed": len({e.video_id for e in group}), "missing_before": len(rels)}
        print(f"  {archive}: {rep['videos_needed']} videos needed, {len(rels)} not yet extracted")
        if rels and not args.skip_download:
            zip_path = ds / "video" / archive
            if not zip_path.exists():
                size = hub_file_sizes(MVBENCH_REPO_ID, [f"video/{archive}"]).get(f"video/{archive}", 0)
                ensure_space(archive, ds, 2 * size, args.min_free_gb)
                t0 = time.time()
                zip_path = hub_download(MVBENCH_REPO_ID, f"video/{archive}", ds)
                rep["download_s"] = round(time.time() - t0, 1)
            rep.update(extract_mvbench_archive(zip_path, rels, videos / prefix, args.delete_zips))
        report["archives"][archive] = rep
    if _drop(args):
        exs, n = _drop_missing(exs, lambda e: e.video_path)
        report["dropped_missing_video"] = n
    save_manifest(exs, root / MVBENCH_OUT)
    report.update({"questions": len(exs), "per_task": {t: sum(e.task == t for e in exs) for t in MVBENCH_DYN_SOURCES}})
    return report


def extract_mvbench_archive(zip_path: Path, rels: Sequence[str], dest: Path, delete_zip: bool) -> dict[str, Any]:
    with zipfile.ZipFile(zip_path) as zf:
        mapping = match_members_by_suffix(zf.namelist(), rels)
    rep: dict[str, Any] = {"unmatched_in_archive": sorted(set(rels) - set(mapping))[:50]}
    rep["extract"] = extract_members(zip_path, mapping, dest, lambda rel, member: rel)
    if delete_zip:
        Path(zip_path).unlink(missing_ok=True)
        rep["zip_deleted"] = True
    return rep


def _drop(args: argparse.Namespace) -> bool:
    return bool(args.require_videos or not args.skip_download)


def _write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return path


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


STAGERS = {"mme_videoocr": stage_mme_holdout, "mvbench": stage_mvbench_holdout}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="/home/ubuntu/data")
    ap.add_argument("--datasets", default="mme_videoocr,mvbench")
    ap.add_argument("--prior-manifests", default=None,
                    help="comma-separated dev/eval manifests to stay video-disjoint from "
                         "(default <data-root>/manifest_dev.jsonl,<data-root>/manifest_eval.jsonl)")
    ap.add_argument("--max-duration", type=float, default=60.0, help="MME-VideoOCR max video duration (s)")
    ap.add_argument("--direct-tasks", default=None,
                    help=f"comma-separated containment_match tasks (default: tasks matching {DIRECT_TASK_PATTERN!r})")
    ap.add_argument("--min-free-gb", type=float, default=25.0, help="free space to keep after downloads")
    ap.add_argument("--delete-zips", action="store_true", help="delete each archive right after extraction")
    ap.add_argument("--skip-download", action="store_true",
                    help="never download archives; build manifests from annotations on disk")
    ap.add_argument("--offline-annotations", action="store_true", help="never download annotation files either")
    ap.add_argument("--disjoint-direct-from-mcq", action="store_true",
                    help="drop direct-recognition items whose video is also used by the MME MCQ holdout "
                         "(default: keep them; the overlap is always reported)")
    ap.add_argument("--require-videos", action="store_true",
                    help="drop questions whose video is missing (default unless --skip-download)")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.data_root)
    names = [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = sorted(set(names) - set(STAGERS))
    if unknown:
        print(f"unknown datasets {unknown}; choose from {sorted(STAGERS)}")
        return 2
    if not args.skip_download and free_gb(root) < args.min_free_gb:
        print(f"[abort] less than --min-free-gb={args.min_free_gb:g} GB free at {root}")
        return 3
    priors = (args.prior_manifests.split(",") if args.prior_manifests
              else [str(root / "manifest_dev.jsonl"), str(root / "manifest_eval.jsonl")])
    banned, prior_counts = prior_video_ids(priors)
    print(f"Staging holdout {names} under {root}; {len(banned)} prior dev/eval videos banned")
    reports = {name: STAGERS[name](root, banned, args) for name in names}
    out = {"data_root": str(root), "datasets": names, "prior_manifests": prior_counts,
           "banned_prior_videos": len(banned), "max_duration_s": args.max_duration,
           "free_gb_after": round(free_gb(root), 2), "per_dataset": reports}
    mme = reports.get("mme_videoocr")
    if isinstance(mme, dict) and "mme_mcq_direct_shared_video_count" in mme:
        out["mme_mcq_direct_shared_video_count"] = mme["mme_mcq_direct_shared_video_count"]
        out["mme_mcq_direct_shared_videos"] = mme["mme_mcq_direct_shared_videos"]
    (root / REPORT_OUT).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: (v.get("mcq_questions", v.get("questions")) if isinstance(v, dict) else v)
                      for k, v in reports.items()}))
    print(f"wrote holdout manifests + {root / REPORT_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
