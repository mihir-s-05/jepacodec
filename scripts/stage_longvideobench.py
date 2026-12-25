#!/usr/bin/env python
"""Stage LongVideoBench validation videos and manifests for Phase 4 evaluation.

Supports:
* Downloading ``lvb_val.json`` from ``longvideobench/LongVideoBench`` with automatic fallback to
  ``data/validation-00000-of-00001.parquet`` from ``longvideobench/LongVideoBench-Meta``.
* Sequential streaming extraction from truncated multi-part tar archives
  (``videos.tar.part.aa``, ``videos.tar.part.ab``, ...) using a read-only chained stream,
  extracting only needed validation videos via atomic ``.part`` + ``os.replace`` and gracefully
  stopping at the truncated boundary file.
* Zero-disk HTTP tar-part streaming (``--stream-http``) and mid-archive start offset
  (``--start-part``) with automatic ustar header resync (``_UstarResyncReader``).
* Disk-space guard (``--min-free-gb``) and optional part deletion (``--delete-tars``).
* Separating pure-visual questions (``manifest_lvb_val_visual.jsonl``) from all questions
  (``manifest_lvb_val_all.jsonl``) plus writing ``lvb_staging_report.json``.

Example::

    python scripts/stage_longvideobench.py --data-root /home/ubuntu/data/longvideobench \\
        --max-tar-parts 2 --delete-tars --min-free-gb 20
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import sys
import tarfile
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jepacodec.benchmarks.real_video import VIDEO_EXTENSIONS

LVB_REPO_ID = "longvideobench/LongVideoBench"
LVB_META_REPO_ID = "longvideobench/LongVideoBench-Meta"
LVB_VAL_JSON = "lvb_val.json"
LVB_META_PARQUET = "data/validation-00000-of-00001.parquet"
TAR_PART_PREFIX = "videos.tar.part."
DEFAULT_PART_GB = 5.5
CHUNK_BYTES = 1024 * 1024
GB = 1e9


def _load_stager() -> ModuleType:
    name = "_stage_real_datasets_for_lvb"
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


def tar_part_names(max_parts: int, start_part: int = 0) -> list[str]:
    """Return ``['videos.tar.part.aa', ...]`` of length ``max_parts`` starting at ``start_part``."""
    if start_part < 0:
        raise ValueError(f"start_part must be >= 0, got {start_part}")
    if max_parts < 1:
        raise ValueError(f"max_parts must be >= 1, got {max_parts}")
    if start_part + max_parts > 26 * 26:
        raise ValueError(f"start_part + max_parts must be <= 676, got {start_part + max_parts}")
    out: list[str] = []
    for i in range(start_part, start_part + max_parts):
        a, b = divmod(i, 26)
        out.append(f"{TAR_PART_PREFIX}{chr(ord('a') + a)}{chr(ord('a') + b)}")
    return out


# --------------------------------------------------------------------------------------
# Chained sequential reader & truncated multi-part tar extractor
# --------------------------------------------------------------------------------------


class _ChainedFileReader(io.RawIOBase):
    """Sequential read-only stream over an ordered list of split archive part files."""

    def __init__(self, paths: Sequence[Path]) -> None:
        super().__init__()
        self._paths = [Path(p) for p in paths]
        self._idx = 0
        self._fh: io.BufferedReader | None = None

    def readable(self) -> bool:
        return True

    def _open_next(self) -> bool:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self._idx >= len(self._paths):
            return False
        self._fh = self._paths[self._idx].open("rb")
        self._idx += 1
        return True

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if size == 0:
            return b""
        read_all = size is None or size < 0
        chunks: list[bytes] = []
        remaining = -1 if read_all else int(size)
        while True:
            if self._fh is None and not self._open_next():
                break
            assert self._fh is not None
            data = self._fh.read(-1 if read_all else remaining)
            if not data:
                if not self._open_next():
                    break
                continue
            chunks.append(data)
            if not read_all:
                remaining -= len(data)
                if remaining <= 0:
                    break
        return b"".join(chunks)

    def readinto(self, b: Any) -> int:
        mv = memoryview(b).cast("B")
        data = self.read(len(mv))
        n = len(data)
        mv[:n] = data
        return n

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        super().close()


class _CrossHostAuthStrippingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization on cross-host redirects (e.g. HF Hub -> Xet/S3 presigned URL)."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_p = urllib.parse.urlsplit(req.full_url)
        new_p = urllib.parse.urlsplit(newurl)
        old_origin = (old_p.scheme.lower(), (old_p.hostname or "").lower(), old_p.port or (443 if old_p.scheme.lower() == "https" else 80))
        new_origin = (new_p.scheme.lower(), (new_p.hostname or "").lower(), new_p.port or (443 if new_p.scheme.lower() == "https" else 80))
        if old_origin != new_origin:
            for key in [k for k in new_req.headers if k.lower() == "authorization"]:
                new_req.remove_header(key)
            for key in [k for k in new_req.unredirected_hdrs if k.lower() == "authorization"]:
                new_req.remove_header(key)
        return new_req


_HTTP_OPENER = urllib.request.build_opener(_CrossHostAuthStrippingRedirectHandler())


class _ChainedHTTPStream(io.RawIOBase):
    """Sequential read-only HTTP stream over ordered Hugging Face dataset tar parts."""

    def __init__(
        self,
        repo_id: str,
        part_names: Sequence[str],
        *,
        timeout: int = 60,
        max_retries: int = 3,
    ) -> None:
        super().__init__()
        self._repo_id = repo_id
        self._part_names = list(part_names)
        self._timeout = int(timeout)
        self._max_retries = int(max_retries)
        self._idx = 0
        self._resp: Any = None
        self._iter: Any = None
        self._buf = bytearray()
        self._part_name = ""
        self._part_offset = 0
        self._headers: dict[str, str] | None = None
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def _get_headers(self) -> dict[str, str]:
        if self._headers is None:
            from huggingface_hub.utils import build_hf_headers

            self._headers = dict(build_hf_headers())
        return self._headers

    def _close_resp(self) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] error closing HTTP response: {exc}", flush=True)
            self._resp = None
        self._iter = None

    def _open_url(self, name: str, offset: int = 0) -> None:
        from huggingface_hub import hf_hub_url

        self._close_resp()
        url = hf_hub_url(self._repo_id, name, repo_type="dataset")
        headers = self._get_headers()
        if offset > 0:
            headers = {**headers, "Range": f"bytes={offset}-"}
        req = urllib.request.Request(url, headers=headers)
        resp = _HTTP_OPENER.open(req, timeout=self._timeout)
        status = getattr(resp, "status", resp.getcode())
        if offset > 0 and status != 206:
            resp.close()
            raise OSError(
                f"HTTP server ignored Range resume for {name} at byte {offset} (status={status})"
            )
        self._resp = resp
        self._iter = iter(lambda: resp.read(CHUNK_BYTES), b"")

    def _open_next(self) -> bool:
        self._close_resp()
        if self._idx >= len(self._part_names):
            return False
        name = self._part_names[self._idx]
        self._idx += 1
        self._part_name = name
        self._part_offset = 0
        print(f"Streaming {self._repo_id}/{name} (part {self._idx}/{len(self._part_names)})...", flush=True)
        last_exc: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                self._open_url(name, offset=0)
                return True
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self._max_retries:
                    print(f"  [retry {attempt}/{self._max_retries}] failed to open {name}: {exc}", flush=True)
        raise OSError(f"failed to stream {self._repo_id}/{name} after {self._max_retries} attempts: {last_exc}") from last_exc

    def _next_chunk(self) -> bytes:
        retries = 0
        while True:
            if self._iter is None and not self._open_next():
                return b""
            assert self._iter is not None
            try:
                chunk = next(self._iter)
            except StopIteration:
                print(f"  Finished streaming {self._part_name} ({self._part_offset / GB:.2f} GB)", flush=True)
                if not self._open_next():
                    return b""
                continue
            except Exception as exc:
                retries += 1
                if retries > self._max_retries:
                    raise OSError(
                        f"HTTP stream dropped on {self._part_name} at byte {self._part_offset} "
                        f"after {self._max_retries} retries: {exc}"
                    ) from exc
                print(
                    f"  [retry {retries}/{self._max_retries}] resuming {self._part_name} "
                    f"at byte {self._part_offset} after error: {exc}",
                    flush=True,
                )
                self._open_url(self._part_name, offset=self._part_offset)
                continue
            if chunk:
                self._part_offset += len(chunk)
                self.bytes_read += len(chunk)
                return chunk

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if size == 0:
            return b""
        read_all = size is None or size < 0
        if read_all:
            out = bytearray(self._buf)
            self._buf.clear()
            while True:
                chunk = self._next_chunk()
                if not chunk:
                    break
                out.extend(chunk)
            return bytes(out)
        need = int(size)
        while len(self._buf) < need:
            chunk = self._next_chunk()
            if not chunk:
                break
            self._buf.extend(chunk)
        take = min(need, len(self._buf))
        data = bytes(self._buf[:take])
        del self._buf[:take]
        return data

    def readinto(self, b: Any) -> int:
        mv = memoryview(b).cast("B")
        data = self.read(len(mv))
        n = len(data)
        mv[:n] = data
        return n

    def close(self) -> None:
        self._close_resp()
        self._buf.clear()
        super().close()


class _UstarResyncReader(io.RawIOBase):
    """Aligns a mid-archive split-tar stream to the first valid 512-byte ustar header block."""

    def __init__(self, raw_stream: io.IOBase, *, max_scan_bytes: int = 512 * 1024 * 1024) -> None:
        super().__init__()
        self._raw = raw_stream
        self._max_scan_bytes = int(max_scan_bytes)
        self._synced = False
        self._prefix = bytearray()
        self.skipped_bytes = 0

    def readable(self) -> bool:
        return True

    @staticmethod
    def _is_valid_ustar_header(blk: bytes) -> bool:
        if len(blk) != 512 or blk[257:262] != b"ustar":
            return False
        try:
            info = tarfile.TarInfo.frombuf(blk, encoding="utf-8", errors="surrogateescape")
        except tarfile.TarError:
            return False
        return info.size >= 0 and bool(info.name)

    def _sync(self) -> None:
        buf = bytearray()
        scanned = 0
        search_from = 257
        while True:
            while True:
                idx = buf.find(b"ustar", search_from)
                if idx == -1:
                    keep = min(len(buf), 512)
                    discard = len(buf) - keep
                    if discard > 0:
                        scanned += discard
                        del buf[:discard]
                    search_from = 257
                    break
                hdr_start = idx - 257
                if hdr_start + 512 > len(buf):
                    scanned += hdr_start
                    del buf[:hdr_start]
                    search_from = 257
                    break
                blk = bytes(buf[hdr_start : hdr_start + 512])
                if self._is_valid_ustar_header(blk):
                    self.skipped_bytes = scanned + hdr_start
                    self._prefix = bytearray(buf[hdr_start:])
                    self._synced = True
                    return
                search_from = idx + 1
            if scanned > self._max_scan_bytes:
                raise EOFError(f"could not locate valid ustar header within {self._max_scan_bytes} bytes")
            chunk = self._raw.read(64 * 1024)
            if not chunk:
                raise EOFError(f"reached EOF before locating valid ustar header (scanned {scanned + len(buf)} bytes)")
            buf.extend(chunk)

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if size == 0:
            return b""
        if not self._synced:
            self._sync()
        read_all = size is None or size < 0
        if read_all:
            out = bytearray(self._prefix)
            self._prefix.clear()
            tail = self._raw.read(-1)
            if tail:
                out.extend(tail)
            return bytes(out)
        need = int(size)
        if self._prefix:
            take = min(need, len(self._prefix))
            data = bytes(self._prefix[:take])
            del self._prefix[:take]
            return data
        return self._raw.read(need) or b""

    def readinto(self, b: Any) -> int:
        mv = memoryview(b).cast("B")
        data = self.read(len(mv))
        n = len(data)
        mv[:n] = data
        return n

    def close(self) -> None:
        self._raw.close()
        self._prefix.clear()
        super().close()


def _sanitize_basename(name: str) -> str | None:
    """Return a safe flat filename for an archive member, or ``None`` if unsafe/empty."""
    posix = PurePosixPath(name.replace("\\", "/"))
    base = posix.name
    if not base or base in (".", "..") or "/" in base or "\\" in base:
        return None
    return base


def _safe_child(out_dir: Path, filename: str) -> Path:
    root = out_dir.resolve()
    dest = (root / filename).resolve()
    if dest.parent != root:
        raise ValueError(f"unsafe destination path {dest!r} outside {root!r}")
    return dest


def extract_tar_stream(
    stream: io.IOBase,
    out_dir: str | Path,
    wanted_basenames: Iterable[str],
) -> dict[str, Any]:
    """Stream-extract wanted regular files from an open (possibly truncated) tar stream.

    Stops gracefully if the stream cuts a file or tar header in half, removing any incomplete
    ``.part`` temporary file so only complete files exist in ``out_dir``.
    """
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    wanted = {b for raw in wanted_basenames if (b := _sanitize_basename(str(raw))) is not None}

    extracted: list[str] = []
    skipped_existing: list[str] = []
    skipped_unwanted = 0
    total_bytes = 0
    truncated = False
    truncated_member: str | None = None
    truncated_error: str | None = None
    active_tmp: Path | None = None

    try:
        with tarfile.open(fileobj=stream, mode="r|") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                base = _sanitize_basename(member.name)
                if base is None:
                    continue
                if wanted and base not in wanted:
                    skipped_unwanted += 1
                    continue
                dest = _safe_child(dest_dir, base)
                if dest.exists() and dest.stat().st_size == member.size:
                    skipped_existing.append(base)
                    continue
                src = tf.extractfile(member)
                if src is None:
                    continue
                truncated_member = base
                tmp = dest.with_name(f"{base}.part")
                active_tmp = tmp
                written = 0
                with src, tmp.open("wb") as out_fh:
                    while True:
                        buf = src.read(CHUNK_BYTES)
                        if not buf:
                            break
                        out_fh.write(buf)
                        written += len(buf)
                if written != member.size:
                    raise EOFError(f"short read for {base}: got {written}/{member.size} bytes")
                os.replace(tmp, dest)
                active_tmp = None
                truncated_member = None
                extracted.append(base)
                total_bytes += written
    except (tarfile.ReadError, EOFError, OSError) as exc:
        truncated = True
        truncated_error = f"{type(exc).__name__}: {exc}"
    finally:
        if active_tmp is not None and active_tmp.exists():
            try:
                active_tmp.unlink()
            except OSError:
                pass

    return {
        "extracted": extracted,
        "skipped_existing": skipped_existing,
        "skipped_unwanted": skipped_unwanted,
        "bytes_extracted": total_bytes,
        "truncated": truncated,
        "truncated_member": truncated_member,
        "truncated_error": truncated_error,
    }


def extract_tar_parts_prefix(
    part_paths: Sequence[Path],
    out_dir: str | Path,
    wanted_basenames: Iterable[str],
    *,
    start_part: int = 0,
) -> dict[str, Any]:
    """Stream-extract wanted regular files from an ordered (possibly truncated) split tar.

    When ``start_part > 0``, resyncs to the first valid 512-byte ustar header block before
    parsing tar members so mid-archive split parts extract cleanly.
    """
    with _ChainedFileReader(part_paths) as raw_stream:
        if start_part > 0:
            with _UstarResyncReader(raw_stream) as stream:
                return extract_tar_stream(stream, out_dir, wanted_basenames)
        return extract_tar_stream(raw_stream, out_dir, wanted_basenames)


# --------------------------------------------------------------------------------------
# Metadata parsing & loading (JSON + Parquet formats)
# --------------------------------------------------------------------------------------


def _video_filename(row: dict[str, Any], video_id: str) -> str:
    raw_vp = row.get("video_path")
    if raw_vp:
        base = _sanitize_basename(str(raw_vp))
        if base:
            return base
    vid_base = _sanitize_basename(video_id) or video_id
    if Path(vid_base).suffix.lower() in VIDEO_EXTENSIONS:
        return vid_base
    return f"{vid_base}.mp4"


def parse_lvb_row(row: dict[str, Any], video_root: Path) -> dict[str, Any] | None:
    """Parse one LongVideoBench row (either ``lvb_val.json`` or Meta parquet schema)."""
    item_id = row.get("id")
    video_id = row.get("video_id")
    question = row.get("question")
    if item_id is None or video_id is None or question is None:
        return None
    item_id_str = str(item_id).strip()
    vid_str = str(video_id).strip()
    q_str = str(question)

    if "candidates" in row and row["candidates"] is not None:
        choices = [str(c) for c in row["candidates"]]
    elif any(f"option{i}" in row for i in range(5)):
        raw_opts = [row.get(f"option{i}") for i in range(5)]
        opts = ["" if o is None else str(o) for o in raw_opts]
        while opts and opts[-1].strip().upper() in ("", "N/A", "NONE"):
            opts.pop()
        choices = [o.strip() for o in opts]
    else:
        return None

    if len(choices) < 2:
        return None
    raw_ans = row.get("correct_choice")
    if raw_ans is None:
        return None
    try:
        answer_idx = int(raw_ans)
    except (TypeError, ValueError):
        return None
    if not 0 <= answer_idx < len(choices):
        return None

    q_cat = str(row.get("question_category") or "").strip()
    topic_cat = row.get("topic_category")
    duration = row.get("duration")
    raw_dg = row.get("duration_group")
    try:
        duration_group: Any = int(raw_dg) if raw_dg is not None else None
    except (TypeError, ValueError):
        duration_group = str(raw_dg)

    basename = _video_filename(row, vid_str)
    dest_path = Path(video_root) / basename
    is_visual_only = ("subtitle" not in q_str.lower()) and (q_cat != "TOS")

    return {
        "example_id": f"lvb:{item_id_str}",
        "video_id": f"lvb:{vid_str}",
        "dataset": "longvideobench",
        "task": q_cat,
        "question": q_str,
        "choices": choices,
        "answer_idx": answer_idx,
        "video_path": str(dest_path),
        "eval_method": "multiple_choice",
        "metadata": {
            "duration": duration,
            "duration_group": duration_group,
            "topic_category": topic_cat,
            "is_visual_only": is_visual_only,
            "video_filename": basename,
        },
    }


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    except ImportError:
        import pandas as pd

        return pd.read_parquet(path).to_dict(orient="records")


def load_lvb_metadata(
    data_root: Path,
    *,
    meta_only: bool = False,
    skip_download: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Load LongVideoBench validation metadata from JSON (preferred) or Meta parquet fallback."""
    json_path = data_root / LVB_VAL_JSON
    parquet_path = data_root / LVB_META_PARQUET

    if not meta_only:
        if not json_path.exists() and not skip_download:
            try:
                json_path = hub_download(LVB_REPO_ID, LVB_VAL_JSON, data_root)
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] could not download {LVB_VAL_JSON} from {LVB_REPO_ID}: {exc}", flush=True)
        if json_path.exists():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("data") or list(data.values())
            return list(data), str(json_path)

    if not parquet_path.exists() and not skip_download:
        parquet_path = hub_download(LVB_META_REPO_ID, LVB_META_PARQUET, data_root)
    if not parquet_path.exists():
        raise FileNotFoundError(f"neither {json_path} nor {parquet_path} found on disk")
    return _read_parquet_rows(parquet_path), str(parquet_path)


def _sort_key(item: dict[str, Any]) -> tuple[tuple[int, Any], str, str]:
    dg = item.get("metadata", {}).get("duration_group")
    dg_key = (0, int(dg)) if isinstance(dg, int) else (1, str(dg or ""))
    return (dg_key, str(item.get("task", "")), str(item.get("example_id", "")))


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=str, required=True)
    ap.add_argument("--max-tar-parts", type=int, default=2)
    ap.add_argument("--start-part", type=int, default=0, help="0-indexed starting tar part (e.g. 2 -> videos.tar.part.ac)")
    ap.add_argument("--stream-http", action="store_true", help="Stream tar parts directly over HTTP without saving parts to disk")
    ap.add_argument("--delete-tars", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--duration-groups", type=str, default=None, help="Optional comma-separated filter, e.g. 60,600,3600")
    ap.add_argument("--meta-only", action="store_true", help="Use LongVideoBench-Meta parquet instead of lvb_val.json")
    ap.add_argument("--skip-download", action="store_true", help="Rebuild manifests from already-extracted videos on disk")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    data_root = Path(args.data_root)
    videos_dir = data_root / "videos"
    data_root.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)

    raw_rows, meta_source = load_lvb_metadata(data_root, meta_only=args.meta_only, skip_download=args.skip_download)
    parsed: list[dict[str, Any]] = []
    skipped_invalid = 0
    for r in raw_rows:
        item = parse_lvb_row(r, videos_dir)
        if item is None:
            skipped_invalid += 1
        else:
            parsed.append(item)

    if args.duration_groups:
        want_dg = {str(x).strip() for x in args.duration_groups.split(",") if x.strip()}
        parsed = [it for it in parsed if str(it["metadata"].get("duration_group", "")) in want_dg]

    wanted_basenames = sorted({str(it["metadata"]["video_filename"]) for it in parsed})
    print(f"Loaded {len(parsed)} valid val items ({len(wanted_basenames)} unique videos) from {meta_source}", flush=True)

    extract_stats: dict[str, Any] = {
        "extracted": [],
        "skipped_existing": [],
        "skipped_unwanted": 0,
        "bytes_extracted": 0,
        "truncated": False,
        "truncated_member": None,
        "truncated_error": None,
    }
    downloaded_parts: list[Path] = []
    if not args.skip_download:
        start_part = int(args.start_part)
        part_names = tar_part_names(int(args.max_tar_parts), start_part=start_part)
        avail_gb = free_gb(data_root)
        if args.stream_http:
            need_gb = float(args.min_free_gb)
            if avail_gb < need_gb:
                raise SystemExit(
                    f"insufficient disk space in {data_root}: {avail_gb:.1f} GB free, need >= {need_gb:.1f} GB "
                    f"(min_free_gb={args.min_free_gb:.1f}, stream_http=True)"
                )
            print(
                f"HTTP-streaming {len(part_names)} tar part(s) ({part_names[0]}..{part_names[-1]}) "
                f"into {videos_dir} (free={avail_gb:.1f} GB)...",
                flush=True,
            )
            with _ChainedHTTPStream(LVB_REPO_ID, part_names) as raw_stream:
                if start_part > 0:
                    with _UstarResyncReader(raw_stream) as stream:
                        extract_stats = extract_tar_stream(stream, videos_dir, wanted_basenames)
                else:
                    extract_stats = extract_tar_stream(raw_stream, videos_dir, wanted_basenames)
                streamed_bytes = raw_stream.bytes_read
            print(
                f"Streamed {streamed_bytes / GB:.2f} GB; extracted {len(extract_stats['extracted'])} new videos "
                f"({extract_stats['bytes_extracted'] / GB:.2f} GB, skipped_existing={len(extract_stats['skipped_existing'])}, "
                f"truncated={extract_stats['truncated']})",
                flush=True,
            )
        else:
            sizes = hub_file_sizes(LVB_REPO_ID, part_names)
            est_bytes = sum(sizes.get(p, 0) or int(DEFAULT_PART_GB * GB) for p in part_names)
            est_gb = est_bytes / GB
            need_gb = float(args.min_free_gb) + max(12.0 if len(part_names) > 1 else est_gb, est_gb)
            if avail_gb < need_gb:
                raise SystemExit(
                    f"insufficient disk space in {data_root}: {avail_gb:.1f} GB free, need >= {need_gb:.1f} GB "
                    f"(min_free_gb={args.min_free_gb:.1f} + est_download={est_gb:.1f})"
                )

            for name in part_names:
                print(f"Downloading {LVB_REPO_ID}/{name} (free={free_gb(data_root):.1f} GB)...", flush=True)
                p = hub_download(LVB_REPO_ID, name, data_root)
                downloaded_parts.append(p)

            print(f"Stream-extracting {len(downloaded_parts)} tar part(s) into {videos_dir}...", flush=True)
            extract_stats = extract_tar_parts_prefix(
                downloaded_parts, videos_dir, wanted_basenames, start_part=start_part
            )
            print(
                f"Extracted {len(extract_stats['extracted'])} new videos "
                f"({extract_stats['bytes_extracted'] / GB:.2f} GB, skipped_existing={len(extract_stats['skipped_existing'])}, "
                f"truncated={extract_stats['truncated']})",
                flush=True,
            )
            if args.delete_tars:
                for p in downloaded_parts:
                    if p.exists():
                        p.unlink()
                        print(f"Deleted tar part {p.name}", flush=True)

    present = [it for it in parsed if Path(it["video_path"]).exists()]
    present.sort(key=_sort_key)
    visual = [it for it in present if bool(it["metadata"].get("is_visual_only"))]

    all_path = data_root / "manifest_lvb_val_all.jsonl"
    vis_path = data_root / "manifest_lvb_val_visual.jsonl"
    report_path = data_root / "lvb_staging_report.json"

    _write_jsonl(all_path, present)
    _write_jsonl(vis_path, visual)

    video_files = sorted({str(it["video_path"]) for it in present})
    total_video_bytes = sum(Path(p).stat().st_size for p in video_files if Path(p).exists())

    report = {
        "meta_source": meta_source,
        "duration_groups_filter": args.duration_groups,
        "start_part": int(args.start_part),
        "stream_http": bool(args.stream_http),
        "total_raw_rows": len(raw_rows),
        "skipped_invalid_rows": skipped_invalid,
        "total_val_items_after_filter": len(parsed),
        "total_extracted_items_all": len(present),
        "total_extracted_items_visual": len(visual),
        "total_extracted_videos": len(video_files),
        "total_extracted_video_bytes": total_video_bytes,
        "all_by_duration_group": dict(sorted(Counter(str(it["metadata"].get("duration_group")) for it in present).items())),
        "visual_by_duration_group": dict(sorted(Counter(str(it["metadata"].get("duration_group")) for it in visual).items())),
        "all_by_question_category": dict(sorted(Counter(str(it.get("task")) for it in present).items())),
        "visual_by_question_category": dict(sorted(Counter(str(it.get("task")) for it in visual).items())),
        "extract_stats": {
            "n_extracted": len(extract_stats["extracted"]),
            "n_skipped_existing": len(extract_stats["skipped_existing"]),
            "skipped_unwanted": extract_stats["skipped_unwanted"],
            "bytes_extracted": extract_stats["bytes_extracted"],
            "truncated": extract_stats["truncated"],
            "truncated_member": extract_stats["truncated_member"],
            "truncated_error": extract_stats["truncated_error"],
        },
        "manifests": {
            "all": str(all_path),
            "visual": str(vis_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Wrote {len(visual)} visual / {len(present)} total items across {len(video_files)} videos "
        f"({total_video_bytes / GB:.2f} GB) -> {vis_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
