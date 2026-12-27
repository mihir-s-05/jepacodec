"""Two-clip test. Construct pairs locally, then score the rank-free stimuli on Prime."""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from . import protocol as p
from . import video
from .evidence import OFFSETS, decode_views
from .prompts import Trial

ROOT = p.RESULTS / "phase62p_prime_rtx6000"
INPUT = ROOT / "pairs.json"
OUT = ROOT / "out"
PIN = "9afe529a42af9ca147b723692f0e1d8534c446a42576d652e6555a808828eb60"
FRAMES = {"eight": 8, "two": 2, "blind": 8, "shuffled": 8, "swap": 8}
ORDERS = ("AB", "AB", "BA", "BA")


def construct(plan, truth):
    """Local only. Leave all associations with retrieval rank and references out of the GPU input."""
    p.audit(plan, truth)
    qs = plan["questions"]
    groups = p.grouped(qs)
    questions = {
        e: {k: q[k] for k in ("video_id", "file_bytes", "question", "choices")} for e, q in qs.items()
    }
    pairs, cohorts = {}, {"diagnostic": {}, "natural": {}}
    for e, q in sorted(qs.items()):
        centers, ref = q["centers"], truth[e]["ref"]
        valid = p.hit_indices(centers, ref)
        opposite = next((i for i in range(1, len(centers)) if (i in valid) != (0 in valid)), None)
        for name, j in (("natural", 1), ("diagnostic", opposite)):
            if j is None:
                continue
            times = sorted((centers[0], centers[j]))
            key = p.digest(["phase62p", e, times])[:20]
            pair = {"question": e, "centers": times, "swaps": []}
            if key in pairs and (pairs[key]["question"], pairs[key]["centers"]) != (e, times):
                raise ValueError("Pair ID collision")
            pairs[key] = pair
            cohorts[name][e] = key
            if name == "diagnostic":
                own = p.hit_indices(times, ref)
                for other in groups[q["video_id"]]:
                    alt = truth[other]["ref"]
                    if max(ref[0] - alt[1], alt[0] - ref[1]) <= 20:
                        continue
                    if p.hit_indices(times, alt) == {0, 1} - own:
                        pair["swaps"].append(other)

    spec = {"questions": questions, "pairs": dict(sorted(pairs.items())), "shuffled": plan["shuffled"]}
    return spec, cohorts


def load():
    spec = json.loads(INPUT.read_text(encoding="utf-8"))
    if p.digest(spec) != PIN:
        raise ValueError("Unrecognized two-clip input")
    return spec


def grouped_pairs(spec):
    groups = {v: [] for v in p.grouped(spec["questions"])}
    for key, item in sorted(spec["pairs"].items()):
        groups[spec["questions"][item["question"]]["video_id"]].append(key)
    return groups


def trials(spec, keys):
    for key in keys:
        pair = spec["pairs"][key]
        q = pair["question"]
        first = int(p.digest(["order", 42, key])[-1], 16) % 2
        queries = [("eight", q), ("two", q), ("blind", None), ("shuffled", spec["shuffled"][q])]
        queries.extend(("swap", other) for other in pair["swaps"])
        for arm, query in queries:
            for perm, labels in enumerate(ORDERS):
                left = first ^ (perm % 2)
                yield Trial(key, query, arm, perm, (left, 1 - left), labels)


def timestamps(spec, keys):
    return sorted({c + dt for key in keys for c in spec["pairs"][key]["centers"] for dt in OFFSETS[8]})


def audit(spec, cohorts, plan, truth):
    groups = grouped_pairs(spec)
    jobs = list(trials(spec, spec["pairs"]))
    if spec["questions"].keys() & spec["pairs"].keys() or len({j.key() for j in jobs}) != len(jobs):
        raise ValueError("Duplicate job or mixed ID spaces")
    counts = {}
    for name, subset in cohorts.items():
        hist = Counter()
        for eid, key in subset.items():
            pair = spec["pairs"][key]
            c = pair["centers"]
            ranked = plan["questions"][eid]["centers"]
            if c[1] - c[0] < 20 or ranked[0] not in c or pair["question"] != eid:
                raise ValueError("Wrong pair")
            valid = p.hit_indices(c, truth[eid]["ref"])
            first = c.index(ranked[0])
            if len(valid) == 1:
                hist["index_only" if first in valid else "challenger_only"] += 1
            else:
                hist["both" if valid else "neither"] += 1
        counts[name] = dict(hist)
    if counts != {
        "diagnostic": {"index_only": 39, "challenger_only": 42},
        "natural": {"index_only": 33, "challenger_only": 15, "both": 6, "neither": 69},
    }:
        raise ValueError(f"Wrong pair counts {counts}")
    return {
        "sha256": p.digest(spec),
        "cohorts": counts,
        "videos": len(groups),
        "unique_pairs": len(spec["pairs"]),
        "jobs": len(jobs),
        "by_arm": dict(Counter(j.arm for j in jobs)),
        "times": sum(len(timestamps(spec, keys)) for keys in groups.values()),
    }


def run(spec, directory, output):
    video.check_files(spec, directory)
    import torch
    import transformers

    from .qwen import MODEL, REVISION, Verifier

    torch.set_num_threads(2)
    torch.manual_seed(42)
    table = {**spec["questions"], **spec["pairs"]}
    items = list(grouped_pairs(spec).items())
    output.mkdir(exist_ok=True, parents=True)
    started = time.perf_counter()
    meta = {
        "model": MODEL,
        "revision": REVISION,
        "sha256": p.digest(spec),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "candidate_prefix": True,
        "offsets": OFFSETS,
        "parity": [],
        "videos": {},
    }

    def decode(item):
        vid, keys = item
        images, info = decode_views(directory / (vid + ".mp4"), timestamps(spec, keys), include_high=False)
        return images[1], info

    with (
        (output / "scores.jsonl").open("x", encoding="utf-8", newline="\n") as stream,
        ThreadPoolExecutor(max_workers=1) as worker,
    ):
        pending = worker.submit(decode, items[0])
        verifier = Verifier.load(candidate_prefix=True)
        meta.update(gpu=torch.cuda.get_device_name(), model_load_s=verifier.clock() - started)
        print(f"Loaded {MODEL} on {meta['gpu']} in {meta['model_load_s']:.1f}s", flush=True)
        for i, (vid, keys) in enumerate(items):
            pictures, info = pending.result()
            pending = worker.submit(decode, items[i + 1]) if i + 1 < len(items) else None
            start = verifier.clock()
            cached = verifier.encode(pictures, {t: j for j, t in enumerate(info["times"])}, batch_size=32)
            info.update(vision_s=verifier.clock() - start, rows={})
            w, h = info["low_size"]
            if cached.visual.shape[1] != w * h // 1024:
                raise ValueError("Unexpected token grid")
            jobs = list(trials(spec, keys))
            for arm, n in FRAMES.items():
                part = [t for t in jobs if t.arm == arm]
                if not part:
                    continue
                frames = replace(cached, offsets=OFFSETS[n])
                if i == 0 and arm in ("eight", "two"):
                    check = verifier.parity(part[:4], table, frames, pictures)
                    if check["argmax_agree"] != 4:
                        raise ValueError("Native parity changed a selection")
                    meta["parity"].append(check)
                    print("Parity", check, flush=True)
                # One pair per batch. Other questions cannot alter the padding of this comparison.
                for j in range(0, len(part), 4):
                    for row in verifier.score(part[j : j + 4], table, frames):
                        stream.write(p.canonical(row) + "\n")
                info["rows"][arm] = len(part)
            stream.flush()
            meta["videos"][vid] = info
            meta.update(
                token_ids=verifier.token_ids,
                peak_bytes=torch.cuda.max_memory_allocated(),
                elapsed_s=verifier.clock() - started,
            )
            tmp = output / "run.tmp"
            p.write_json(tmp, meta)
            tmp.replace(output / "run.json")
            print(
                f"Completed {i + 1}/{len(items)} {vid} · {len(keys)} pairs · {len(jobs)} trials · "
                f"{meta['elapsed_s']:.1f}s",
                flush=True,
            )
            del frames, cached, pictures
