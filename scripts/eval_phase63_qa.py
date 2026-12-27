#!/usr/bin/env python
"""Phase 6.3. Ask the original question about one, two or four retrieved moments."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from phase62a import protocol as p
from phase62a import video
from phase63 import plan as spec


def jobs(questions, ids):
    """Share visual features, never answers, between a donor and its shuffled recipients."""
    recipients = defaultdict(list)
    for e in ids:
        recipients[questions[e]["shuffled_id"]].append(e)
    yield "P8", ids[0], [(e, "P8") for e in ids]
    yield "U8", ids[0], [(e, "U8") for e in ids]
    for source in ids:
        order = [*spec.LAYOUTS, "Oracle"]
        random.Random("63/42/" + source).shuffle(order)
        for layout in order:
            targets = [(source, layout)]
            if layout != "Oracle":
                targets.extend((e, layout + "_shuffled") for e in recipients[source])
                random.Random("63/42/" + source + layout).shuffle(targets)
            yield layout, source, targets


def rectangular(path, ts, backend, args, device):
    import eval_phase5b_retrieval as b

    frames, stats = b._decode_video_frames(
        path,
        ts,
        max_side=768,
        gop_index=None,
        seek_penalty_frames=args.seek_penalty_frames,
        dry_run_stub=args.dry_run_stub,
    )
    tok, ds, coords, ms = b._encode_rect_128(backend, frames, args.patch_size, device)
    return {
        "tokens": tok,
        "deepstack": ds,
        "coords": coords,
        "tpr": 1,
        "n_visual_tokens": int(tok.shape[0]),
        "vision_ms": ms,
        "stats": stats,
        "requested_timestamps_sec": ts,
    }


def replay_video(questions, ids, path, backend, args, device, *, warm=False):
    import eval_phase5b_retrieval as b

    def score(q, bundle):
        item = SimpleNamespace(question=q["question"], choices=q["choices"])
        return backend.score_mcq(
            item, bundle["tokens"], bundle["deepstack"], bundle["coords"], bundle["tpr"], None
        )

    path = str(path)
    gop, gop_ms = b.timed(device, lambda: b.build_gop_index(path))
    if abs(gop.duration_sec - questions[ids[0]]["duration"]) > 0.25:
        raise ValueError(f"Unexpected video duration for {path}")
    if warm:
        example = questions[ids[0]]
        packed = b._build_p8_bundle(path, gop, backend, args, device)
        score(example, packed)
        rect = rectangular(path, example["times"]["U8"], backend, args, device)
        score(example, rect)
        del packed, rect

    for layout, source, targets in jobs(questions, ids):
        q = questions[source]

        if layout == "P8":
            acquire = partial(b._build_p8_bundle, path, gop, backend, args, device)
        else:
            acquire = partial(rectangular, path, q["times"][layout], backend, args, device)

        bundle, acquire_ms = b.timed(device, acquire)
        stats = b._stats_dict(bundle["stats"])
        for eid, arm in targets:
            result, llm_ms = b.timed(device, partial(score, questions[eid], bundle))
            lp = result["logprobs"]
            if len(lp) != 4 or not all(map(math.isfinite, lp)):
                raise ValueError(f"Invalid letter scores for {eid} {arm}")
            yield dict(
                example_id=eid,
                video_id=q["video_id"],
                arm=arm,
                source_id=source if arm.endswith("_shuffled") else eid,
                cand_logprobs=lp,
                final_visual_tokens=bundle["n_visual_tokens"],
                requested_timestamps_sec=bundle["requested_timestamps_sec"],
                **stats,
                vision_ms=bundle["vision_ms"],
                acquire_ms=acquire_ms,
                llm_ms=llm_ms,
                gop_ms=gop_ms if layout == "P8" else 0.0,
            )
        del bundle


def run(plan, videos, output, stub):
    from importlib.metadata import version

    import av
    import eval_phase5b_retrieval as b
    import torch

    video.check_files(plan, videos)
    output.mkdir(parents=True, exist_ok=True)
    qs = plan["questions"]
    groups = p.grouped(qs)
    args = b.parse_args(["--manifest", "unused", "--out-dir", str(output)])
    args.dry_run_stub = stub
    device = torch.device("cpu" if stub else "cuda")
    if not stub and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device")
    torch.manual_seed(42)
    meta = {
        "plan_digest": p.digest(plan),
        "dry_run_stub": stub,
        "model": args.model_id,
        "scoring_protocol": b.SCORING_PROTOCOL,
        "torch": str(torch.__version__),
        "transformers": version("transformers") if not stub else None,
        "av": av.__version__,
        "gpu": torch.cuda.get_device_name() if not stub else None,
        "videos": {},
    }
    if args.model_id != spec.MODEL:
        raise ValueError("Wrong answer model")
    print("Loading", meta, flush=True)
    start = time.perf_counter()
    backend = (b.p5a.StubLongVideoBackend if stub else b.p5a.QwenLongVideoBackend)(args, device)
    meta["load_s"] = time.perf_counter() - start
    if not stub:
        meta["revision"] = getattr(backend.b.oracle.model.config, "_commit_hash", None)
    p.write_json(output / "meta.json", meta)
    with (output / "records.jsonl").open("x", encoding="utf8", newline="\n") as out, torch.no_grad():
        for i, (vid, ids) in enumerate(groups.items(), 1):
            start = time.perf_counter()
            count = 0
            print(f"Starting {i}/{len(groups)} {vid} ({len(ids)} questions)", flush=True)
            for r in replay_video(qs, ids, videos / (vid + ".mp4"), backend, args, device, warm=i == 1):
                out.write(p.canonical(r) + "\n")
                count += 1
                if count % 50 == 0:
                    out.flush()
                    print(
                        f"  {vid} {count}/{len(ids) * len(spec.ARMS)} in {time.perf_counter() - start:.1f}s",
                        flush=True,
                    )
            if count != len(spec.ARMS) * len(ids):
                raise ValueError("Incomplete score set")
            out.flush()
            meta["videos"][vid] = {"rows": count, "seconds": time.perf_counter() - start}
            p.write_json(output / "meta.json", meta)
            print(
                f"Completed {i}/{len(groups)} {vid} {count} scores in {time.perf_counter() - start:.1f}s",
                flush=True,
            )


def profile(plan, output):
    """Price the frozen index's text path separately, one user query (with choices) at a time."""
    import eval_phase5b_retrieval as b
    import torch

    from jepacodec.sensors.peripheral_index import SigLIPPeripheralEncoder

    device = torch.device("cuda")
    rows = plan["questions"]
    result = {"plan_digest": p.digest(plan), "gpu": torch.cuda.get_device_name(), "query_ms": {}}
    with torch.no_grad():
        for name in spec.ENCODERS:
            enc = SigLIPPeripheralEncoder(name, device)

            first = next(iter(rows.values()))
            enc.encode_text([first["question"], *first["choices"]])
            data = {}
            for eid, q in rows.items():
                z, ms = b.timed(device, partial(enc.encode_text, [q["question"], *q["choices"]]))
                if z.shape[0] != 5 or not torch.isfinite(z).all():
                    raise ValueError("Invalid text features")
                data[eid] = ms
            result["query_ms"][name] = data
            print(f"Text encoder {name} {len(data)} sets of question and choices", flush=True)
            del enc
    p.write_json(output / "query_costs.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "audit", "stage", "run", "profile", "report"))
    parser.add_argument("--plan", type=Path, default=spec.PLAN)
    parser.add_argument("--videos", type=Path, default=Path("/workspace/videos"))
    parser.add_argument("--output", type=Path, default=spec.DIR / "out")
    parser.add_argument("--dry-run-stub", action="store_true")
    args = parser.parse_args()
    if args.action == "freeze":
        print(json.dumps(spec.freeze(), indent=2))
        return
    plan = spec.validate(spec.read(args.plan))
    if args.action == "audit":
        print(json.dumps(spec.audit(plan), indent=2))
    elif args.action == "stage":
        video.stage(plan, args.videos)
    elif args.action == "run":
        run(plan, args.videos, args.output, args.dry_run_stub)
    elif args.action == "profile":
        profile(plan, args.output)
    else:
        from phase63.report import write_report

        write_report(plan, args.output)


if __name__ == "__main__":
    main()
