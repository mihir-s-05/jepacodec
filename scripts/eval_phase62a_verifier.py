#!/usr/bin/env python
"""Phase 6.2A. Freeze and report locally. Stage and run on a single GPU without evaluation labels."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phase62a import protocol as p

PIN = "15cb352f3d683a648d4ba20fecc787f58c85cda8d2489495865e1d13672604e9"


def load_plan():
    plan = json.loads(p.FROZEN.read_text(encoding="utf-8"))
    if p.digest(plan) != PIN:
        raise ValueError("Frozen input differs from the reviewed natural lists")
    return plan


def run(plan, directory, output, *, candidate_prefix=False):
    from phase62a.video import check_files, decode_video

    check_files(plan, directory)
    import torch
    import transformers
    from phase62a.prompts import trials
    from phase62a.qwen import MODEL, REVISION, Verifier

    torch.manual_seed(p.SEEDS[0])
    torch.set_num_threads(2)
    start = time.perf_counter()
    questions = plan["questions"]
    groups = list(p.grouped(questions).items())
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": MODEL,
        "revision": REVISION,
        "sha256": p.digest(plan),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "videos": {},
        "parity": [],
        "candidate_prefix": candidate_prefix,
    }
    # Decode ahead by one video. Only requested frames from the 13 development MP4s are materialized.
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        (output / "scores.jsonl").open("x", encoding="utf-8", newline="\n") as log,
    ):
        pending = pool.submit(decode_video, plan, groups[0][1], directory)
        verifier = Verifier.load(candidate_prefix=candidate_prefix)
        metadata.update(gpu=torch.cuda.get_device_name(), model_load_s=verifier.clock() - start)
        print(f"Model loaded in {metadata['model_load_s']:.1f}s on {metadata['gpu']}", flush=True)
        for n, (vid, ids) in enumerate(groups):
            images, index, info = pending.result()
            if n + 1 < len(groups):
                pending = pool.submit(decode_video, plan, groups[n + 1][1], directory)
            before = verifier.clock()
            frames = verifier.encode(images, index)
            info.update(vision_s=verifier.clock() - before, tokens_per_frame=frames.visual.shape[1])
            batches = defaultdict(list)
            for trial in trials(plan, ids):
                batches[(trial.arm, trial.perm)].append(trial)
            if n == 0:
                for arm in (p.POINT, p.FIVE, p.TEN):
                    parity = verifier.parity(batches[(arm, 0)][:2], questions, frames, images)
                    metadata["parity"].append(parity)
                    print(f"Native HF parity {parity}", flush=True)
            count = 0
            for (arm, _), batch in batches.items():
                # Fixed batch caps per depth. Charge actual padded and nonpadding tokens.
                limit = 32 if arm == p.POINT else 6 if arm == p.TEN else 12
                for offset in range(0, len(batch), limit):
                    rows = verifier.score(batch[offset : offset + limit], questions, frames)
                    for row in rows:
                        log.write(p.canonical(row) + "\n")
                    count += len(rows)
            log.flush()
            metadata["videos"][vid] = info
            metadata.update(
                token_ids=verifier.token_ids,
                peak_bytes=torch.cuda.max_memory_allocated(),
                elapsed_s=verifier.clock() - start,
            )
            p.write_json(output / "run.json", metadata)
            print(
                f"[{n + 1}/{len(groups)}] {vid}: {len(ids)} questions, {len(images)} frames, {count} "
                f"prefills, audio={len(info['audio'])}, elapsed={metadata['elapsed_s']:.1f}s",
                flush=True,
            )
            del images, frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "audit", "stage", "run", "report"))
    parser.add_argument("--embeddings-dir", type=Path, default=p.EMBEDDINGS)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--candidate-prefix", action="store_true", help="Post hoc listwise format check")
    parser.add_argument("--output", type=Path, default=p.RESULTS / "phase62a_prime_rtx6000/out")
    args = parser.parse_args(argv)
    if args.action == "freeze":
        p.freeze(args.embeddings_dir)
        return
    plan = load_plan()
    if args.action in {"stage", "run"} and not args.videos:
        parser.error("--videos required for stage and run")
    if args.action == "audit":
        print(json.dumps(p.audit(plan, p.dev_rows()[1]), indent=2))
    elif args.action == "stage":
        from phase62a.video import stage

        stage(plan, args.videos)
    elif args.action == "run":
        run(plan, args.videos, args.output, candidate_prefix=args.candidate_prefix)
    else:
        from phase62a.report import report

        report(plan, args.output)


if __name__ == "__main__":
    main()
