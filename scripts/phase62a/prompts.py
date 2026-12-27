"""Create and score blinded trials with chronological images in each slot."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from jepacodec.oracle.taylor import (
    scoring_prefix_and_candidates,
    verify_continuation_tokenization,
)

from .protocol import BLIND, FIVE, POINT, SEEDS, SHUFFLE, SWAP, TEN, slot_order

PROTOCOL = "answer_colon_space"
GOAL = (
    "Select video evidence, without answering the question. Two frames from each short "
    "interval are shown in chronological order. Look for direct visual evidence of the "
    "specific event, action, object state or identifier needed to answer the question."
)


@dataclass(frozen=True)
class Trial:
    source: str
    query: str | None
    arm: str
    perm: int
    order: tuple[int, ...]  # slot -> zero-based index in the source retrieval list
    labels: str  # slot -> single visible label, randomized separately from rank

    def record(self):
        return {**asdict(self), "order": list(self.order)}

    def key(self):
        return self.source, self.query, self.arm, self.perm, self.order

    def content(self, questions, *, n_frames=2):
        # Only the question and options pass into the text. No IDs, ranks, scores, or timestamps.
        count = {2: "Two", 8: "Eight"}[n_frames]
        pieces = [{"type": "text", "text": GOAL.replace("Two frames", f"{count} frames")}]
        if self.query is not None:
            q = questions[self.query]
            options = "\n".join(f"- {text}" for text in q["choices"])
            pieces.append(
                {"type": "text", "text": f"\nQuestion: {q['question']}\nPossible answers:\n{options}\n"}
            )
        if self.arm == POINT:
            pieces.extend({"type": "image"} for _ in range(n_frames))
            instruction = (
                "Does this interval contain strong direct evidence for answering the question? "
                "Return Y for yes or N for no."
            )
        else:
            for label in self.labels:
                pieces.append({"type": "text", "text": f"\nCandidate {label}:\n"})
                pieces.extend({"type": "image"} for _ in range(n_frames))
            instruction = (
                "Several candidates may share a setting or people. Choose the single strongest "
                "evidence interval. Return only its candidate label."
            )
        pieces.append({"type": "text", "text": "\n" + instruction})
        return [{"role": "user", "content": pieces}]


def trials(plan, ids):
    for eid in ids:
        for i in slot_order(eid, 5, 0):
            yield Trial(eid, eid, POINT, 0, (i,), "YN")
        for p, seed in enumerate(SEEDS):
            for depth in (5, 10):
                order = tuple(slot_order(eid, depth, p))
                letters = list("ABCDEFGHIJ"[:depth])
                random.Random(f"labels/{seed}/{eid}/{depth}").shuffle(letters)
                labels = "".join(letters)
                if depth == 10:
                    yield Trial(eid, eid, TEN, p, order, labels)
                else:
                    yield Trial(eid, eid, FIVE, p, order, labels)
                    yield Trial(eid, plan["shuffled"][eid], SHUFFLE, p, order, labels)
                    yield Trial(eid, None, BLIND, p, order, labels)
                    for other in plan["swaps"][eid]:
                        yield Trial(eid, other, SWAP, p, order, labels)


def prompt(processor, trial, questions, *, candidate_prefix=False, n_frames=2):
    chat = processor.apply_chat_template(
        trial.content(questions, n_frames=n_frames), tokenize=False, add_generation_prompt=True
    )
    prefix, candidates = scoring_prefix_and_candidates(trial.labels, PROTOCOL)
    if candidate_prefix and trial.arm != POINT:
        # Preserve the original response boundary so its distribution is observable one position earlier.
        label_ids(processor.tokenizer, chat + prefix, [" Candidate"])
        prefix += " Candidate"
    return chat + prefix, candidates


def label_ids(tokenizer, prefix, candidates):
    check = verify_continuation_tokenization(tokenizer, prefix, candidates)
    ids = check["candidate_ids"]
    if not check["valid"] or any(len(row) != 1 for row in ids) or len({row[0] for row in ids}) != len(ids):
        raise ValueError(f"Invalid single-token label boundary for {candidates}")
    return [row[0] for row in ids]


def candidate_mass(logprobs):
    if not all(math.isfinite(lp) and lp <= 0 for lp in logprobs):
        raise ValueError("Nonfinite or unnormalized candidate log-probability")
    mass = sum(math.exp(lp) for lp in logprobs)
    if not 0 < mass <= 1.00001:
        raise ValueError(f"Invalid candidate probability mass {mass}")
    return mass
