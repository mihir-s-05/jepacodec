# Phase 6.2A protocol

This is a development diagnostic of reference localization. It does not score multiple-choice answers. No training, ASR, OCR rescoring, QA replay, or confirmation evaluation is part of this run.

## Frozen inputs

The 123 development IDs come from the completed Phase 6.1B cohort. The four answer options and question come from the Phase 5A development manifest. For each encoder, score the Phase 6.0 saved frame embeddings with the Phase 6.1A question-plus-options probes. Standardize each curve across that video, sum the two curves, and apply the original peak/top-three pooling and 20-second nonmaximum suppression. Keep the first ten windows. The five-candidate list is the prefix of that list.

Candidate generation never receives reference intervals, answers, historical distractors, or correctness. After ranking, the local evaluator uses reference intervals to define a separate swap intervention. Historical failure and OCR tags are diagnostic strata only. The frozen input contains the natural lists, scores, question text, options, video metadata and query assignment IDs. Its canonical SHA-256 is pinned in the entry point. The GPU archive excludes benchmark manifests, previous predictions, and embeddings. Only the thirteen allowlisted MP4s are extracted from the two LVBench archives.

## Inference and checks

- Use the pinned Qwen3-VL-4B-Instruct revision in `scripts/phase62a/qwen.py` under Transformers 4.57.6. Use the two frames at center minus and plus five seconds. Letterbox to an aspect-matched grid of about 80 merged tokens per frame. The 16:9 videos use 384 × 224 and the 4:3 videos use 320 × 256.
- Read single-token log probabilities after the `Answer:` prefix, including the leading space in each continuation. Check the token boundary for every prompt and report probability mass under the full vocabulary. Validate the cached ViT and DeepStack path against native multi-image inference before the main pass.
- For five candidates, score each interval independently by log P(Y) minus log P(N). Compare with jointly choosing a label from the same ten images. Also evaluate ten candidates jointly. No ranks, timestamps, scores, ground truth, or previous answers appear in prompts.
- Shuffle slots and labels independently using seeds 42 and 2026. Treat the first run as primary and report the repeat separately. Break ties by displayed order. The independent arm uses the primary order only to break ties.
- Run matched five-candidate controls with no query and with a same-video derangement of the complete question and options. Score both against the original target. For 43 directed pairs across 31 sources, swap to another question whose reference is over 20 seconds away and has a disjoint set of valid windows in the source list. Reuse the original slots, labels and frames. Score against the new target and count joint successes. Thirty-nine pairs have timestamp coverage for both queries under two-frame sampling.
- Report the original Phase 6.1A hit criterion. At least one of eight bin midpoints in the selected 20-second interval must be within five seconds of the reference. Report two-frame coverage separately. Use all 123 questions including uncovered misses. Bootstrap paired hit differences by resampling videos 10,000 times with seed 42.

## Decision before inference

Advance requires all primary tests below. The numeric definitions of material advantage, comparable cost and slot sensitivity make the qualitative parts of the review explicit before collecting predictions.

| Criterion | Five candidates | Ten candidates |
|---|---:|---:|
| Hits / 123 | ≥46 | ≥49 |
| Retained fusion hits / 39 | ≥35 | ≥35 |
| Recoverable hits / 37 | ≥11 | ≥13 |
| Historical no-OCR hits / 89 | ≥29 | ≥29 |
| Improved videos | ≥5 | ≥5 |
| Net gain excluding any one video | Positive | Positive |
| Both permutations vs 39 | Positive | Positive |
| Difference between permutations | ≤5 hits | ≤5 hits |
| Maximum single label or slot share in either permutation | <50% | <50% |

Only the five-candidate arm has matched controls. Its primary result must beat both blind and shuffled queries by at least three hits each. It must also beat pointwise by at least three hits, or finish within one hit or better at ≥20% lower batch-amortized prefill time. The latter excludes shared decode and vision work, which are identical for the matched images. These are development criteria, not significance tests.

## Reproduction

Run from the repository root. The frozen inputs allow audit and report generation without model weights or the original embedding cache. Rebuilding candidates additionally requires the untracked Phase 6.0 embedding files and the original numerical environment. The checked-in file is authoritative for replay.

```sh
python scripts/eval_phase62a_verifier.py audit
python -m pytest -q tests/test_phase62a_verifier.py
# Optional local regeneration with the Phase 6.0 embeddings
python scripts/eval_phase62a_verifier.py freeze
# On an ephemeral GPU with the source archive and frozen inputs
bash results/phase62a_prime_rtx6000/run_phase62a_prime.sh
# Locally after copying scores.jsonl and run.json into results/phase62a_prime_rtx6000/out
python scripts/eval_phase62a_verifier.py report
```


## Response-format check after the primary run

The first run (`c9f7f0c`) put only 3.82% and 1.71% median vocabulary probability on the allowed listwise letters at five and ten candidates. Its primary result stands. A single follow-up within the original budget checks whether Qwen expects a word before the letter.

Pass `--candidate-prefix` to the Prime shell script. For listwise trials, supply `Answer: Candidate` in place of `Answer:` and score the same leading-space letter tokens. Read the previous position's distribution to count how often the word Candidate would have been first. All slots, labels, frame sampling, questions, prompts, and decision thresholds stay fixed. Repeat pointwise unchanged as a reproducibility check. Save the follow-up separately in `results/phase62a_prime_rtx6000/format_check` and regenerate its report with `python scripts/eval_phase62a_verifier.py report --output results/phase62a_prime_rtx6000/format_check`. Do not select between runs by ground-truth performance.
