# Phase 6.2A · Can a frozen verifier find the right occurrence?

**Keep the first fused retrieval result. Stop before QA replay and training.** On 123 development questions from 13 LVBench videos, the fused index selected a reference window 39 times. Qwen3-VL-4B-Instruct selected one 29 times from five candidates and 32 times from ten. With ten choices it corrected 9 misses and lost 16 existing hits. The ten-choice target was 49.

This tests one part of the proposed video memory system. Given a reusable index and a limited set of previews, can the reader locate the occurrence worth inspecting in detail? A hit means one of eight bin midpoints in the chosen 20-second interval lies within five seconds of the annotated interval. The experiment measures localization only. It leaves answer accuracy and the value of a learned memory writer open.

## Where the misses occur

The [frozen protocol](../phase62a_local/README.md) uses natural lists generated without references. Each candidate contributes two chronological images at its center ±5 seconds. The top five are the first five of the top ten. All 123 questions count, including those whose lists miss the reference entirely.

| Primary selection | Hits | Kept of 39 | Fixed | Lost | Hits on 37 historical recoverable cases | Hits on 89 cases without an OCR cue |
|---|---:|---:|---:|---:|---:|---:|
| Fusion rank 1 | 39 | 39 | 0 | 0 | 6 | 24 |
| Five independent yes/no judgments | 27 | 21 | 6 | 18 | 4 | 18 |
| Five compared jointly | 29 | 25 | 4 | 14 | 3 | 19 |
| Ten compared jointly | 32 | 23 | 9 | 16 | 5 | 22 |
| Five jointly, question removed | 20 | 16 | 4 | 23 | 3 | 16 |
| Five jointly, question shuffled within video | 21 | 16 | 5 | 18 | 4 | 16 |

The ten-candidate lists covered 81 references. Of the 84 cases Fusion missed at rank one, 42 had no correct candidate in the ten. Of the other 42, Qwen recovered 9 and missed 33. The two preview timestamps overlapped the reference tolerance in 80 of those 81 covered lists. Timestamp overlap alone cannot establish that a particular image shows legible or discriminating evidence.

**Even perfect fallback would miss the targets for the primary ordering.** If a selector could consult ground truth and choose between Fusion rank one and Qwen's single pick, its ceiling would equal 39 plus the number of new hits. This post hoc bound is 43 at five candidates and 48 at ten, below 46 and 49. It applies only to those fixed pairs of picks. A rule that can select a third window has different limits.

## Does Qwen use the question?

Joint comparison at five beats both query controls and requires 46.05 ms of batch-amortized prefill per question versus 61.45 ms for five independent judgments. Both methods use the same images. This timing excludes shared decode and vision work.

Changing only the question and answer options changed the pick in 33 of 43 directed swaps. Both selections were correct in just 4 pairs. Repeating with different slots and labels gave 8 joint successes. Only 2 pairs succeeded under both permutations, both from one video. The 43 pairs share 31 source lists, so the counts are descriptive.

The ordinary five- and ten-candidate picks were identical across orderings in only 60 and 50 of 123 cases, respectively. The repeat scored 32 and 25 hits. We keep the first ordering as primary. The paired video bootstrap interval for ten versus Fusion spans −12.5 to +2.1 percentage points. The decision follows the predefined development thresholds and makes no claim of a population-wide decrease.

## Response-format sensitivity

After the [primary run](out/phase62a_summary.md) we found that only 3.82% and 1.71% of next-token probability, at the median, went to the allowed letters after `Answer:`. We specified one [follow-up](format_check/phase62a_summary.md) in `f25eaf8` before collecting its scores. The scoring prefix became `Answer: Candidate`. The original next-token distribution was also recorded one position earlier.

| First ordering | Most likely next token was “Candidate” | Median total probability of allowed labels after the word | Hits | Fixed / lost | Perfect fallback ceiling |
|---|---:|---:|---:|---:|---:|
| Five candidates | 118/123 | ≈100% | 29 | 5 / 15 | 44 |
| Ten candidates | 122/123 | ≈100% | 27 | 8 / 20 | 47 |

The extra word resolved the low probability assigned to the labels. Neither selection threshold was reached. In the follow-up, 8 and 6 swaps succeeded under the two orderings, with 4 shared successes from one video. The original run remains primary.

## Execution and verification

| Prime RTX PRO 6000 spot run | Frozen code | Model load and evaluation | Sandbox lifetime | Final charge |
|---|---|---:|---:|---:|
| Primary | `dbf1eef` | 320.3 s | 385.9 s | $0.2141 |
| Response-format check | `f25eaf8` | 258.5 s | 325.6 s | $0.1805 |

Both sandboxes terminated after download and checksum verification. Prime billed **$0.3946 total** against a $0.60 cap. Both runs used Transformers 4.57.6. Each passed six native Hugging Face parity examples with zero maximum absolute difference in candidate log probabilities. The original log probabilities matched exactly across all 615 independent judgments and 1,070 listwise trials at the original response boundary.

Each run requested 1,810 distinct video timestamps. Random access required 1,747 seeks and 119,143 decoded frames, with zero fallback frames and at most 36.71 ms timestamp error. Replacing the requested times with the actual decoded times changed zero preview hit flags. Eleven of 13 files contained an audio track with detectable activity. No audio was supplied to Qwen. No ASR, training, QA replay, or confirmation-set evaluation ran.

To verify from the repository root with the checked-in data and no model weights, run the following commands.

```sh
python scripts/eval_phase62a_verifier.py audit
python scripts/eval_phase62a_verifier.py report
python scripts/eval_phase62a_verifier.py report --output results/phase62a_prime_rtx6000/format_check
python -m pytest -q tests/test_phase62a_verifier.py
```

Each result directory contains the raw trials, timing and decode metadata, a run log, and the generated Markdown and JSON summaries. The [protocol](../phase62a_local/README.md) documents the gate definitions, input provenance, and GPU replay procedure.
