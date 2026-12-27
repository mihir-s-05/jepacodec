# Does Fusion improve video question answering?

**One retrieved clip gave the highest answer accuracy on development data. Four clips covered more events.** With eight frames to spend, giving all eight to the top-ranked 20 seconds answered 60 of 123 primary questions correctly, 16 more than the packed uniform baseline. Splitting the same frames across four clips covered 24 additional events and answered two fewer questions correctly.

This is a development screen on 13 LVBench videos. The planned two-clip comparison was inconclusive, and the data do not establish a unique best layout. The confirmation split was untouched.

## The planned test

We froze the [protocol](protocol.md) and [frame schedules](plan.json) at `88e3fed` before running Qwen3-VL-4B-Instruct. The primary subset contains the same 123 questions as the [two-clip verifier study](../phase62p_prime_rtx6000/README.md). The question and four options feed Fusion. The answerer sees the original question and options in every condition. Each shuffled control substitutes frames retrieved for a different question about the same video.

**Two clips with four frames each (F2)** improved over packed uniform by 9.8 percentage points. It fixed 30 answers and lost 18. The paired 95% interval was −0.8 to +21.3 points. Compared with its shuffled control, the gain was 13.8 points with an interval of 0.0 to +27.9. This misses the planned requirement for intervals strictly above zero.

| Layout | Event hits out of 123 | Correct out of 123 | Accuracy | Matched shuffle | Accuracy on all 190 |
|---|---:|---:|---:|---:|---:|
| Packed uniform (P8) | 12 | 44 | 35.8% | — | 39.5% |
| Uniform eight frames (U8) | 11 | 41 | 33.3% | — | 35.3% |
| One clip × eight frames (F1) | 39 | 60 | 48.8% | 28.5% | 50.0% |
| Two clips × four frames (F2) | 54 | 56 | 45.5% | 31.7% | 46.8% |
| Four clips × two frames (F4) | 63 | 58 | 47.2% | 34.1% | 47.9% |
| Four global frames and two from each of two clips | 54 | 58 | 47.2% | 33.3% | 47.9% |
| Annotated 20-second window | 123 | 82 | 66.7% | — | 63.2% |

An event hit requires a decoded frame within five seconds of the reference. P8 packs six or eight frames into 1,024 tokens. All other layouts use eight frames with identical rectangular encoding per question, averaging 951 visual tokens over all 190 questions. The larger cohort includes every primary question.

## How much evidence supports one clip?

- F1 improved on P8 by **13.0 points**. It fixed 32 answers and lost 16. Its individual video-bootstrap interval was +1.9 to +25.6 points. Accounting for all four layout comparisons with P8 widened this to **−1.1 to +27.1**. Against its own shuffle, F1 gained 20.3 points (+7.3 to +36.0).
- Seven videos improved, two declined and four tied. One documentary (`aJI8XTa_DII`) accounted for eight of the 16 net gains. Omitting it left 47 correct for F1 and 39 for P8 across 107 questions. The advantage stayed positive when any one video was omitted.
- On the overlapping 190-question cohort, F1 answered 95 correctly versus 75 for P8. On the primary subset the simpler [Phase 5B](../phase5b_prime_rtx6000/out/phase5b_lvbench_dev/phase5b_summary.md) Index8 answered 52 correctly. F1's 6.5-point improvement over Index8 had a paired interval of −3.7 to +16.2. The comparison with Index8 including answer options was also inconclusive.

## Why more coverage did not yield more answers

F4 kept all 39 events reached by F1. On those questions, F1 answered 27 correctly and F4 answered 21. Among the 24 additional events F4 reached, it fixed five answers and lost three. On the 60 questions where both missed, it fixed nine and lost seven. Combined, that is a net loss of two answers. The F4 minus F1 interval was −10.1 to +7.5 points.

A hit can still miss the precise instant. In the birdhouse counting question (`lvbench_S8vPx-u9p_A_599`), the annotation spans 353–357 seconds. F1 included 353.76 seconds and answered correctly. F4's nearest frames were at 350 and 360 seconds. Both layouts earned a hit, and only F1 had a frame inside the annotation. Even among the 28 primary questions where both had a frame strictly inside or on the annotation, F1 answered 19 correctly and F4 answered 15. These are post-run descriptions. They do not separate effects of temporal detail, distractors or answer variability.

## Cost and decision

With the index ready, F1 took an estimated **986 ms per question** versus **186 ms** for cached P8. Decoding alone averaged 623 ms for F1. Building the dual index averaged 37.8 seconds per video versus 1.19 seconds to prepare P8. At the observed reuse rate of 190 questions over 13 videos, the estimates were 3.57 seconds and 0.27 seconds per question. The cost model combines archived Prime ingestion timings, single-thread CPU lookups and new GPU measurements for text encoding, decoding, vision and answering. The [time breakdown](out/summary.md) includes all layouts.

Keep F1 as a candidate for an independent accuracy check. The development data give no reliable advantage to spreading the same budget across more clips. The current implementation also has no latency advantage over cached uniform sampling.

## Reproduction and audit

The Prime RTX PRO 6000 spot sandbox ran for 21 minutes 38 seconds and cost $0.7175. It terminated after all [four downloads](out/SHA256SUMS) passed verification. All 570 control predictions reproduced every option score exactly from Phase 5A (U8) and Phase 5B (P8 and fixed 20-second oracle). There were no fallback frames. The largest timestamp error was 0.041 seconds.

The [raw scores](out/records.jsonl), [run metadata](out/meta.json), [text timings](out/query_costs.json), [index timings](index_costs.json) and [run log](out/run_phase63.log) support the [paired results](out/summary.md) and [machine-readable report](out/summary.json). From the repository root, these commands use only local files and require no model weights.

```sh
python scripts/eval_phase63_qa.py audit
python scripts/eval_phase63_qa.py report
python -m pytest -q tests/test_phase63_qa.py
```
