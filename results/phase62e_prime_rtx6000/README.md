# Phase 6.2 · Can better previews help Qwen find the right moment?

**Keep Fusion as the default first choice.** On 123 LVBench development questions, the index alone found the annotated moment 39 times. Giving Qwen eight large frames from each of ten possible clips raised its score from 32 to 34 at 16 times the visual token count. That leaves it five hits behind Fusion.

The original project asks how to preserve enough information to find an important detail later. Here the index had already put a correct clip in the first ten for 81 questions. This [follow-up to Phase 6.2A](../phase62a_prime_rtx6000/README.md) changed what Qwen could see while holding those lists fixed. It measures localization of a 20-second clip. A correct selection does not establish that the model could answer the question.

## Where the extra evidence helped

The [frozen comparison](protocol.md) uses ten clips, the first ordering and the original `Answer:` scoring position. The repeat changes both the order and the candidate letters. The last two columns compare the first ordering with Fusion.

| Frames per clip | Relative visual tokens | First order | Repeat | Fusion misses rescued | Fusion hits lost |
|---|---:|---:|---:|---:|---:|
| 2 small | 1× | 32 | 25 | 9 | 16 |
| 8 small | 4× | 30 | 30 | 6 | 15 |
| 2 large | 4× | 27 | 25 | 9 | 21 |
| 8 large | 16× | 34 | 28 | 9 | 14 |

**The richest preview made fewer costly overrides.** It kept 25 of Fusion’s 39 hits and recovered 9 of the 42 misses with a correct alternative available. The other 42 misses had no correct clip to choose. Relative to Qwen’s two small frames, it fixed 11 cases and lost 9. The net gain of 1.6 percentage points has a 95% interval from −5.0 to +7.8 points when resampling the 13 videos.

**At the same visual token count, eight small frames beat two large frames.** The margin was 3 hits in the main comparison and 5 on repeat. The direction held across both list lengths, both orders and both scoring positions. These eight comparisons share questions and every paired interval includes zero.

On the 84 questions from sources at least 720 pixels tall, two small and eight large frames each scored 23. The net gain of two came from the 39 questions on four 360p videos, where enlarging an image cannot restore missing detail.

**The result depends on how the choices are presented.** With eight large frames, Qwen picked the same clip in both orders on only 40 of 123 questions. At the alternative `Answer: Candidate` scoring position, richer previews improved the first ordering from 27 to 39, tying Fusion, and the repeat from 26 to 32. No configuration beat 39. None reached the earlier targets of 46 hits with five clips or 49 with ten.

## What this means for the next experiment

With just two frames, 80 of the 81 lists containing a correct clip already had a sampled timestamp within five seconds of the annotated interval. Eight frames brought this to 81. A timestamp near an event does not tell us whether the frames show what distinguishes it. We showed ordered stills without audio.

I would next test whether Qwen can distinguish **two similar occurrences**. Give it Fusion’s first pick and a competing clip, hide their ranks and reverse their order. Count rescues and lost hits separately. Start with eight small frames. This isolates whether Qwen can recognize the relevant change before spending more on storing or enlarging previews.

## Run record

One Prime RTX PRO 6000 spot sandbox ran for 1,328.3 seconds and cost **$0.7342**. Model loading and evaluation took 1,257.7 seconds. The sandbox terminated after all three downloads passed SHA-256 verification. No training, downstream question answering or confirmation-set evaluation ran.

The GPU used the code and blinded inputs from `f05a07b`. All 578 baseline trials matched the archived scores exactly at each scoring position. All eight checks against native Qwen scoring also matched. The local report checks the ten candidate letters used here. The earlier yes/no control had two additional tokens. An independent check reproduced all 32 sets of selections and all 48 paired contrasts from the raw scores and timestamps.

The [full tables](out/summary.md) cover both list lengths, swapped questions and timings. The [machine-readable report](out/summary.json) contains per-question selections and per-video differences. The [raw scores](out/scores.jsonl), [run metadata](out/run.json) and [GPU log](out/run_phase62e.log) are included.

To rebuild the tables from the repository root with no model weights, use the following commands.

```sh
python scripts/eval_phase62_evidence.py report
python -m pytest -q tests/test_phase62_evidence.py tests/test_phase62a_verifier.py
```
