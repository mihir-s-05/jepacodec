# Experiment 1 · Does Fusion improve answers?

This is an exploratory development screen. The answer model is frozen Qwen3-VL-4B-Instruct, using the Phase 5B multiple-choice scorer (`answer_colon_space`). Only the 13 LVBench development videos are eligible. Evaluate the same 123 short-reference questions without explicit timestamps used for Phase 6.2 as the primary cohort. Also report all 190 development questions. These cohorts overlap. No confirmation examples, fine-tuning, answer-based routing, verifier or prompt search enter the experiment.

## Frozen inputs

Use Phase 6's saved 0.2 fps image and text features with the Phase 6.1A Fusion_qc_both rule. Compute a normalized similarity curve from each of the two SigLIP encoders using the question and all options, sum the curves and take non-overlapping 20-second windows. All top-ten centers on the 123 primary questions must reproduce Phase 6.2. The local plan digest (SHA-256 of sorted compact UTF-8 JSON) is `2c81a0cb6477a374aee984d68c7c6f7a1d58dfbad5b337253f282abe4415171a`.

Choose targets at equal bin midpoints within each time interval, then sort chronologically. The answerer sees only images and its original question and options. It never sees the layout, rank, times, labels or scores. Only the reference control uses annotations to select frames. The GPU plan contains those scheduled times without the answer key or raw annotation fields.

| Layout | Input to the answerer |
|---|---|
| P8 | Strong Phase 5B packed uniform control, 1,024 tokens. Depending on aspect ratio it packs six or eight frames. |
| U8 | Eight uniform frames over the full video, same rectangular encoding as all rows below. |
| F1 | Eight frames from the first retrieved window. |
| F2 | Four frames from each of the top two. |
| F4 | Two frames from each of the top four. |
| Hybrid | Four uniform global frames and two frames from each of the top two. |
| Matched shuffle | For each of F1, F2, F4 and Hybrid substitute the schedule from another question in the same video. Keep the recipient's question and options. |
| Oracle | Eight frames from the fixed 20 seconds centered on the reference midpoint, shifted to fit at boundaries. |

All rectangular layouts use the Phase 5B target of 128 visual tokens per frame with aspect-ratio rounding. These have exactly the same token count within a question. The existing primary shuffle is fixed. Additional questions use a seeded within-video cycle. For the one video with just one additional question, its donor is the first other ID in the video, so one donor is reused on the secondary cohort.

Score every question in all 11 conditions (2,090 predictions). Reuse question-independent visual computation for uniform layouts and share each retrieved visual bundle with its shuffled recipients. Shuffle layout order and genuine versus shuffled call order deterministically within each donor. Include a warm-up on both image representations. Save actual frame timestamps, decoder statistics, timing and all four candidate scores. Validate inputs and reconstruct choices locally using the first maximum, as in Phase 5B. Compare P8, U8 and Oracle with the matching prior runs.

## Outcomes and uncertainty

The main result is answer accuracy on the primary cohort. The prespecified comparison is F2 versus P8, with F2 versus its own shuffled version checking whether the question helped. F2 doubles the number of candidate moments while retaining four views of each. Report all layouts versus P8, matched U8 and their own shuffles. Use paired 95% percentile intervals from 10,000 resamples of whole source videos, seed 42, question-weighted. Also report a joint uncertainty band for the four layout gains over P8 from the 95th percentile of the largest absolute centered bootstrap error. Treat any winning layout as a development result. Look for at least five points over P8 and evidence of improvement over both P8 and its shuffle before recommending confirmation.

A timestamp hit means at least one actual decoded frame within five seconds of the annotated interval. Count all sampled frames including global anchors. Hits are a diagnostic. Report paired rescues and losses in answers separately. Inspect changes in answers when new schedules cover more events. Include the earlier 37 recoverable cases only as a descriptive subset.

## Cost

Report the separate costs of ingesting a video, finding windows, decoding frames, vision encoding and answer scoring. Use recorded per-video decode and both image encoder times from the existing Phase 6 index, time its normalization and lookup locally on a single CPU thread, and benchmark the two text encoders on Prime per query including the four options. Reuse the frozen embeddings for ranking regardless of the timing run. Measure complete frame acquisition including resizing separately from the underlying decode and ViT timers. Warm-cache uniform QA reuses the same visual tokens for all questions. Charge retrieval the full acquisition of its eight frames for each question, even when the experiment shares those frames between actual and shuffled trials. Hybrid re-decodes global frames. Report measured timings and a modeled amortized comparison, with startup, model loading, one-time transfers and disk persistence excluded. No claim of matched total compute follows from matching answer tokens.

## Reproduction

With the previous local feature cache, run `python scripts/eval_phase63_qa.py freeze`. Without it, use the checked-in plan and `python scripts/eval_phase63_qa.py audit`. The Prime script starts at the repository root in a clean sandbox. Run `bash results/phase63_prime_rtx6000/run_phase63_prime.sh`. Copy the output files from `/workspace/out` to the local result directory's `out` folder. Run `python scripts/eval_phase63_qa.py report` locally to join labels and score.
