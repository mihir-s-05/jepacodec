# Phase 6.2 · Evidence sufficiency on natural retrieval lists

This development diagnostic follows [Phase 6.2A](../phase62a_local/README.md). It asks whether temporal sampling or spatial detail helps the same frozen Qwen3-VL-4B-Instruct verifier recognize the correct occurrence. All four conditions use identical questions, answer options, candidate windows, labels and slot orders. No training, downstream question answering, audio, OCR or confirmation evaluation is included.

## Comparison fixed before the run

Use all 123 questions from 13 videos with the Phase 6.2A pinned input. Retain the top ten and the nested top five per question. Repeat both orderings and the 43 directed query swaps in every condition. This makes 578 decisions per condition and 2,312 total. No new windows are selected using annotations. The GPU receives no reference intervals, answer keys, published predictions or development manifest.

| View | Frames per 20 s window | Input on 16:9 / 4:3 | Visual tokens per window |
|---|---:|---|---:|
| 2_low | 2 | 384 × 224 / 320 × 256 | 168 / 160 |
| 8_low | 8 | 384 × 224 / 320 × 256 | 672 / 640 |
| 2_high | 2 | 768 × 448 / 640 × 512 | 672 / 640 |
| 8_high | 8 | 768 × 448 / 640 × 512 | 2688 / 2560 |

The two-frame view uses offsets −5 and +5 seconds. The eight-frame view retains that pair and adds −8.75, −3, −1, +1, +3, +8.75 seconds. The outer samples coincide with the endpoints of the original eight-midpoint localization test. Each image is rendered at both scales from the same decoded source frame. Low resolution retains the previous 640-pixel intermediate limit. High resolution uses 1024 pixels. Both use aspect-preserving letterboxing. Nine source videos are at least 720p. Report the other four separately because upsampling cannot restore absent detail.

Use the original question and label template with only the word indicating frame count changed. Record both possible scoring boundaries in one causal pass. The original `Answer:` distribution is the primary comparison with Phase 6.2A. `Answer: Candidate` gives the separate format-sensitivity result. Each continuation is a single leading-space letter token. Neither scores nor permutations are averaged. Test native versus cached scoring at both depths in every condition. Check the two-frame low-resolution replay against both archived runs.

## Interpretation

The primary outcome is reference localization on all 123 questions at depth ten, in the first ordering. As before, a hit requires at least one of the eight standard bin midpoints in the chosen window within five seconds of the reference, independent of which frames were shown. Report five-candidate results, repeat orderings, retention of the 39 Fusion hits, changes from the two-frame baseline, and joint swap successes separately.

Compare each richer condition against 2_low. Compare 8_low directly with 2_high at exactly equal visual token count. Also measure the effect of extra frames at high resolution and extra detail with eight frames. Bootstrap paired question-level differences by resampling the 13 source videos as clusters, 10,000 draws with seed 42. These are descriptive development intervals across overlapping contrasts. They do not certify a winner. Inspect whether effects persist across permutations, scoring boundaries and videos.

The prior targets of 46 and 49 hits at depths five and ten and retention of 35/39 are reference thresholds. This diagnostic does not repeat every Phase 6.2A control or authorize QA replay. Even a positive difference here still needs matched controls. A null result would be specific to the tested sampling, scales and verifier.

## Running

On the Prime GPU from the root of a minimal source archive, use `bash results/phase62e_prime_rtx6000/run_phase62e_prime.sh`. The script stages only the approved videos. Each video is checkpointed separately in the run metadata. After copying the output files to the local `out` directory, use `python scripts/eval_phase62_evidence.py report` to join the references and produce the tables. The report needs no weights.
