# Phase 6.2 · Two-clip discrimination

This development experiment follows the [preview study](../phase62e_prime_rtx6000/README.md). Can the same frozen Qwen3-VL-4B-Instruct model recognize which of two candidate intervals covers a requested event when the correct interval is available? Does that ability carry over to a choice available at query time? We measure localization only. No training, answer generation, audio, external OCR or confirmation data enters this experiment.

## Construction frozen before inference

Use the unchanged [Fusion top ten](../phase62a_local/candidates.json) for the 123 development questions from 13 videos. A hit uses the original localization definition. At least one of the eight equal-bin midpoints in the 20-second clip must lie within five seconds of the annotated interval. The definition is independent of the frames shown.

- **Diagnostic.** Keep Fusion’s first clip. From ranks 2 through 10 take the highest-ranked clip with the opposite hit status. This intentionally uses annotations to choose a competitor, never to invent a window. It yields 81 questions with one valid choice each. Fusion starts right on 39 and wrong on 42. The other 42 questions have no valid clip in the ten and are excluded from this comparison.
- **Natural.** Use the original top two on all 123 questions, without consulting annotations to choose either clip. Only the first is valid on 33, only the second on 15, both on 6 and neither on 69. These choices can yield at most 54 hits, compared with Fusion’s 39.
- The cohorts share 48 pairs. Evaluate the 156 unique pairs once each. The diagnostic is a conditional test of discrimination, with an easier availability assumption than retrieval. The top-two result measures practical utility on this development cohort.

The GPU receives [pairs.json](pairs.json) with question text, answer options, video IDs, file sizes, two centers per pair and control mappings. Centers are stored chronologically. It receives no rankings, retrieval scores, reference intervals, answers or cohort membership. The model sees only the prompt, question and options where applicable, two letter labels and the images. No clip identifiers or times are included in the prompt.

## Conditions

Render the same small, letterboxed images as before. The main view uses eight ordered stills at offsets −8.75, −5, −3, −1, +1, +3, +5, +8.75 seconds. The two-frame comparison uses −5 and +5 seconds. Each trial compares two clips. All four presentations of one pair and condition share a batch.

1. Randomize which clip appears first with the frozen pair ID and seed 42, with labels A then B.
2. Reverse the two clips, keeping the letters tied to their positions.
3. Repeat the first presentation with labels B then A.
4. Reverse the clips with labels B then A.

The time order within each clip stays fixed. Crossed presentations separate position and letter preferences. A tie goes to the first displayed clip for forced choice. A tie never counts as permission to override Fusion.

For each pair, run eight frames with the correct question, two frames with the correct question, eight frames without the question or options, and eight with a different same-video question and options from the fixed derangement. Evaluate all four against the original reference. Separately, nine diagnostic pairs admit a second question whose interval is over 20 seconds from the original and whose unique valid choice is the opposite clip. Present that question and evaluate against its own reference. These 36 swap presentations bring the total to 2,532.

## Scoring and interpretation

Use the single leading-space letter token after `Answer: Candidate` as primary, chosen because the prior study found that this position assigned almost all probability to the permitted letters. Retain the simultaneous scores after `Answer:` as a sensitivity check. Check cached scoring against native inference for one four-presentation batch at each frame count. Record the probability mass and actual decoded timestamps.

The primary diagnostic score is the fraction correct averaged over all four presentations per question, then over the 81 questions. Any fixed letter or slot rule gets exactly 50%. Report each presentation separately, including hits kept, rescues and losses versus Fusion. Also count pairs correct on both A-then-B presentations and on all four. Report whether a clip stays selected across order changes with labels fixed, and across label changes with clips fixed.

Compare the main eight-frame score against chance, Fusion, two frames, no question and a shuffled question. Compute paired 95% percentile intervals from 10,000 bootstrap samples of the 13 videos with seed 42. Keep all questions and presentations for a sampled video together. These comparisons overlap. The nine swap examples are descriptive. Count successes on both questions in the same presentation and across all presentations.

On the natural top two, also evaluate a fixed conservative rule. Keep Fusion’s first result unless all four presentations strictly prefer its challenger. Report this rule for the diagnostic as context. The rule uses four model passes per question. No selection threshold, answer replay or training run will be chosen using these results.

To reproduce locally without pretrained weights, run `python scripts/eval_phase62_pairs.py audit` and then `python scripts/eval_phase62_pairs.py report`. For the GPU step use [the runner](run_phase62p_prime.sh) with a minimal source checkout and the frozen pair file. The local `freeze` command reconstructs that file and checks its digest before writing.
