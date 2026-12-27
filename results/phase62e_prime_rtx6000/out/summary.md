# Phase 6.2 · Can richer previews identify the correct occurrence?

This development experiment measures reference localization on the same 123 questions from 13 videos. The fused index gets 39 hits at rank one. Five and ten candidates cover 66 and 81 references. Each 20-second window is judged with the same eight-midpoint rule in every condition. The verifier saw two or eight frames per window. No answer generation was evaluated.

The main comparison uses ten candidates, the first slot ordering (p0), and the original `Answer:` boundary. The second ordering (p1) and `Answer: Candidate` boundary are reported separately. Eight smaller frames and two larger frames require the same visual token count.

## Original scoring

| Choices | View | Hits p0 | Hits p1 | Same pick | Fusion hits kept | Fixed / lost vs Fusion | Recovered / 37 | No OCR / 89 | Shown hits | Label mass |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2_low | 29 | 32 | 60 | 25 | 4 / 14 | 3 | 19 | 28 | 0.038 |
| 5 | 8_low | 31 | 38 | 58 | 24 | 7 / 15 | 6 | 19 | 31 | 0.020 |
| 5 | 2_high | 30 | 34 | 65 | 21 | 9 / 18 | 4 | 20 | 28 | 0.077 |
| 5 | 8_high | 35 | 32 | 45 | 23 | 12 / 16 | 6 | 25 | 35 | 0.018 |
| 10 | 2_low | 32 | 25 | 50 | 23 | 9 / 16 | 5 | 22 | 29 | 0.017 |
| 10 | 8_low | 30 | 30 | 44 | 24 | 6 / 15 | 6 | 19 | 30 | 0.005 |
| 10 | 2_high | 27 | 25 | 53 | 18 | 9 / 21 | 5 | 18 | 24 | 0.030 |
| 10 | 8_high | 34 | 28 | 40 | 25 | 9 / 14 | 6 | 23 | 34 | 0.006 |

All counts use the first order unless marked. Shown hits require a decoded preview timestamp inside the reference tolerance. Label mass is the median sum of allowed letter probabilities over the full vocabulary. The historical no-OCR and recoverable subsets overlap.

### Paired changes at ten candidates

| First view vs second | Gained / lost | Net hits p0 | Net hits p1 | Change p0 (pp) | 95% interval (pp) | Videos up / down | Worst net omitting one video |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8_low vs 2_low | 5 / 7 | -2 | +5 | -1.6 | [-6.2, +2.8] | 2 / 3 | -3 |
| 2_high vs 2_low | 5 / 10 | -5 | +0 | -4.1 | [-9.2, +0.9] | 2 / 6 | -6 |
| 8_high vs 2_low | 11 / 9 | +2 | +3 | +1.6 | [-5.0, +7.8] | 6 / 4 | +0 |
| 8_low vs 2_high | 10 / 7 | +3 | +5 | +2.4 | [-0.9, +6.4] | 4 / 1 | +2 |
| 8_high vs 2_high | 14 / 7 | +7 | +3 | +5.7 | [+1.0, +10.5] | 6 / 1 | +5 |
| 8_high vs 8_low | 7 / 3 | +4 | -2 | +3.3 | [-1.5, +7.5] | 5 / 2 | +2 |

Intervals use 10,000 paired bootstrap draws over videos. The contrasts share questions and are exploratory. Per-video differences and all five-candidate contrasts are in the JSON file.

### Swapping the question while holding the five clips fixed

| View | Both previews covered | Changed p0 | Both right p0 | Changed p1 | Both right p1 | Both right in both orders |
|---|---:|---:|---:|---:|---:|---:|
| 2_low | 39 | 33 | 4 | 34 | 8 | 2 |
| 8_low | 43 | 26 | 11 | 30 | 10 | 4 |
| 2_high | 39 | 32 | 9 | 38 | 7 | 4 |
| 8_high | 43 | 28 | 15 | 29 | 7 | 3 |

There are 43 directed pairs with disjoint reference windows. They share 31 source lists. Joint success means that the original and swapped questions both led to a correct selection.

## Response-format sensitivity

| Choices | View | Hits p0 | Hits p1 | Same pick | Fusion hits kept | Fixed / lost vs Fusion | Recovered / 37 | No OCR / 89 | Shown hits | Label mass |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2_low | 29 | 30 | 70 | 24 | 5 / 15 | 4 | 19 | 28 | 1.000 |
| 5 | 8_low | 33 | 35 | 62 | 25 | 8 / 14 | 6 | 21 | 33 | 1.000 |
| 5 | 2_high | 28 | 29 | 68 | 21 | 7 / 18 | 5 | 18 | 26 | 1.000 |
| 5 | 8_high | 32 | 35 | 60 | 22 | 10 / 17 | 6 | 21 | 32 | 1.000 |
| 10 | 2_low | 27 | 26 | 69 | 19 | 8 / 20 | 5 | 19 | 23 | 1.000 |
| 10 | 8_low | 33 | 35 | 60 | 26 | 7 / 13 | 6 | 21 | 33 | 1.000 |
| 10 | 2_high | 31 | 29 | 69 | 18 | 13 / 21 | 6 | 22 | 28 | 1.000 |
| 10 | 8_high | 39 | 32 | 50 | 28 | 11 / 11 | 8 | 24 | 39 | 1.000 |

All counts use the first order unless marked. Shown hits require a decoded preview timestamp inside the reference tolerance. Label mass is the median sum of allowed letter probabilities over the full vocabulary. The historical no-OCR and recoverable subsets overlap.

### Paired changes at ten candidates

| First view vs second | Gained / lost | Net hits p0 | Net hits p1 | Change p0 (pp) | 95% interval (pp) | Videos up / down | Worst net omitting one video |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8_low vs 2_low | 13 / 7 | +6 | +9 | +4.9 | [-2.6, +12.5] | 6 / 2 | +2 |
| 2_high vs 2_low | 8 / 4 | +4 | +3 | +3.3 | [+0.0, +7.0] | 5 / 1 | +3 |
| 8_high vs 2_low | 20 / 8 | +12 | +6 | +9.8 | [+2.5, +16.9] | 8 / 2 | +7 |
| 8_low vs 2_high | 13 / 11 | +2 | +6 | +1.6 | [-6.6, +9.0] | 4 / 3 | -1 |
| 8_high vs 2_high | 18 / 10 | +8 | +3 | +6.5 | [-3.1, +14.3] | 6 / 2 | +4 |
| 8_high vs 8_low | 10 / 4 | +6 | -3 | +4.9 | [-1.1, +9.5] | 6 / 1 | +4 |

Intervals use 10,000 paired bootstrap draws over videos. The contrasts share questions and are exploratory. Per-video differences and all five-candidate contrasts are in the JSON file.

### Swapping the question while holding the five clips fixed

| View | Both previews covered | Changed p0 | Both right p0 | Changed p1 | Both right p1 | Both right in both orders |
|---|---:|---:|---:|---:|---:|---:|
| 2_low | 39 | 34 | 8 | 36 | 6 | 4 |
| 8_low | 43 | 33 | 16 | 36 | 15 | 8 |
| 2_high | 39 | 37 | 9 | 37 | 7 | 5 |
| 8_high | 43 | 35 | 14 | 29 | 13 | 9 |

There are 43 directed pairs with disjoint reference windows. They share 31 source lists. Joint success means that the original and swapped questions both led to a correct selection.

## Image detail and cost

Each large preview doubles both dimensions. Four videos have 360-pixel source height, so scaling them up cannot recover absent information. Nine videos have source height of at least 720 pixels. The following rows use the primary ten-candidate comparison.

| View | Source ≥720p / 84 | Source 360p / 39 | Lists with a preview hit | Mean visual tokens | Prepare ms | Prefill ms |
|---|---:|---:|---:|---:|---:|---:|
| 2_low | 23 | 9 | 80 | 1666 | 5.2 | 86.6 |
| 8_low | 21 | 9 | 81 | 6665 | 13.0 | 271.3 |
| 2_high | 18 | 9 | 80 | 6665 | 10.1 | 260.9 |
| 8_high | 23 | 11 | 81 | 26661 | 33.4 | 1552.4 |

The two scoring boundaries share a forward pass. Synchronized prefill timings omit shared decode, vision processing, and the diagnostic extra output projection. Batch size varies with prompt length. Timing is an amortized measurement per question.

## Replay and integrity

- direct baseline vs archive — exact scores for 578/578 trials, 0 changed picks, maximum absolute log probability difference 0.
- candidate baseline vs archive — exact scores for 578/578 trials, 0 changed picks, maximum absolute log probability difference 0.
- Baseline decoded times vs archive — 0 of 1810 changed, maximum shift 0.000 ms.
- Native vs cached scoring — 8 checks with matching selections, maximum absolute log probability difference 0.
- 2,312 trials with 17,168,000 visual tokens from 7,558 timestamp requests. Maximum frame error was 40.71 ms across 370,980 decoded frames and 1,562 seeks.
- NVIDIA RTX PRO 6000 Blackwell Server Edition, 1257.7 s including model load, peak allocation 22.33 GiB.

See the [frozen protocol](../protocol.md) for the planned contrasts and scope.
