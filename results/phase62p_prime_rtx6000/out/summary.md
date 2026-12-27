# Phase 6.2 · Can Qwen choose between two clips?

Correctness means selecting a 20-second clip near the reference event. The diagnostic includes 81 questions with exactly one valid choice. The natural test uses the first two retrieval results on all 123 questions. The [protocol](../protocol.md) defines the cohorts, controls and prespecified rule.

Each column P0 through P3 counts hits on the same questions. P0 and P1 show labels A then B with the two clips reversed. P2 and P3 repeat those orders with labels B then A. The primary score averages correctness over the four presentations of each question before averaging over questions.

## Primary scoring after `Answer: Candidate`

### One valid clip per pair · 81 questions

| Setting | P0 | P1 | P2 | P3 | Mean hits | Accuracy | Both AB right | All four right | All four wrong | Same clip all four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 frames | 51 | 49 | 54 | 44 | 49.50 | 61.1% | 37 | 26 | 6 | 32 |
| 2 frames | 49 | 47 | 47 | 46 | 47.25 | 58.3% | 36 | 29 | 17 | 46 |
| No question | 43 | 38 | 41 | 36 | 39.50 | 48.8% | 21 | 18 | 19 | 37 |
| Different question | 38 | 37 | 35 | 43 | 38.25 | 47.2% | 26 | 18 | 23 | 41 |

Fusion starts with 39 hits. The following changes use eight frames with the correct question.

| Decision | Hits | Original hits kept | Rescues | Losses |
|---|---:|---:|---:|---:|
| P0 | 51 | 31 | 20 | 8 |
| P1 | 49 | 27 | 22 | 12 |
| P2 | 54 | 30 | 24 | 9 |
| P3 | 44 | 23 | 21 | 16 |
| Four-presentation mean | 49.5 | 27.75 | 21.75 | 11.25 |
| Override only if unanimous | 45 | 37 | 8 | 2 |

Holding the letters fixed and reversing the order kept the same clip in 94/162 comparisons. Changing the letters alone kept it in 118/162. Of 324 selections, 204 used the left slot, 128 used A and 0 tied. Median probability mass on the two letters was 1.0000.

| Paired comparison | Difference (percentage points) | 95% interval | Videos up / down |
|---|---:|---:|---:|
| Eight vs random choice | +11.11 | [+3.57, +17.33] | 9 / 4 |
| Eight vs Fusion | +12.96 | [+5.72, +23.36] | 11 / 1 |
| Eight vs two | +2.78 | [-5.77, +11.56] | 6 / 5 |
| Eight vs no question | +12.35 | [+2.65, +21.05] | 9 / 4 |
| Eight vs different question | +13.89 | [+2.99, +26.17] | 9 / 3 |
| Unanimous rule vs Fusion | +7.41 | [+2.13, +15.71] | 5 / 0 |

### Top two from Fusion · 123 questions

| Setting | P0 | P1 | P2 | P3 | Mean hits | Accuracy | Both AB right | All four right | All four wrong | Same clip all four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 frames | 40 | 35 | 43 | 29 | 36.75 | 29.9% | 31 | 24 | 72 | 45 |
| 2 frames | 39 | 33 | 42 | 34 | 37.00 | 30.1% | 30 | 28 | 77 | 65 |
| No question | 32 | 27 | 34 | 28 | 30.25 | 24.6% | 19 | 17 | 81 | 50 |
| Different question | 29 | 28 | 30 | 33 | 30.00 | 24.4% | 21 | 16 | 80 | 52 |

Fusion starts with 39 hits. The following changes use eight frames with the correct question.

| Decision | Hits | Original hits kept | Rescues | Losses |
|---|---:|---:|---:|---:|
| P0 | 40 | 33 | 7 | 6 |
| P1 | 35 | 28 | 7 | 11 |
| P2 | 43 | 31 | 12 | 8 |
| P3 | 29 | 24 | 5 | 15 |
| Four-presentation mean | 36.75 | 29 | 7.75 | 10 |
| Override only if unanimous | 40 | 37 | 3 | 2 |

Holding the letters fixed and reversing the order kept the same clip in 137/246 comparisons. Changing the letters alone kept it in 185/246. Of 492 selections, 305 used the left slot, 213 used A and 0 tied. Median probability mass on the two letters was 1.0000.

| Paired comparison | Difference (percentage points) | 95% interval | Videos up / down |
|---|---:|---:|---:|
| Eight vs random choice | +5.49 | [+0.69, +11.22] | 8 / 3 |
| Eight vs Fusion | -1.83 | [-5.15, +2.63] | 4 / 6 |
| Eight vs two | -0.20 | [-4.17, +3.46] | 5 / 4 |
| Eight vs no question | +5.28 | [+1.35, +10.35] | 8 / 2 |
| Eight vs different question | +5.49 | [+1.55, +9.38] | 9 / 3 |
| Unanimous rule vs Fusion | +0.81 | [-1.77, +3.97] | 2 / 1 |

### Same clips with opposite target questions

| Outcome across 9 pairs | P0 | P1 | P2 | P3 |
|---|---:|---:|---:|---:|
| Changed choice | 5 | 3 | 5 | 6 |
| Both choices correct | 5 | 2 | 5 | 4 |

Qwen got both questions right in all four presentations for 1 of 9 pairs.

## Sensitivity after `Answer:`

### One valid clip per pair · 81 questions

| Setting | P0 | P1 | P2 | P3 | Mean hits | Accuracy | Both AB right | All four right | All four wrong | Same clip all four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 frames | 52 | 50 | 50 | 41 | 48.25 | 59.6% | 34 | 13 | 4 | 17 |
| 2 frames | 46 | 44 | 47 | 49 | 46.50 | 57.4% | 27 | 18 | 10 | 28 |
| No question | 39 | 39 | 41 | 38 | 39.25 | 48.5% | 23 | 13 | 13 | 26 |
| Different question | 33 | 45 | 43 | 42 | 40.75 | 50.3% | 22 | 10 | 11 | 21 |

Fusion starts with 39 hits. The following changes use eight frames with the correct question.

| Decision | Hits | Original hits kept | Rescues | Losses |
|---|---:|---:|---:|---:|
| P0 | 52 | 30 | 22 | 9 |
| P1 | 50 | 27 | 23 | 12 |
| P2 | 50 | 27 | 23 | 12 |
| P3 | 41 | 22 | 19 | 17 |
| Four-presentation mean | 48.25 | 26.5 | 21.75 | 12.5 |
| Override only if unanimous | 39 | 37 | 2 | 2 |

Holding the letters fixed and reversing the order kept the same clip in 71/162 comparisons. Changing the letters alone kept it in 81/162. Of 324 selections, 191 used the left slot, 93 used A and 0 tied. Median probability mass on the two letters was 0.0062.

| Paired comparison | Difference (percentage points) | 95% interval | Videos up / down |
|---|---:|---:|---:|
| Eight vs random choice | +9.57 | [+2.11, +15.38] | 9 / 3 |
| Eight vs Fusion | +11.42 | [+5.21, +20.00] | 10 / 1 |
| Eight vs two | +2.16 | [-4.29, +7.67] | 5 / 5 |
| Eight vs no question | +11.11 | [+2.57, +17.58] | 11 / 2 |
| Eight vs different question | +9.26 | [+1.64, +16.58] | 8 / 4 |
| Unanimous rule vs Fusion | +0.00 | [-3.30, +4.23] | 1 / 1 |

### Top two from Fusion · 123 questions

| Setting | P0 | P1 | P2 | P3 | Mean hits | Accuracy | Both AB right | All four right | All four wrong | Same clip all four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 frames | 39 | 36 | 40 | 30 | 36.25 | 29.5% | 26 | 17 | 71 | 24 |
| 2 frames | 38 | 32 | 38 | 37 | 36.25 | 29.5% | 24 | 21 | 75 | 40 |
| No question | 29 | 26 | 33 | 27 | 28.75 | 23.4% | 19 | 15 | 78 | 34 |
| Different question | 26 | 32 | 34 | 29 | 30.25 | 24.6% | 18 | 11 | 75 | 23 |

Fusion starts with 39 hits. The following changes use eight frames with the correct question.

| Decision | Hits | Original hits kept | Rescues | Losses |
|---|---:|---:|---:|---:|
| P0 | 39 | 31 | 8 | 8 |
| P1 | 36 | 28 | 8 | 11 |
| P2 | 40 | 28 | 12 | 11 |
| P3 | 30 | 25 | 5 | 14 |
| Four-presentation mean | 36.25 | 28 | 8.25 | 11 |
| Override only if unanimous | 38 | 37 | 1 | 2 |

Holding the letters fixed and reversing the order kept the same clip in 98/246 comparisons. Changing the letters alone kept it in 120/246. Of 492 selections, 272 used the left slot, 144 used A and 0 tied. Median probability mass on the two letters was 0.0066.

| Paired comparison | Difference (percentage points) | 95% interval | Videos up / down |
|---|---:|---:|---:|
| Eight vs random choice | +5.08 | [+0.85, +10.88] | 6 / 1 |
| Eight vs Fusion | -2.24 | [-5.29, +2.08] | 5 / 7 |
| Eight vs two | +0.00 | [-3.35, +3.20] | 5 / 5 |
| Eight vs no question | +6.10 | [+2.10, +11.29] | 9 / 1 |
| Eight vs different question | +4.88 | [+1.54, +8.78] | 8 / 1 |
| Unanimous rule vs Fusion | -0.81 | [-3.17, +2.20] | 1 / 2 |

### Same clips with opposite target questions

| Outcome across 9 pairs | P0 | P1 | P2 | P3 |
|---|---:|---:|---:|---:|
| Changed choice | 6 | 4 | 4 | 3 |
| Both choices correct | 5 | 3 | 4 | 2 |

Qwen got both questions right in all four presentations for 1 of 9 pairs.

## Where the comparisons overlap

This descriptive follow-up uses the primary eight-frame scores. In 48 pairs, Fusion’s actual top two already had exactly one valid clip. On these identical pairs, Fusion’s first choice was right 33 times. Qwen averaged 30.75 hits across the four presentations.

The unanimous rule rescued 8 diagnostic misses. Of those, 3 had their first valid clip at rank two. The rest needed a deeper candidate. The sorted ranks were 2, 2, 2, 6, 6, 6, 6, 8.

## Checks and scope

Paired intervals resample 13 whole videos 10,000 times. For random choice, each pair contributes its number of valid clips divided by two. The comparisons overlap. All controls use the original target except the deliberate opposite-target question swaps.

Among the diagnostic pairs, 81 had a decoded timestamp within the reference tolerance at eight frames and 77 at two. Timing alone does not establish visibility of a cue.

The run used 156 distinct pairs, 2,532 trials, 2,747,136 visual tokens and 2,028 timestamp requests. The decoder read 113,356 frames with 629 seeks. Maximum timestamp error was 40.71 ms. All eight native parity selections agreed with the cached path. Maximum log probability difference was 0.

NVIDIA RTX PRO 6000 Blackwell Server Edition. Model loading and evaluation took 251.0 seconds and used 10.82 GiB peak allocated GPU memory.

The [JSON report](summary.json) includes trial-level choices by chronological clip index, per-video differences, swap details, costs and preview coverage.
