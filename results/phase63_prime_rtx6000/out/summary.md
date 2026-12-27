# Phase 6.3 · Fusion and downstream answer accuracy

Every condition answers the original four-choice question with frozen Qwen3-VL-4B. The primary questions are a subset of the full development set. Both use the same 13 videos. Only the oracle uses reference times for selection. See the [frozen protocol](../protocol.md).

## Short references without explicit timestamps (123 questions)

A hit requires a decoded frame within five seconds of the reference. Correct counts use the first maximum score. The fractional column splits credit equally among tied maxima.

| Layout | Correct | Accuracy | Ties | Fractional | Hits | Correct on hits | Correct on misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| P8 | 44 | 35.8% | 3 | 35.8% | 12 | 5 | 39 |
| U8 | 41 | 33.3% | 2 | 33.3% | 11 | 5 | 36 |
| F1 | 60 | 48.8% | 1 | 48.8% | 39 | 27 | 33 |
| F2 | 56 | 45.5% | 2 | 45.9% | 54 | 32 | 24 |
| F4 | 58 | 47.2% | 3 | 45.9% | 63 | 36 | 22 |
| Hybrid | 58 | 47.2% | 2 | 47.2% | 54 | 28 | 30 |
| F1_shuffled | 35 | 28.5% | 1 | 28.5% | 2 | 0 | 35 |
| F2_shuffled | 39 | 31.7% | 0 | 31.7% | 3 | 1 | 38 |
| F4_shuffled | 42 | 34.1% | 5 | 33.7% | 10 | 3 | 39 |
| Hybrid_shuffled | 41 | 33.3% | 5 | 33.3% | 7 | 3 | 38 |
| Oracle | 82 | 66.7% | 1 | 67.1% | 123 | 82 | 0 |

### Paired answer differences

All differences are in percentage points. Intervals use 10,000 resamples of whole videos. The joint band covers the four comparisons against P8 together. The last column omits each video in turn.

| Comparison | Gain | 95% interval | Joint 95% | Fixed / lost | Videos up / down | Leave one out |
|---|---:|---:|---:|---:|---:|---:|
| F1 vs P8 | +13.0 | [+1.9, +25.6] | [-1.1, +27.1] | 32 / 16 | 7 / 2 | [+7.5, +15.6] |
| F1 vs U8 | +15.4 | [+2.2, +29.9] | — | 35 / 16 | 7 / 3 | [+8.4, +18.3] |
| F1 vs F1_shuffled | +20.3 | [+7.3, +36.0] | — | 36 / 11 | 9 / 1 | [+13.1, +22.7] |
| F2 vs P8 | +9.8 | [-0.8, +21.3] | [-4.4, +23.9] | 30 / 18 | 7 / 3 | [+6.5, +12.2] |
| F2 vs U8 | +12.2 | [+0.9, +23.9] | — | 28 / 13 | 7 / 2 | [+7.5, +14.8] |
| F2 vs F2_shuffled | +13.8 | [+0.0, +27.9] | — | 31 / 14 | 6 / 3 | [+8.4, +16.5] |
| F2 vs F1 | -3.3 | [-9.1, +3.5] | — | 10 / 14 | 3 / 4 | [-4.4, -0.9] |
| F4 vs P8 | +11.4 | [-2.0, +23.4] | [-2.8, +25.5] | 32 / 18 | 7 / 3 | [+8.4, +14.8] |
| F4 vs U8 | +13.8 | [+0.0, +26.0] | — | 30 / 13 | 7 / 2 | [+9.3, +17.4] |
| F4 vs F4_shuffled | +13.0 | [-0.9, +28.0] | — | 30 / 14 | 6 / 1 | [+6.5, +16.5] |
| F4 vs F1 | -1.6 | [-10.1, +7.5] | — | 15 / 17 | 4 / 4 | [-4.4, +0.9] |
| Hybrid vs P8 | +11.4 | [-0.8, +22.8] | [-2.8, +25.5] | 33 / 19 | 9 / 3 | [+9.3, +14.8] |
| Hybrid vs U8 | +13.8 | [+0.8, +25.2] | — | 30 / 13 | 8 / 2 | [+10.3, +17.4] |
| Hybrid vs Hybrid_shuffled | +13.8 | [+2.3, +26.3] | — | 25 / 8 | 7 / 1 | [+9.3, +16.8] |
| Hybrid vs F1 | -1.6 | [-10.5, +8.0] | — | 14 / 16 | 6 / 4 | [-3.5, +1.9] |
| Oracle vs P8 | +30.9 | [+20.7, +39.5] | — | 41 / 3 | 11 / 1 | [+29.0, +33.9] |
| Oracle vs U8 | +33.3 | [+22.2, +42.7] | — | 45 / 4 | 11 / 1 | [+29.9, +36.5] |
| U8 vs P8 | -2.4 | [-7.7, +4.1] | — | 8 / 11 | 4 / 5 | [-3.7, -0.9] |
| F4 vs F2 | +1.6 | [-6.3, +9.1] | — | 15 / 13 | 4 / 4 | [-0.9, +3.5] |
| Hybrid vs F2 | +1.6 | [-3.4, +6.8] | — | 13 / 11 | 6 / 4 | [+0.8, +2.8] |

### Additional comparisons with Phase 5B

These exploratory comparisons use archived predictions on the same questions. Index8 used one encoder with the question alone. Index8_choices also saw the options. Both used a 20-second window. Index4+2+2 used two 12-second windows, so the Hybrid comparison also changes window length.

| Comparison | Earlier correct | Gain | 95% interval | Fixed / lost |
|---|---:|---:|---:|---:|
| F1 vs Index8 | 52 | +6.5 | [-3.7, +16.2] | 17 / 9 |
| F1 vs Index8_choices | 53 | +5.7 | [-2.2, +12.8] | 15 / 8 |
| F2 vs Index8 | 52 | +3.3 | [-6.1, +13.9] | 18 / 14 |
| Hybrid vs Index4+2+2 | 53 | +4.1 | [-5.6, +13.1] | 14 / 9 |

### When clip coverage changed

Each cell gives the number of questions followed by answers fixed and answers lost. Coverage compares actual frames in the first layout with the second. This is descriptive.

| Comparison | Gained a hit | Lost a hit | Both hit | Neither hit |
|---|---:|---:|---:|---:|
| F1 vs P8 | 35 (+12/−1) | 8 (+2/−2) | 4 (+2/−0) | 76 (+16/−13) |
| F2 vs P8 | 47 (+17/−4) | 5 (+1/−0) | 7 (+1/−2) | 64 (+11/−12) |
| F2 vs F1 | 15 (+2/−0) | 0 (+0/−0) | 39 (+1/−6) | 69 (+7/−8) |
| F4 vs P8 | 55 (+17/−6) | 4 (+2/−0) | 8 (+2/−1) | 56 (+11/−11) |
| F4 vs F1 | 24 (+5/−3) | 0 (+0/−0) | 39 (+1/−7) | 60 (+9/−7) |
| F4 vs F2 | 9 (+3/−1) | 0 (+0/−0) | 54 (+4/−6) | 60 (+8/−6) |
| Hybrid vs P8 | 47 (+14/−6) | 5 (+2/−0) | 7 (+0/−1) | 64 (+17/−12) |
| Hybrid vs F1 | 16 (+4/−2) | 1 (+0/−0) | 38 (+1/−10) | 68 (+9/−4) |
| Hybrid vs F2 | 1 (+0/−0) | 1 (+0/−0) | 53 (+4/−8) | 68 (+9/−3) |

## All development questions (190 questions)

A hit requires a decoded frame within five seconds of the reference. Correct counts use the first maximum score. The fractional column splits credit equally among tied maxima.

| Layout | Correct | Accuracy | Ties | Fractional | Hits | Correct on hits | Correct on misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| P8 | 75 | 39.5% | 5 | 39.2% | 37 | 21 | 54 |
| U8 | 67 | 35.3% | 5 | 35.5% | 36 | 18 | 49 |
| F1 | 95 | 50.0% | 2 | 49.7% | 64 | 41 | 54 |
| F2 | 89 | 46.8% | 4 | 47.4% | 90 | 55 | 34 |
| F4 | 91 | 47.9% | 3 | 47.1% | 104 | 60 | 31 |
| Hybrid | 91 | 47.9% | 3 | 47.9% | 97 | 53 | 38 |
| F1_shuffled | 62 | 32.6% | 1 | 32.6% | 20 | 8 | 54 |
| F2_shuffled | 69 | 36.3% | 2 | 36.6% | 22 | 11 | 58 |
| F4_shuffled | 72 | 37.9% | 6 | 37.6% | 33 | 16 | 56 |
| Hybrid_shuffled | 68 | 35.8% | 6 | 35.8% | 35 | 18 | 50 |
| Oracle | 120 | 63.2% | 2 | 63.7% | 190 | 120 | 0 |

### Paired answer differences

All differences are in percentage points. Intervals use 10,000 resamples of whole videos. The joint band covers the four comparisons against P8 together. The last column omits each video in turn.

| Comparison | Gain | 95% interval | Joint 95% | Fixed / lost | Videos up / down | Leave one out |
|---|---:|---:|---:|---:|---:|---:|
| F1 vs P8 | +10.5 | [+2.5, +19.8] | [-0.1, +21.2] | 45 / 25 | 7 / 2 | [+6.9, +12.1] |
| F1 vs U8 | +14.7 | [+5.8, +25.4] | — | 51 / 23 | 10 / 2 | [+10.3, +16.8] |
| F1 vs F1_shuffled | +17.4 | [+9.2, +28.3] | — | 49 / 16 | 12 / 0 | [+12.6, +18.8] |
| F2 vs P8 | +7.4 | [+1.0, +14.1] | [-3.3, +18.0] | 40 / 26 | 8 / 4 | [+5.2, +8.7] |
| F2 vs U8 | +11.6 | [+4.2, +20.0] | — | 43 / 21 | 9 / 2 | [+8.6, +13.3] |
| F2 vs F2_shuffled | +10.5 | [+1.5, +20.4] | — | 42 / 22 | 7 / 2 | [+6.9, +13.2] |
| F2 vs F1 | -3.2 | [-6.8, +0.6] | — | 15 / 21 | 2 / 6 | [-3.9, -1.7] |
| F4 vs P8 | +8.4 | [-2.2, +18.4] | [-2.2, +19.1] | 44 / 28 | 8 / 4 | [+6.3, +11.6] |
| F4 vs U8 | +12.6 | [+1.1, +23.7] | — | 45 / 21 | 9 / 4 | [+9.8, +15.6] |
| F4 vs F4_shuffled | +10.0 | [-1.2, +22.4] | — | 44 / 25 | 7 / 5 | [+5.7, +12.7] |
| F4 vs F1 | -2.1 | [-9.8, +5.5] | — | 23 / 27 | 5 / 5 | [-3.4, +0.0] |
| Hybrid vs P8 | +8.4 | [+1.1, +15.5] | [-2.2, +19.1] | 43 / 27 | 8 / 2 | [+6.9, +10.4] |
| Hybrid vs U8 | +12.6 | [+4.5, +20.7] | — | 44 / 20 | 9 / 2 | [+10.3, +15.0] |
| Hybrid vs Hybrid_shuffled | +12.1 | [+1.6, +22.5] | — | 37 / 14 | 8 / 2 | [+9.2, +15.5] |
| Hybrid vs F1 | -2.1 | [-8.0, +3.7] | — | 16 / 20 | 5 / 5 | [-3.4, +0.0] |
| Oracle vs P8 | +23.7 | [+16.3, +30.8] | — | 58 / 13 | 12 / 0 | [+21.8, +25.9] |
| Oracle vs U8 | +27.9 | [+20.0, +35.8] | — | 63 / 10 | 13 / 0 | [+25.3, +29.9] |
| U8 vs P8 | -4.2 | [-7.2, -1.1] | — | 10 / 18 | 1 / 7 | [-5.2, -3.4] |
| F4 vs F2 | +1.1 | [-6.7, +8.2] | — | 23 / 21 | 7 / 4 | [-0.6, +2.9] |
| Hybrid vs F2 | +1.1 | [-3.5, +5.6] | — | 17 / 15 | 6 / 5 | [+0.0, +2.3] |

### Additional comparisons with Phase 5B

These exploratory comparisons use archived predictions on the same questions. Index8 used one encoder with the question alone. Index8_choices also saw the options. Both used a 20-second window. Index4+2+2 used two 12-second windows, so the Hybrid comparison also changes window length.

| Comparison | Earlier correct | Gain | 95% interval | Fixed / lost |
|---|---:|---:|---:|---:|
| F1 vs Index8 | 81 | +7.4 | [+0.5, +13.8] | 26 / 12 |
| F1 vs Index8_choices | 82 | +6.8 | [+1.1, +12.4] | 25 / 12 |
| F2 vs Index8 | 81 | +4.2 | [-2.5, +11.4] | 30 / 22 |
| Hybrid vs Index4+2+2 | 85 | +3.2 | [-3.6, +10.2] | 21 / 15 |

### When clip coverage changed

Each cell gives the number of questions followed by answers fixed and answers lost. Coverage compares actual frames in the first layout with the second. This is descriptive.

| Comparison | Gained a hit | Lost a hit | Both hit | Neither hit |
|---|---:|---:|---:|---:|
| F1 vs P8 | 42 (+15/−2) | 15 (+2/−4) | 22 (+5/−2) | 111 (+23/−17) |
| F2 vs P8 | 62 (+22/−5) | 9 (+1/−2) | 28 (+5/−4) | 91 (+12/−15) |
| F2 vs F1 | 26 (+3/−1) | 0 (+0/−0) | 64 (+3/−7) | 100 (+9/−13) |
| F4 vs P8 | 73 (+22/−8) | 6 (+2/−1) | 31 (+6/−4) | 80 (+14/−15) |
| F4 vs F1 | 40 (+9/−7) | 0 (+0/−0) | 64 (+3/−8) | 86 (+11/−12) |
| F4 vs F2 | 14 (+5/−2) | 0 (+0/−0) | 90 (+6/−9) | 86 (+12/−10) |
| Hybrid vs P8 | 68 (+20/−9) | 8 (+2/−1) | 29 (+3/−4) | 85 (+18/−13) |
| Hybrid vs F1 | 34 (+5/−5) | 1 (+0/−0) | 63 (+1/−10) | 92 (+10/−5) |
| Hybrid vs F2 | 8 (+1/−1) | 1 (+0/−0) | 89 (+5/−10) | 92 (+11/−4) |

## Time and compute on the development workload

The measurement combines actual recorded index creation on Prime, single-thread CPU search over saved embeddings, a separate timed GPU pass for both text encoders, and the new QA run. Setup is averaged per video. Warm times are means per question after setup. The Q columns model equal reuse of each video. Times exclude download, model load and persistence.

Fusion indexes 750 frames per video on average after decoding 102,993 frames. The average text encoding takes 47.8 ms and the CPU search takes 22.4 ms.

| Layout | Tokens | Setup s | Warm ms | Q=1 ms | Q=4 ms | Q=16 ms | Actual mix ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| P8 | 1,024.0 | 1.19 | 186 | 1,372 | 482 | 260 | 267 |
| U8 | 951.4 | 0.83 | 182 | 1,013 | 390 | 234 | 239 |
| F1 | 951.4 | 37.83 | 986 | 38,812 | 10,442 | 3,350 | 3,574 |
| F2 | 951.4 | 37.83 | 1067 | 38,894 | 10,524 | 3,432 | 3,656 |
| F4 | 951.4 | 37.83 | 1065 | 38,892 | 10,522 | 3,429 | 3,653 |
| Hybrid | 951.4 | 37.83 | 1067 | 38,894 | 10,524 | 3,431 | 3,655 |
| Oracle | 951.4 | 0.00 | 933 | 933 | 933 | 933 | 933 |

Acquisition includes decoding, resizing and vision encoding. Uniform acquisition is reusable across questions and charged during setup. Retrieved inputs are charged once per question. The oracle has free reference times. All stage timings below are in milliseconds.

| Layout | Frames decoded | Seeks | Decode | Vision | Acquisition | Answer |
|---|---:|---:|---:|---:|---:|---:|
| P8 | 599.1 | 7.7 | 748.1 | 113.1 | 874.2 | 185.7 |
| U8 | 633.7 | 8.0 | 755.4 | 99.2 | 863.7 | 182.4 |
| F1 | 540.5 | 1.0 | 623.3 | 99.4 | 731.6 | 183.9 |
| F2 | 580.0 | 8.0 | 704.9 | 99.3 | 813.5 | 183.7 |
| F4 | 552.7 | 8.0 | 703.0 | 99.3 | 811.4 | 183.7 |
| Hybrid | 550.3 | 8.0 | 704.9 | 99.2 | 813.5 | 183.5 |
| Oracle | 540.8 | 1.1 | 638.9 | 99.5 | 747.3 | 185.2 |

## Checks against the earlier QA runs

All 2,090 predictions were present. Maximum absolute timing error was 0.0405 s. There were 0 fallback frames.

| Control | Matching choices | Identical four-score vectors | Largest absolute score difference |
|---|---:|---:|---:|
| P8 | 190/190 | 190/190 | 0 |
| U8 | 190/190 | 190/190 | 0 |
| Oracle | 190/190 | 190/190 | 0 |
