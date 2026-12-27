# Phase 6.2A · Natural occurrence verification

**NO-GO for QA replay.** The frozen development set contains 123 questions from 13 videos. A hit measures whether the selected window covers the reference. This run does not score answers.

## Selection on all questions

The same 20-second window rule applies to all arms. A hit requires at least one of eight evenly spaced bin midpoints within five seconds of the annotation. Preview hits use the two requested timestamps instead. The natural lists cover 66 references at five and 81 at ten.

| Arm | Hits | Fixed / broken | Kept /39 | Recovered /37 | No OCR /89 | Old hits /30 | Preview | Videos up | Min net excluding one video | 95% CI vs fusion (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fusion_qc_both | 39 | 0 / 0 | 39 | 6 | 24 | 25 | 37 | 0 | +0 | [+0.0, +0.0] |
| Qwen_pointwise | 27 | 6 / 18 | 21 | 4 | 18 | 18 | 26 | 1 | -13 | [-18.6, -1.9] |
| Qwen_listwise_5_p0 | 29 | 4 / 14 | 25 | 3 | 19 | 20 | 28 | 3 | -11 | [-15.5, +0.0] |
| Qwen_listwise_10_p0 | 32 | 9 / 16 | 23 | 5 | 22 | 17 | 29 | 3 | -8 | [-12.5, +2.1] |
| Qwen_listwise_5_no_query_p0 | 20 | 4 / 23 | 16 | 3 | 16 | 13 | 18 | 0 | -19 | [-25.4, -7.1] |
| Qwen_listwise_5_shuffled_query_p0 | 21 | 5 / 23 | 16 | 4 | 16 | 12 | 19 | 1 | -19 | [-24.0, -5.3] |
| Qwen_listwise_5_p1 | 32 | 9 / 16 | 23 | 7 | 20 | 17 | 31 | 3 | -8 | [-10.3, +0.0] |
| Qwen_listwise_10_p1 | 25 | 8 / 22 | 17 | 5 | 16 | 15 | 23 | 2 | -15 | [-18.9, -3.3] |
| Qwen_listwise_5_no_query_p1 | 22 | 4 / 21 | 18 | 5 | 14 | 12 | 21 | 0 | -17 | [-21.9, -6.7] |
| Qwen_listwise_5_shuffled_query_p1 | 18 | 6 / 27 | 12 | 5 | 11 | 9 | 16 | 0 | -21 | [-28.9, -8.2] |

p0 is primary. p1 is a separate sensitivity check. The two permutations are never averaged. Intervals use 10,000 paired video bootstrap draws. Historical OCR and failure groups are retrospective.

## Same pixels and labels, different question

43 directed pairs share 31 source lists. Some targets occupy multiple valid windows. Only 39 pairs have both references covered by the two preview timestamps. Counts are descriptive because sources and videos repeat.

| Permutation | Changed | Original correct | Swapped correct | Both | Both among 39 | Both with targets reversed | Independent uniform expected both |
|---|---:|---:|---:|---:|---:|---:|---:|
| p0 | 33 | 16 | 23 | 4 | 4 | 2 | 2.16 |
| p1 | 34 | 22 | 20 | 8 | 7 | 1 | 2.16 |

## Slot sensitivity and scoring cost

- Qwen_listwise_5 chose the same window in 60/123 cases across permutations.
- Qwen_listwise_10 chose the same window in 50/123 cases across permutations.
- Qwen_listwise_5_no_query chose the same window in 50/123 cases across permutations.
- Qwen_listwise_5_shuffled_query chose the same window in 63/123 cases across permutations.

| Arm | Prefills | Mean tokens / question | Padded | Visual | Prepare ms | Prefill ms | Median label mass | Mass below 0.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen_pointwise | 615 | 1436.0 | 1513.3 | 833.2 | 4.32 | 61.45 | 0.9209 | 48 |
| Qwen_listwise_5_p0 | 123 | 989.7 | 1009.8 | 833.2 | 2.32 | 46.05 | 0.0382 | 98 |
| Qwen_listwise_10_p0 | 123 | 1862.9 | 1876.1 | 1666.3 | 4.65 | 85.66 | 0.0171 | 103 |
| Qwen_listwise_5_no_query_p0 | 123 | 948.2 | 948.2 | 833.2 | 1.98 | 37.85 | 0.1394 | 51 |
| Qwen_listwise_5_shuffled_query_p0 | 123 | 989.7 | 1008.9 | 833.2 | 2.29 | 45.92 | 0.0255 | 108 |
| Qwen_listwise_5_p1 | 123 | 989.7 | 1009.8 | 833.2 | 2.24 | 45.78 | 0.0405 | 94 |
| Qwen_listwise_10_p1 | 123 | 1862.9 | 1876.1 | 1666.3 | 4.58 | 86.04 | 0.0201 | 102 |
| Qwen_listwise_5_no_query_p1 | 123 | 948.2 | 948.2 | 833.2 | 2.06 | 38.61 | 0.1731 | 40 |
| Qwen_listwise_5_shuffled_query_p1 | 123 | 989.7 | 1008.9 | 833.2 | 2.25 | 46.35 | 0.0226 | 106 |
| Qwen_listwise_5_swap_p0 | 43 | 992.4 | 1008.3 | 835.3 | 2.34 | 50.77 | 0.0267 | 37 |
| Qwen_listwise_5_swap_p1 | 43 | 992.4 | 1008.3 | 835.3 | 2.33 | 50.97 | 0.0271 | 32 |

Prefill time includes cached state assembly, language model and full-vocabulary scoring. Times are synchronized, batch-amortized per question. Pointwise sums five independent judgments. These numbers exclude the shared preview decode and vision pass and do not measure online latency.

The run used NVIDIA RTX PRO 6000 Blackwell Server Edition and took 320.3 s including model loading. Peak allocated memory was 11.12 GiB. Decoding 1810 unique timestamp requests took 169.7 s and 1747 seeks across videos. Shared vision encoding took 20.6 s. Audio tracks were present in 11/13 videos and activity was detected in 11/13. No audio reached the model.

## Development gates

- Pass — matched_controls
- Pass — comparison
- Fail — k5_hits
- Fail — k5_retained
- Fail — k5_recoverable
- Fail — k5_no_ocr
- Fail — k5_videos
- Fail — k5_leave_one_out
- Fail — k5_permutations
- Pass — k5_no_dominant_slot_or_label
- Fail — k10_hits
- Fail — k10_retained
- Fail — k10_recoverable
- Fail — k10_no_ocr
- Fail — k10_videos
- Fail — k10_leave_one_out
- Fail — k10_permutations
- Pass — k10_no_dominant_slot_or_label

Frozen candidate SHA-256 is `15cb352f3d683a648d4ba20fecc787f58c85cda8d2489495865e1d13672604e9`.
