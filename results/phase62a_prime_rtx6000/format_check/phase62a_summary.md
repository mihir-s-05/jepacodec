# Phase 6.2A · Post hoc response-format sensitivity

**NO-GO under the same criteria.** This sensitivity check uses `Answer: Candidate` for listwise scoring. The primary result remains the original run. The frozen development set contains 123 questions from 13 videos. A hit measures whether the selected window covers the reference. This run does not score answers.

## Selection on all questions

The same 20-second window rule applies to all arms. A hit requires at least one of eight evenly spaced bin midpoints within five seconds of the annotation. Preview hits use the two requested timestamps instead. The natural lists cover 66 references at five and 81 at ten.

| Arm | Hits | Fixed / broken | Kept /39 | Recovered /37 | No OCR /89 | Old hits /30 | Preview | Videos up | Min net excluding one video | 95% CI vs fusion (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fusion_qc_both | 39 | 0 / 0 | 39 | 6 | 24 | 25 | 37 | 0 | +0 | [+0.0, +0.0] |
| Qwen_pointwise | 27 | 6 / 18 | 21 | 4 | 18 | 18 | 26 | 1 | -13 | [-18.6, -1.9] |
| Qwen_listwise_5_p0 | 29 | 5 / 15 | 24 | 4 | 19 | 19 | 28 | 2 | -11 | [-13.8, -1.1] |
| Qwen_listwise_10_p0 | 27 | 8 / 20 | 19 | 5 | 19 | 14 | 23 | 2 | -13 | [-18.8, -1.0] |
| Qwen_listwise_5_no_query_p0 | 21 | 5 / 23 | 16 | 4 | 16 | 12 | 19 | 0 | -18 | [-24.1, -6.7] |
| Qwen_listwise_5_shuffled_query_p0 | 15 | 4 / 28 | 11 | 2 | 11 | 7 | 13 | 0 | -24 | [-30.4, -10.6] |
| Qwen_listwise_5_p1 | 30 | 8 / 17 | 22 | 6 | 18 | 17 | 29 | 2 | -10 | [-12.5, -1.7] |
| Qwen_listwise_10_p1 | 26 | 6 / 19 | 20 | 4 | 17 | 15 | 22 | 2 | -14 | [-19.8, -1.6] |
| Qwen_listwise_5_no_query_p1 | 26 | 8 / 21 | 18 | 6 | 18 | 14 | 25 | 2 | -14 | [-19.8, -2.2] |
| Qwen_listwise_5_shuffled_query_p1 | 16 | 6 / 29 | 10 | 4 | 11 | 7 | 15 | 0 | -23 | [-28.6, -9.7] |

p0 is primary. p1 is a separate sensitivity check. The two permutations are never averaged. Intervals use 10,000 paired video bootstrap draws. Historical OCR and failure groups are retrospective.

## Same pixels and labels, different question

43 directed pairs share 31 source lists. Some targets occupy multiple valid windows. Only 39 pairs have both references covered by the two preview timestamps. Counts are descriptive because sources and videos repeat.

| Permutation | Changed | Original correct | Swapped correct | Both | Both among 39 | Both with targets reversed | Independent uniform expected both |
|---|---:|---:|---:|---:|---:|---:|---:|
| p0 | 34 | 20 | 22 | 8 | 7 | 2 | 2.16 |
| p1 | 36 | 20 | 21 | 6 | 6 | 1 | 2.16 |

## Slot sensitivity and scoring cost

- Qwen_listwise_5 chose the same window in 70/123 cases across permutations.
- Qwen_listwise_10 chose the same window in 69/123 cases across permutations.
- Qwen_listwise_5_no_query chose the same window in 62/123 cases across permutations.
- Qwen_listwise_5_shuffled_query chose the same window in 74/123 cases across permutations.

| Arm | Prefills | Mean tokens / question | Padded | Visual | Prepare ms | Prefill ms | Median label mass | Mass below 0.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen_pointwise | 615 | 1436.0 | 1513.3 | 833.2 | 5.00 | 62.49 | 0.9209 | 48 |
| Qwen_listwise_5_p0 | 123 | 990.7 | 1010.8 | 833.2 | 2.89 | 47.36 | 1.0000 | 0 |
| Qwen_listwise_10_p0 | 123 | 1863.9 | 1877.1 | 1666.3 | 5.53 | 86.85 | 1.0000 | 0 |
| Qwen_listwise_5_no_query_p0 | 123 | 949.2 | 949.2 | 833.2 | 2.66 | 39.28 | 1.0000 | 0 |
| Qwen_listwise_5_shuffled_query_p0 | 123 | 990.7 | 1009.9 | 833.2 | 3.07 | 47.27 | 1.0000 | 0 |
| Qwen_listwise_5_p1 | 123 | 990.7 | 1010.8 | 833.2 | 3.02 | 47.91 | 1.0000 | 0 |
| Qwen_listwise_10_p1 | 123 | 1863.9 | 1877.1 | 1666.3 | 5.62 | 87.02 | 1.0000 | 0 |
| Qwen_listwise_5_no_query_p1 | 123 | 949.2 | 949.2 | 833.2 | 2.55 | 39.53 | 1.0000 | 0 |
| Qwen_listwise_5_shuffled_query_p1 | 123 | 990.7 | 1009.9 | 833.2 | 3.01 | 48.04 | 1.0000 | 0 |
| Qwen_listwise_5_swap_p0 | 43 | 993.4 | 1009.3 | 835.3 | 2.89 | 55.61 | 1.0000 | 0 |
| Qwen_listwise_5_swap_p1 | 43 | 993.4 | 1009.3 | 835.3 | 3.08 | 53.91 | 1.0000 | 0 |

## Original response boundary

At the original assistant prefix, read the next-token distribution before forcing the word Candidate. This diagnostic never changes selection. Its extra head projection is outside the prefill timer.

| Arm | Candidate is most likely | Median P(Candidate) | Median direct label mass |
|---|---:|---:|---:|
| Qwen_listwise_5_p0 | 118/123 | 0.9573 | 0.0382 |
| Qwen_listwise_5_p1 | 118/123 | 0.9532 | 0.0405 |
| Qwen_listwise_10_p0 | 122/123 | 0.9788 | 0.0171 |
| Qwen_listwise_10_p1 | 122/123 | 0.9750 | 0.0201 |
| Qwen_listwise_5_no_query_p0 | 115/123 | 0.8600 | 0.1394 |
| Qwen_listwise_5_no_query_p1 | 116/123 | 0.8267 | 0.1731 |
| Qwen_listwise_5_shuffled_query_p0 | 119/123 | 0.9600 | 0.0255 |
| Qwen_listwise_5_shuffled_query_p1 | 120/123 | 0.9649 | 0.0226 |

Prefill time includes cached state assembly, language model and full-vocabulary scoring. Times are synchronized, batch-amortized per question. Pointwise sums five independent judgments. These numbers exclude the shared preview decode and vision pass and do not measure online latency.

The run used NVIDIA RTX PRO 6000 Blackwell Server Edition and took 258.5 s including model loading. Peak allocated memory was 11.12 GiB. Decoding 1810 unique timestamp requests took 187.6 s and 1747 seeks across videos. Shared vision encoding took 22.0 s. Audio tracks were present in 11/13 videos and activity was detected in 11/13. No audio reached the model.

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
