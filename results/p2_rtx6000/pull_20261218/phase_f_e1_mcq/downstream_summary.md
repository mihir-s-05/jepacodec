# Phase 2 / Phase F downstream evaluation (qwen3vl, policy `budgeted_init_sobel`, MCQ)

- items: 200 / videos: 179; T=16, K=256 regions (1024 tokens), canvas 4096 tokens
- checkpoints: `m` (/home/ubuntu/results/p2/train/m/best.pt), `r_raw` (/home/ubuntu/results/p2/train/r_raw/best.pt), `r_innov` (/home/ubuntu/results/p2/train/r_innov/best.pt)
- wall time: 621.6 s; records: 2400

## Arms

| Arm | Stage | N | Tokens | correct | margin | cand_nll | Agree dense | periph ms | sensor ms | sparse ViT ms | codec ms | frontend ms | LLM ms | feat cos 1A | feat cos 1B unobs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_full_4096 | baseline | 200 | 4096 | 0.530 | 2.324 | 1.866 | 1.000 | 0.00 | 0.00 | 0.00 | 0.00 | 89.22 | 175.13 | - | - |
| rect_dense_t4 | baseline | 200 | 1009 | 0.470 | 1.071 | 2.313 | 0.710 | 0.00 | 0.00 | 0.00 | 0.00 | 26.75 | 56.13 | - | - |
| keyframe_4_prop_4096 | baseline | 200 | 4096 | 0.490 | 1.484 | 2.316 | 0.805 | 0.00 | 0.00 | 0.00 | 0.00 | 28.42 | 172.01 | - | - |
| raw_sparse_1024 | baseline | 200 | 1024 | 0.520 | 1.739 | 1.918 | 0.765 | 0.00 | 3.80 | 33.39 | 0.00 | 37.18 | 56.55 | - | - |
| m_1a_sparse_1024 | 1A | 200 | 1024 | 0.515 | 1.742 | 1.898 | 0.770 | 8.22 | 3.80 | 33.39 | 4.29 | 49.79 | 56.55 | 0.77/0.89/0.74/0.75 | 0.46/0.69/0.37/0.50 |
| m_1b_full_4096 | 1B | 200 | 4096 | 0.530 | 1.604 | 1.923 | 0.775 | 8.22 | 3.80 | 33.39 | 4.29 | 49.79 | 172.22 | 0.77/0.89/0.74/0.75 | 0.46/0.69/0.37/0.50 |
| r_raw_1a_sparse_1024 | 1A | 200 | 1024 | 0.515 | 1.736 | 1.893 | 0.775 | 8.22 | 3.80 | 33.39 | 81.88 | 126.01 | 56.28 | 0.77/0.89/0.74/0.75 | 0.54/0.78/0.48/0.58 |
| r_raw_1b_full_4096 | 1B | 200 | 4096 | 0.525 | 1.764 | 1.861 | 0.775 | 8.22 | 3.80 | 33.39 | 81.88 | 126.01 | 170.84 | 0.77/0.89/0.74/0.75 | 0.54/0.78/0.48/0.58 |
| r_innov_1a_sparse_1024 | 1A | 200 | 1024 | 0.510 | 1.670 | 1.917 | 0.770 | 8.22 | 3.80 | 33.39 | 82.45 | 127.42 | 55.92 | 0.77/0.89/0.74/0.75 | 0.54/0.78/0.48/0.58 |
| r_innov_1b_full_4096 | 1B | 200 | 4096 | 0.500 | 1.721 | 1.881 | 0.755 | 8.22 | 3.80 | 33.39 | 82.45 | 127.42 | 171.63 | 0.77/0.89/0.74/0.75 | 0.54/0.78/0.48/0.58 |
| r_innov_1a_final_only | 1A | 200 | 1024 | 0.530 | 1.627 | 1.947 | 0.770 | 8.22 | 3.80 | 33.39 | 82.45 | 127.42 | 56.32 | - | - |
| r_innov_1a_ds_only | 1A | 200 | 1024 | 0.525 | 1.804 | 1.892 | 0.770 | 8.22 | 3.80 | 33.39 | 82.45 | 127.42 | 56.31 | - | - |

## Paired video-clustered bootstrap (A - B)

| A | B | Comparison | Metric | Mean A | Mean B | Diff | CI95 | P(<=0) | Videos | Q |
|---|---|---|---|---|---|---|---|---|---|---|
| m_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | correct | 0.515 | 0.520 | -0.005 | [-0.040, 0.031] | 0.661 | 179 | 200 |
| m_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | margin | 1.742 | 1.739 | 0.004 | [-0.160, 0.166] | 0.481 | 179 | 200 |
| m_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | cand_nll | 1.898 | 1.918 | -0.020 | [-0.116, 0.076] | 0.664 | 179 | 200 |
| m_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | correct | 0.515 | 0.470 | 0.045 | [-0.021, 0.113] | 0.111 | 179 | 200 |
| m_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | margin | 1.742 | 1.071 | 0.672 | [-0.046, 1.417] | 0.033 | 179 | 200 |
| m_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | cand_nll | 1.898 | 2.313 | -0.415 | [-0.746, -0.097] | 0.996 | 179 | 200 |
| m_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | correct | 0.530 | 0.520 | 0.010 | [-0.024, 0.045] | 0.331 | 179 | 200 |
| m_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | margin | 1.604 | 1.739 | -0.135 | [-0.351, 0.075] | 0.895 | 179 | 200 |
| m_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | cand_nll | 1.923 | 1.918 | 0.005 | [-0.121, 0.135] | 0.475 | 179 | 200 |
| m_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | correct | 0.530 | 0.470 | 0.060 | [-0.010, 0.131] | 0.054 | 179 | 200 |
| m_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | margin | 1.604 | 1.071 | 0.533 | [-0.195, 1.288] | 0.076 | 179 | 200 |
| m_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | cand_nll | 1.923 | 2.313 | -0.390 | [-0.736, -0.052] | 0.988 | 179 | 200 |
| m_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | correct | 0.530 | 0.490 | 0.040 | [-0.010, 0.092] | 0.073 | 179 | 200 |
| m_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | margin | 1.604 | 1.484 | 0.120 | [-0.333, 0.564] | 0.300 | 179 | 200 |
| m_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | cand_nll | 1.923 | 2.316 | -0.393 | [-0.651, -0.137] | 0.999 | 179 | 200 |
| m_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | correct | 0.530 | 0.530 | 0.000 | [-0.050, 0.050] | 0.542 | 179 | 200 |
| m_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | margin | 1.604 | 2.324 | -0.721 | [-1.095, -0.354] | 1.000 | 179 | 200 |
| m_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | cand_nll | 1.923 | 1.866 | 0.057 | [-0.173, 0.289] | 0.309 | 179 | 200 |
| r_raw_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | correct | 0.515 | 0.520 | -0.005 | [-0.040, 0.030] | 0.662 | 179 | 200 |
| r_raw_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | margin | 1.736 | 1.739 | -0.003 | [-0.143, 0.138] | 0.507 | 179 | 200 |
| r_raw_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | cand_nll | 1.893 | 1.918 | -0.025 | [-0.116, 0.063] | 0.715 | 179 | 200 |
| r_raw_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | correct | 0.515 | 0.470 | 0.045 | [-0.025, 0.114] | 0.117 | 179 | 200 |
| r_raw_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | margin | 1.736 | 1.071 | 0.666 | [-0.050, 1.408] | 0.034 | 179 | 200 |
| r_raw_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | cand_nll | 1.893 | 2.313 | -0.420 | [-0.750, -0.099] | 0.996 | 179 | 200 |
| r_raw_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | correct | 0.525 | 0.520 | 0.005 | [-0.035, 0.045] | 0.456 | 179 | 200 |
| r_raw_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | margin | 1.764 | 1.739 | 0.025 | [-0.200, 0.249] | 0.405 | 179 | 200 |
| r_raw_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | cand_nll | 1.861 | 1.918 | -0.056 | [-0.178, 0.060] | 0.824 | 179 | 200 |
| r_raw_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | correct | 0.525 | 0.470 | 0.055 | [-0.015, 0.125] | 0.069 | 179 | 200 |
| r_raw_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | margin | 1.764 | 1.071 | 0.693 | [-0.046, 1.462] | 0.033 | 179 | 200 |
| r_raw_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | cand_nll | 1.861 | 2.313 | -0.451 | [-0.782, -0.130] | 0.998 | 179 | 200 |
| r_raw_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | correct | 0.525 | 0.490 | 0.035 | [-0.015, 0.085] | 0.102 | 179 | 200 |
| r_raw_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | margin | 1.764 | 1.484 | 0.280 | [-0.166, 0.733] | 0.112 | 179 | 200 |
| r_raw_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | cand_nll | 1.861 | 2.316 | -0.455 | [-0.710, -0.204] | 1.000 | 179 | 200 |
| r_raw_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | correct | 0.525 | 0.530 | -0.005 | [-0.038, 0.026] | 0.678 | 179 | 200 |
| r_raw_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | margin | 1.764 | 1.604 | 0.160 | [0.013, 0.307] | 0.016 | 179 | 200 |
| r_raw_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | cand_nll | 1.861 | 1.923 | -0.062 | [-0.160, 0.026] | 0.909 | 179 | 200 |
| r_raw_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | correct | 0.525 | 0.530 | -0.005 | [-0.056, 0.045] | 0.617 | 179 | 200 |
| r_raw_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | margin | 1.764 | 2.324 | -0.561 | [-0.900, -0.219] | 0.999 | 179 | 200 |
| r_raw_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | cand_nll | 1.861 | 1.866 | -0.004 | [-0.218, 0.208] | 0.510 | 179 | 200 |
| r_innov_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | correct | 0.510 | 0.520 | -0.010 | [-0.046, 0.026] | 0.746 | 179 | 200 |
| r_innov_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | margin | 1.670 | 1.739 | -0.069 | [-0.217, 0.076] | 0.820 | 179 | 200 |
| r_innov_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | cand_nll | 1.917 | 1.918 | -0.001 | [-0.093, 0.090] | 0.510 | 179 | 200 |
| r_innov_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | correct | 0.510 | 0.470 | 0.040 | [-0.030, 0.109] | 0.145 | 179 | 200 |
| r_innov_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | margin | 1.670 | 1.071 | 0.599 | [-0.115, 1.343] | 0.049 | 179 | 200 |
| r_innov_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | cand_nll | 1.917 | 2.313 | -0.396 | [-0.727, -0.073] | 0.993 | 179 | 200 |
| r_innov_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | correct | 0.500 | 0.520 | -0.020 | [-0.062, 0.021] | 0.855 | 179 | 200 |
| r_innov_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | margin | 1.721 | 1.739 | -0.018 | [-0.243, 0.203] | 0.557 | 179 | 200 |
| r_innov_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | cand_nll | 1.881 | 1.918 | -0.037 | [-0.160, 0.085] | 0.724 | 179 | 200 |
| r_innov_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | correct | 0.500 | 0.470 | 0.030 | [-0.041, 0.102] | 0.232 | 179 | 200 |
| r_innov_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | margin | 1.721 | 1.071 | 0.650 | [-0.086, 1.420] | 0.042 | 179 | 200 |
| r_innov_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | cand_nll | 1.881 | 2.313 | -0.432 | [-0.768, -0.106] | 0.996 | 179 | 200 |
| r_innov_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | correct | 0.500 | 0.490 | 0.010 | [-0.040, 0.061] | 0.389 | 179 | 200 |
| r_innov_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | margin | 1.721 | 1.484 | 0.237 | [-0.213, 0.686] | 0.150 | 179 | 200 |
| r_innov_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | cand_nll | 1.881 | 2.316 | -0.435 | [-0.694, -0.176] | 1.000 | 179 | 200 |
| r_innov_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | correct | 0.500 | 0.530 | -0.030 | [-0.059, -0.005] | 0.995 | 179 | 200 |
| r_innov_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | margin | 1.721 | 1.604 | 0.117 | [-0.023, 0.257] | 0.049 | 179 | 200 |
| r_innov_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | cand_nll | 1.881 | 1.923 | -0.042 | [-0.134, 0.042] | 0.826 | 179 | 200 |
| r_innov_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | correct | 0.500 | 0.530 | -0.030 | [-0.083, 0.025] | 0.888 | 179 | 200 |
| r_innov_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | margin | 1.721 | 2.324 | -0.604 | [-0.956, -0.252] | 0.999 | 179 | 200 |
| r_innov_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | cand_nll | 1.881 | 1.866 | 0.015 | [-0.212, 0.237] | 0.439 | 179 | 200 |
| r_innov_1a_final_only | raw_sparse_1024 | ablation: final stream only | correct | 0.530 | 0.520 | 0.010 | [-0.025, 0.045] | 0.333 | 179 | 200 |
| r_innov_1a_final_only | raw_sparse_1024 | ablation: final stream only | margin | 1.627 | 1.739 | -0.111 | [-0.221, -0.004] | 0.980 | 179 | 200 |
| r_innov_1a_final_only | raw_sparse_1024 | ablation: final stream only | cand_nll | 1.947 | 1.918 | 0.029 | [-0.038, 0.094] | 0.198 | 179 | 200 |
| r_innov_1a_ds_only | raw_sparse_1024 | ablation: DeepStack only | correct | 0.525 | 0.520 | 0.005 | [-0.016, 0.026] | 0.417 | 179 | 200 |
| r_innov_1a_ds_only | raw_sparse_1024 | ablation: DeepStack only | margin | 1.804 | 1.739 | 0.065 | [-0.004, 0.132] | 0.031 | 179 | 200 |
| r_innov_1a_ds_only | raw_sparse_1024 | ablation: DeepStack only | cand_nll | 1.892 | 1.918 | -0.025 | [-0.070, 0.019] | 0.872 | 179 | 200 |

## Gates (primary metric `correct`; PASS = CI95 lower bound > 0, TREND = diff > 0)

| Checkpoint | Gate B: 1A vs raw sparse | 1A vs rect t4 | Gate C: 1B vs rect t4 | 1B vs keyframe | 1B vs raw | 1B vs M | Gate C verdict | Gate D codec ms (median / p95) | Frontend ms | Gate D |
|---|---|---|---|---|---|---|---|---|---|---|
| m | FAIL | TREND | TREND | TREND | TREND | N/A | TREND | 4.29 / 4.62 | 49.79 | PASS |
| r_raw | FAIL | TREND | TREND | TREND | TREND | FAIL | TREND | 81.88 / 87.85 | 126.01 | FAIL |
| r_innov | FAIL | TREND | TREND | TREND | FAIL | FAIL | TREND | 82.45 / 87.08 | 127.42 | FAIL |

Gate D target: median codec_ms <= 10 ms per 16-frame clip on CUDA. `frontend_ms` of codec arms = periph + sensor + sparse ViT + codec (no dense teacher).
