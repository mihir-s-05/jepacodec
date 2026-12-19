# Phase 2 / Phase F downstream evaluation (qwen3vl, policy `budgeted_init_sobel`, direct OCR)

- items: 200 / videos: 144; T=16, K=256 regions (1024 tokens), canvas 4096 tokens
- checkpoints: `m` (/home/ubuntu/results/p2/train/m/best.pt), `r_raw` (/home/ubuntu/results/p2/train/r_raw/best.pt), `r_innov` (/home/ubuntu/results/p2/train/r_innov/best.pt)
- wall time: 1341.6 s; records: 2000

## Arms

| Arm | Stage | N | Tokens | boundary_correct | correct | unicode_exact | char_edit_sim | periph ms | sensor ms | sparse ViT ms | codec ms | frontend ms | LLM ms | feat cos 1A | feat cos 1B unobs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_full_4096 | baseline | 200 | 4096 | 0.585 | 0.585 | 0.530 | 0.655 | 0.00 | 0.00 | 0.00 | 0.00 | 89.37 | 570.51 | - | - |
| rect_dense_t4 | baseline | 200 | 1008 | 0.570 | 0.570 | 0.525 | 0.656 | 0.00 | 0.00 | 0.00 | 0.00 | 26.63 | 183.35 | - | - |
| keyframe_4_prop_4096 | baseline | 200 | 4096 | 0.500 | 0.500 | 0.450 | 0.593 | 0.00 | 0.00 | 0.00 | 0.00 | 28.40 | 568.66 | - | - |
| raw_sparse_1024 | baseline | 200 | 1024 | 0.540 | 0.540 | 0.480 | 0.620 | 0.00 | 3.81 | 33.27 | 0.00 | 37.04 | 186.82 | - | - |
| m_1a_sparse_1024 | 1A | 200 | 1024 | 0.535 | 0.535 | 0.465 | 0.614 | 8.22 | 3.81 | 33.27 | 4.35 | 49.61 | 183.87 | 0.76/0.88/0.72/0.72 | 0.49/0.69/0.37/0.52 |
| m_1b_full_4096 | 1B | 200 | 4096 | 0.515 | 0.520 | 0.455 | 0.595 | 8.22 | 3.81 | 33.27 | 4.35 | 49.61 | 568.40 | 0.76/0.88/0.72/0.72 | 0.49/0.69/0.37/0.52 |
| r_raw_1a_sparse_1024 | 1A | 200 | 1024 | 0.545 | 0.545 | 0.470 | 0.610 | 8.22 | 3.81 | 33.27 | 82.05 | 127.01 | 185.01 | 0.76/0.87/0.72/0.72 | 0.55/0.77/0.46/0.58 |
| r_raw_1b_full_4096 | 1B | 200 | 4096 | 0.515 | 0.515 | 0.465 | 0.594 | 8.22 | 3.81 | 33.27 | 82.05 | 127.01 | 568.44 | 0.76/0.87/0.72/0.72 | 0.55/0.77/0.46/0.58 |
| r_innov_1a_sparse_1024 | 1A | 200 | 1024 | 0.555 | 0.555 | 0.485 | 0.617 | 8.22 | 3.81 | 33.27 | 82.06 | 127.28 | 185.38 | 0.76/0.87/0.71/0.72 | 0.55/0.77/0.47/0.58 |
| r_innov_1b_full_4096 | 1B | 200 | 4096 | 0.535 | 0.540 | 0.485 | 0.611 | 8.22 | 3.81 | 33.27 | 82.06 | 127.28 | 568.12 | 0.76/0.87/0.71/0.72 | 0.55/0.77/0.47/0.58 |

## Paired video-clustered bootstrap (A - B)

| A | B | Comparison | Metric | Mean A | Mean B | Diff | CI95 | P(<=0) | Videos | Q |
|---|---|---|---|---|---|---|---|---|---|---|
| m_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | boundary_correct | 0.535 | 0.540 | -0.005 | [-0.040, 0.031] | 0.660 | 144 | 200 |
| m_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | correct | 0.535 | 0.540 | -0.005 | [-0.040, 0.031] | 0.660 | 144 | 200 |
| m_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | unicode_exact | 0.465 | 0.480 | -0.015 | [-0.047, 0.019] | 0.858 | 144 | 200 |
| m_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | char_edit_sim | 0.614 | 0.620 | -0.006 | [-0.028, 0.017] | 0.681 | 144 | 200 |
| m_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | boundary_correct | 0.535 | 0.570 | -0.035 | [-0.112, 0.043] | 0.830 | 144 | 200 |
| m_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | correct | 0.535 | 0.570 | -0.035 | [-0.112, 0.043] | 0.830 | 144 | 200 |
| m_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | unicode_exact | 0.465 | 0.525 | -0.060 | [-0.135, 0.015] | 0.949 | 144 | 200 |
| m_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | char_edit_sim | 0.614 | 0.656 | -0.042 | [-0.101, 0.017] | 0.917 | 144 | 200 |
| m_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | boundary_correct | 0.515 | 0.540 | -0.025 | [-0.061, 0.010] | 0.940 | 144 | 200 |
| m_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | correct | 0.520 | 0.540 | -0.020 | [-0.057, 0.016] | 0.891 | 144 | 200 |
| m_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | unicode_exact | 0.455 | 0.480 | -0.025 | [-0.058, 0.005] | 0.957 | 144 | 200 |
| m_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | char_edit_sim | 0.595 | 0.620 | -0.025 | [-0.051, 0.001] | 0.972 | 144 | 200 |
| m_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | boundary_correct | 0.515 | 0.570 | -0.055 | [-0.129, 0.016] | 0.939 | 144 | 200 |
| m_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | correct | 0.520 | 0.570 | -0.050 | [-0.124, 0.024] | 0.918 | 144 | 200 |
| m_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | unicode_exact | 0.455 | 0.525 | -0.070 | [-0.141, 0.000] | 0.978 | 144 | 200 |
| m_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | char_edit_sim | 0.595 | 0.656 | -0.061 | [-0.118, -0.005] | 0.984 | 144 | 200 |
| m_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | boundary_correct | 0.515 | 0.500 | 0.015 | [-0.040, 0.072] | 0.330 | 144 | 200 |
| m_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | correct | 0.520 | 0.500 | 0.020 | [-0.036, 0.078] | 0.270 | 144 | 200 |
| m_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | unicode_exact | 0.455 | 0.450 | 0.005 | [-0.051, 0.062] | 0.460 | 144 | 200 |
| m_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | char_edit_sim | 0.595 | 0.593 | 0.002 | [-0.043, 0.048] | 0.454 | 144 | 200 |
| m_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | boundary_correct | 0.515 | 0.585 | -0.070 | [-0.124, -0.015] | 0.997 | 144 | 200 |
| m_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | correct | 0.520 | 0.585 | -0.065 | [-0.120, -0.010] | 0.993 | 144 | 200 |
| m_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | unicode_exact | 0.455 | 0.530 | -0.075 | [-0.129, -0.024] | 0.998 | 144 | 200 |
| m_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | char_edit_sim | 0.595 | 0.655 | -0.059 | [-0.100, -0.020] | 0.998 | 144 | 200 |
| r_raw_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | boundary_correct | 0.545 | 0.540 | 0.005 | [-0.029, 0.036] | 0.427 | 144 | 200 |
| r_raw_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | correct | 0.545 | 0.540 | 0.005 | [-0.029, 0.036] | 0.427 | 144 | 200 |
| r_raw_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | unicode_exact | 0.470 | 0.480 | -0.010 | [-0.043, 0.020] | 0.785 | 144 | 200 |
| r_raw_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | char_edit_sim | 0.610 | 0.620 | -0.009 | [-0.032, 0.012] | 0.799 | 144 | 200 |
| r_raw_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | boundary_correct | 0.545 | 0.570 | -0.025 | [-0.104, 0.054] | 0.756 | 144 | 200 |
| r_raw_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | correct | 0.545 | 0.570 | -0.025 | [-0.104, 0.054] | 0.756 | 144 | 200 |
| r_raw_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | unicode_exact | 0.470 | 0.525 | -0.055 | [-0.132, 0.021] | 0.928 | 144 | 200 |
| r_raw_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | char_edit_sim | 0.610 | 0.656 | -0.046 | [-0.107, 0.014] | 0.930 | 144 | 200 |
| r_raw_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | boundary_correct | 0.515 | 0.540 | -0.025 | [-0.069, 0.015] | 0.903 | 144 | 200 |
| r_raw_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | correct | 0.515 | 0.540 | -0.025 | [-0.069, 0.015] | 0.903 | 144 | 200 |
| r_raw_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | unicode_exact | 0.465 | 0.480 | -0.015 | [-0.056, 0.025] | 0.808 | 144 | 200 |
| r_raw_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | char_edit_sim | 0.594 | 0.620 | -0.026 | [-0.059, 0.008] | 0.938 | 144 | 200 |
| r_raw_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | boundary_correct | 0.515 | 0.570 | -0.055 | [-0.132, 0.020] | 0.932 | 144 | 200 |
| r_raw_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | correct | 0.515 | 0.570 | -0.055 | [-0.132, 0.020] | 0.932 | 144 | 200 |
| r_raw_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | unicode_exact | 0.465 | 0.525 | -0.060 | [-0.134, 0.010] | 0.956 | 144 | 200 |
| r_raw_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | char_edit_sim | 0.594 | 0.656 | -0.062 | [-0.122, -0.004] | 0.982 | 144 | 200 |
| r_raw_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | boundary_correct | 0.515 | 0.500 | 0.015 | [-0.040, 0.070] | 0.323 | 144 | 200 |
| r_raw_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | correct | 0.515 | 0.500 | 0.015 | [-0.040, 0.070] | 0.323 | 144 | 200 |
| r_raw_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | unicode_exact | 0.465 | 0.450 | 0.015 | [-0.039, 0.069] | 0.326 | 144 | 200 |
| r_raw_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | char_edit_sim | 0.594 | 0.593 | 0.002 | [-0.040, 0.043] | 0.469 | 144 | 200 |
| r_raw_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | boundary_correct | 0.515 | 0.515 | 0.000 | [-0.041, 0.041] | 0.552 | 144 | 200 |
| r_raw_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | correct | 0.515 | 0.520 | -0.005 | [-0.049, 0.036] | 0.642 | 144 | 200 |
| r_raw_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | unicode_exact | 0.465 | 0.455 | 0.010 | [-0.031, 0.051] | 0.361 | 144 | 200 |
| r_raw_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | char_edit_sim | 0.594 | 0.595 | -0.001 | [-0.031, 0.028] | 0.527 | 144 | 200 |
| r_raw_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | boundary_correct | 0.515 | 0.585 | -0.070 | [-0.125, -0.016] | 0.996 | 144 | 200 |
| r_raw_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | correct | 0.515 | 0.585 | -0.070 | [-0.125, -0.016] | 0.996 | 144 | 200 |
| r_raw_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | unicode_exact | 0.465 | 0.530 | -0.065 | [-0.119, -0.014] | 0.995 | 144 | 200 |
| r_raw_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | char_edit_sim | 0.594 | 0.655 | -0.060 | [-0.102, -0.021] | 0.998 | 144 | 200 |
| r_innov_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | boundary_correct | 0.555 | 0.540 | 0.015 | [-0.015, 0.046] | 0.201 | 144 | 200 |
| r_innov_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | correct | 0.555 | 0.540 | 0.015 | [-0.015, 0.046] | 0.201 | 144 | 200 |
| r_innov_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | unicode_exact | 0.485 | 0.480 | 0.005 | [-0.020, 0.031] | 0.429 | 144 | 200 |
| r_innov_1a_sparse_1024 | raw_sparse_1024 | 1A vs raw sparse | char_edit_sim | 0.617 | 0.620 | -0.003 | [-0.025, 0.019] | 0.608 | 144 | 200 |
| r_innov_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | boundary_correct | 0.555 | 0.570 | -0.015 | [-0.091, 0.061] | 0.679 | 144 | 200 |
| r_innov_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | correct | 0.555 | 0.570 | -0.015 | [-0.091, 0.061] | 0.679 | 144 | 200 |
| r_innov_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | unicode_exact | 0.485 | 0.525 | -0.040 | [-0.114, 0.035] | 0.871 | 144 | 200 |
| r_innov_1a_sparse_1024 | rect_dense_t4 | 1A vs rect dense t4 | char_edit_sim | 0.617 | 0.656 | -0.040 | [-0.098, 0.019] | 0.905 | 144 | 200 |
| r_innov_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | boundary_correct | 0.535 | 0.540 | -0.005 | [-0.045, 0.035] | 0.648 | 144 | 200 |
| r_innov_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | correct | 0.540 | 0.540 | 0.000 | [-0.041, 0.041] | 0.552 | 144 | 200 |
| r_innov_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | unicode_exact | 0.485 | 0.480 | 0.005 | [-0.030, 0.040] | 0.448 | 144 | 200 |
| r_innov_1b_full_4096 | raw_sparse_1024 | 1B vs raw sparse | char_edit_sim | 0.611 | 0.620 | -0.009 | [-0.039, 0.021] | 0.720 | 144 | 200 |
| r_innov_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | boundary_correct | 0.535 | 0.570 | -0.035 | [-0.111, 0.039] | 0.840 | 144 | 200 |
| r_innov_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | correct | 0.540 | 0.570 | -0.030 | [-0.106, 0.045] | 0.804 | 144 | 200 |
| r_innov_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | unicode_exact | 0.485 | 0.525 | -0.040 | [-0.115, 0.034] | 0.872 | 144 | 200 |
| r_innov_1b_full_4096 | rect_dense_t4 | 1B vs rect dense t4 | char_edit_sim | 0.611 | 0.656 | -0.046 | [-0.104, 0.012] | 0.940 | 144 | 200 |
| r_innov_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | boundary_correct | 0.535 | 0.500 | 0.035 | [-0.020, 0.091] | 0.126 | 144 | 200 |
| r_innov_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | correct | 0.540 | 0.500 | 0.040 | [-0.015, 0.097] | 0.095 | 144 | 200 |
| r_innov_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | unicode_exact | 0.485 | 0.450 | 0.035 | [-0.020, 0.091] | 0.125 | 144 | 200 |
| r_innov_1b_full_4096 | keyframe_4_prop_4096 | 1B vs keyframe propagation | char_edit_sim | 0.611 | 0.593 | 0.018 | [-0.026, 0.062] | 0.206 | 144 | 200 |
| r_innov_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | boundary_correct | 0.535 | 0.515 | 0.020 | [-0.020, 0.059] | 0.191 | 144 | 200 |
| r_innov_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | correct | 0.540 | 0.520 | 0.020 | [-0.020, 0.059] | 0.191 | 144 | 200 |
| r_innov_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | unicode_exact | 0.485 | 0.455 | 0.030 | [-0.010, 0.069] | 0.080 | 144 | 200 |
| r_innov_1b_full_4096 | m_1b_full_4096 | 1B recurrent vs memoryless M | char_edit_sim | 0.611 | 0.595 | 0.016 | [-0.012, 0.043] | 0.133 | 144 | 200 |
| r_innov_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | boundary_correct | 0.535 | 0.585 | -0.050 | [-0.103, 0.000] | 0.975 | 144 | 200 |
| r_innov_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | correct | 0.540 | 0.585 | -0.045 | [-0.098, 0.010] | 0.958 | 144 | 200 |
| r_innov_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | unicode_exact | 0.485 | 0.530 | -0.045 | [-0.099, 0.010] | 0.959 | 144 | 200 |
| r_innov_1b_full_4096 | dense_full_4096 | 1B vs dense teacher | char_edit_sim | 0.611 | 0.655 | -0.044 | [-0.084, -0.004] | 0.985 | 144 | 200 |

## Gates (primary metric `boundary_correct`; PASS = CI95 lower bound > 0, TREND = diff > 0)

| Checkpoint | Gate B: 1A vs raw sparse | 1A vs rect t4 | Gate C: 1B vs rect t4 | 1B vs keyframe | 1B vs raw | 1B vs M | Gate C verdict | Gate D codec ms (median / p95) | Frontend ms | Gate D |
|---|---|---|---|---|---|---|---|---|---|---|
| m | FAIL | FAIL | FAIL | TREND | FAIL | N/A | FAIL | 4.35 / 4.68 | 49.61 | PASS |
| r_raw | TREND | FAIL | FAIL | TREND | FAIL | FAIL | FAIL | 82.05 / 88.07 | 127.01 | FAIL |
| r_innov | TREND | FAIL | FAIL | TREND | FAIL | TREND | FAIL | 82.06 / 87.30 | 127.28 | FAIL |

Gate D target: median codec_ms <= 10 ms per 16-frame clip on CUDA. `frontend_ms` of codec arms = periph + sensor + sparse ViT + codec (no dense teacher).
