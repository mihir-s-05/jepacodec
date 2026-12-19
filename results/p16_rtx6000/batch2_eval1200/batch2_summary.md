### Batch 2 arms (+ phase-averaged stride, multi-seed uniform_valid)

| Arm | N | Acc | Margin | Tok | Pad | Nbrs | Even | Imbal | Attn GF | Sensor ms | Periph ms | Vision ms | LLM ms | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text_only | 1200 | 0.409 | -0.499 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 33.109 | 33.109 |
| dense_full | 1200 | 0.619 | 2.897 | 4096.000 | 0.470 | 3.500 | 0.500 | 1.000 | 1649.267 | 0.000 | 0.000 | 87.283 | 175.134 | 262.564 |
| temporal_stride_p0 | 1200 | 0.581 | 2.084 | 1024.000 | 0.470 | 3.500 | 1.000 | 4.000 | 412.317 | 0.000 | 0.000 | 26.790 | 55.468 | 82.386 |
| temporal_stride_p1 | 1200 | 0.575 | 2.091 | 1024.000 | 0.470 | 3.500 | 0.000 | 4.000 | 412.317 | 0.000 | 0.000 | 26.332 | 55.162 | 81.617 |
| temporal_stride_p2 | 1200 | 0.585 | 2.202 | 1024.000 | 0.470 | 3.500 | 1.000 | 4.000 | 412.317 | 0.000 | 0.000 | 26.244 | 55.120 | 81.486 |
| temporal_stride_p3 | 1200 | 0.582 | 2.274 | 1024.000 | 0.470 | 3.500 | 0.000 | 4.000 | 412.317 | 0.000 | 0.000 | 26.225 | 55.156 | 81.503 |
| rect_dense_t4 | 1200 | 0.607 | 2.221 | 1004.470 | 0.000 | 3.738 | 0.500 | 1.000 | 396.801 | 0.000 | 0.000 | 24.515 | 54.173 | 78.707 |
| rect_dense_t8 | 1200 | 0.598 | 2.144 | 953.880 | 0.000 | 3.616 | 0.500 | 1.000 | 179.036 | 0.000 | 0.000 | 25.612 | 51.418 | 77.049 |
| spatial_downsample_rect | 1200 | 0.576 | 1.892 | 962.547 | 0.000 | 3.466 | 0.500 | 1.000 | 91.120 | 0.000 | 0.000 | 27.269 | 51.213 | 78.501 |
| uniform_valid_s0 | 1200 | 0.582 | 1.655 | 1024.000 | 0.000 | 1.518 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 32.155 | 55.108 | 87.818 |
| uniform_valid_s1 | 1200 | 0.593 | 1.676 | 1024.000 | 0.000 | 1.517 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 32.166 | 55.083 | 87.808 |
| uniform_valid_s2 | 1200 | 0.596 | 1.677 | 1024.000 | 0.000 | 1.516 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 32.103 | 55.083 | 87.720 |
| regular_lattice_valid | 1200 | 0.618 | 1.846 | 1024.000 | 0.000 | 2.001 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 31.991 | 55.029 | 87.500 |
| sobel_b | 1200 | 0.605 | 1.972 | 1024.000 | 0.000 | 2.435 | 0.467 | 1.231 | 126.915 | 3.544 | 0.000 | 33.247 | 54.935 | 92.434 |
| sobel_b_spatially_shuffled | 1200 | 0.602 | 1.895 | 1024.000 | 0.000 | 1.887 | 0.467 | 1.231 | 126.915 | 3.544 | 0.000 | 33.098 | 54.955 | 92.568 |
| sobel_b_translated | 1200 | 0.606 | 1.903 | 1024.000 | 0.000 | 2.406 | 0.467 | 1.231 | 126.915 | 3.544 | 0.000 | 33.226 | 55.041 | 93.639 |
| sobel_b_raw_diff | 1200 | 0.609 | 2.038 | 1024.000 | 0.000 | 2.557 | 0.468 | 1.294 | 133.424 | 0.289 | 0.000 | 33.049 | 54.975 | 88.983 |
| sobel_b_uncomp_diff | 1200 | 0.613 | 2.052 | 1024.000 | 0.000 | 2.495 | 0.468 | 1.216 | 125.339 | 0.513 | 0.000 | 33.207 | 55.060 | 89.457 |
| sobel_outlier_r025 | 1200 | 0.618 | 1.867 | 1024.000 | 0.000 | 2.096 | 0.474 | 1.057 | 108.978 | 3.544 | 0.000 | 33.926 | 54.960 | 93.731 |
| dinov2_lam100 | 1200 | 0.622 | 2.051 | 1024.000 | 0.000 | 2.314 | 0.478 | 1.290 | 133.001 | 3.544 | 9.998 | 33.860 | 54.928 | 104.294 |
| temporal_stride_avg | 1200 | 0.581 | 2.163 | 1024.000 | 0.470 | 3.500 | 1.000 | 4.000 | 412.317 | 0.000 | 0.000 | 26.790 | 55.468 | 82.386 |
| uniform_valid_avg | 1200 | 0.590 | 1.669 | 1024.000 | 0.000 | 1.517 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 32.155 | 55.108 | 87.818 |

### Preregistered gates (strongest dense = rect_dense_t4)

| Gate | A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G1 | sobel_b | uniform_valid_avg | selection vs multi-seed uniform_valid | 0.605 | 0.590 | 0.015 | -0.004 | 0.033 | 1024 | 1200 |
| G2 | sobel_b | rect_dense_t4 | vs strongest equal-budget dense baseline | 0.605 | 0.607 | -0.002 | -0.025 | 0.023 | 1024 | 1200 |
| G3 | sobel_b | sobel_b_spatially_shuffled | spatial placement (per-frame counts fixed) | 0.605 | 0.602 | 0.003 | -0.015 | 0.023 | 1024 | 1200 |
| G4 | sobel_b | sobel_b_translated | content alignment (shape + counts fixed) | 0.605 | 0.606 | -0.001 | -0.021 | 0.021 | 1024 | 1200 |
| G5 | sobel_b | sobel_b_raw_diff | signal: motion-compensated vs raw diff | 0.605 | 0.609 | -0.004 | -0.022 | 0.013 | 1024 | 1200 |
| G6 | sobel_b | sobel_b_uncomp_diff | signal: motion-compensated vs uncompensated | 0.605 | 0.613 | -0.007 | -0.023 | 0.008 | 1024 | 1200 |
| G7 | dinov2_lam100 | sobel_b | semantic surprise vs Sobel-B | 0.622 | 0.605 | 0.017 | -0.002 | 0.035 | 1024 | 1200 |

### Per-task accuracy

| Arm | Dataset | Task | N | Acc | Frac acc | Margin |
|---|---:|---:|---:|---:|---:|---:|
| text_only | mme_videoocr | change_detection | 100 | 0.300 | 0.305 | -1.384 |
| text_only | mme_videoocr | spatial_grounding | 100 | 0.230 | 0.230 | -1.489 |
| text_only | mme_videoocr | temporal_grounding | 100 | 0.190 | 0.213 | -1.259 |
| text_only | mme_videoocr | text_centric_qa | 200 | 0.285 | 0.295 | -1.516 |
| text_only | mme_videoocr | tracking | 100 | 0.250 | 0.250 | -1.652 |
| text_only | mvbench | action_antonym | 200 | 0.700 | 0.698 | 1.160 |
| text_only | mvbench | fine_grained_action | 200 | 0.305 | 0.302 | -1.157 |
| text_only | mvbench | scene_transition | 200 | 0.680 | 0.677 | 1.411 |
| dense_full | mme_videoocr | change_detection | 100 | 0.540 | 0.540 | 1.576 |
| dense_full | mme_videoocr | spatial_grounding | 100 | 0.620 | 0.630 | 3.481 |
| dense_full | mme_videoocr | temporal_grounding | 100 | 0.370 | 0.375 | -0.311 |
| dense_full | mme_videoocr | text_centric_qa | 200 | 0.710 | 0.708 | 4.569 |
| dense_full | mme_videoocr | tracking | 100 | 0.330 | 0.325 | -1.349 |
| dense_full | mvbench | action_antonym | 200 | 0.685 | 0.688 | 2.846 |
| dense_full | mvbench | fine_grained_action | 200 | 0.465 | 0.472 | -0.080 |
| dense_full | mvbench | scene_transition | 200 | 0.925 | 0.925 | 8.351 |
| temporal_stride_p0 | mme_videoocr | change_detection | 100 | 0.420 | 0.425 | -0.439 |
| temporal_stride_p0 | mme_videoocr | spatial_grounding | 100 | 0.530 | 0.535 | 2.360 |
| temporal_stride_p0 | mme_videoocr | temporal_grounding | 100 | 0.330 | 0.345 | -0.874 |
| temporal_stride_p0 | mme_videoocr | text_centric_qa | 200 | 0.595 | 0.600 | 2.746 |
| temporal_stride_p0 | mme_videoocr | tracking | 100 | 0.310 | 0.315 | -1.469 |
| temporal_stride_p0 | mvbench | action_antonym | 200 | 0.675 | 0.685 | 2.443 |
| temporal_stride_p0 | mvbench | fine_grained_action | 200 | 0.525 | 0.525 | 0.111 |
| temporal_stride_p0 | mvbench | scene_transition | 200 | 0.895 | 0.897 | 7.417 |
| temporal_stride_p1 | mme_videoocr | change_detection | 100 | 0.450 | 0.445 | -0.547 |
| temporal_stride_p1 | mme_videoocr | spatial_grounding | 100 | 0.580 | 0.580 | 2.224 |
| temporal_stride_p1 | mme_videoocr | temporal_grounding | 100 | 0.320 | 0.333 | -1.065 |
| temporal_stride_p1 | mme_videoocr | text_centric_qa | 200 | 0.565 | 0.573 | 2.838 |
| temporal_stride_p1 | mme_videoocr | tracking | 100 | 0.370 | 0.370 | -1.257 |
| temporal_stride_p1 | mvbench | action_antonym | 200 | 0.660 | 0.662 | 2.393 |
| temporal_stride_p1 | mvbench | fine_grained_action | 200 | 0.470 | 0.470 | 0.083 |
| temporal_stride_p1 | mvbench | scene_transition | 200 | 0.895 | 0.892 | 7.552 |
| temporal_stride_p2 | mme_videoocr | change_detection | 100 | 0.480 | 0.480 | -0.024 |
| temporal_stride_p2 | mme_videoocr | spatial_grounding | 100 | 0.600 | 0.600 | 2.396 |
| temporal_stride_p2 | mme_videoocr | temporal_grounding | 100 | 0.290 | 0.308 | -0.766 |
| temporal_stride_p2 | mme_videoocr | text_centric_qa | 200 | 0.600 | 0.610 | 3.169 |
| temporal_stride_p2 | mme_videoocr | tracking | 100 | 0.350 | 0.360 | -1.205 |
| temporal_stride_p2 | mvbench | action_antonym | 200 | 0.655 | 0.655 | 2.274 |
| temporal_stride_p2 | mvbench | fine_grained_action | 200 | 0.490 | 0.489 | -0.064 |
| temporal_stride_p2 | mvbench | scene_transition | 200 | 0.905 | 0.905 | 7.635 |
| temporal_stride_p3 | mme_videoocr | change_detection | 100 | 0.520 | 0.520 | 0.389 |
| temporal_stride_p3 | mme_videoocr | spatial_grounding | 100 | 0.590 | 0.595 | 2.555 |
| temporal_stride_p3 | mme_videoocr | temporal_grounding | 100 | 0.350 | 0.360 | -0.701 |
| temporal_stride_p3 | mme_videoocr | text_centric_qa | 200 | 0.580 | 0.595 | 3.398 |
| temporal_stride_p3 | mme_videoocr | tracking | 100 | 0.320 | 0.315 | -1.173 |
| temporal_stride_p3 | mvbench | action_antonym | 200 | 0.650 | 0.647 | 2.302 |
| temporal_stride_p3 | mvbench | fine_grained_action | 200 | 0.465 | 0.465 | -0.285 |
| temporal_stride_p3 | mvbench | scene_transition | 200 | 0.905 | 0.907 | 7.693 |
| rect_dense_t4 | mme_videoocr | change_detection | 100 | 0.540 | 0.535 | -0.315 |
| rect_dense_t4 | mme_videoocr | spatial_grounding | 100 | 0.600 | 0.595 | 2.643 |
| rect_dense_t4 | mme_videoocr | temporal_grounding | 100 | 0.320 | 0.330 | -0.502 |
| rect_dense_t4 | mme_videoocr | text_centric_qa | 200 | 0.630 | 0.627 | 3.504 |
| rect_dense_t4 | mme_videoocr | tracking | 100 | 0.350 | 0.345 | -1.039 |
| rect_dense_t4 | mvbench | action_antonym | 200 | 0.675 | 0.675 | 2.394 |
| rect_dense_t4 | mvbench | fine_grained_action | 200 | 0.515 | 0.510 | 0.066 |
| rect_dense_t4 | mvbench | scene_transition | 200 | 0.915 | 0.915 | 6.972 |
| rect_dense_t8 | mme_videoocr | change_detection | 100 | 0.530 | 0.530 | 0.310 |
| rect_dense_t8 | mme_videoocr | spatial_grounding | 100 | 0.610 | 0.610 | 2.443 |
| rect_dense_t8 | mme_videoocr | temporal_grounding | 100 | 0.310 | 0.320 | -0.462 |
| rect_dense_t8 | mme_videoocr | text_centric_qa | 200 | 0.600 | 0.600 | 2.661 |
| rect_dense_t8 | mme_videoocr | tracking | 100 | 0.350 | 0.345 | -1.117 |
| rect_dense_t8 | mvbench | action_antonym | 200 | 0.695 | 0.695 | 2.441 |
| rect_dense_t8 | mvbench | fine_grained_action | 200 | 0.490 | 0.490 | -0.004 |
| rect_dense_t8 | mvbench | scene_transition | 200 | 0.905 | 0.907 | 7.179 |
| spatial_downsample_rect | mme_videoocr | change_detection | 100 | 0.430 | 0.430 | 0.240 |
| spatial_downsample_rect | mme_videoocr | spatial_grounding | 100 | 0.540 | 0.540 | 1.915 |
| spatial_downsample_rect | mme_videoocr | temporal_grounding | 100 | 0.380 | 0.390 | -0.352 |
| spatial_downsample_rect | mme_videoocr | text_centric_qa | 200 | 0.555 | 0.560 | 1.490 |
| spatial_downsample_rect | mme_videoocr | tracking | 100 | 0.280 | 0.285 | -1.131 |
| spatial_downsample_rect | mvbench | action_antonym | 200 | 0.680 | 0.685 | 2.212 |
| spatial_downsample_rect | mvbench | fine_grained_action | 200 | 0.490 | 0.490 | 0.085 |
| spatial_downsample_rect | mvbench | scene_transition | 200 | 0.915 | 0.915 | 7.228 |
| uniform_valid_s0 | mme_videoocr | change_detection | 100 | 0.480 | 0.485 | -0.117 |
| uniform_valid_s0 | mme_videoocr | spatial_grounding | 100 | 0.550 | 0.550 | 1.699 |
| uniform_valid_s0 | mme_videoocr | temporal_grounding | 100 | 0.320 | 0.333 | -0.644 |
| uniform_valid_s0 | mme_videoocr | text_centric_qa | 200 | 0.555 | 0.557 | 1.706 |
| uniform_valid_s0 | mme_videoocr | tracking | 100 | 0.330 | 0.330 | -1.085 |
| uniform_valid_s0 | mvbench | action_antonym | 200 | 0.685 | 0.680 | 1.785 |
| uniform_valid_s0 | mvbench | fine_grained_action | 200 | 0.495 | 0.494 | -0.034 |
| uniform_valid_s0 | mvbench | scene_transition | 200 | 0.915 | 0.912 | 6.549 |
| uniform_valid_s1 | mme_videoocr | change_detection | 100 | 0.500 | 0.495 | 0.125 |
| uniform_valid_s1 | mme_videoocr | spatial_grounding | 100 | 0.540 | 0.550 | 1.510 |
| uniform_valid_s1 | mme_videoocr | temporal_grounding | 100 | 0.350 | 0.370 | -0.501 |
| uniform_valid_s1 | mme_videoocr | text_centric_qa | 200 | 0.535 | 0.535 | 1.462 |
| uniform_valid_s1 | mme_videoocr | tracking | 100 | 0.380 | 0.380 | -0.990 |
| uniform_valid_s1 | mvbench | action_antonym | 200 | 0.700 | 0.705 | 1.834 |
| uniform_valid_s1 | mvbench | fine_grained_action | 200 | 0.525 | 0.525 | 0.129 |
| uniform_valid_s1 | mvbench | scene_transition | 200 | 0.915 | 0.912 | 6.556 |
| uniform_valid_s2 | mme_videoocr | change_detection | 100 | 0.420 | 0.425 | -0.240 |
| uniform_valid_s2 | mme_videoocr | spatial_grounding | 100 | 0.590 | 0.590 | 2.254 |
| uniform_valid_s2 | mme_videoocr | temporal_grounding | 100 | 0.400 | 0.415 | -0.450 |
| uniform_valid_s2 | mme_videoocr | text_centric_qa | 200 | 0.560 | 0.562 | 1.643 |
| uniform_valid_s2 | mme_videoocr | tracking | 100 | 0.350 | 0.365 | -1.209 |
| uniform_valid_s2 | mvbench | action_antonym | 200 | 0.700 | 0.700 | 1.899 |
| uniform_valid_s2 | mvbench | fine_grained_action | 200 | 0.520 | 0.512 | -0.138 |
| uniform_valid_s2 | mvbench | scene_transition | 200 | 0.915 | 0.917 | 6.477 |
| regular_lattice_valid | mme_videoocr | change_detection | 100 | 0.510 | 0.510 | 0.460 |
| regular_lattice_valid | mme_videoocr | spatial_grounding | 100 | 0.590 | 0.595 | 1.873 |
| regular_lattice_valid | mme_videoocr | temporal_grounding | 100 | 0.400 | 0.400 | -0.482 |
| regular_lattice_valid | mme_videoocr | text_centric_qa | 200 | 0.610 | 0.610 | 2.324 |
| regular_lattice_valid | mme_videoocr | tracking | 100 | 0.410 | 0.410 | -1.014 |
| regular_lattice_valid | mvbench | action_antonym | 200 | 0.710 | 0.703 | 1.824 |
| regular_lattice_valid | mvbench | fine_grained_action | 200 | 0.530 | 0.525 | 0.073 |
| regular_lattice_valid | mvbench | scene_transition | 200 | 0.905 | 0.905 | 6.441 |
| sobel_b | mme_videoocr | change_detection | 100 | 0.540 | 0.535 | 0.771 |
| sobel_b | mme_videoocr | spatial_grounding | 100 | 0.610 | 0.610 | 2.344 |
| sobel_b | mme_videoocr | temporal_grounding | 100 | 0.330 | 0.335 | -0.657 |
| sobel_b | mme_videoocr | text_centric_qa | 200 | 0.620 | 0.620 | 2.307 |
| sobel_b | mme_videoocr | tracking | 100 | 0.350 | 0.350 | -0.911 |
| sobel_b | mvbench | action_antonym | 200 | 0.690 | 0.693 | 2.040 |
| sobel_b | mvbench | fine_grained_action | 200 | 0.480 | 0.480 | -0.098 |
| sobel_b | mvbench | scene_transition | 200 | 0.925 | 0.927 | 6.810 |
| sobel_b_spatially_shuffled | mme_videoocr | change_detection | 100 | 0.490 | 0.495 | 0.234 |
| sobel_b_spatially_shuffled | mme_videoocr | spatial_grounding | 100 | 0.560 | 0.565 | 2.126 |
| sobel_b_spatially_shuffled | mme_videoocr | temporal_grounding | 100 | 0.370 | 0.385 | -0.802 |
| sobel_b_spatially_shuffled | mme_videoocr | text_centric_qa | 200 | 0.560 | 0.565 | 2.161 |
| sobel_b_spatially_shuffled | mme_videoocr | tracking | 100 | 0.310 | 0.315 | -1.190 |
| sobel_b_spatially_shuffled | mvbench | action_antonym | 200 | 0.735 | 0.730 | 2.152 |
| sobel_b_spatially_shuffled | mvbench | fine_grained_action | 200 | 0.520 | 0.515 | 0.093 |
| sobel_b_spatially_shuffled | mvbench | scene_transition | 200 | 0.930 | 0.930 | 6.782 |
| sobel_b_translated | mme_videoocr | change_detection | 100 | 0.490 | 0.475 | 0.011 |
| sobel_b_translated | mme_videoocr | spatial_grounding | 100 | 0.600 | 0.605 | 2.064 |
| sobel_b_translated | mme_videoocr | temporal_grounding | 100 | 0.330 | 0.345 | -0.649 |
| sobel_b_translated | mme_videoocr | text_centric_qa | 200 | 0.575 | 0.575 | 2.511 |
| sobel_b_translated | mme_videoocr | tracking | 100 | 0.310 | 0.310 | -1.288 |
| sobel_b_translated | mvbench | action_antonym | 200 | 0.745 | 0.743 | 2.149 |
| sobel_b_translated | mvbench | fine_grained_action | 200 | 0.515 | 0.512 | 0.024 |
| sobel_b_translated | mvbench | scene_transition | 200 | 0.935 | 0.935 | 6.664 |
| sobel_b_raw_diff | mme_videoocr | change_detection | 100 | 0.520 | 0.525 | 0.432 |
| sobel_b_raw_diff | mme_videoocr | spatial_grounding | 100 | 0.620 | 0.620 | 2.286 |
| sobel_b_raw_diff | mme_videoocr | temporal_grounding | 100 | 0.330 | 0.330 | -0.635 |
| sobel_b_raw_diff | mme_videoocr | text_centric_qa | 200 | 0.635 | 0.637 | 2.858 |
| sobel_b_raw_diff | mme_videoocr | tracking | 100 | 0.350 | 0.350 | -0.907 |
| sobel_b_raw_diff | mvbench | action_antonym | 200 | 0.700 | 0.700 | 2.012 |
| sobel_b_raw_diff | mvbench | fine_grained_action | 200 | 0.485 | 0.492 | -0.104 |
| sobel_b_raw_diff | mvbench | scene_transition | 200 | 0.925 | 0.925 | 6.871 |
| sobel_b_uncomp_diff | mme_videoocr | change_detection | 100 | 0.550 | 0.555 | 0.821 |
| sobel_b_uncomp_diff | mme_videoocr | spatial_grounding | 100 | 0.650 | 0.645 | 2.603 |
| sobel_b_uncomp_diff | mme_videoocr | temporal_grounding | 100 | 0.320 | 0.345 | -0.591 |
| sobel_b_uncomp_diff | mme_videoocr | text_centric_qa | 200 | 0.630 | 0.635 | 2.809 |
| sobel_b_uncomp_diff | mme_videoocr | tracking | 100 | 0.360 | 0.370 | -0.780 |
| sobel_b_uncomp_diff | mvbench | action_antonym | 200 | 0.690 | 0.698 | 1.953 |
| sobel_b_uncomp_diff | mvbench | fine_grained_action | 200 | 0.500 | 0.497 | -0.159 |
| sobel_b_uncomp_diff | mvbench | scene_transition | 200 | 0.915 | 0.917 | 6.681 |
| sobel_outlier_r025 | mme_videoocr | change_detection | 100 | 0.570 | 0.575 | 0.853 |
| sobel_outlier_r025 | mme_videoocr | spatial_grounding | 100 | 0.610 | 0.615 | 2.076 |
| sobel_outlier_r025 | mme_videoocr | temporal_grounding | 100 | 0.390 | 0.405 | -0.480 |
| sobel_outlier_r025 | mme_videoocr | text_centric_qa | 200 | 0.600 | 0.603 | 2.231 |
| sobel_outlier_r025 | mme_videoocr | tracking | 100 | 0.400 | 0.400 | -1.084 |
| sobel_outlier_r025 | mvbench | action_antonym | 200 | 0.705 | 0.708 | 1.948 |
| sobel_outlier_r025 | mvbench | fine_grained_action | 200 | 0.520 | 0.517 | -0.037 |
| sobel_outlier_r025 | mvbench | scene_transition | 200 | 0.900 | 0.900 | 6.376 |
| dinov2_lam100 | mme_videoocr | change_detection | 100 | 0.490 | 0.480 | 0.053 |
| dinov2_lam100 | mme_videoocr | spatial_grounding | 100 | 0.620 | 0.615 | 2.319 |
| dinov2_lam100 | mme_videoocr | temporal_grounding | 100 | 0.360 | 0.365 | -0.418 |
| dinov2_lam100 | mme_videoocr | text_centric_qa | 200 | 0.640 | 0.635 | 2.701 |
| dinov2_lam100 | mme_videoocr | tracking | 100 | 0.390 | 0.395 | -0.798 |
| dinov2_lam100 | mvbench | action_antonym | 200 | 0.735 | 0.735 | 2.135 |
| dinov2_lam100 | mvbench | fine_grained_action | 200 | 0.485 | 0.490 | -0.029 |
| dinov2_lam100 | mvbench | scene_transition | 200 | 0.940 | 0.940 | 6.920 |
| temporal_stride_avg | mme_videoocr | change_detection | 100 | 0.468 | 0.468 | -0.155 |
| temporal_stride_avg | mme_videoocr | spatial_grounding | 100 | 0.575 | 0.578 | 2.384 |
| temporal_stride_avg | mme_videoocr | temporal_grounding | 100 | 0.323 | 0.336 | -0.852 |
| temporal_stride_avg | mme_videoocr | text_centric_qa | 200 | 0.585 | 0.594 | 3.038 |
| temporal_stride_avg | mme_videoocr | tracking | 100 | 0.338 | 0.340 | -1.276 |
| temporal_stride_avg | mvbench | action_antonym | 200 | 0.660 | 0.662 | 2.353 |
| temporal_stride_avg | mvbench | fine_grained_action | 200 | 0.487 | 0.487 | -0.039 |
| temporal_stride_avg | mvbench | scene_transition | 200 | 0.900 | 0.901 | 7.574 |
| uniform_valid_avg | mme_videoocr | change_detection | 100 | 0.467 | 0.468 | -0.077 |
| uniform_valid_avg | mme_videoocr | spatial_grounding | 100 | 0.560 | 0.563 | 1.821 |
| uniform_valid_avg | mme_videoocr | temporal_grounding | 100 | 0.357 | 0.373 | -0.532 |
| uniform_valid_avg | mme_videoocr | text_centric_qa | 200 | 0.550 | 0.552 | 1.604 |
| uniform_valid_avg | mme_videoocr | tracking | 100 | 0.353 | 0.358 | -1.095 |
| uniform_valid_avg | mvbench | action_antonym | 200 | 0.695 | 0.695 | 1.840 |
| uniform_valid_avg | mvbench | fine_grained_action | 200 | 0.513 | 0.511 | -0.014 |
| uniform_valid_avg | mvbench | scene_transition | 200 | 0.915 | 0.914 | 6.527 |

### Secondary paired bootstrap (resampled by video_id)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text_only | uniform_valid_avg | vs uniform_valid_avg | 0.409 | 0.590 | -0.181 | -0.211 | -0.148 | 1024 | 1200 |
| dense_full | uniform_valid_avg | vs uniform_valid_avg | 0.619 | 0.590 | 0.029 | 0.006 | 0.051 | 1024 | 1200 |
| rect_dense_t4 | uniform_valid_avg | vs uniform_valid_avg | 0.607 | 0.590 | 0.016 | -0.006 | 0.037 | 1024 | 1200 |
| rect_dense_t8 | uniform_valid_avg | vs uniform_valid_avg | 0.598 | 0.590 | 0.008 | -0.012 | 0.029 | 1024 | 1200 |
| spatial_downsample_rect | uniform_valid_avg | vs uniform_valid_avg | 0.576 | 0.590 | -0.014 | -0.036 | 0.006 | 1024 | 1200 |
| regular_lattice_valid | uniform_valid_avg | vs uniform_valid_avg | 0.618 | 0.590 | 0.028 | 0.011 | 0.046 | 1024 | 1200 |
| sobel_b | uniform_valid_avg | vs uniform_valid_avg | 0.605 | 0.590 | 0.015 | -0.004 | 0.033 | 1024 | 1200 |
| sobel_b_spatially_shuffled | uniform_valid_avg | vs uniform_valid_avg | 0.602 | 0.590 | 0.011 | -0.006 | 0.029 | 1024 | 1200 |
| sobel_b_translated | uniform_valid_avg | vs uniform_valid_avg | 0.606 | 0.590 | 0.016 | -0.003 | 0.036 | 1024 | 1200 |
| sobel_b_raw_diff | uniform_valid_avg | vs uniform_valid_avg | 0.609 | 0.590 | 0.019 | -0.001 | 0.038 | 1024 | 1200 |
| sobel_b_uncomp_diff | uniform_valid_avg | vs uniform_valid_avg | 0.613 | 0.590 | 0.022 | 0.004 | 0.042 | 1024 | 1200 |
| sobel_outlier_r025 | uniform_valid_avg | vs uniform_valid_avg | 0.618 | 0.590 | 0.028 | 0.010 | 0.045 | 1024 | 1200 |
| dinov2_lam100 | uniform_valid_avg | vs uniform_valid_avg | 0.622 | 0.590 | 0.031 | 0.013 | 0.049 | 1024 | 1200 |
| text_only | temporal_stride_avg | vs temporal_stride_avg | 0.409 | 0.581 | -0.171 | -0.203 | -0.137 | 1024 | 1200 |
| dense_full | temporal_stride_avg | vs temporal_stride_avg | 0.619 | 0.581 | 0.039 | 0.021 | 0.057 | 1024 | 1200 |
| rect_dense_t4 | temporal_stride_avg | vs temporal_stride_avg | 0.607 | 0.581 | 0.026 | 0.008 | 0.044 | 1024 | 1200 |
| rect_dense_t8 | temporal_stride_avg | vs temporal_stride_avg | 0.598 | 0.581 | 0.018 | 0.001 | 0.035 | 1024 | 1200 |
| spatial_downsample_rect | temporal_stride_avg | vs temporal_stride_avg | 0.576 | 0.581 | -0.005 | -0.023 | 0.013 | 1024 | 1200 |
| regular_lattice_valid | temporal_stride_avg | vs temporal_stride_avg | 0.618 | 0.581 | 0.038 | 0.016 | 0.058 | 1024 | 1200 |
| sobel_b | temporal_stride_avg | vs temporal_stride_avg | 0.605 | 0.581 | 0.024 | 0.004 | 0.045 | 1024 | 1200 |
| sobel_b_spatially_shuffled | temporal_stride_avg | vs temporal_stride_avg | 0.602 | 0.581 | 0.021 | 0.001 | 0.041 | 1024 | 1200 |
| sobel_b_translated | temporal_stride_avg | vs temporal_stride_avg | 0.606 | 0.581 | 0.025 | 0.005 | 0.045 | 1024 | 1200 |
| sobel_b_raw_diff | temporal_stride_avg | vs temporal_stride_avg | 0.609 | 0.581 | 0.029 | 0.008 | 0.049 | 1024 | 1200 |
| sobel_b_uncomp_diff | temporal_stride_avg | vs temporal_stride_avg | 0.613 | 0.581 | 0.032 | 0.012 | 0.052 | 1024 | 1200 |
| sobel_outlier_r025 | temporal_stride_avg | vs temporal_stride_avg | 0.618 | 0.581 | 0.038 | 0.017 | 0.058 | 1024 | 1200 |
| dinov2_lam100 | temporal_stride_avg | vs temporal_stride_avg | 0.622 | 0.581 | 0.041 | 0.022 | 0.060 | 1024 | 1200 |
