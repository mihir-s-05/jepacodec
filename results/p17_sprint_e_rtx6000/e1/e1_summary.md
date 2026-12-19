### Sprint E1 arms (+ 3-seed uniform_valid averages) and retention

| Arm | N | Acc | Margin | Tok | Pad | cos | cos ctr | rel L2 | norm ratio | DeepStack cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text_only | 544 | 0.322 | -1.835 | 0.000 | 0.000 | - | - | - | - | - |
| dense_full | 544 | 0.544 | 1.790 | 4096.000 | 0.414 | - | - | - | - | - |
| rect_dense_t4 | 544 | 0.496 | 1.154 | 1010.250 | 0.000 | - | - | - | - | - |
| dense_gather_uniform_valid_s0 | 544 | 0.509 | 1.322 | 1024.000 | 0.000 | - | - | - | - | - |
| sparse_encode_uniform_valid_s0 | 544 | 0.493 | 0.920 | 1024.000 | 0.000 | 0.620 | 0.490 | 1.056 | 1.167 | 0.674 |
| dense_gather_uniform_valid_s1 | 544 | 0.528 | 1.475 | 1024.000 | 0.000 | - | - | - | - | - |
| sparse_encode_uniform_valid_s1 | 544 | 0.520 | 1.064 | 1024.000 | 0.000 | 0.621 | 0.491 | 1.056 | 1.170 | 0.676 |
| dense_gather_uniform_valid_s2 | 544 | 0.496 | 1.274 | 1024.000 | 0.000 | - | - | - | - | - |
| sparse_encode_uniform_valid_s2 | 544 | 0.502 | 0.928 | 1024.000 | 0.000 | 0.621 | 0.491 | 1.056 | 1.169 | 0.675 |
| dense_gather_regular_lattice_valid | 544 | 0.529 | 1.526 | 1024.000 | 0.000 | - | - | - | - | - |
| sparse_encode_regular_lattice_valid | 544 | 0.518 | 1.283 | 1024.000 | 0.000 | 0.628 | 0.501 | 1.047 | 1.171 | 0.682 |
| dense_gather_sobel_outlier_r025 | 544 | 0.524 | 1.499 | 1024.000 | 0.000 | - | - | - | - | - |
| sparse_encode_sobel_outlier_r025 | 544 | 0.542 | 1.459 | 1024.000 | 0.000 | 0.704 | 0.590 | 0.881 | 1.082 | 0.729 |
| dense_gather_sobel_b | 544 | 0.520 | 1.356 | 1024.000 | 0.000 | - | - | - | - | - |
| sparse_encode_sobel_b | 544 | 0.539 | 1.296 | 1024.000 | 0.000 | 0.751 | 0.652 | 0.776 | 1.050 | 0.772 |
| sobel_b_spatially_shuffled | 544 | 0.511 | 0.925 | 1024.000 | 0.000 | 0.700 | 0.595 | 0.887 | 1.116 | 0.746 |
| sobel_b_translated | 544 | 0.502 | 1.011 | 1024.000 | 0.000 | 0.717 | 0.615 | 0.851 | 1.095 | 0.749 |
| dense_gather_uniform_valid_avg | 544 | 0.511 | 1.357 | 1024.000 | 0.000 | - | - | - | - | - |
| sparse_encode_uniform_valid_avg | 544 | 0.505 | 0.971 | 1024.000 | 0.000 | 0.621 | 0.491 | 1.056 | 1.168 | 0.674 |

### L(P) = Acc(sparse_encode, P) - Acc(dense_gather, P)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse_encode_uniform_valid_s0 | dense_gather_uniform_valid_s0 | L(uniform_valid_s0) | 0.493 | 0.509 | -0.017 | -0.050 | 0.017 | 496 | 544 |
| sparse_encode_uniform_valid_s1 | dense_gather_uniform_valid_s1 | L(uniform_valid_s1) | 0.520 | 0.528 | -0.007 | -0.040 | 0.026 | 496 | 544 |
| sparse_encode_uniform_valid_s2 | dense_gather_uniform_valid_s2 | L(uniform_valid_s2) | 0.502 | 0.496 | 0.006 | -0.029 | 0.040 | 496 | 544 |
| sparse_encode_regular_lattice_valid | dense_gather_regular_lattice_valid | L(regular_lattice_valid) | 0.518 | 0.529 | -0.011 | -0.047 | 0.026 | 496 | 544 |
| sparse_encode_sobel_outlier_r025 | dense_gather_sobel_outlier_r025 | L(sobel_outlier_r025) | 0.542 | 0.524 | 0.018 | -0.011 | 0.049 | 496 | 544 |
| sparse_encode_sobel_b | dense_gather_sobel_b | L(sobel_b) | 0.539 | 0.520 | 0.018 | -0.007 | 0.046 | 496 | 544 |
| sparse_encode_uniform_valid_avg | dense_gather_uniform_valid_avg | L(uniform_valid_avg) | 0.505 | 0.511 | -0.006 | -0.030 | 0.018 | 496 | 544 |

### Interactions I = L(P) - L(base)

| Name | Policy | Base | DiD acc | CI lo | CI hi | DiD margin | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I_MAD | sobel_outlier_r025 | uniform_valid_avg | 0.025 | -0.008 | 0.057 | 0.346 | 496 | 544 |
| I_lattice | regular_lattice_valid | uniform_valid_avg | -0.005 | -0.038 | 0.029 | 0.143 | 496 | 544 |
| I_MAD_minus_I_lattice | sobel_outlier_r025 | regular_lattice_valid | 0.029 | -0.013 | 0.071 | 0.203 | 496 | 544 |
| I_sobel_b | sobel_b | uniform_valid_avg | 0.025 | -0.006 | 0.056 | 0.326 | 496 | 544 |

### Paired bootstrap (resampled by video_id)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_gather_uniform_valid_avg | rect_dense_t4 | dense_gather uniform_valid_avg vs rect_dense_t4 | 0.511 | 0.496 | 0.015 | -0.021 | 0.050 | 496 | 544 |
| dense_gather_uniform_valid_avg | dense_full | dense_gather uniform_valid_avg vs dense_full | 0.511 | 0.544 | -0.033 | -0.061 | -0.006 | 496 | 544 |
| dense_gather_regular_lattice_valid | rect_dense_t4 | dense_gather regular_lattice_valid vs rect_dense_t4 | 0.529 | 0.496 | 0.033 | -0.006 | 0.072 | 496 | 544 |
| dense_gather_regular_lattice_valid | dense_full | dense_gather regular_lattice_valid vs dense_full | 0.529 | 0.544 | -0.015 | -0.044 | 0.015 | 496 | 544 |
| dense_gather_sobel_outlier_r025 | rect_dense_t4 | dense_gather sobel_outlier_r025 vs rect_dense_t4 | 0.524 | 0.496 | 0.028 | -0.011 | 0.067 | 496 | 544 |
| dense_gather_sobel_outlier_r025 | dense_full | dense_gather sobel_outlier_r025 vs dense_full | 0.524 | 0.544 | -0.020 | -0.050 | 0.009 | 496 | 544 |
| dense_gather_sobel_b | rect_dense_t4 | dense_gather sobel_b vs rect_dense_t4 | 0.520 | 0.496 | 0.024 | -0.017 | 0.064 | 496 | 544 |
| dense_gather_sobel_b | dense_full | dense_gather sobel_b vs dense_full | 0.520 | 0.544 | -0.024 | -0.055 | 0.007 | 496 | 544 |
| dense_gather_regular_lattice_valid | dense_gather_uniform_valid_avg | dense_gather regular_lattice_valid vs uniform_valid_avg | 0.529 | 0.511 | 0.018 | -0.004 | 0.041 | 496 | 544 |
| dense_gather_sobel_outlier_r025 | dense_gather_uniform_valid_avg | dense_gather sobel_outlier_r025 vs uniform_valid_avg | 0.524 | 0.511 | 0.013 | -0.012 | 0.037 | 496 | 544 |
| dense_gather_sobel_b | dense_gather_uniform_valid_avg | dense_gather sobel_b vs uniform_valid_avg | 0.520 | 0.511 | 0.009 | -0.017 | 0.035 | 496 | 544 |
| sparse_encode_uniform_valid_avg | rect_dense_t4 | sparse_encode uniform_valid_avg vs rect_dense_t4 | 0.505 | 0.496 | 0.009 | -0.027 | 0.044 | 496 | 544 |
| sparse_encode_uniform_valid_avg | dense_full | sparse_encode uniform_valid_avg vs dense_full | 0.505 | 0.544 | -0.039 | -0.071 | -0.008 | 496 | 544 |
| sparse_encode_regular_lattice_valid | rect_dense_t4 | sparse_encode regular_lattice_valid vs rect_dense_t4 | 0.518 | 0.496 | 0.022 | -0.018 | 0.062 | 496 | 544 |
| sparse_encode_regular_lattice_valid | dense_full | sparse_encode regular_lattice_valid vs dense_full | 0.518 | 0.544 | -0.026 | -0.063 | 0.011 | 496 | 544 |
| sparse_encode_sobel_outlier_r025 | rect_dense_t4 | sparse_encode sobel_outlier_r025 vs rect_dense_t4 | 0.542 | 0.496 | 0.046 | 0.007 | 0.085 | 496 | 544 |
| sparse_encode_sobel_outlier_r025 | dense_full | sparse_encode sobel_outlier_r025 vs dense_full | 0.542 | 0.544 | -0.002 | -0.034 | 0.031 | 496 | 544 |
| sparse_encode_sobel_b | rect_dense_t4 | sparse_encode sobel_b vs rect_dense_t4 | 0.539 | 0.496 | 0.042 | 0.004 | 0.081 | 496 | 544 |
| sparse_encode_sobel_b | dense_full | sparse_encode sobel_b vs dense_full | 0.539 | 0.544 | -0.006 | -0.037 | 0.026 | 496 | 544 |
| sparse_encode_regular_lattice_valid | sparse_encode_uniform_valid_avg | sparse_encode regular_lattice_valid vs uniform_valid_avg | 0.518 | 0.505 | 0.013 | -0.013 | 0.041 | 496 | 544 |
| sparse_encode_sobel_outlier_r025 | sparse_encode_uniform_valid_avg | sparse_encode sobel_outlier_r025 vs uniform_valid_avg | 0.542 | 0.505 | 0.037 | 0.009 | 0.066 | 496 | 544 |
| sparse_encode_sobel_b | sparse_encode_uniform_valid_avg | sparse_encode sobel_b vs uniform_valid_avg | 0.539 | 0.505 | 0.034 | 0.004 | 0.064 | 496 | 544 |
| sparse_encode_sobel_b | sobel_b_spatially_shuffled | Sobel-B placement (per-frame counts fixed) | 0.539 | 0.511 | 0.028 | -0.005 | 0.061 | 496 | 544 |
| sparse_encode_sobel_b | sobel_b_translated | Sobel-B content alignment (shape + counts fixed) | 0.539 | 0.502 | 0.037 | 0.004 | 0.070 | 496 | 544 |

### Per-task accuracy

| Arm | Dataset | Task | N | Acc | Frac acc | Margin |
|---|---:|---:|---:|---:|---:|---:|
| text_only | mme_videoocr | AIGC_video | 7 | 0.143 | 0.143 | -3.018 |
| text_only | mme_videoocr | adversarial_video | 50 | 0.360 | 0.380 | -1.147 |
| text_only | mme_videoocr | complex_reasoning | 125 | 0.432 | 0.444 | -0.545 |
| text_only | mme_videoocr | mathematical_formula_parsing | 50 | 0.540 | 0.520 | 1.252 |
| text_only | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.110 | 0.115 | -5.217 |
| text_only | mme_videoocr | named_entity_recognition | 33 | 0.303 | 0.283 | -1.337 |
| text_only | mme_videoocr | scrolling_text_comprehension | 50 | 0.260 | 0.260 | -1.647 |
| text_only | mme_videoocr | subtitle_based_video_understanding | 79 | 0.367 | 0.367 | -1.987 |
| text_only | mme_videoocr | table_parsing | 50 | 0.240 | 0.240 | -2.183 |
| dense_full | mme_videoocr | AIGC_video | 7 | 0.571 | 0.571 | 1.982 |
| dense_full | mme_videoocr | adversarial_video | 50 | 0.640 | 0.650 | 4.785 |
| dense_full | mme_videoocr | complex_reasoning | 125 | 0.536 | 0.524 | 1.208 |
| dense_full | mme_videoocr | mathematical_formula_parsing | 50 | 0.620 | 0.610 | 2.140 |
| dense_full | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.200 | 0.195 | -3.180 |
| dense_full | mme_videoocr | named_entity_recognition | 33 | 0.697 | 0.712 | 4.614 |
| dense_full | mme_videoocr | scrolling_text_comprehension | 50 | 0.640 | 0.620 | 3.507 |
| dense_full | mme_videoocr | subtitle_based_video_understanding | 79 | 0.797 | 0.797 | 5.652 |
| dense_full | mme_videoocr | table_parsing | 50 | 0.480 | 0.480 | 0.135 |
| rect_dense_t4 | mme_videoocr | AIGC_video | 7 | 0.714 | 0.714 | 2.482 |
| rect_dense_t4 | mme_videoocr | adversarial_video | 50 | 0.540 | 0.540 | 2.247 |
| rect_dense_t4 | mme_videoocr | complex_reasoning | 125 | 0.512 | 0.512 | 1.233 |
| rect_dense_t4 | mme_videoocr | mathematical_formula_parsing | 50 | 0.560 | 0.560 | 2.695 |
| rect_dense_t4 | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.260 | 0.260 | -2.816 |
| rect_dense_t4 | mme_videoocr | named_entity_recognition | 33 | 0.576 | 0.576 | 2.621 |
| rect_dense_t4 | mme_videoocr | scrolling_text_comprehension | 50 | 0.580 | 0.580 | 3.077 |
| rect_dense_t4 | mme_videoocr | subtitle_based_video_understanding | 79 | 0.658 | 0.671 | 3.290 |
| rect_dense_t4 | mme_videoocr | table_parsing | 50 | 0.400 | 0.400 | -0.190 |
| dense_gather_uniform_valid_s0 | mme_videoocr | AIGC_video | 7 | 0.571 | 0.571 | 1.786 |
| dense_gather_uniform_valid_s0 | mme_videoocr | adversarial_video | 50 | 0.640 | 0.640 | 3.665 |
| dense_gather_uniform_valid_s0 | mme_videoocr | complex_reasoning | 125 | 0.560 | 0.556 | 1.458 |
| dense_gather_uniform_valid_s0 | mme_videoocr | mathematical_formula_parsing | 50 | 0.580 | 0.580 | 2.220 |
| dense_gather_uniform_valid_s0 | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.170 | 0.170 | -2.871 |
| dense_gather_uniform_valid_s0 | mme_videoocr | named_entity_recognition | 33 | 0.697 | 0.697 | 3.545 |
| dense_gather_uniform_valid_s0 | mme_videoocr | scrolling_text_comprehension | 50 | 0.540 | 0.530 | 2.385 |
| dense_gather_uniform_valid_s0 | mme_videoocr | subtitle_based_video_understanding | 79 | 0.696 | 0.696 | 3.929 |
| dense_gather_uniform_valid_s0 | mme_videoocr | table_parsing | 50 | 0.400 | 0.400 | -0.587 |
| sparse_encode_uniform_valid_s0 | mme_videoocr | AIGC_video | 7 | 0.429 | 0.429 | 1.196 |
| sparse_encode_uniform_valid_s0 | mme_videoocr | adversarial_video | 50 | 0.620 | 0.620 | 3.455 |
| sparse_encode_uniform_valid_s0 | mme_videoocr | complex_reasoning | 125 | 0.512 | 0.508 | 0.903 |
| sparse_encode_uniform_valid_s0 | mme_videoocr | mathematical_formula_parsing | 50 | 0.560 | 0.570 | 1.960 |
| sparse_encode_uniform_valid_s0 | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.200 | 0.195 | -3.270 |
| sparse_encode_uniform_valid_s0 | mme_videoocr | named_entity_recognition | 33 | 0.576 | 0.576 | 2.973 |
| sparse_encode_uniform_valid_s0 | mme_videoocr | scrolling_text_comprehension | 50 | 0.620 | 0.610 | 2.635 |
| sparse_encode_uniform_valid_s0 | mme_videoocr | subtitle_based_video_understanding | 79 | 0.696 | 0.690 | 3.337 |
| sparse_encode_uniform_valid_s0 | mme_videoocr | table_parsing | 50 | 0.340 | 0.350 | -1.160 |
| dense_gather_uniform_valid_s1 | mme_videoocr | AIGC_video | 7 | 0.571 | 0.571 | 2.179 |
| dense_gather_uniform_valid_s1 | mme_videoocr | adversarial_video | 50 | 0.620 | 0.620 | 3.245 |
| dense_gather_uniform_valid_s1 | mme_videoocr | complex_reasoning | 125 | 0.536 | 0.540 | 1.382 |
| dense_gather_uniform_valid_s1 | mme_videoocr | mathematical_formula_parsing | 50 | 0.580 | 0.590 | 1.815 |
| dense_gather_uniform_valid_s1 | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.250 | 0.255 | -2.495 |
| dense_gather_uniform_valid_s1 | mme_videoocr | named_entity_recognition | 33 | 0.606 | 0.606 | 3.894 |
| dense_gather_uniform_valid_s1 | mme_videoocr | scrolling_text_comprehension | 50 | 0.580 | 0.570 | 2.915 |
| dense_gather_uniform_valid_s1 | mme_videoocr | subtitle_based_video_understanding | 79 | 0.759 | 0.759 | 4.296 |
| dense_gather_uniform_valid_s1 | mme_videoocr | table_parsing | 50 | 0.440 | 0.440 | -0.050 |
| sparse_encode_uniform_valid_s1 | mme_videoocr | AIGC_video | 7 | 0.714 | 0.714 | 2.250 |
| sparse_encode_uniform_valid_s1 | mme_videoocr | adversarial_video | 50 | 0.660 | 0.670 | 2.978 |
| sparse_encode_uniform_valid_s1 | mme_videoocr | complex_reasoning | 125 | 0.544 | 0.548 | 1.091 |
| sparse_encode_uniform_valid_s1 | mme_videoocr | mathematical_formula_parsing | 50 | 0.620 | 0.610 | 1.520 |
| sparse_encode_uniform_valid_s1 | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.230 | 0.230 | -2.721 |
| sparse_encode_uniform_valid_s1 | mme_videoocr | named_entity_recognition | 33 | 0.636 | 0.636 | 3.235 |
| sparse_encode_uniform_valid_s1 | mme_videoocr | scrolling_text_comprehension | 50 | 0.640 | 0.640 | 2.863 |
| sparse_encode_uniform_valid_s1 | mme_videoocr | subtitle_based_video_understanding | 79 | 0.684 | 0.690 | 3.503 |
| sparse_encode_uniform_valid_s1 | mme_videoocr | table_parsing | 50 | 0.320 | 0.320 | -1.052 |
| dense_gather_uniform_valid_s2 | mme_videoocr | AIGC_video | 7 | 0.571 | 0.571 | 1.054 |
| dense_gather_uniform_valid_s2 | mme_videoocr | adversarial_video | 50 | 0.620 | 0.630 | 4.043 |
| dense_gather_uniform_valid_s2 | mme_videoocr | complex_reasoning | 125 | 0.520 | 0.519 | 1.004 |
| dense_gather_uniform_valid_s2 | mme_videoocr | mathematical_formula_parsing | 50 | 0.560 | 0.540 | 1.758 |
| dense_gather_uniform_valid_s2 | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.200 | 0.205 | -2.551 |
| dense_gather_uniform_valid_s2 | mme_videoocr | named_entity_recognition | 33 | 0.636 | 0.636 | 3.595 |
| dense_gather_uniform_valid_s2 | mme_videoocr | scrolling_text_comprehension | 50 | 0.540 | 0.540 | 2.785 |
| dense_gather_uniform_valid_s2 | mme_videoocr | subtitle_based_video_understanding | 79 | 0.696 | 0.703 | 3.671 |
| dense_gather_uniform_valid_s2 | mme_videoocr | table_parsing | 50 | 0.380 | 0.390 | -0.452 |
| sparse_encode_uniform_valid_s2 | mme_videoocr | AIGC_video | 7 | 0.714 | 0.714 | 1.964 |
| sparse_encode_uniform_valid_s2 | mme_videoocr | adversarial_video | 50 | 0.700 | 0.700 | 3.520 |
| sparse_encode_uniform_valid_s2 | mme_videoocr | complex_reasoning | 125 | 0.496 | 0.496 | 0.556 |
| sparse_encode_uniform_valid_s2 | mme_videoocr | mathematical_formula_parsing | 50 | 0.540 | 0.540 | 1.738 |
| sparse_encode_uniform_valid_s2 | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.200 | 0.205 | -2.793 |
| sparse_encode_uniform_valid_s2 | mme_videoocr | named_entity_recognition | 33 | 0.606 | 0.606 | 2.655 |
| sparse_encode_uniform_valid_s2 | mme_videoocr | scrolling_text_comprehension | 50 | 0.660 | 0.650 | 3.040 |
| sparse_encode_uniform_valid_s2 | mme_videoocr | subtitle_based_video_understanding | 79 | 0.646 | 0.646 | 3.263 |
| sparse_encode_uniform_valid_s2 | mme_videoocr | table_parsing | 50 | 0.400 | 0.400 | -1.190 |
| dense_gather_regular_lattice_valid | mme_videoocr | AIGC_video | 7 | 0.571 | 0.571 | 1.411 |
| dense_gather_regular_lattice_valid | mme_videoocr | adversarial_video | 50 | 0.640 | 0.650 | 3.982 |
| dense_gather_regular_lattice_valid | mme_videoocr | complex_reasoning | 125 | 0.512 | 0.512 | 1.153 |
| dense_gather_regular_lattice_valid | mme_videoocr | mathematical_formula_parsing | 50 | 0.580 | 0.580 | 2.145 |
| dense_gather_regular_lattice_valid | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.240 | 0.240 | -2.499 |
| dense_gather_regular_lattice_valid | mme_videoocr | named_entity_recognition | 33 | 0.636 | 0.636 | 3.716 |
| dense_gather_regular_lattice_valid | mme_videoocr | scrolling_text_comprehension | 50 | 0.600 | 0.600 | 2.713 |
| dense_gather_regular_lattice_valid | mme_videoocr | subtitle_based_video_understanding | 79 | 0.785 | 0.783 | 4.627 |
| dense_gather_regular_lattice_valid | mme_videoocr | table_parsing | 50 | 0.440 | 0.440 | -0.085 |
| sparse_encode_regular_lattice_valid | mme_videoocr | AIGC_video | 7 | 0.429 | 0.429 | -0.607 |
| sparse_encode_regular_lattice_valid | mme_videoocr | adversarial_video | 50 | 0.680 | 0.690 | 3.605 |
| sparse_encode_regular_lattice_valid | mme_videoocr | complex_reasoning | 125 | 0.536 | 0.532 | 1.036 |
| sparse_encode_regular_lattice_valid | mme_videoocr | mathematical_formula_parsing | 50 | 0.500 | 0.510 | 1.797 |
| sparse_encode_regular_lattice_valid | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.230 | 0.230 | -2.474 |
| sparse_encode_regular_lattice_valid | mme_videoocr | named_entity_recognition | 33 | 0.576 | 0.576 | 3.042 |
| sparse_encode_regular_lattice_valid | mme_videoocr | scrolling_text_comprehension | 50 | 0.640 | 0.640 | 2.997 |
| sparse_encode_regular_lattice_valid | mme_videoocr | subtitle_based_video_understanding | 79 | 0.722 | 0.722 | 4.002 |
| sparse_encode_regular_lattice_valid | mme_videoocr | table_parsing | 50 | 0.440 | 0.440 | -0.333 |
| dense_gather_sobel_outlier_r025 | mme_videoocr | AIGC_video | 7 | 0.571 | 0.571 | 1.875 |
| dense_gather_sobel_outlier_r025 | mme_videoocr | adversarial_video | 50 | 0.660 | 0.650 | 3.723 |
| dense_gather_sobel_outlier_r025 | mme_videoocr | complex_reasoning | 125 | 0.544 | 0.544 | 1.417 |
| dense_gather_sobel_outlier_r025 | mme_videoocr | mathematical_formula_parsing | 50 | 0.560 | 0.560 | 1.920 |
| dense_gather_sobel_outlier_r025 | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.160 | 0.160 | -3.220 |
| dense_gather_sobel_outlier_r025 | mme_videoocr | named_entity_recognition | 33 | 0.636 | 0.636 | 4.182 |
| dense_gather_sobel_outlier_r025 | mme_videoocr | scrolling_text_comprehension | 50 | 0.640 | 0.620 | 2.622 |
| dense_gather_sobel_outlier_r025 | mme_videoocr | subtitle_based_video_understanding | 79 | 0.772 | 0.772 | 5.229 |
| dense_gather_sobel_outlier_r025 | mme_videoocr | table_parsing | 50 | 0.440 | 0.440 | -0.340 |
| sparse_encode_sobel_outlier_r025 | mme_videoocr | AIGC_video | 7 | 0.571 | 0.571 | 1.464 |
| sparse_encode_sobel_outlier_r025 | mme_videoocr | adversarial_video | 50 | 0.680 | 0.680 | 3.460 |
| sparse_encode_sobel_outlier_r025 | mme_videoocr | complex_reasoning | 125 | 0.592 | 0.588 | 1.515 |
| sparse_encode_sobel_outlier_r025 | mme_videoocr | mathematical_formula_parsing | 50 | 0.580 | 0.570 | 1.945 |
| sparse_encode_sobel_outlier_r025 | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.190 | 0.190 | -3.187 |
| sparse_encode_sobel_outlier_r025 | mme_videoocr | named_entity_recognition | 33 | 0.636 | 0.636 | 3.773 |
| sparse_encode_sobel_outlier_r025 | mme_videoocr | scrolling_text_comprehension | 50 | 0.600 | 0.590 | 2.742 |
| sparse_encode_sobel_outlier_r025 | mme_videoocr | subtitle_based_video_understanding | 79 | 0.797 | 0.797 | 5.263 |
| sparse_encode_sobel_outlier_r025 | mme_videoocr | table_parsing | 50 | 0.420 | 0.420 | -0.693 |
| dense_gather_sobel_b | mme_videoocr | AIGC_video | 7 | 0.571 | 0.571 | 0.946 |
| dense_gather_sobel_b | mme_videoocr | adversarial_video | 50 | 0.620 | 0.620 | 3.028 |
| dense_gather_sobel_b | mme_videoocr | complex_reasoning | 125 | 0.544 | 0.552 | 1.318 |
| dense_gather_sobel_b | mme_videoocr | mathematical_formula_parsing | 50 | 0.540 | 0.540 | 1.880 |
| dense_gather_sobel_b | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.210 | 0.210 | -3.306 |
| dense_gather_sobel_b | mme_videoocr | named_entity_recognition | 33 | 0.636 | 0.636 | 3.992 |
| dense_gather_sobel_b | mme_videoocr | scrolling_text_comprehension | 50 | 0.620 | 0.620 | 2.648 |
| dense_gather_sobel_b | mme_videoocr | subtitle_based_video_understanding | 79 | 0.772 | 0.766 | 4.953 |
| dense_gather_sobel_b | mme_videoocr | table_parsing | 50 | 0.380 | 0.400 | -0.080 |
| sparse_encode_sobel_b | mme_videoocr | AIGC_video | 7 | 0.571 | 0.571 | -0.679 |
| sparse_encode_sobel_b | mme_videoocr | adversarial_video | 50 | 0.660 | 0.660 | 2.965 |
| sparse_encode_sobel_b | mme_videoocr | complex_reasoning | 125 | 0.552 | 0.548 | 1.464 |
| sparse_encode_sobel_b | mme_videoocr | mathematical_formula_parsing | 50 | 0.560 | 0.560 | 2.055 |
| sparse_encode_sobel_b | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.180 | 0.180 | -3.593 |
| sparse_encode_sobel_b | mme_videoocr | named_entity_recognition | 33 | 0.697 | 0.697 | 4.061 |
| sparse_encode_sobel_b | mme_videoocr | scrolling_text_comprehension | 50 | 0.640 | 0.630 | 2.702 |
| sparse_encode_sobel_b | mme_videoocr | subtitle_based_video_understanding | 79 | 0.810 | 0.797 | 4.970 |
| sparse_encode_sobel_b | mme_videoocr | table_parsing | 50 | 0.440 | 0.440 | -0.537 |
| sobel_b_spatially_shuffled | mme_videoocr | AIGC_video | 7 | 0.571 | 0.571 | 0.589 |
| sobel_b_spatially_shuffled | mme_videoocr | adversarial_video | 50 | 0.700 | 0.700 | 3.302 |
| sobel_b_spatially_shuffled | mme_videoocr | complex_reasoning | 125 | 0.512 | 0.516 | 0.840 |
| sobel_b_spatially_shuffled | mme_videoocr | mathematical_formula_parsing | 50 | 0.560 | 0.560 | 1.755 |
| sobel_b_spatially_shuffled | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.200 | 0.205 | -3.290 |
| sobel_b_spatially_shuffled | mme_videoocr | named_entity_recognition | 33 | 0.636 | 0.636 | 3.451 |
| sobel_b_spatially_shuffled | mme_videoocr | scrolling_text_comprehension | 50 | 0.620 | 0.610 | 2.770 |
| sobel_b_spatially_shuffled | mme_videoocr | subtitle_based_video_understanding | 79 | 0.671 | 0.671 | 3.098 |
| sobel_b_spatially_shuffled | mme_videoocr | table_parsing | 50 | 0.440 | 0.450 | -0.540 |
| sobel_b_translated | mme_videoocr | AIGC_video | 7 | 0.429 | 0.357 | -0.411 |
| sobel_b_translated | mme_videoocr | adversarial_video | 50 | 0.640 | 0.640 | 2.855 |
| sobel_b_translated | mme_videoocr | complex_reasoning | 125 | 0.488 | 0.494 | 0.920 |
| sobel_b_translated | mme_videoocr | mathematical_formula_parsing | 50 | 0.560 | 0.560 | 1.978 |
| sobel_b_translated | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.190 | 0.190 | -3.167 |
| sobel_b_translated | mme_videoocr | named_entity_recognition | 33 | 0.636 | 0.636 | 3.258 |
| sobel_b_translated | mme_videoocr | scrolling_text_comprehension | 50 | 0.640 | 0.640 | 2.747 |
| sobel_b_translated | mme_videoocr | subtitle_based_video_understanding | 79 | 0.709 | 0.709 | 3.514 |
| sobel_b_translated | mme_videoocr | table_parsing | 50 | 0.420 | 0.420 | -0.188 |
| dense_gather_uniform_valid_avg | mme_videoocr | AIGC_video | 7 | 0.571 | 0.571 | 1.673 |
| dense_gather_uniform_valid_avg | mme_videoocr | adversarial_video | 50 | 0.627 | 0.630 | 3.651 |
| dense_gather_uniform_valid_avg | mme_videoocr | complex_reasoning | 125 | 0.539 | 0.538 | 1.281 |
| dense_gather_uniform_valid_avg | mme_videoocr | mathematical_formula_parsing | 50 | 0.573 | 0.570 | 1.931 |
| dense_gather_uniform_valid_avg | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.207 | 0.210 | -2.639 |
| dense_gather_uniform_valid_avg | mme_videoocr | named_entity_recognition | 33 | 0.646 | 0.646 | 3.678 |
| dense_gather_uniform_valid_avg | mme_videoocr | scrolling_text_comprehension | 50 | 0.553 | 0.547 | 2.695 |
| dense_gather_uniform_valid_avg | mme_videoocr | subtitle_based_video_understanding | 79 | 0.717 | 0.719 | 3.965 |
| dense_gather_uniform_valid_avg | mme_videoocr | table_parsing | 50 | 0.407 | 0.410 | -0.363 |
| sparse_encode_uniform_valid_avg | mme_videoocr | AIGC_video | 7 | 0.619 | 0.619 | 1.804 |
| sparse_encode_uniform_valid_avg | mme_videoocr | adversarial_video | 50 | 0.660 | 0.663 | 3.318 |
| sparse_encode_uniform_valid_avg | mme_videoocr | complex_reasoning | 125 | 0.517 | 0.517 | 0.850 |
| sparse_encode_uniform_valid_avg | mme_videoocr | mathematical_formula_parsing | 50 | 0.573 | 0.573 | 1.739 |
| sparse_encode_uniform_valid_avg | mme_videoocr | multi_hop_needle_in_a_haystack | 100 | 0.210 | 0.210 | -2.928 |
| sparse_encode_uniform_valid_avg | mme_videoocr | named_entity_recognition | 33 | 0.606 | 0.606 | 2.955 |
| sparse_encode_uniform_valid_avg | mme_videoocr | scrolling_text_comprehension | 50 | 0.640 | 0.633 | 2.846 |
| sparse_encode_uniform_valid_avg | mme_videoocr | subtitle_based_video_understanding | 79 | 0.675 | 0.675 | 3.368 |
| sparse_encode_uniform_valid_avg | mme_videoocr | table_parsing | 50 | 0.353 | 0.357 | -1.134 |
