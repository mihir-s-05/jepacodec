### Sprint E4 native-video bridge (T=32 frames -> 16 temporal groups, K=256 regions, K=128/chunk of 8 groups)

| Arm | N | Acc | Margin | Tok | Seq len | Regions | cos | Vision ms | LLM ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_native_16f_valid | 544 | 0.520 | 1.015 | 1200.000 | 1339.180 | 300.000 | - | 43.466 | 54.572 |
| dense_gather_native_uniform_valid_s0 | 544 | 0.531 | 1.155 | 1024.000 | 1228.682 | 256.000 | - | 84.399 | 53.235 |
| sparse_encode_native_uniform_valid_s0 | 544 | 0.498 | 0.736 | 1024.000 | 1228.682 | 256.000 | 0.610 | 33.273 | 52.659 |
| dense_gather_native_uniform_valid_s1 | 544 | 0.522 | 1.057 | 1024.000 | 1228.682 | 256.000 | - | 84.399 | 52.691 |
| sparse_encode_native_uniform_valid_s1 | 544 | 0.509 | 0.793 | 1024.000 | 1228.682 | 256.000 | 0.611 | 32.709 | 52.467 |
| dense_gather_native_uniform_valid_s2 | 544 | 0.528 | 1.029 | 1024.000 | 1228.682 | 256.000 | - | 84.399 | 52.613 |
| sparse_encode_native_uniform_valid_s2 | 544 | 0.502 | 0.799 | 1024.000 | 1228.682 | 256.000 | 0.611 | 32.422 | 52.461 |
| dense_gather_native_regular_lattice_valid | 544 | 0.535 | 1.276 | 1024.000 | 1228.682 | 256.000 | - | 84.399 | 52.609 |
| sparse_encode_native_regular_lattice_valid | 544 | 0.518 | 1.013 | 1024.000 | 1228.682 | 256.000 | 0.617 | 32.466 | 52.433 |
| dense_gather_native_sobel_outlier_r025 | 544 | 0.535 | 1.238 | 1024.000 | 1228.682 | 256.000 | - | 84.399 | 52.642 |
| sparse_encode_native_sobel_outlier_r025 | 544 | 0.526 | 1.107 | 1024.000 | 1228.682 | 256.000 | 0.686 | 33.836 | 52.355 |
| dense_gather_native_sobel_b | 544 | 0.562 | 1.412 | 1024.000 | 1228.682 | 256.000 | - | 84.399 | 52.645 |
| sparse_encode_native_sobel_b | 544 | 0.537 | 1.239 | 1024.000 | 1228.682 | 256.000 | 0.731 | 32.910 | 52.368 |
| dense_gather_native_uniform_valid_avg | 544 | 0.527 | 1.080 | 1024.000 | 1228.682 | 256.000 | - | 84.399 | 53.235 |
| sparse_encode_native_uniform_valid_avg | 544 | 0.503 | 0.776 | 1024.000 | 1228.682 | 256.000 | 0.611 | 33.273 | 52.659 |

### L(P) = Acc(sparse_encode_native, P) - Acc(dense_gather_native, P)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse_encode_native_uniform_valid_s0 | dense_gather_native_uniform_valid_s0 | L(native_uniform_valid_s0) | 0.498 | 0.531 | -0.033 | -0.065 | -0.002 | 496 | 544 |
| sparse_encode_native_uniform_valid_s1 | dense_gather_native_uniform_valid_s1 | L(native_uniform_valid_s1) | 0.509 | 0.522 | -0.013 | -0.047 | 0.022 | 496 | 544 |
| sparse_encode_native_uniform_valid_s2 | dense_gather_native_uniform_valid_s2 | L(native_uniform_valid_s2) | 0.502 | 0.528 | -0.026 | -0.057 | 0.006 | 496 | 544 |
| sparse_encode_native_regular_lattice_valid | dense_gather_native_regular_lattice_valid | L(native_regular_lattice_valid) | 0.518 | 0.535 | -0.017 | -0.047 | 0.015 | 496 | 544 |
| sparse_encode_native_sobel_outlier_r025 | dense_gather_native_sobel_outlier_r025 | L(native_sobel_outlier_r025) | 0.526 | 0.535 | -0.009 | -0.036 | 0.017 | 496 | 544 |
| sparse_encode_native_sobel_b | dense_gather_native_sobel_b | L(native_sobel_b) | 0.537 | 0.562 | -0.026 | -0.051 | 0.000 | 496 | 544 |
| sparse_encode_native_uniform_valid_avg | dense_gather_native_uniform_valid_avg | L(native_uniform_valid_avg) | 0.503 | 0.527 | -0.024 | -0.047 | -0.001 | 496 | 544 |

### Native-video interactions I = L(P) - L(base)

| Name | Policy | Base | DiD acc | CI lo | CI hi | DiD margin | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I_MAD | native_sobel_outlier_r025 | native_uniform_valid_avg | 0.015 | -0.016 | 0.045 | 0.173 | 496 | 544 |
| I_lattice | native_regular_lattice_valid | native_uniform_valid_avg | 0.007 | -0.023 | 0.038 | 0.042 | 496 | 544 |
| I_MAD_minus_I_lattice | native_sobel_outlier_r025 | native_regular_lattice_valid | 0.007 | -0.028 | 0.041 | 0.131 | 496 | 544 |
| I_sobel_b | native_sobel_b | native_uniform_valid_avg | -0.002 | -0.033 | 0.029 | 0.131 | 496 | 544 |

### Paired bootstrap (resampled by video_id)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_gather_native_uniform_valid_avg | dense_native_16f_valid | dense_gather native uniform_valid_avg vs dense_native_16f_valid | 0.527 | 0.520 | 0.007 | -0.018 | 0.032 | 496 | 544 |
| dense_gather_native_regular_lattice_valid | dense_native_16f_valid | dense_gather native regular_lattice_valid vs dense_native_16f_valid | 0.535 | 0.520 | 0.015 | -0.015 | 0.044 | 496 | 544 |
| dense_gather_native_sobel_outlier_r025 | dense_native_16f_valid | dense_gather native sobel_outlier_r025 vs dense_native_16f_valid | 0.535 | 0.520 | 0.015 | -0.015 | 0.044 | 496 | 544 |
| dense_gather_native_sobel_b | dense_native_16f_valid | dense_gather native sobel_b vs dense_native_16f_valid | 0.562 | 0.520 | 0.042 | 0.011 | 0.073 | 496 | 544 |
| sparse_encode_native_uniform_valid_avg | dense_native_16f_valid | sparse_encode native uniform_valid_avg vs dense_native_16f_valid | 0.503 | 0.520 | -0.017 | -0.047 | 0.012 | 496 | 544 |
| sparse_encode_native_regular_lattice_valid | dense_native_16f_valid | sparse_encode native regular_lattice_valid vs dense_native_16f_valid | 0.518 | 0.520 | -0.002 | -0.035 | 0.032 | 496 | 544 |
| sparse_encode_native_sobel_outlier_r025 | dense_native_16f_valid | sparse_encode native sobel_outlier_r025 vs dense_native_16f_valid | 0.526 | 0.520 | 0.006 | -0.027 | 0.038 | 496 | 544 |
| sparse_encode_native_sobel_b | dense_native_16f_valid | sparse_encode native sobel_b vs dense_native_16f_valid | 0.537 | 0.520 | 0.017 | -0.015 | 0.048 | 496 | 544 |
