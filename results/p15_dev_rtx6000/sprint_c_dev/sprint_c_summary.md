### Sprint C arms

| Arm | N | Acc | Margin | Tok | Pad | Nbrs | Even | Imbal | Attn GF | Sensor ms | Periph ms | Vision ms | LLM ms | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_gather_uniform_s0 | 175 | 0.589 | 1.801 | 1024.000 | 0.488 | 0.834 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 102.929 | 48.544 | 152.282 |
| sparse_encode_uniform_s0 | 175 | 0.526 | 1.033 | 1024.000 | 0.488 | 0.834 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 30.228 | 47.204 | 77.954 |
| dense_gather_uniform_valid | 175 | 0.583 | 1.568 | 1024.000 | 0.000 | 1.564 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 102.929 | 46.961 | 150.641 |
| sparse_encode_uniform_valid | 175 | 0.611 | 1.128 | 1024.000 | 0.000 | 1.564 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 29.984 | 46.970 | 77.438 |
| dense_gather_contiguous_blocks_valid | 175 | 0.566 | 1.364 | 1024.000 | 0.000 | 2.496 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 102.929 | 46.906 | 150.670 |
| sparse_encode_contiguous_blocks_valid | 175 | 0.560 | 1.196 | 1024.000 | 0.000 | 2.496 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 29.879 | 46.940 | 77.382 |
| dense_gather_static_sobel_mag | 175 | 0.566 | 1.430 | 1024.000 | 0.000 | 2.108 | 0.500 | 1.010 | 104.061 | 0.486 | 0.000 | 102.929 | 46.921 | 151.837 |
| sparse_encode_static_sobel_mag | 175 | 0.571 | 1.313 | 1024.000 | 0.000 | 2.108 | 0.500 | 1.010 | 104.061 | 0.486 | 0.000 | 30.922 | 46.934 | 79.584 |
| dense_gather_sobel_b | 175 | 0.600 | 1.600 | 1024.000 | 0.000 | 2.542 | 0.465 | 1.324 | 136.428 | 3.184 | 0.000 | 102.929 | 46.874 | 153.863 |
| sparse_encode_sobel_b | 175 | 0.617 | 1.514 | 1024.000 | 0.000 | 2.542 | 0.465 | 1.324 | 136.428 | 3.184 | 0.000 | 30.623 | 47.003 | 81.426 |
| dense_gather_sobel_outlier_r025 | 175 | 0.606 | 1.595 | 1024.000 | 0.000 | 2.108 | 0.476 | 1.049 | 108.126 | 3.184 | 0.000 | 102.929 | 46.821 | 154.380 |
| sparse_encode_sobel_outlier_r025 | 175 | 0.554 | 1.260 | 1024.000 | 0.000 | 2.108 | 0.476 | 1.049 | 108.126 | 3.184 | 0.000 | 31.204 | 46.854 | 82.413 |

### Selected-region representation retention (sparse vs dense, exact masks)

| Arm | N | Acc | Margin | cos | cos ctr | rel L2 | norm ratio | DeepStack cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse_encode_uniform_s0 | 175 | 0.526 | 1.033 | 0.561 | 0.430 | 1.268 | 1.350 | 0.674 |
| sparse_encode_uniform_valid | 175 | 0.611 | 1.128 | 0.639 | 0.503 | 1.050 | 1.179 | 0.689 |
| sparse_encode_contiguous_blocks_valid | 175 | 0.560 | 1.196 | 0.649 | 0.515 | 1.017 | 1.145 | 0.679 |
| sparse_encode_static_sobel_mag | 175 | 0.571 | 1.313 | 0.701 | 0.570 | 0.932 | 1.127 | 0.723 |
| sparse_encode_sobel_b | 175 | 0.617 | 1.514 | 0.720 | 0.603 | 0.889 | 1.111 | 0.747 |
| sparse_encode_sobel_outlier_r025 | 175 | 0.554 | 1.260 | 0.688 | 0.560 | 0.944 | 1.120 | 0.716 |

### Difference-in-differences (sparse loss vs base)

| Policy | Base | DiD acc | CI lo | CI hi | DiD margin | Videos |
|---|---:|---:|---:|---:|---:|---:|
| contiguous_blocks_valid | uniform_s0 | 0.057 | -0.017 | 0.135 | 0.600 | 154 |
| contiguous_blocks_valid | uniform_valid | -0.034 | -0.103 | 0.034 | 0.273 | 154 |
| sobel_b | uniform_s0 | 0.080 | 0.006 | 0.160 | 0.681 | 154 |
| sobel_b | uniform_valid | -0.011 | -0.085 | 0.062 | 0.354 | 154 |
| sobel_outlier_r025 | uniform_s0 | 0.011 | -0.060 | 0.087 | 0.433 | 154 |
| sobel_outlier_r025 | uniform_valid | -0.080 | -0.154 | -0.006 | 0.106 | 154 |
| static_sobel_mag | uniform_s0 | 0.069 | -0.011 | 0.152 | 0.651 | 154 |
| static_sobel_mag | uniform_valid | -0.023 | -0.108 | 0.063 | 0.323 | 154 |
| uniform_s0 | uniform_valid | -0.091 | -0.166 | -0.023 | -0.328 | 154 |
| uniform_valid | uniform_s0 | 0.091 | 0.023 | 0.166 | 0.328 | 154 |

### Paired bootstrap (resampled by video_id)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse_encode_contiguous_blocks_valid | dense_gather_contiguous_blocks_valid | sparse-encoding loss | 0.560 | 0.566 | -0.006 | -0.066 | 0.057 | 154 | 175 |
| sparse_encode_sobel_b | dense_gather_sobel_b | sparse-encoding loss | 0.617 | 0.600 | 0.017 | -0.046 | 0.082 | 154 | 175 |
| sparse_encode_sobel_outlier_r025 | dense_gather_sobel_outlier_r025 | sparse-encoding loss | 0.554 | 0.606 | -0.051 | -0.112 | 0.006 | 154 | 175 |
| sparse_encode_static_sobel_mag | dense_gather_static_sobel_mag | sparse-encoding loss | 0.571 | 0.566 | 0.006 | -0.058 | 0.071 | 154 | 175 |
| sparse_encode_uniform_s0 | dense_gather_uniform_s0 | sparse-encoding loss | 0.526 | 0.589 | -0.063 | -0.118 | -0.011 | 154 | 175 |
| sparse_encode_uniform_valid | dense_gather_uniform_valid | sparse-encoding loss | 0.611 | 0.583 | 0.029 | -0.035 | 0.096 | 154 | 175 |
