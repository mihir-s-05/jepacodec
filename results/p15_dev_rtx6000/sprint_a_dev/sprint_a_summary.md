### Sprint A arms

| Arm | N | Acc | Margin | Tok | Pad | Nbrs | Even | Imbal | Attn GF | Sensor ms | Periph ms | Vision ms | LLM ms | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| temporal_stride_p0 | 175 | 0.600 | 2.042 | 1024.000 | 0.491 | 3.500 | 1.000 | 4.000 | 412.317 | 0.000 | 0.000 | 41.657 | 49.545 | 91.332 |
| temporal_stride_p1 | 175 | 0.611 | 1.814 | 1024.000 | 0.491 | 3.500 | 0.000 | 4.000 | 412.317 | 0.000 | 0.000 | 25.932 | 48.166 | 74.219 |
| temporal_stride_p2 | 175 | 0.623 | 2.048 | 1024.000 | 0.491 | 3.500 | 1.000 | 4.000 | 412.317 | 0.000 | 0.000 | 25.849 | 48.039 | 74.004 |
| temporal_stride_p3 | 175 | 0.634 | 2.104 | 1024.000 | 0.491 | 3.500 | 0.000 | 4.000 | 412.317 | 0.000 | 0.000 | 25.570 | 47.894 | 73.578 |
| temporal_stride_center | 175 | 0.623 | 2.048 | 1024.000 | 0.491 | 3.500 | 1.000 | 4.000 | 412.317 | 0.000 | 0.000 | 25.849 | 47.766 | 73.732 |
| spatial_downsample | 175 | 0.497 | 0.929 | 1024.000 | 0.486 | 3.000 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 30.953 | 47.756 | 78.825 |
| spatial_downsample_rect | 175 | 0.549 | 1.034 | 958.994 | 0.000 | 3.466 | 0.500 | 1.000 | 90.427 | 0.000 | 0.000 | 29.071 | 43.796 | 72.882 |
| uniform_s0 | 175 | 0.526 | 1.033 | 1024.000 | 0.488 | 0.834 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 30.808 | 47.646 | 78.894 |
| uniform_s1 | 175 | 0.537 | 1.231 | 1024.000 | 0.492 | 0.837 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 30.664 | 47.664 | 78.738 |
| uniform_s2 | 175 | 0.549 | 1.059 | 1024.000 | 0.490 | 0.831 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 30.739 | 47.571 | 78.716 |
| uniform_valid | 175 | 0.611 | 1.128 | 1024.000 | 0.000 | 1.564 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 30.709 | 47.723 | 78.920 |
| regular_lattice_valid | 175 | 0.589 | 1.342 | 1024.000 | 0.000 | 2.063 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 30.619 | 47.556 | 78.609 |
| contiguous_blocks_valid | 175 | 0.560 | 1.196 | 1024.000 | 0.000 | 2.496 | 0.500 | 1.000 | 103.079 | 0.000 | 0.000 | 30.769 | 47.540 | 78.898 |
| static_sobel_mag | 175 | 0.571 | 1.313 | 1024.000 | 0.000 | 2.108 | 0.500 | 1.010 | 104.061 | 0.523 | 0.000 | 31.690 | 47.585 | 81.090 |
| raw_frame_diff | 175 | 0.577 | 1.345 | 1024.000 | 0.000 | 2.148 | 0.479 | 1.050 | 108.215 | 0.274 | 0.000 | 32.104 | 47.516 | 81.137 |
| uncomp_sobel_diff | 175 | 0.560 | 1.379 | 1024.000 | 0.000 | 2.161 | 0.479 | 1.049 | 108.146 | 0.464 | 0.000 | 32.565 | 47.553 | 81.838 |
| sobel_b | 175 | 0.617 | 1.514 | 1024.000 | 0.000 | 2.542 | 0.465 | 1.324 | 136.428 | 3.330 | 0.000 | 31.547 | 47.667 | 83.186 |
| sobel_outlier_r0 | 175 | 0.560 | 1.343 | 1024.000 | 0.000 | 2.249 | 0.503 | 1.016 | 104.714 | 3.330 | 0.000 | 30.642 | 47.516 | 82.445 |
| sobel_outlier_r0125 | 175 | 0.566 | 1.375 | 1024.000 | 0.000 | 2.146 | 0.487 | 1.027 | 105.908 | 3.330 | 0.000 | 32.043 | 47.552 | 84.078 |
| sobel_outlier_r025 | 175 | 0.554 | 1.260 | 1024.000 | 0.000 | 2.108 | 0.476 | 1.049 | 108.126 | 3.330 | 0.000 | 32.228 | 47.579 | 84.358 |
| sobel_outlier_r050 | 175 | 0.560 | 1.326 | 1024.000 | 0.000 | 2.003 | 0.482 | 1.033 | 106.523 | 3.330 | 0.000 | 31.653 | 47.452 | 83.752 |
| sobel_fixed_per_frame | 175 | 0.549 | 1.267 | 1024.000 | 0.000 | 2.240 | 0.500 | 1.000 | 103.079 | 3.330 | 0.000 | 30.528 | 47.688 | 82.570 |
| sobel_spatially_shuffled | 175 | 0.549 | 1.151 | 1024.000 | 0.000 | 1.639 | 0.476 | 1.049 | 108.126 | 3.330 | 0.000 | 32.201 | 47.539 | 84.572 |
| sobel_translated | 175 | 0.606 | 1.449 | 1024.000 | 0.000 | 2.060 | 0.476 | 1.049 | 108.126 | 3.330 | 0.000 | 32.148 | 47.452 | 85.337 |
| temporal_stride_avg | 175 | 0.617 | 2.002 | 1024.000 | 0.491 | 3.500 | 1.000 | 4.000 | 412.317 | 0.000 | 0.000 | 41.657 | 49.545 | 91.332 |

### Paired bootstrap (resampled by video_id)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| temporal_stride_center | temporal_stride_avg | vs phase-averaged temporal stride | 0.623 | 0.617 | 0.006 | -0.023 | 0.036 | 154 | 175 |
| spatial_downsample | temporal_stride_avg | vs phase-averaged temporal stride | 0.497 | 0.617 | -0.120 | -0.184 | -0.058 | 154 | 175 |
| spatial_downsample_rect | temporal_stride_avg | vs phase-averaged temporal stride | 0.549 | 0.617 | -0.069 | -0.138 | -0.001 | 154 | 175 |
| uniform_s0 | temporal_stride_avg | vs phase-averaged temporal stride | 0.526 | 0.617 | -0.091 | -0.142 | -0.039 | 154 | 175 |
| uniform_s1 | temporal_stride_avg | vs phase-averaged temporal stride | 0.537 | 0.617 | -0.080 | -0.144 | -0.012 | 154 | 175 |
| uniform_s2 | temporal_stride_avg | vs phase-averaged temporal stride | 0.549 | 0.617 | -0.069 | -0.126 | -0.010 | 154 | 175 |
| uniform_valid | temporal_stride_avg | vs phase-averaged temporal stride | 0.611 | 0.617 | -0.006 | -0.067 | 0.052 | 154 | 175 |
| regular_lattice_valid | temporal_stride_avg | vs phase-averaged temporal stride | 0.589 | 0.617 | -0.029 | -0.086 | 0.031 | 154 | 175 |
| contiguous_blocks_valid | temporal_stride_avg | vs phase-averaged temporal stride | 0.560 | 0.617 | -0.057 | -0.121 | 0.004 | 154 | 175 |
| static_sobel_mag | temporal_stride_avg | vs phase-averaged temporal stride | 0.571 | 0.617 | -0.046 | -0.113 | 0.022 | 154 | 175 |
| raw_frame_diff | temporal_stride_avg | vs phase-averaged temporal stride | 0.577 | 0.617 | -0.040 | -0.103 | 0.025 | 154 | 175 |
| uncomp_sobel_diff | temporal_stride_avg | vs phase-averaged temporal stride | 0.560 | 0.617 | -0.057 | -0.121 | 0.004 | 154 | 175 |
| sobel_b | temporal_stride_avg | vs phase-averaged temporal stride | 0.617 | 0.617 | 0.000 | -0.067 | 0.070 | 154 | 175 |
| sobel_outlier_r0 | temporal_stride_avg | vs phase-averaged temporal stride | 0.560 | 0.617 | -0.057 | -0.118 | 0.003 | 154 | 175 |
| sobel_outlier_r0125 | temporal_stride_avg | vs phase-averaged temporal stride | 0.566 | 0.617 | -0.051 | -0.111 | 0.010 | 154 | 175 |
| sobel_outlier_r025 | temporal_stride_avg | vs phase-averaged temporal stride | 0.554 | 0.617 | -0.063 | -0.120 | -0.001 | 154 | 175 |
| sobel_outlier_r050 | temporal_stride_avg | vs phase-averaged temporal stride | 0.560 | 0.617 | -0.057 | -0.115 | -0.001 | 154 | 175 |
| sobel_fixed_per_frame | temporal_stride_avg | vs phase-averaged temporal stride | 0.549 | 0.617 | -0.069 | -0.130 | -0.005 | 154 | 175 |
| sobel_spatially_shuffled | temporal_stride_avg | vs phase-averaged temporal stride | 0.549 | 0.617 | -0.069 | -0.123 | -0.016 | 154 | 175 |
| sobel_translated | temporal_stride_avg | vs phase-averaged temporal stride | 0.606 | 0.617 | -0.011 | -0.072 | 0.044 | 154 | 175 |
| uniform_valid | uniform_s0 | padding avoidance | 0.611 | 0.526 | 0.086 | 0.034 | 0.144 | 154 | 175 |
| regular_lattice_valid | uniform_valid | lattice vs random | 0.589 | 0.611 | -0.023 | -0.082 | 0.035 | 154 | 175 |
| contiguous_blocks_valid | uniform_valid | spatial contiguity | 0.560 | 0.611 | -0.051 | -0.107 | 0.006 | 154 | 175 |
| spatial_downsample_rect | spatial_downsample | letterbox padding cost | 0.549 | 0.497 | 0.051 | -0.006 | 0.114 | 154 | 175 |
| sobel_outlier_r025 | uniform_valid | Sobel selection quality | 0.554 | 0.611 | -0.057 | -0.112 | 0.000 | 154 | 175 |
| sobel_spatially_shuffled | sobel_outlier_r025 | spatial placement (counts fixed) | 0.549 | 0.554 | -0.006 | -0.065 | 0.052 | 154 | 175 |
| sobel_translated | sobel_outlier_r025 | content alignment (shape fixed) | 0.606 | 0.554 | 0.051 | -0.006 | 0.110 | 154 | 175 |
| sobel_fixed_per_frame | sobel_outlier_r025 | per-frame balance | 0.549 | 0.554 | -0.006 | -0.055 | 0.040 | 154 | 175 |
| static_sobel_mag | sobel_outlier_r025 | signal: static edges | 0.571 | 0.554 | 0.017 | -0.041 | 0.075 | 154 | 175 |
| raw_frame_diff | sobel_outlier_r025 | signal: raw diff | 0.577 | 0.554 | 0.023 | -0.023 | 0.068 | 154 | 175 |
| uncomp_sobel_diff | sobel_outlier_r025 | signal: no motion compensation | 0.560 | 0.554 | 0.006 | -0.042 | 0.055 | 154 | 175 |
| sobel_b | sobel_outlier_r025 | global top-K vs outlier+reserve | 0.617 | 0.554 | 0.063 | 0.011 | 0.118 | 154 | 175 |
| sobel_outlier_r0 | sobel_outlier_r025 | reserve sweep | 0.560 | 0.554 | 0.006 | -0.044 | 0.053 | 154 | 175 |
| sobel_outlier_r0125 | sobel_outlier_r025 | reserve sweep | 0.566 | 0.554 | 0.011 | -0.034 | 0.057 | 154 | 175 |
| sobel_outlier_r050 | sobel_outlier_r025 | reserve sweep | 0.560 | 0.554 | 0.006 | -0.045 | 0.052 | 154 | 175 |
