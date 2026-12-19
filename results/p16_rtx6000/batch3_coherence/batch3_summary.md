### Spatial coherence vs centre prior at 256 regions

| Arm | T | Keep | N | Acc | Margin | Tok | Pad | Nbrs | Centre frac | Components |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform_valid_s0@T16 | 16 | 0.250 | 300 | 0.540 | 0.750 | 1024.000 | 0.000 | 1.526 | 0.389 | 4.809 |
| uniform_valid_s1@T16 | 16 | 0.250 | 300 | 0.550 | 0.865 | 1024.000 | 0.000 | 1.523 | 0.389 | 4.816 |
| uniform_valid_s2@T16 | 16 | 0.250 | 300 | 0.540 | 1.009 | 1024.000 | 0.000 | 1.525 | 0.386 | 4.820 |
| contiguous_blocks_valid_s0@T16 | 16 | 0.250 | 300 | 0.520 | 0.863 | 1024.000 | 0.000 | 2.489 | 0.531 | 1.702 |
| contiguous_blocks_valid_s1@T16 | 16 | 0.250 | 300 | 0.520 | 0.890 | 1024.000 | 0.000 | 2.486 | 0.534 | 1.698 |
| contiguous_blocks_valid_s2@T16 | 16 | 0.250 | 300 | 0.517 | 0.804 | 1024.000 | 0.000 | 2.487 | 0.530 | 1.708 |
| disjoint_blocks_valid_s0@T16 | 16 | 0.250 | 300 | 0.523 | 0.798 | 1024.000 | 0.000 | 2.523 | 0.388 | 1.951 |
| disjoint_blocks_valid_s1@T16 | 16 | 0.250 | 300 | 0.530 | 0.978 | 1024.000 | 0.000 | 2.523 | 0.389 | 1.949 |
| disjoint_blocks_valid_s2@T16 | 16 | 0.250 | 300 | 0.530 | 0.876 | 1024.000 | 0.000 | 2.527 | 0.388 | 1.937 |
| center_prior_indep_valid_s0@T16 | 16 | 0.250 | 300 | 0.517 | 0.721 | 1024.000 | 0.000 | 1.777 | 0.524 | 3.558 |
| center_prior_indep_valid_s1@T16 | 16 | 0.250 | 300 | 0.533 | 0.816 | 1024.000 | 0.000 | 1.774 | 0.523 | 3.563 |
| center_prior_indep_valid_s2@T16 | 16 | 0.250 | 300 | 0.520 | 0.855 | 1024.000 | 0.000 | 1.784 | 0.525 | 3.548 |
| sobel_b_blocks@T16 | 16 | 0.250 | 300 | 0.527 | 1.106 | 1024.000 | 0.000 | 2.883 | 0.400 | 1.217 |
| sobel_b@T16 | 16 | 0.250 | 300 | 0.543 | 1.154 | 1024.000 | 0.000 | 2.490 | 0.428 | 1.792 |
| uniform_valid_avg@T16 | 16 | 0.250 | 300 | 0.543 | 0.875 | 1024.000 | 0.000 | 1.525 | 0.388 | 4.815 |
| contiguous_blocks_valid_avg@T16 | 16 | 0.250 | 300 | 0.519 | 0.852 | 1024.000 | 0.000 | 2.487 | 0.532 | 1.703 |
| disjoint_blocks_valid_avg@T16 | 16 | 0.250 | 300 | 0.528 | 0.884 | 1024.000 | 0.000 | 2.524 | 0.388 | 1.946 |
| center_prior_indep_valid_avg@T16 | 16 | 0.250 | 300 | 0.523 | 0.797 | 1024.000 | 0.000 | 1.778 | 0.524 | 3.556 |
| uniform_valid_s0@T32 | 32 | 0.125 | 300 | 0.530 | 0.360 | 1024.000 | 0.000 | 0.708 | 0.390 | 5.206 |
| uniform_valid_s1@T32 | 32 | 0.125 | 300 | 0.490 | 0.257 | 1024.000 | 0.000 | 0.704 | 0.386 | 5.217 |
| uniform_valid_s2@T32 | 32 | 0.125 | 300 | 0.510 | 0.538 | 1024.000 | 0.000 | 0.704 | 0.388 | 5.219 |
| contiguous_blocks_valid_s0@T32 | 32 | 0.125 | 300 | 0.503 | 0.350 | 1024.000 | 0.000 | 2.132 | 0.567 | 1.626 |
| contiguous_blocks_valid_s1@T32 | 32 | 0.125 | 300 | 0.500 | 0.437 | 1024.000 | 0.000 | 2.133 | 0.568 | 1.622 |
| contiguous_blocks_valid_s2@T32 | 32 | 0.125 | 300 | 0.500 | 0.319 | 1024.000 | 0.000 | 2.132 | 0.568 | 1.627 |
| disjoint_blocks_valid_s0@T32 | 32 | 0.125 | 300 | 0.540 | 0.510 | 1024.000 | 0.000 | 2.172 | 0.390 | 1.656 |
| disjoint_blocks_valid_s1@T32 | 32 | 0.125 | 300 | 0.497 | 0.191 | 1024.000 | 0.000 | 2.176 | 0.388 | 1.648 |
| disjoint_blocks_valid_s2@T32 | 32 | 0.125 | 300 | 0.543 | 0.518 | 1024.000 | 0.000 | 2.169 | 0.387 | 1.663 |
| center_prior_indep_valid_s0@T32 | 32 | 0.125 | 300 | 0.470 | 0.225 | 1024.000 | 0.000 | 0.873 | 0.561 | 4.592 |
| center_prior_indep_valid_s1@T32 | 32 | 0.125 | 300 | 0.497 | 0.282 | 1024.000 | 0.000 | 0.865 | 0.559 | 4.619 |
| center_prior_indep_valid_s2@T32 | 32 | 0.125 | 300 | 0.477 | 0.267 | 1024.000 | 0.000 | 0.865 | 0.556 | 4.614 |
| sobel_b_blocks@T32 | 32 | 0.125 | 300 | 0.567 | 0.985 | 1024.000 | 0.000 | 2.643 | 0.400 | 1.222 |
| sobel_b@T32 | 32 | 0.125 | 300 | 0.540 | 0.877 | 1024.000 | 0.000 | 1.917 | 0.424 | 2.066 |
| uniform_valid_avg@T32 | 32 | 0.125 | 300 | 0.510 | 0.385 | 1024.000 | 0.000 | 0.705 | 0.388 | 5.214 |
| contiguous_blocks_valid_avg@T32 | 32 | 0.125 | 300 | 0.501 | 0.369 | 1024.000 | 0.000 | 2.133 | 0.568 | 1.625 |
| disjoint_blocks_valid_avg@T32 | 32 | 0.125 | 300 | 0.527 | 0.406 | 1024.000 | 0.000 | 2.172 | 0.388 | 1.655 |
| center_prior_indep_valid_avg@T32 | 32 | 0.125 | 300 | 0.481 | 0.258 | 1024.000 | 0.000 | 0.868 | 0.559 | 4.608 |
| uniform_valid_s0@T64 | 64 | 0.062 | 300 | 0.483 | -0.168 | 1024.000 | 0.000 | 0.306 | 0.389 | 3.389 |
| uniform_valid_s1@T64 | 64 | 0.062 | 300 | 0.460 | -0.103 | 1024.000 | 0.000 | 0.306 | 0.389 | 3.387 |
| uniform_valid_s2@T64 | 64 | 0.062 | 300 | 0.487 | 0.072 | 1024.000 | 0.000 | 0.306 | 0.392 | 3.388 |
| contiguous_blocks_valid_s0@T64 | 64 | 0.062 | 300 | 0.463 | -0.080 | 1024.000 | 0.000 | 2.000 | 0.588 | 1.000 |
| contiguous_blocks_valid_s1@T64 | 64 | 0.062 | 300 | 0.493 | 0.126 | 1024.000 | 0.000 | 2.000 | 0.583 | 1.000 |
| contiguous_blocks_valid_s2@T64 | 64 | 0.062 | 300 | 0.487 | 0.060 | 1024.000 | 0.000 | 2.000 | 0.584 | 1.000 |
| disjoint_blocks_valid_s0@T64 | 64 | 0.062 | 300 | 0.483 | 0.164 | 1024.000 | 0.000 | 2.000 | 0.388 | 1.000 |
| disjoint_blocks_valid_s1@T64 | 64 | 0.062 | 300 | 0.460 | 0.043 | 1024.000 | 0.000 | 2.000 | 0.388 | 1.000 |
| disjoint_blocks_valid_s2@T64 | 64 | 0.062 | 300 | 0.497 | 0.227 | 1024.000 | 0.000 | 2.000 | 0.389 | 1.000 |
| center_prior_indep_valid_s0@T64 | 64 | 0.062 | 300 | 0.483 | 0.063 | 1024.000 | 0.000 | 0.383 | 0.574 | 3.235 |
| center_prior_indep_valid_s1@T64 | 64 | 0.062 | 300 | 0.440 | -0.193 | 1024.000 | 0.000 | 0.380 | 0.575 | 3.241 |
| center_prior_indep_valid_s2@T64 | 64 | 0.062 | 300 | 0.433 | -0.226 | 1024.000 | 0.000 | 0.386 | 0.573 | 3.229 |
| sobel_b_blocks@T64 | 64 | 0.062 | 300 | 0.523 | 0.740 | 1024.000 | 0.000 | 2.514 | 0.396 | 1.172 |
| sobel_b@T64 | 64 | 0.062 | 300 | 0.537 | 0.527 | 1024.000 | 0.000 | 1.564 | 0.409 | 1.903 |
| uniform_valid_avg@T64 | 64 | 0.062 | 300 | 0.477 | -0.067 | 1024.000 | 0.000 | 0.306 | 0.390 | 3.388 |
| contiguous_blocks_valid_avg@T64 | 64 | 0.062 | 300 | 0.481 | 0.035 | 1024.000 | 0.000 | 2.000 | 0.585 | 1.000 |
| disjoint_blocks_valid_avg@T64 | 64 | 0.062 | 300 | 0.480 | 0.145 | 1024.000 | 0.000 | 2.000 | 0.389 | 1.000 |
| center_prior_indep_valid_avg@T64 | 64 | 0.062 | 300 | 0.452 | -0.119 | 1024.000 | 0.000 | 0.383 | 0.574 | 3.235 |

### Paired bootstrap (resampled by video_id)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| disjoint_blocks_valid_avg@T16 | uniform_valid_avg@T16 | T=16: coherence at equal marginals | 0.528 | 0.543 | -0.016 | -0.042 | 0.010 | 258 | 300 |
| center_prior_indep_valid_avg@T16 | contiguous_blocks_valid_avg@T16 | T=16: coherence at matched centre prior (indep - blocks) | 0.523 | 0.519 | 0.004 | -0.021 | 0.032 | 258 | 300 |
| contiguous_blocks_valid_avg@T16 | uniform_valid_avg@T16 | T=16: overlapping blocks (coherence + centre prior) | 0.519 | 0.543 | -0.024 | -0.055 | 0.006 | 258 | 300 |
| center_prior_indep_valid_avg@T16 | uniform_valid_avg@T16 | T=16: centre prior alone | 0.523 | 0.543 | -0.020 | -0.045 | 0.004 | 258 | 300 |
| sobel_b_blocks@T16 | sobel_b@T16 | T=16: content-driven coherence | 0.527 | 0.543 | -0.017 | -0.055 | 0.020 | 258 | 300 |
| sobel_b_blocks@T16 | disjoint_blocks_valid_avg@T16 | T=16: Sobel-scored vs random tiles | 0.527 | 0.528 | -0.001 | -0.039 | 0.034 | 258 | 300 |
| disjoint_blocks_valid_avg@T32 | uniform_valid_avg@T32 | T=32: coherence at equal marginals | 0.527 | 0.510 | 0.017 | -0.014 | 0.047 | 258 | 300 |
| center_prior_indep_valid_avg@T32 | contiguous_blocks_valid_avg@T32 | T=32: coherence at matched centre prior (indep - blocks) | 0.481 | 0.501 | -0.020 | -0.052 | 0.011 | 258 | 300 |
| contiguous_blocks_valid_avg@T32 | uniform_valid_avg@T32 | T=32: overlapping blocks (coherence + centre prior) | 0.501 | 0.510 | -0.009 | -0.039 | 0.022 | 258 | 300 |
| center_prior_indep_valid_avg@T32 | uniform_valid_avg@T32 | T=32: centre prior alone | 0.481 | 0.510 | -0.029 | -0.056 | -0.002 | 258 | 300 |
| sobel_b_blocks@T32 | sobel_b@T32 | T=32: content-driven coherence | 0.567 | 0.540 | 0.027 | -0.016 | 0.068 | 258 | 300 |
| sobel_b_blocks@T32 | disjoint_blocks_valid_avg@T32 | T=32: Sobel-scored vs random tiles | 0.567 | 0.527 | 0.040 | -0.006 | 0.089 | 258 | 300 |
| disjoint_blocks_valid_avg@T64 | uniform_valid_avg@T64 | T=64: coherence at equal marginals | 0.480 | 0.477 | 0.003 | -0.032 | 0.039 | 258 | 300 |
| center_prior_indep_valid_avg@T64 | contiguous_blocks_valid_avg@T64 | T=64: coherence at matched centre prior (indep - blocks) | 0.452 | 0.481 | -0.029 | -0.060 | 0.002 | 258 | 300 |
| contiguous_blocks_valid_avg@T64 | uniform_valid_avg@T64 | T=64: overlapping blocks (coherence + centre prior) | 0.481 | 0.477 | 0.004 | -0.027 | 0.036 | 258 | 300 |
| center_prior_indep_valid_avg@T64 | uniform_valid_avg@T64 | T=64: centre prior alone | 0.452 | 0.477 | -0.024 | -0.056 | 0.005 | 258 | 300 |
| sobel_b_blocks@T64 | sobel_b@T64 | T=64: content-driven coherence | 0.523 | 0.537 | -0.013 | -0.054 | 0.028 | 258 | 300 |
| sobel_b_blocks@T64 | disjoint_blocks_valid_avg@T64 | T=64: Sobel-scored vs random tiles | 0.523 | 0.480 | 0.043 | -0.002 | 0.086 | 258 | 300 |
