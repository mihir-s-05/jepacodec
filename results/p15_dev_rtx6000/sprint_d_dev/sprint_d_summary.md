### Native video parity (n=32)

| Path vs HF native video | Acc | HF Acc | Max |dlogit| | Mean |dlogit| | Top-1 agree |
|---|---:|---:|---:|---:|---:|
| custom_image_dense | 0.562 | 0.625 | 9.151 | 2.067 | 0.781 |
| custom_dense | 0.562 | 0.625 | 9.267 | 2.210 | 0.844 |
| native_dense | 0.531 | 0.625 | 8.897 | 2.217 | 0.875 |

### Observation-rate scaling at 256 regions

| Arm | T | Keep | N | Acc | Margin | Tok | Pad | Even | Imbal | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform_valid@T04 | 4 | 1.000 | 175 | 0.571 | 1.270 | 520.777 | 0.000 | 0.500 | 1.000 | 60.518 |
| contiguous_blocks_valid@T04 | 4 | 1.000 | 175 | 0.571 | 1.270 | 520.777 | 0.000 | 0.500 | 1.000 | 56.300 |
| static_sobel_mag@T04 | 4 | 1.000 | 175 | 0.571 | 1.270 | 520.777 | 0.000 | 0.500 | 1.000 | 56.378 |
| sobel_outlier_r025@T04 | 4 | 1.000 | 175 | 0.571 | 1.270 | 520.777 | 0.000 | 0.500 | 1.000 | 58.894 |
| uniform_valid@T08 | 8 | 0.500 | 175 | 0.589 | 1.462 | 1024.000 | 0.000 | 0.500 | 1.000 | 83.667 |
| contiguous_blocks_valid@T08 | 8 | 0.500 | 175 | 0.589 | 1.444 | 1024.000 | 0.000 | 0.500 | 1.000 | 77.127 |
| static_sobel_mag@T08 | 8 | 0.500 | 175 | 0.589 | 1.445 | 1024.000 | 0.000 | 0.501 | 1.001 | 77.332 |
| sobel_outlier_r025@T08 | 8 | 0.500 | 175 | 0.589 | 1.450 | 1024.000 | 0.000 | 0.500 | 1.002 | 79.643 |
| uniform_valid@T16 | 16 | 0.250 | 175 | 0.566 | 1.329 | 1024.000 | 0.000 | 0.500 | 1.000 | 94.898 |
| contiguous_blocks_valid@T16 | 16 | 0.250 | 175 | 0.560 | 1.137 | 1024.000 | 0.000 | 0.500 | 1.000 | 78.902 |
| static_sobel_mag@T16 | 16 | 0.250 | 175 | 0.571 | 1.335 | 1024.000 | 0.000 | 0.501 | 1.011 | 80.380 |
| sobel_outlier_r025@T16 | 16 | 0.250 | 175 | 0.566 | 1.299 | 1024.000 | 0.000 | 0.476 | 1.048 | 83.184 |
| uniform_valid@T32 | 32 | 0.125 | 175 | 0.554 | 0.916 | 1024.000 | 0.000 | 0.500 | 1.000 | 120.361 |
| contiguous_blocks_valid@T32 | 32 | 0.125 | 175 | 0.549 | 1.078 | 1024.000 | 0.000 | 0.500 | 1.000 | 90.861 |
| static_sobel_mag@T32 | 32 | 0.125 | 175 | 0.531 | 0.945 | 1024.000 | 0.000 | 0.499 | 1.087 | 91.676 |
| sobel_outlier_r025@T32 | 32 | 0.125 | 175 | 0.537 | 0.972 | 1024.000 | 0.000 | 0.492 | 1.165 | 94.197 |
| uniform_valid@T64 | 64 | 0.062 | 175 | 0.486 | 0.544 | 1024.000 | 0.000 | 0.500 | 1.000 | 171.366 |
| contiguous_blocks_valid@T64 | 64 | 0.062 | 175 | 0.554 | 0.848 | 1024.000 | 0.000 | 0.500 | 1.000 | 111.744 |
| static_sobel_mag@T64 | 64 | 0.062 | 175 | 0.480 | 0.425 | 1024.000 | 0.000 | 0.499 | 1.311 | 114.539 |
| sobel_outlier_r025@T64 | 64 | 0.062 | 175 | 0.480 | 0.608 | 1024.000 | 0.000 | 0.494 | 1.493 | 117.944 |

### Paired bootstrap (resampled by video_id)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| contiguous_blocks_valid@T04 | uniform_valid@T04 | T=4 selection vs uniform_valid | 0.571 | 0.571 | 0.000 | 0.000 | 0.000 | 154 | 175 |
| static_sobel_mag@T04 | uniform_valid@T04 | T=4 selection vs uniform_valid | 0.571 | 0.571 | 0.000 | 0.000 | 0.000 | 154 | 175 |
| sobel_outlier_r025@T04 | uniform_valid@T04 | T=4 selection vs uniform_valid | 0.571 | 0.571 | 0.000 | 0.000 | 0.000 | 154 | 175 |
| contiguous_blocks_valid@T08 | uniform_valid@T08 | T=8 selection vs uniform_valid | 0.589 | 0.589 | 0.000 | 0.000 | 0.000 | 154 | 175 |
| static_sobel_mag@T08 | uniform_valid@T08 | T=8 selection vs uniform_valid | 0.589 | 0.589 | 0.000 | 0.000 | 0.000 | 154 | 175 |
| sobel_outlier_r025@T08 | uniform_valid@T08 | T=8 selection vs uniform_valid | 0.589 | 0.589 | 0.000 | 0.000 | 0.000 | 154 | 175 |
| contiguous_blocks_valid@T16 | uniform_valid@T16 | T=16 selection vs uniform_valid | 0.560 | 0.566 | -0.006 | -0.062 | 0.051 | 154 | 175 |
| static_sobel_mag@T16 | uniform_valid@T16 | T=16 selection vs uniform_valid | 0.571 | 0.566 | 0.006 | -0.060 | 0.073 | 154 | 175 |
| sobel_outlier_r025@T16 | uniform_valid@T16 | T=16 selection vs uniform_valid | 0.566 | 0.566 | 0.000 | -0.065 | 0.062 | 154 | 175 |
| contiguous_blocks_valid@T32 | uniform_valid@T32 | T=32 selection vs uniform_valid | 0.549 | 0.554 | -0.006 | -0.068 | 0.058 | 154 | 175 |
| static_sobel_mag@T32 | uniform_valid@T32 | T=32 selection vs uniform_valid | 0.531 | 0.554 | -0.023 | -0.101 | 0.052 | 154 | 175 |
| sobel_outlier_r025@T32 | uniform_valid@T32 | T=32 selection vs uniform_valid | 0.537 | 0.554 | -0.017 | -0.085 | 0.053 | 154 | 175 |
| contiguous_blocks_valid@T64 | uniform_valid@T64 | T=64 selection vs uniform_valid | 0.554 | 0.486 | 0.069 | 0.000 | 0.138 | 154 | 175 |
| static_sobel_mag@T64 | uniform_valid@T64 | T=64 selection vs uniform_valid | 0.480 | 0.486 | -0.006 | -0.078 | 0.063 | 154 | 175 |
| sobel_outlier_r025@T64 | uniform_valid@T64 | T=64 selection vs uniform_valid | 0.480 | 0.486 | -0.006 | -0.084 | 0.074 | 154 | 175 |
| uniform_valid@T04 | uniform_valid@T16 | observation rate T=4 vs T=16 | 0.571 | 0.566 | 0.006 | -0.048 | 0.058 | 154 | 175 |
| contiguous_blocks_valid@T04 | contiguous_blocks_valid@T16 | observation rate T=4 vs T=16 | 0.571 | 0.560 | 0.011 | -0.047 | 0.067 | 154 | 175 |
| static_sobel_mag@T04 | static_sobel_mag@T16 | observation rate T=4 vs T=16 | 0.571 | 0.571 | 0.000 | -0.064 | 0.062 | 154 | 175 |
| sobel_outlier_r025@T04 | sobel_outlier_r025@T16 | observation rate T=4 vs T=16 | 0.571 | 0.566 | 0.006 | -0.052 | 0.065 | 154 | 175 |
| uniform_valid@T08 | uniform_valid@T16 | observation rate T=8 vs T=16 | 0.589 | 0.566 | 0.023 | -0.023 | 0.069 | 154 | 175 |
| contiguous_blocks_valid@T08 | contiguous_blocks_valid@T16 | observation rate T=8 vs T=16 | 0.589 | 0.560 | 0.029 | -0.018 | 0.080 | 154 | 175 |
| static_sobel_mag@T08 | static_sobel_mag@T16 | observation rate T=8 vs T=16 | 0.589 | 0.571 | 0.017 | -0.050 | 0.081 | 154 | 175 |
| sobel_outlier_r025@T08 | sobel_outlier_r025@T16 | observation rate T=8 vs T=16 | 0.589 | 0.566 | 0.023 | -0.028 | 0.075 | 154 | 175 |
| uniform_valid@T32 | uniform_valid@T16 | observation rate T=32 vs T=16 | 0.554 | 0.566 | -0.011 | -0.073 | 0.047 | 154 | 175 |
| contiguous_blocks_valid@T32 | contiguous_blocks_valid@T16 | observation rate T=32 vs T=16 | 0.549 | 0.560 | -0.011 | -0.063 | 0.041 | 154 | 175 |
| static_sobel_mag@T32 | static_sobel_mag@T16 | observation rate T=32 vs T=16 | 0.531 | 0.571 | -0.040 | -0.107 | 0.023 | 154 | 175 |
| sobel_outlier_r025@T32 | sobel_outlier_r025@T16 | observation rate T=32 vs T=16 | 0.537 | 0.566 | -0.029 | -0.091 | 0.029 | 154 | 175 |
| uniform_valid@T64 | uniform_valid@T16 | observation rate T=64 vs T=16 | 0.486 | 0.566 | -0.080 | -0.152 | -0.012 | 154 | 175 |
| contiguous_blocks_valid@T64 | contiguous_blocks_valid@T16 | observation rate T=64 vs T=16 | 0.554 | 0.560 | -0.006 | -0.079 | 0.064 | 154 | 175 |
| static_sobel_mag@T64 | static_sobel_mag@T16 | observation rate T=64 vs T=16 | 0.480 | 0.571 | -0.091 | -0.169 | -0.012 | 154 | 175 |
| sobel_outlier_r025@T64 | sobel_outlier_r025@T16 | observation rate T=64 vs T=16 | 0.480 | 0.566 | -0.086 | -0.160 | -0.012 | 154 | 175 |
