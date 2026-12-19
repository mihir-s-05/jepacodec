### Sprint E3 MVBench dynamics (T=16: chunked K=128/chunk of 8, T=32: fullclip K=256, T=64: fullclip K=256)

| Arm | T | N | Acc | Margin | Tok | Pad | Nbrs | Components | Attn GF | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text_only@T16 | 16 | 400 | 0.385 | -0.426 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 37.481 |
| dense_full@T16 | 16 | 400 | 0.378 | -0.748 | 4096.000 | 0.498 | 3.500 | 1.000 | 1649.267 | 261.265 |
| rect_dense_t4@T16 | 16 | 400 | 0.372 | -1.101 | 1008.070 | 0.000 | 3.738 | 1.000 | 399.588 | 81.906 |
| rect_dense_t8@T16 | 16 | 400 | 0.375 | -0.979 | 960.400 | 0.000 | 3.617 | 1.000 | 181.373 | 80.255 |
| uniform_valid_s0@T16 | 16 | 400 | 0.352 | -0.731 | 1024.000 | 0.000 | 1.572 | 4.497 | 103.079 | 91.120 |
| uniform_valid_s1@T16 | 16 | 400 | 0.375 | -0.732 | 1024.000 | 0.000 | 1.572 | 4.491 | 103.079 | 89.256 |
| uniform_valid_s2@T16 | 16 | 400 | 0.347 | -0.726 | 1024.000 | 0.000 | 1.564 | 4.537 | 103.079 | 88.583 |
| regular_lattice_valid@T16 | 16 | 400 | 0.362 | -0.787 | 1024.000 | 0.000 | 2.160 | 1.968 | 103.079 | 88.011 |
| sobel_b@T16 | 16 | 400 | 0.378 | -0.653 | 1024.000 | 0.000 | 2.494 | 1.696 | 121.355 | 92.844 |
| sobel_outlier_r025@T16 | 16 | 400 | 0.372 | -0.663 | 1024.000 | 0.000 | 2.191 | 2.479 | 107.790 | 93.796 |
| sobel_b_blocks@T16 | 16 | 400 | 0.360 | -0.686 | 1024.000 | 0.000 | 2.857 | 1.173 | 126.961 | 92.127 |
| sobel_b_blocks_matched_quota_tiles_s0@T16 | 16 | 400 | 0.365 | -0.832 | 1024.000 | 0.000 | 2.697 | 1.647 | 126.961 | 92.653 |
| sobel_b_blocks_matched_quota_tiles_s1@T16 | 16 | 400 | 0.345 | -0.771 | 1024.000 | 0.000 | 2.700 | 1.636 | 126.961 | 92.384 |
| sobel_b_blocks_matched_quota_tiles_s2@T16 | 16 | 400 | 0.355 | -0.807 | 1024.000 | 0.000 | 2.699 | 1.641 | 126.961 | 92.200 |
| uniform_valid_avg@T16 | 16 | 400 | 0.358 | -0.730 | 1024.000 | 0.000 | 1.569 | 4.508 | 103.079 | 91.120 |
| sobel_b_blocks_matched_quota_tiles_avg@T16 | 16 | 400 | 0.355 | -0.803 | 1024.000 | 0.000 | 2.698 | 1.641 | 126.961 | 92.653 |
| uniform_valid_s0@T32 | 32 | 400 | 0.370 | -0.768 | 1024.000 | 0.000 | 0.734 | 5.105 | 51.540 | 102.676 |
| uniform_valid_s1@T32 | 32 | 400 | 0.357 | -0.763 | 1024.000 | 0.000 | 0.732 | 5.115 | 51.540 | 105.381 |
| uniform_valid_s2@T32 | 32 | 400 | 0.355 | -0.734 | 1024.000 | 0.000 | 0.735 | 5.101 | 51.540 | 103.511 |
| regular_lattice_valid@T32 | 32 | 400 | 0.350 | -0.810 | 1024.000 | 0.000 | 1.085 | 3.661 | 51.540 | 101.690 |
| disjoint_blocks_valid_s0@T32 | 32 | 400 | 0.362 | -0.705 | 1024.000 | 0.000 | 2.177 | 1.646 | 51.540 | 100.434 |
| disjoint_blocks_valid_s1@T32 | 32 | 400 | 0.380 | -0.689 | 1024.000 | 0.000 | 2.174 | 1.652 | 51.540 | 100.076 |
| disjoint_blocks_valid_s2@T32 | 32 | 400 | 0.365 | -0.699 | 1024.000 | 0.000 | 2.176 | 1.649 | 51.540 | 99.745 |
| sobel_b@T32 | 32 | 400 | 0.365 | -0.621 | 1024.000 | 0.000 | 1.930 | 1.878 | 71.599 | 102.931 |
| sobel_b_blocks@T32 | 32 | 400 | 0.357 | -0.713 | 1024.000 | 0.000 | 2.557 | 1.171 | 81.833 | 101.664 |
| sobel_b_blocks_matched_quota_tiles_s0@T32 | 32 | 400 | 0.345 | -0.799 | 1024.000 | 0.000 | 2.387 | 1.542 | 81.833 | 102.610 |
| sobel_b_blocks_matched_quota_tiles_s1@T32 | 32 | 400 | 0.333 | -0.755 | 1024.000 | 0.000 | 2.384 | 1.548 | 81.833 | 101.934 |
| sobel_b_blocks_matched_quota_tiles_s2@T32 | 32 | 400 | 0.333 | -0.733 | 1024.000 | 0.000 | 2.383 | 1.551 | 81.833 | 101.638 |
| uniform_valid_avg@T32 | 32 | 400 | 0.361 | -0.755 | 1024.000 | 0.000 | 0.733 | 5.107 | 51.540 | 102.676 |
| disjoint_blocks_valid_avg@T32 | 32 | 400 | 0.369 | -0.697 | 1024.000 | 0.000 | 2.176 | 1.649 | 51.540 | 100.434 |
| sobel_b_blocks_matched_quota_tiles_avg@T32 | 32 | 400 | 0.337 | -0.762 | 1024.000 | 0.000 | 2.385 | 1.547 | 81.833 | 102.610 |
| uniform_valid_s0@T64 | 64 | 400 | 0.357 | -0.736 | 1024.000 | 0.000 | 0.315 | 3.371 | 25.770 | 125.293 |
| uniform_valid_s1@T64 | 64 | 400 | 0.357 | -0.761 | 1024.000 | 0.000 | 0.313 | 3.375 | 25.770 | 128.409 |
| uniform_valid_s2@T64 | 64 | 400 | 0.370 | -0.747 | 1024.000 | 0.000 | 0.313 | 3.375 | 25.770 | 124.626 |
| regular_lattice_valid@T64 | 64 | 400 | 0.365 | -0.748 | 1024.000 | 0.000 | 0.434 | 3.132 | 25.770 | 123.269 |
| sobel_b@T64 | 64 | 400 | 0.372 | -0.657 | 1024.000 | 0.000 | 1.441 | 1.720 | 45.001 | 123.056 |
| sobel_b_matched_quota_cells_s0@T64 | 64 | 400 | 0.362 | -0.800 | 1024.000 | 0.000 | 0.620 | 3.336 | 45.001 | 122.907 |
| sobel_b_matched_quota_cells_s1@T64 | 64 | 400 | 0.375 | -0.763 | 1024.000 | 0.000 | 0.624 | 3.327 | 45.001 | 122.908 |
| sobel_b_matched_quota_cells_s2@T64 | 64 | 400 | 0.367 | -0.788 | 1024.000 | 0.000 | 0.629 | 3.316 | 45.001 | 122.418 |
| uniform_valid_avg@T64 | 64 | 400 | 0.362 | -0.748 | 1024.000 | 0.000 | 0.313 | 3.374 | 25.770 | 125.293 |
| sobel_b_matched_quota_cells_avg@T64 | 64 | 400 | 0.368 | -0.784 | 1024.000 | 0.000 | 0.625 | 3.326 | 45.001 | 122.907 |

### Matched-quota controls: per-frame count / FLOP audit

| Control | Reference | N | Counts match | FLOPs match |
|---|---:|---:|---:|---:|
| sobel_b_blocks_matched_quota_tiles_s0@T16 | sobel_b_blocks@T16 | 400 | 1.000 | 1.000 |
| sobel_b_blocks_matched_quota_tiles_s1@T16 | sobel_b_blocks@T16 | 400 | 1.000 | 1.000 |
| sobel_b_blocks_matched_quota_tiles_s2@T16 | sobel_b_blocks@T16 | 400 | 1.000 | 1.000 |
| sobel_b_blocks_matched_quota_tiles_s0@T32 | sobel_b_blocks@T32 | 400 | 1.000 | 1.000 |
| sobel_b_blocks_matched_quota_tiles_s1@T32 | sobel_b_blocks@T32 | 400 | 1.000 | 1.000 |
| sobel_b_blocks_matched_quota_tiles_s2@T32 | sobel_b_blocks@T32 | 400 | 1.000 | 1.000 |
| sobel_b_matched_quota_cells_s0@T64 | sobel_b@T64 | 400 | 1.000 | 1.000 |
| sobel_b_matched_quota_cells_s1@T64 | sobel_b@T64 | 400 | 1.000 | 1.000 |
| sobel_b_matched_quota_cells_s2@T64 | sobel_b@T64 | 400 | 1.000 | 1.000 |

### Paired bootstrap (resampled by video_id)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sobel_b@T16 | uniform_valid_avg@T16 | T=16: Sobel-B vs multi-seed uniform_valid | 0.378 | 0.358 | 0.019 | -0.012 | 0.051 | 400 | 400 |
| sobel_b@T16 | regular_lattice_valid@T16 | T=16: Sobel-B vs lattice | 0.378 | 0.362 | 0.015 | -0.020 | 0.050 | 400 | 400 |
| sobel_outlier_r025@T16 | uniform_valid_avg@T16 | T=16: MAD vs uniform_valid | 0.372 | 0.358 | 0.014 | -0.016 | 0.045 | 400 | 400 |
| regular_lattice_valid@T16 | uniform_valid_avg@T16 | T=16: lattice vs random | 0.362 | 0.358 | 0.004 | -0.023 | 0.033 | 400 | 400 |
| sobel_b@T16 | rect_dense_t4@T16 | T=16: Sobel-B vs rect_dense_t4 | 0.378 | 0.372 | 0.005 | -0.037 | 0.048 | 400 | 400 |
| sobel_b@T16 | rect_dense_t8@T16 | T=16: Sobel-B vs rect_dense_t8 | 0.378 | 0.375 | 0.003 | -0.037 | 0.045 | 400 | 400 |
| sobel_b@T16 | dense_full@T16 | T=16: Sobel-B vs dense_full | 0.378 | 0.378 | 0.000 | -0.040 | 0.040 | 400 | 400 |
| sobel_b_blocks@T16 | sobel_b@T16 | T=16: content-driven coherence | 0.360 | 0.378 | -0.018 | -0.050 | 0.015 | 400 | 400 |
| sobel_b_blocks@T16 | sobel_b_blocks_matched_quota_tiles_avg@T16 | T=16: Sobel tiles vs random tiles at matched per-frame quota | 0.360 | 0.355 | 0.005 | -0.025 | 0.036 | 400 | 400 |
| sobel_b@T32 | uniform_valid_avg@T32 | T=32: Sobel-B vs multi-seed uniform_valid | 0.365 | 0.361 | 0.004 | -0.030 | 0.039 | 400 | 400 |
| sobel_b@T32 | regular_lattice_valid@T32 | T=32: Sobel-B vs lattice | 0.365 | 0.350 | 0.015 | -0.025 | 0.055 | 400 | 400 |
| regular_lattice_valid@T32 | uniform_valid_avg@T32 | T=32: lattice vs random | 0.350 | 0.361 | -0.011 | -0.037 | 0.014 | 400 | 400 |
| sobel_b_blocks@T32 | sobel_b@T32 | T=32: content-driven coherence | 0.357 | 0.365 | -0.007 | -0.043 | 0.028 | 400 | 400 |
| sobel_b_blocks@T32 | sobel_b_blocks_matched_quota_tiles_avg@T32 | T=32: Sobel tiles vs random tiles at matched per-frame quota | 0.357 | 0.337 | 0.021 | -0.008 | 0.051 | 400 | 400 |
| sobel_b_blocks_matched_quota_tiles_avg@T32 | disjoint_blocks_valid_avg@T32 | T=32: Sobel per-frame allocation (random tiles) | 0.337 | 0.369 | -0.033 | -0.060 | -0.006 | 400 | 400 |
| disjoint_blocks_valid_avg@T32 | uniform_valid_avg@T32 | T=32: coherence at equal marginals | 0.369 | 0.361 | 0.008 | -0.011 | 0.028 | 400 | 400 |
| sobel_b@T64 | uniform_valid_avg@T64 | T=64: Sobel-B vs multi-seed uniform_valid | 0.372 | 0.362 | 0.011 | -0.025 | 0.048 | 400 | 400 |
| sobel_b@T64 | regular_lattice_valid@T64 | T=64: Sobel-B vs lattice | 0.372 | 0.365 | 0.007 | -0.033 | 0.048 | 400 | 400 |
| regular_lattice_valid@T64 | uniform_valid_avg@T64 | T=64: lattice vs random | 0.365 | 0.362 | 0.003 | -0.020 | 0.027 | 400 | 400 |
| sobel_b@T64 | sobel_b_matched_quota_cells_avg@T64 | T=64: Sobel placement vs random cells at matched per-frame quota | 0.372 | 0.368 | 0.004 | -0.026 | 0.034 | 400 | 400 |
| sobel_b_matched_quota_cells_avg@T64 | uniform_valid_avg@T64 | T=64: Sobel per-frame allocation (random cells) | 0.368 | 0.362 | 0.007 | -0.018 | 0.031 | 400 | 400 |

### Per-task accuracy

| Arm | Dataset | Task | N | Acc | Frac acc | Margin |
|---|---:|---:|---:|---:|---:|---:|
| text_only@T16 | mvbench | action_count | 200 | 0.400 | 0.425 | -0.204 |
| text_only@T16 | mvbench | object_shuffle | 200 | 0.370 | 0.370 | -0.648 |
| dense_full@T16 | mvbench | action_count | 200 | 0.370 | 0.369 | -1.032 |
| dense_full@T16 | mvbench | object_shuffle | 200 | 0.385 | 0.375 | -0.465 |
| rect_dense_t4@T16 | mvbench | action_count | 200 | 0.360 | 0.360 | -1.623 |
| rect_dense_t4@T16 | mvbench | object_shuffle | 200 | 0.385 | 0.380 | -0.579 |
| rect_dense_t8@T16 | mvbench | action_count | 200 | 0.345 | 0.350 | -1.382 |
| rect_dense_t8@T16 | mvbench | object_shuffle | 200 | 0.405 | 0.398 | -0.575 |
| uniform_valid_s0@T16 | mvbench | action_count | 200 | 0.365 | 0.360 | -0.864 |
| uniform_valid_s0@T16 | mvbench | object_shuffle | 200 | 0.340 | 0.335 | -0.599 |
| uniform_valid_s1@T16 | mvbench | action_count | 200 | 0.365 | 0.365 | -0.881 |
| uniform_valid_s1@T16 | mvbench | object_shuffle | 200 | 0.385 | 0.388 | -0.584 |
| uniform_valid_s2@T16 | mvbench | action_count | 200 | 0.350 | 0.355 | -0.877 |
| uniform_valid_s2@T16 | mvbench | object_shuffle | 200 | 0.345 | 0.338 | -0.574 |
| regular_lattice_valid@T16 | mvbench | action_count | 200 | 0.355 | 0.347 | -0.949 |
| regular_lattice_valid@T16 | mvbench | object_shuffle | 200 | 0.370 | 0.365 | -0.626 |
| sobel_b@T16 | mvbench | action_count | 200 | 0.400 | 0.390 | -0.641 |
| sobel_b@T16 | mvbench | object_shuffle | 200 | 0.355 | 0.345 | -0.665 |
| sobel_outlier_r025@T16 | mvbench | action_count | 200 | 0.410 | 0.420 | -0.649 |
| sobel_outlier_r025@T16 | mvbench | object_shuffle | 200 | 0.335 | 0.332 | -0.677 |
| sobel_b_blocks@T16 | mvbench | action_count | 200 | 0.355 | 0.357 | -0.734 |
| sobel_b_blocks@T16 | mvbench | object_shuffle | 200 | 0.365 | 0.360 | -0.638 |
| sobel_b_blocks_matched_quota_tiles_s0@T16 | mvbench | action_count | 200 | 0.365 | 0.360 | -1.047 |
| sobel_b_blocks_matched_quota_tiles_s0@T16 | mvbench | object_shuffle | 200 | 0.365 | 0.372 | -0.618 |
| sobel_b_blocks_matched_quota_tiles_s1@T16 | mvbench | action_count | 200 | 0.350 | 0.347 | -0.920 |
| sobel_b_blocks_matched_quota_tiles_s1@T16 | mvbench | object_shuffle | 200 | 0.340 | 0.352 | -0.622 |
| sobel_b_blocks_matched_quota_tiles_s2@T16 | mvbench | action_count | 200 | 0.335 | 0.335 | -0.999 |
| sobel_b_blocks_matched_quota_tiles_s2@T16 | mvbench | object_shuffle | 200 | 0.375 | 0.383 | -0.614 |
| uniform_valid_avg@T16 | mvbench | action_count | 200 | 0.360 | 0.360 | -0.874 |
| uniform_valid_avg@T16 | mvbench | object_shuffle | 200 | 0.357 | 0.353 | -0.586 |
| sobel_b_blocks_matched_quota_tiles_avg@T16 | mvbench | action_count | 200 | 0.350 | 0.347 | -0.989 |
| sobel_b_blocks_matched_quota_tiles_avg@T16 | mvbench | object_shuffle | 200 | 0.360 | 0.369 | -0.618 |
| uniform_valid_s0@T32 | mvbench | action_count | 200 | 0.380 | 0.378 | -0.917 |
| uniform_valid_s0@T32 | mvbench | object_shuffle | 200 | 0.360 | 0.350 | -0.619 |
| uniform_valid_s1@T32 | mvbench | action_count | 200 | 0.355 | 0.360 | -0.919 |
| uniform_valid_s1@T32 | mvbench | object_shuffle | 200 | 0.360 | 0.362 | -0.607 |
| uniform_valid_s2@T32 | mvbench | action_count | 200 | 0.375 | 0.370 | -0.829 |
| uniform_valid_s2@T32 | mvbench | object_shuffle | 200 | 0.335 | 0.345 | -0.639 |
| regular_lattice_valid@T32 | mvbench | action_count | 200 | 0.390 | 0.385 | -0.821 |
| regular_lattice_valid@T32 | mvbench | object_shuffle | 200 | 0.310 | 0.302 | -0.799 |
| disjoint_blocks_valid_s0@T32 | mvbench | action_count | 200 | 0.370 | 0.375 | -0.771 |
| disjoint_blocks_valid_s0@T32 | mvbench | object_shuffle | 200 | 0.355 | 0.350 | -0.638 |
| disjoint_blocks_valid_s1@T32 | mvbench | action_count | 200 | 0.400 | 0.400 | -0.741 |
| disjoint_blocks_valid_s1@T32 | mvbench | object_shuffle | 200 | 0.360 | 0.354 | -0.637 |
| disjoint_blocks_valid_s2@T32 | mvbench | action_count | 200 | 0.380 | 0.390 | -0.731 |
| disjoint_blocks_valid_s2@T32 | mvbench | object_shuffle | 200 | 0.350 | 0.347 | -0.666 |
| sobel_b@T32 | mvbench | action_count | 200 | 0.385 | 0.398 | -0.626 |
| sobel_b@T32 | mvbench | object_shuffle | 200 | 0.345 | 0.343 | -0.617 |
| sobel_b_blocks@T32 | mvbench | action_count | 200 | 0.375 | 0.378 | -0.814 |
| sobel_b_blocks@T32 | mvbench | object_shuffle | 200 | 0.340 | 0.333 | -0.612 |
| sobel_b_blocks_matched_quota_tiles_s0@T32 | mvbench | action_count | 200 | 0.330 | 0.335 | -1.015 |
| sobel_b_blocks_matched_quota_tiles_s0@T32 | mvbench | object_shuffle | 200 | 0.360 | 0.355 | -0.583 |
| sobel_b_blocks_matched_quota_tiles_s1@T32 | mvbench | action_count | 200 | 0.340 | 0.345 | -0.877 |
| sobel_b_blocks_matched_quota_tiles_s1@T32 | mvbench | object_shuffle | 200 | 0.325 | 0.325 | -0.632 |
| sobel_b_blocks_matched_quota_tiles_s2@T32 | mvbench | action_count | 200 | 0.350 | 0.345 | -0.862 |
| sobel_b_blocks_matched_quota_tiles_s2@T32 | mvbench | object_shuffle | 200 | 0.315 | 0.315 | -0.604 |
| uniform_valid_avg@T32 | mvbench | action_count | 200 | 0.370 | 0.369 | -0.888 |
| uniform_valid_avg@T32 | mvbench | object_shuffle | 200 | 0.352 | 0.352 | -0.622 |
| disjoint_blocks_valid_avg@T32 | mvbench | action_count | 200 | 0.383 | 0.388 | -0.748 |
| disjoint_blocks_valid_avg@T32 | mvbench | object_shuffle | 200 | 0.355 | 0.351 | -0.647 |
| sobel_b_blocks_matched_quota_tiles_avg@T32 | mvbench | action_count | 200 | 0.340 | 0.342 | -0.918 |
| sobel_b_blocks_matched_quota_tiles_avg@T32 | mvbench | object_shuffle | 200 | 0.333 | 0.332 | -0.607 |
| uniform_valid_s0@T64 | mvbench | action_count | 200 | 0.375 | 0.385 | -0.734 |
| uniform_valid_s0@T64 | mvbench | object_shuffle | 200 | 0.340 | 0.343 | -0.739 |
| uniform_valid_s1@T64 | mvbench | action_count | 200 | 0.370 | 0.364 | -0.773 |
| uniform_valid_s1@T64 | mvbench | object_shuffle | 200 | 0.345 | 0.343 | -0.748 |
| uniform_valid_s2@T64 | mvbench | action_count | 200 | 0.380 | 0.380 | -0.738 |
| uniform_valid_s2@T64 | mvbench | object_shuffle | 200 | 0.360 | 0.357 | -0.756 |
| regular_lattice_valid@T64 | mvbench | action_count | 200 | 0.380 | 0.390 | -0.701 |
| regular_lattice_valid@T64 | mvbench | object_shuffle | 200 | 0.350 | 0.350 | -0.795 |
| sobel_b@T64 | mvbench | action_count | 200 | 0.395 | 0.390 | -0.705 |
| sobel_b@T64 | mvbench | object_shuffle | 200 | 0.350 | 0.340 | -0.609 |
| sobel_b_matched_quota_cells_s0@T64 | mvbench | action_count | 200 | 0.370 | 0.378 | -0.953 |
| sobel_b_matched_quota_cells_s0@T64 | mvbench | object_shuffle | 200 | 0.355 | 0.350 | -0.647 |
| sobel_b_matched_quota_cells_s1@T64 | mvbench | action_count | 200 | 0.380 | 0.383 | -0.868 |
| sobel_b_matched_quota_cells_s1@T64 | mvbench | object_shuffle | 200 | 0.370 | 0.367 | -0.658 |
| sobel_b_matched_quota_cells_s2@T64 | mvbench | action_count | 200 | 0.365 | 0.372 | -0.896 |
| sobel_b_matched_quota_cells_s2@T64 | mvbench | object_shuffle | 200 | 0.370 | 0.365 | -0.681 |
| uniform_valid_avg@T64 | mvbench | action_count | 200 | 0.375 | 0.376 | -0.748 |
| uniform_valid_avg@T64 | mvbench | object_shuffle | 200 | 0.348 | 0.347 | -0.747 |
| sobel_b_matched_quota_cells_avg@T64 | mvbench | action_count | 200 | 0.372 | 0.378 | -0.905 |
| sobel_b_matched_quota_cells_avg@T64 | mvbench | object_shuffle | 200 | 0.365 | 0.361 | -0.662 |
