# Phase 2 / Phase A oracle diagnostic (qwen3vl, policy `sobel_b`)

- examples: 96 questions / 82 videos; T=16, K=256 regions (1024 tokens), full canvas 4096 tokens
- wall time: 440.1 s

## Arms

| Arm | Group | N | Acc | Margin | Cand NLL | Agree dense | Tokens | Feat cos (final/ds0/ds1/ds2) |
|---|---|---|---|---|---|---|---|---|
| raw_sparse | 1A | 96 | 0.521 | 0.467 | 1.849 | 0.646 | 1024 | 0.71/0.82/0.66/0.68 |
| final_only_oracle | 1A | 96 | 0.490 | 0.264 | 2.010 | 0.615 | 1024 | 1.00/0.82/0.66/0.68 |
| deepstack_only_oracle | 1A | 96 | 0.542 | 0.522 | 1.866 | 0.688 | 1024 | 0.71/1.00/1.00/1.00 |
| ds_level_0_oracle | 1A | 96 | 0.531 | 0.591 | 1.808 | 0.646 | 1024 | 0.71/1.00/0.66/0.68 |
| ds_level_1_oracle | 1A | 96 | 0.531 | 0.509 | 1.862 | 0.656 | 1024 | 0.71/0.82/1.00/0.68 |
| ds_level_2_oracle | 1A | 96 | 0.521 | 0.435 | 1.897 | 0.656 | 1024 | 0.71/0.82/0.66/1.00 |
| full_gather_oracle | 1A | 96 | 0.479 | 0.329 | 1.985 | 0.646 | 1024 | 1.00/1.00/1.00/1.00 |
| deepstack_zeroed | 1A | 96 | 0.490 | 0.150 | 1.977 | 0.615 | 1024 | 0.71/0.00/0.00/0.00 |
| missing_only_oracle_4096 | 1B | 96 | 0.542 | 1.154 | 1.921 | 0.906 | 4096 | 0.93/0.96/0.91/0.92 |
| dense_full_4096 | 1B | 96 | 0.521 | 1.152 | 1.914 | 1.000 | 4096 | 1.00/1.00/1.00/1.00 |
| last_obs_copy_4096 | 1B | 96 | 0.302 | -0.773 | 1.800 | 0.281 | 4096 | 0.26/0.31/0.22/0.24 |
| motion_aligned_copy_4096 | 1B | 96 | 0.240 | -0.726 | 1.753 | 0.292 | 4096 | 0.26/0.31/0.23/0.25 |
| keyframe_4_prop_4096 | 1B | 96 | 0.490 | -0.121 | 2.768 | 0.771 | 4096 | 0.72/0.89/0.70/0.71 |
| nv_raw_sparse | nv | 96 | 0.521 | 0.048 | 2.129 | 0.781 | 1024 | 0.79/0.91/0.78/0.78 |
| nv_full_gather_oracle | nv | 96 | 0.448 | -0.065 | 2.140 | 0.792 | 1024 | 1.00/1.00/1.00/1.00 |
| nv_dense_full | nv | 96 | 0.469 | 0.599 | 1.984 | 1.000 | 2048 | 1.00/1.00/1.00/1.00 |

## Headroom (accuracy deltas vs `raw_sparse`)

- 1A_sparse_repair_headroom: -0.042
- 1B_missing_region_headroom: 0.021
- dense_teacher_gap: 0.000
- final_stream_gain: -0.031
- deepstack_gain: 0.021
- ds_level_gain: 0.01/0.01/0.00
- deepstack_zeroed_delta: -0.031
- copy_recovery_fraction_of_1B: last_obs_copy_4096=-10.500, motion_aligned_copy_4096=-13.500, keyframe_4_prop_4096=-1.500

## Paired video-clustered bootstrap

| A | B | Metric | Mean A | Mean B | Diff | CI95 | P(<=0) |
|---|---|---|---|---|---|---|---|
| final_only_oracle | raw_sparse | correct | 0.490 | 0.521 | -0.031 | [-0.114, 0.055] | 0.80 |
| final_only_oracle | raw_sparse | margin | 0.264 | 0.467 | -0.203 | [-0.751, 0.349] | 0.77 |
| final_only_oracle | raw_sparse | cand_nll | 2.010 | 1.849 | 0.161 | [-0.190, 0.518] | 0.18 |
| deepstack_only_oracle | raw_sparse | correct | 0.542 | 0.521 | 0.021 | [-0.031, 0.072] | 0.26 |
| deepstack_only_oracle | raw_sparse | margin | 0.522 | 0.467 | 0.055 | [-0.138, 0.237] | 0.28 |
| deepstack_only_oracle | raw_sparse | cand_nll | 1.866 | 1.849 | 0.017 | [-0.082, 0.110] | 0.34 |
| ds_level_0_oracle | raw_sparse | correct | 0.531 | 0.521 | 0.010 | [0.000, 0.033] | 0.35 |
| ds_level_0_oracle | raw_sparse | margin | 0.591 | 0.467 | 0.124 | [0.036, 0.232] | 0.00 |
| ds_level_0_oracle | raw_sparse | cand_nll | 1.808 | 1.849 | -0.041 | [-0.122, 0.022] | 0.87 |
| ds_level_1_oracle | raw_sparse | correct | 0.531 | 0.521 | 0.010 | [0.000, 0.033] | 0.35 |
| ds_level_1_oracle | raw_sparse | margin | 0.509 | 0.467 | 0.042 | [-0.066, 0.146] | 0.22 |
| ds_level_1_oracle | raw_sparse | cand_nll | 1.862 | 1.849 | 0.013 | [-0.032, 0.059] | 0.28 |
| ds_level_2_oracle | raw_sparse | correct | 0.521 | 0.521 | 0.000 | [-0.031, 0.032] | 0.66 |
| ds_level_2_oracle | raw_sparse | margin | 0.435 | 0.467 | -0.033 | [-0.133, 0.062] | 0.74 |
| ds_level_2_oracle | raw_sparse | cand_nll | 1.897 | 1.849 | 0.048 | [-0.007, 0.108] | 0.05 |
| full_gather_oracle | raw_sparse | correct | 0.479 | 0.521 | -0.042 | [-0.113, 0.041] | 0.89 |
| full_gather_oracle | raw_sparse | margin | 0.329 | 0.467 | -0.138 | [-0.704, 0.454] | 0.69 |
| full_gather_oracle | raw_sparse | cand_nll | 1.985 | 1.849 | 0.136 | [-0.224, 0.505] | 0.22 |
| deepstack_zeroed | raw_sparse | correct | 0.490 | 0.521 | -0.031 | [-0.108, 0.049] | 0.81 |
| deepstack_zeroed | raw_sparse | margin | 0.150 | 0.467 | -0.318 | [-0.702, 0.039] | 0.95 |
| deepstack_zeroed | raw_sparse | cand_nll | 1.977 | 1.849 | 0.128 | [-0.042, 0.307] | 0.07 |
| missing_only_oracle_4096 | raw_sparse | correct | 0.542 | 0.521 | 0.021 | [-0.071, 0.109] | 0.36 |
| missing_only_oracle_4096 | raw_sparse | margin | 1.154 | 0.467 | 0.686 | [-0.009, 1.438] | 0.03 |
| missing_only_oracle_4096 | raw_sparse | cand_nll | 1.921 | 1.849 | 0.072 | [-0.322, 0.451] | 0.35 |
| dense_full_4096 | raw_sparse | correct | 0.521 | 0.521 | 0.000 | [-0.098, 0.100] | 0.52 |
| dense_full_4096 | raw_sparse | margin | 1.152 | 0.467 | 0.685 | [-0.025, 1.447] | 0.03 |
| dense_full_4096 | raw_sparse | cand_nll | 1.914 | 1.849 | 0.065 | [-0.321, 0.446] | 0.35 |
| last_obs_copy_4096 | raw_sparse | correct | 0.302 | 0.521 | -0.219 | [-0.355, -0.079] | 1.00 |
| last_obs_copy_4096 | raw_sparse | margin | -0.773 | 0.467 | -1.241 | [-2.342, -0.175] | 0.99 |
| last_obs_copy_4096 | raw_sparse | cand_nll | 1.800 | 1.849 | -0.048 | [-0.611, 0.491] | 0.57 |
| motion_aligned_copy_4096 | raw_sparse | correct | 0.240 | 0.521 | -0.281 | [-0.409, -0.146] | 1.00 |
| motion_aligned_copy_4096 | raw_sparse | margin | -0.726 | 0.467 | -1.193 | [-2.265, -0.140] | 0.99 |
| motion_aligned_copy_4096 | raw_sparse | cand_nll | 1.753 | 1.849 | -0.096 | [-0.650, 0.435] | 0.63 |
| keyframe_4_prop_4096 | raw_sparse | correct | 0.490 | 0.521 | -0.031 | [-0.135, 0.073] | 0.75 |
| keyframe_4_prop_4096 | raw_sparse | margin | -0.121 | 0.467 | -0.589 | [-1.652, 0.448] | 0.86 |
| keyframe_4_prop_4096 | raw_sparse | cand_nll | 2.768 | 1.849 | 0.919 | [0.289, 1.592] | 0.00 |
| raw_sparse | dense_full_4096 | correct | 0.521 | 0.521 | 0.000 | [-0.100, 0.098] | 0.56 |
| raw_sparse | dense_full_4096 | margin | 0.467 | 1.152 | -0.685 | [-1.447, 0.025] | 0.97 |
| raw_sparse | dense_full_4096 | cand_nll | 1.849 | 1.914 | -0.065 | [-0.446, 0.321] | 0.65 |
| final_only_oracle | dense_full_4096 | correct | 0.490 | 0.521 | -0.031 | [-0.128, 0.065] | 0.76 |
| final_only_oracle | dense_full_4096 | margin | 0.264 | 1.152 | -0.888 | [-1.705, -0.162] | 0.99 |
| final_only_oracle | dense_full_4096 | cand_nll | 2.010 | 1.914 | 0.096 | [-0.321, 0.549] | 0.34 |
| deepstack_only_oracle | dense_full_4096 | correct | 0.542 | 0.521 | 0.021 | [-0.074, 0.116] | 0.39 |
| deepstack_only_oracle | dense_full_4096 | margin | 0.522 | 1.152 | -0.630 | [-1.410, 0.081] | 0.96 |
| deepstack_only_oracle | dense_full_4096 | cand_nll | 1.866 | 1.914 | -0.048 | [-0.429, 0.354] | 0.60 |
| ds_level_0_oracle | dense_full_4096 | correct | 0.531 | 0.521 | 0.010 | [-0.088, 0.108] | 0.47 |
| ds_level_0_oracle | dense_full_4096 | margin | 0.591 | 1.152 | -0.561 | [-1.307, 0.117] | 0.94 |
| ds_level_0_oracle | dense_full_4096 | cand_nll | 1.808 | 1.914 | -0.106 | [-0.472, 0.276] | 0.72 |
| ds_level_1_oracle | dense_full_4096 | correct | 0.531 | 0.521 | 0.010 | [-0.086, 0.108] | 0.47 |
| ds_level_1_oracle | dense_full_4096 | margin | 0.509 | 1.152 | -0.643 | [-1.434, 0.070] | 0.96 |
| ds_level_1_oracle | dense_full_4096 | cand_nll | 1.862 | 1.914 | -0.052 | [-0.452, 0.359] | 0.61 |
| ds_level_2_oracle | dense_full_4096 | correct | 0.521 | 0.521 | 0.000 | [-0.101, 0.100] | 0.56 |
| ds_level_2_oracle | dense_full_4096 | margin | 0.435 | 1.152 | -0.717 | [-1.515, -0.004] | 0.98 |
| ds_level_2_oracle | dense_full_4096 | cand_nll | 1.897 | 1.914 | -0.017 | [-0.411, 0.393] | 0.55 |
| full_gather_oracle | dense_full_4096 | correct | 0.479 | 0.521 | -0.042 | [-0.135, 0.052] | 0.83 |
| full_gather_oracle | dense_full_4096 | margin | 0.329 | 1.152 | -0.823 | [-1.642, -0.071] | 0.99 |
| full_gather_oracle | dense_full_4096 | cand_nll | 1.985 | 1.914 | 0.071 | [-0.335, 0.513] | 0.37 |
| deepstack_zeroed | dense_full_4096 | correct | 0.490 | 0.521 | -0.031 | [-0.130, 0.073] | 0.76 |
| deepstack_zeroed | dense_full_4096 | margin | 0.150 | 1.152 | -1.003 | [-1.870, -0.188] | 0.99 |
| deepstack_zeroed | dense_full_4096 | cand_nll | 1.977 | 1.914 | 0.063 | [-0.363, 0.500] | 0.40 |
| missing_only_oracle_4096 | dense_full_4096 | correct | 0.542 | 0.521 | 0.021 | [-0.020, 0.063] | 0.24 |
| missing_only_oracle_4096 | dense_full_4096 | margin | 1.154 | 1.152 | 0.001 | [-0.181, 0.193] | 0.51 |
| missing_only_oracle_4096 | dense_full_4096 | cand_nll | 1.921 | 1.914 | 0.007 | [-0.082, 0.101] | 0.44 |
| last_obs_copy_4096 | dense_full_4096 | correct | 0.302 | 0.521 | -0.219 | [-0.365, -0.065] | 1.00 |
| last_obs_copy_4096 | dense_full_4096 | margin | -0.773 | 1.152 | -1.926 | [-3.308, -0.588] | 1.00 |
| last_obs_copy_4096 | dense_full_4096 | cand_nll | 1.800 | 1.914 | -0.114 | [-0.808, 0.524] | 0.62 |
| motion_aligned_copy_4096 | dense_full_4096 | correct | 0.240 | 0.521 | -0.281 | [-0.407, -0.147] | 1.00 |
| motion_aligned_copy_4096 | dense_full_4096 | margin | -0.726 | 1.152 | -1.878 | [-3.205, -0.557] | 1.00 |
| motion_aligned_copy_4096 | dense_full_4096 | cand_nll | 1.753 | 1.914 | -0.161 | [-0.846, 0.456] | 0.69 |
| keyframe_4_prop_4096 | dense_full_4096 | correct | 0.490 | 0.521 | -0.031 | [-0.125, 0.061] | 0.78 |
| keyframe_4_prop_4096 | dense_full_4096 | margin | -0.121 | 1.152 | -1.273 | [-2.328, -0.360] | 1.00 |
| keyframe_4_prop_4096 | dense_full_4096 | cand_nll | 2.768 | 1.914 | 0.854 | [0.297, 1.490] | 0.00 |

## PCA residual spectrum (fraction of variance explained at rank r)

| Residual | Stream | N | D | r=32 | r=64 | r=96 | r=128 | r=192 | r=256 | r=512 | r90 | r95 | r99 | PR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sparse_repair_residual | final | 83968 | 2560 | 0.452 | 0.565 | 0.637 | 0.689 | 0.763 | 0.813 | 0.914 | 457 | 722 | 1452 | 55.4 |
| sparse_repair_residual | deepstack_0 | 83968 | 2560 | 0.623 | 0.696 | 0.744 | 0.779 | 0.829 | 0.864 | 0.938 | 352 | 589 | 1165 | 17.3 |
| sparse_repair_residual | deepstack_1 | 83968 | 2560 | 0.329 | 0.428 | 0.493 | 0.543 | 0.617 | 0.672 | 0.808 | 849 | 1194 | 1846 | 108.1 |
| sparse_repair_residual | deepstack_2 | 83968 | 2560 | 0.257 | 0.337 | 0.395 | 0.443 | 0.518 | 0.577 | 0.735 | 1065 | 1418 | 2026 | 98.2 |
| missing_copy_residual | final | 50176 | 2560 | 0.476 | 0.594 | 0.667 | 0.719 | 0.790 | 0.837 | 0.930 | 398 | 634 | 1317 | 48.6 |
| missing_copy_residual | deepstack_0 | 50176 | 2560 | 0.568 | 0.659 | 0.717 | 0.758 | 0.817 | 0.856 | 0.938 | 361 | 584 | 1127 | 30.5 |
| missing_copy_residual | deepstack_1 | 50176 | 2560 | 0.381 | 0.483 | 0.548 | 0.597 | 0.668 | 0.720 | 0.842 | 734 | 1070 | 1740 | 69.4 |
| missing_copy_residual | deepstack_2 | 50176 | 2560 | 0.319 | 0.405 | 0.465 | 0.512 | 0.585 | 0.640 | 0.783 | 932 | 1288 | 1934 | 53.8 |
| dense_features | final | 83968 | 2560 | 0.526 | 0.649 | 0.721 | 0.770 | 0.833 | 0.872 | 0.946 | 322 | 540 | 1207 | 43.6 |
| dense_features | deepstack_0 | 83968 | 2560 | 0.759 | 0.821 | 0.855 | 0.879 | 0.911 | 0.932 | 0.972 | 166 | 339 | 841 | 14.5 |
| dense_features | deepstack_1 | 83968 | 2560 | 0.461 | 0.565 | 0.627 | 0.671 | 0.732 | 0.775 | 0.874 | 623 | 966 | 1668 | 53.3 |
| dense_features | deepstack_2 | 83968 | 2560 | 0.372 | 0.464 | 0.526 | 0.573 | 0.642 | 0.692 | 0.817 | 841 | 1206 | 1883 | 54.3 |

`*` = rank >= feature dim D (trivially 1.0). r90/r95/r99 = smallest rank reaching 90/95/99% of the variance; PR = participation ratio (effective rank).
