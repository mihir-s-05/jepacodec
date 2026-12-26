# Phase 6.0 Retrieval Failure-Decomposition Diagnostic

- Manifest: `/workspace/data/lvbench/manifest_lvbench_dev.jsonl` (190 questions, 13 videos)
- Base encoder: `google/siglip-base-patch16-224` | Strong encoder: `google/siglip2-so400m-patch14-384`
- Sampling: `0.2 fps`, `decode_max_side=768`, `window=20.0s`, `min_sep=20.0s`
- Distant twin config: `min_gap=60.0s`, `topk=5`, `temp=0.1`
- Recoverable failures tagged: `37` | Existing hits tagged: `30`
- Contact sheets rendered: `37` | Wall time: `633.09s`

## Sanity Checks & Storage Accounting

| Encoder | Model ID | Dim | Mean Norm | Interframe Cos | Img-Txt Cos [min, max] | Compact MiB/hr | Full (+pkt) MiB/hr | med enc_ms |
|---|---|---:|---:|---:|---|---:|---:|---:|
| base | `google/siglip-base-patch16-224` | 768 | 1.0000 | 0.775 | [-0.124, 0.083] | 1.07 | 2.12 | 3327.6 |
| strong | `google/siglip2-so400m-patch14-384` | 1152 | 1.0000 | 0.797 | [-0.106, 0.112] | 1.60 | 2.64 | 5590.9 |

## Astra §5 Retrieval Upgrade Gates (`strict_short_no_ts`, N=123)

- **ALL_GATES_PASS**: `False`

| Metric | Base (B/16) | Strong (SO400M) | Gate Threshold | Pass |
|---|---:|---:|---|---|
| Hit@1 (q_only) | 0.220 | 0.236 | >= 0.300 | `False` |
| Hit@3 (q_only) | 0.382 | 0.382 | >= 0.450 | `False` |
| Strong - Base Hit@1 | - | +0.016 | >= +0.050 | `False` |
| Strong - Shuffled Hit@1 | 0.023 | 0.019 (Δ=+0.217) | >= +0.120 | `True` |
| Compact storage MiB/hr | 1.07 | 1.60 | <= 4.00 | `True` |

## Retrieval Depth Buckets (`single_frame`, `question_only`)

| Encoder | Subset | Metric | N | =1 | 2..5 (1..5) | 6..20 | 21..64 | >64 | med Rank | MRR | Hit@1/3/5/10/20/64 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base | strict_short_no_ts | win_rank_frame5s | 123 | 27 | 29 (56) | 26 | 27 | 14 | 7.0 | 0.339 | 0.22/0.38/0.46/0.57/0.67/0.89 |
| base | strict_short_no_ts | frame_rank_5s | 123 | 22 | 17 (39) | 28 | 23 | 33 | 15.0 | 0.252 | 0.18/0.24/0.32/0.44/0.54/0.73 |
| base | recoverable_37 | win_rank_frame5s | 37 | 0 | 8 (8) | 14 | 11 | 4 | 15.0 | 0.128 | 0.00/0.16/0.22/0.43/0.59/0.89 |
| base | recoverable_37 | frame_rank_5s | 37 | 1 | 4 (5) | 12 | 10 | 10 | 28.0 | 0.092 | 0.03/0.05/0.14/0.30/0.46/0.73 |
| base | no_explicit_ts | win_rank_frame5s | 171 | 50 | 36 (86) | 37 | 31 | 17 | 5.0 | 0.400 | 0.29/0.44/0.50/0.61/0.72/0.90 |
| base | no_explicit_ts | frame_rank_5s | 171 | 42 | 26 (68) | 37 | 29 | 37 | 10.0 | 0.322 | 0.25/0.32/0.40/0.51/0.61/0.78 |
| base | All | win_rank_frame5s | 190 | 51 | 37 (88) | 43 | 39 | 20 | 7.0 | 0.371 | 0.27/0.40/0.46/0.58/0.69/0.89 |
| base | All | frame_rank_5s | 190 | 42 | 28 (70) | 46 | 33 | 41 | 11.0 | 0.298 | 0.22/0.29/0.37/0.49/0.61/0.78 |
| strong | strict_short_no_ts | win_rank_frame5s | 123 | 29 | 29 (58) | 26 | 30 | 9 | 8.0 | 0.352 | 0.24/0.38/0.47/0.53/0.68/0.93 |
| strong | strict_short_no_ts | frame_rank_5s | 123 | 23 | 18 (41) | 22 | 26 | 34 | 18.0 | 0.266 | 0.19/0.28/0.33/0.42/0.51/0.72 |
| strong | recoverable_37 | win_rank_frame5s | 37 | 3 | 9 (12) | 12 | 12 | 1 | 12.0 | 0.191 | 0.08/0.16/0.32/0.43/0.65/0.97 |
| strong | recoverable_37 | frame_rank_5s | 37 | 0 | 6 (6) | 8 | 8 | 15 | 34.0 | 0.095 | 0.00/0.11/0.16/0.22/0.38/0.59 |
| strong | no_explicit_ts | win_rank_frame5s | 171 | 54 | 36 (90) | 31 | 38 | 12 | 4.5 | 0.420 | 0.32/0.45/0.53/0.58/0.71/0.93 |
| strong | no_explicit_ts | frame_rank_5s | 171 | 43 | 28 (71) | 27 | 35 | 38 | 11.0 | 0.335 | 0.25/0.36/0.42/0.50/0.57/0.78 |
| strong | All | win_rank_frame5s | 190 | 56 | 41 (97) | 38 | 40 | 15 | 5.0 | 0.402 | 0.29/0.44/0.51/0.58/0.71/0.92 |
| strong | All | frame_rank_5s | 190 | 45 | 31 (76) | 31 | 39 | 44 | 12.0 | 0.322 | 0.24/0.34/0.40/0.49/0.56/0.77 |

## Zero-Training Representation Probes (`strict_short_no_ts`)

| Encoder | Query Mode | Probe | Hit@1 | Hit@3 | Hit@5 | Hit@20 | med Rank | rec@1 /37 | rec@3 /37 | lost /30 | vids rec |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | question_only | single_frame | 0.220 | 0.382 | 0.455 | 0.667 | 7.0 | 0 | 6 | 4 | 0 |
| base | question_only | pool3 | 0.203 | 0.350 | 0.390 | 0.626 | 10.5 | 1 | 2 | 9 | 1 |
| base | question_only | pool5 | 0.187 | 0.325 | 0.382 | 0.585 | 12.5 | 1 | 2 | 11 | 1 |
| base | question_only | local_resid_only | 0.130 | 0.220 | 0.260 | 0.553 | 17.0 | 2 | 6 | 19 | 2 |
| base | question_only | local_resid_blend25 | 0.187 | 0.366 | 0.455 | 0.667 | 7.0 | 0 | 6 | 7 | 0 |
| base | question_only | local_resid_blend50 | 0.187 | 0.350 | 0.439 | 0.675 | 7.5 | 2 | 6 | 10 | 2 |
| base | question_only | distant_resid_only | 0.122 | 0.171 | 0.228 | 0.488 | 21.0 | 1 | 1 | 18 | 1 |
| base | question_only | distant_resid_blend25 | 0.195 | 0.366 | 0.447 | 0.691 | 8.0 | 0 | 5 | 8 | 0 |
| base | question_only | distant_resid_blend50 | 0.195 | 0.317 | 0.398 | 0.659 | 9.0 | 1 | 3 | 10 | 1 |
| base | question_only | query_rel_margin50 | 0.187 | 0.382 | 0.423 | 0.683 | 9.0 | 1 | 9 | 11 | 1 |
| base | question_only | query_rel_margin100 | 0.098 | 0.163 | 0.236 | 0.480 | 21.0 | 1 | 1 | 20 | 1 |
| base | question_only | before_after_shift | 0.211 | 0.366 | 0.439 | 0.642 | 7.5 | 0 | 6 | 6 | 0 |
| base | question_plus_choices | single_frame | 0.244 | 0.382 | 0.496 | 0.675 | 5.0 | 1 | 7 | 5 | 1 |
| base | question_plus_choices | pool3 | 0.211 | 0.407 | 0.480 | 0.683 | 6.0 | 1 | 8 | 11 | 1 |
| base | question_plus_choices | pool5 | 0.211 | 0.358 | 0.423 | 0.650 | 7.0 | 1 | 5 | 11 | 1 |
| base | question_plus_choices | local_resid_only | 0.065 | 0.138 | 0.211 | 0.545 | 17.0 | 0 | 4 | 25 | 0 |
| base | question_plus_choices | local_resid_blend25 | 0.187 | 0.374 | 0.439 | 0.691 | 6.0 | 2 | 8 | 9 | 2 |
| base | question_plus_choices | local_resid_blend50 | 0.171 | 0.333 | 0.431 | 0.691 | 7.0 | 2 | 9 | 12 | 2 |
| base | question_plus_choices | distant_resid_only | 0.081 | 0.154 | 0.220 | 0.496 | 20.0 | 0 | 2 | 22 | 0 |
| base | question_plus_choices | distant_resid_blend25 | 0.228 | 0.374 | 0.488 | 0.699 | 5.0 | 2 | 8 | 6 | 2 |
| base | question_plus_choices | distant_resid_blend50 | 0.187 | 0.390 | 0.463 | 0.675 | 6.0 | 1 | 9 | 9 | 1 |
| base | question_plus_choices | query_rel_margin50 | 0.220 | 0.407 | 0.455 | 0.683 | 6.0 | 2 | 10 | 8 | 2 |
| base | question_plus_choices | query_rel_margin100 | 0.122 | 0.211 | 0.252 | 0.496 | 20.0 | 1 | 4 | 19 | 1 |
| base | question_plus_choices | before_after_shift | 0.228 | 0.366 | 0.480 | 0.659 | 5.0 | 1 | 7 | 7 | 1 |
| strong | question_only | single_frame | 0.236 | 0.382 | 0.472 | 0.683 | 8.0 | 3 | 6 | 10 | 2 |
| strong | question_only | pool3 | 0.228 | 0.358 | 0.431 | 0.659 | 8.0 | 2 | 8 | 10 | 2 |
| strong | question_only | pool5 | 0.187 | 0.341 | 0.398 | 0.683 | 9.0 | 1 | 6 | 12 | 1 |
| strong | question_only | local_resid_only | 0.138 | 0.252 | 0.309 | 0.520 | 15.0 | 1 | 5 | 18 | 1 |
| strong | question_only | local_resid_blend25 | 0.228 | 0.382 | 0.423 | 0.667 | 11.0 | 1 | 7 | 9 | 1 |
| strong | question_only | local_resid_blend50 | 0.203 | 0.374 | 0.423 | 0.642 | 10.5 | 1 | 8 | 10 | 1 |
| strong | question_only | distant_resid_only | 0.171 | 0.244 | 0.333 | 0.553 | 15.0 | 2 | 3 | 14 | 1 |
| strong | question_only | distant_resid_blend25 | 0.228 | 0.382 | 0.488 | 0.667 | 5.5 | 2 | 9 | 10 | 2 |
| strong | question_only | distant_resid_blend50 | 0.228 | 0.374 | 0.463 | 0.642 | 7.0 | 3 | 9 | 10 | 3 |
| strong | question_only | query_rel_margin50 | 0.228 | 0.398 | 0.472 | 0.683 | 6.0 | 2 | 8 | 9 | 2 |
| strong | question_only | query_rel_margin100 | 0.195 | 0.285 | 0.358 | 0.569 | 15.0 | 2 | 7 | 12 | 1 |
| strong | question_only | before_after_shift | 0.228 | 0.366 | 0.463 | 0.667 | 8.0 | 4 | 7 | 12 | 3 |
| strong | question_plus_choices | single_frame | 0.260 | 0.463 | 0.537 | 0.699 | 4.0 | 3 | 12 | 10 | 3 |
| strong | question_plus_choices | pool3 | 0.252 | 0.447 | 0.528 | 0.748 | 5.0 | 3 | 11 | 10 | 3 |
| strong | question_plus_choices | pool5 | 0.244 | 0.374 | 0.472 | 0.724 | 6.0 | 2 | 6 | 11 | 2 |
| strong | question_plus_choices | local_resid_only | 0.122 | 0.211 | 0.285 | 0.528 | 16.0 | 3 | 5 | 22 | 3 |
| strong | question_plus_choices | local_resid_blend25 | 0.268 | 0.431 | 0.480 | 0.667 | 6.0 | 5 | 10 | 10 | 4 |
| strong | question_plus_choices | local_resid_blend50 | 0.211 | 0.398 | 0.447 | 0.691 | 9.0 | 3 | 7 | 13 | 3 |
| strong | question_plus_choices | distant_resid_only | 0.163 | 0.260 | 0.317 | 0.528 | 16.0 | 2 | 3 | 17 | 1 |
| strong | question_plus_choices | distant_resid_blend25 | 0.252 | 0.431 | 0.480 | 0.667 | 6.0 | 4 | 11 | 10 | 4 |
| strong | question_plus_choices | distant_resid_blend50 | 0.228 | 0.382 | 0.423 | 0.659 | 7.0 | 3 | 10 | 10 | 3 |
| strong | question_plus_choices | query_rel_margin50 | 0.244 | 0.407 | 0.472 | 0.707 | 6.0 | 5 | 8 | 10 | 4 |
| strong | question_plus_choices | query_rel_margin100 | 0.187 | 0.252 | 0.366 | 0.561 | 14.0 | 3 | 6 | 15 | 3 |
| strong | question_plus_choices | before_after_shift | 0.252 | 0.455 | 0.528 | 0.683 | 4.0 | 3 | 12 | 11 | 3 |

## Visual-Twin Aliasing Summary

| Encoder | Subset | N | med ref_vs_top1_sim | med max_distant_twin_sim | med top1_sim_pct | frac top1_pct >= 95% |
|---|---|---:|---:|---:|---:|---:|
| base | strict_short_no_ts | 123 | 0.832 | 0.915 | 86.7% | 0.415 |
| base | recoverable_37 | 37 | 0.796 | 0.919 | 82.8% | 0.189 |
| base | All | 190 | 0.858 | 0.933 | 89.0% | 0.416 |
| strong | strict_short_no_ts | 123 | 0.882 | 0.944 | 93.7% | 0.472 |
| strong | recoverable_37 | 37 | 0.841 | 0.938 | 93.0% | 0.351 |
| strong | All | 190 | 0.898 | 0.960 | 93.6% | 0.463 |

## Recoverable Failure Table (37 cases)

| # | example_id | video_id | ref [s] | B/16 rank (dist_s) | SO400M rank (dist_s) | B/16 fr_rank | SO400M fr_rank | B/16 twin_sim (pct) | tags |
|---:|---|---|---|---|---|---:|---:|---|---|
| 1 | `lvbench_Mcggugol2ts_2833` | `Mcggugol2ts` | [2285.0,2287.0] | 18 (110.0) | 58 (110.0) | 148 | 81 | 0.602 (16%) | ORD |
| 2 | `lvbench_QWXlvx1GoTY_2475` | `QWXlvx1GoTY` | [53.0,55.0] | 151 (7470.0) | 5 (115.0) | 447 | 72 | 0.697 (68%) | - |
| 3 | `lvbench_RbpKkvlHYTw_2787` | `RbpKkvlHYTw` | [480.0,540.0] | 47 (3915.0) | 35 (3920.0) | 53 | 55 | 0.745 (83%) | - |
| 4 | `lvbench_RbpKkvlHYTw_2805` | `RbpKkvlHYTw` | [3809.0,3809.0] | 2 (1654.0) | 8 (1091.0) | 5 | 11 | 0.727 (100%) | - |
| 5 | `lvbench_S8vPx-u9p_A_601` | `S8vPx-u9p_A` | [433.0,447.0] | 38 (248.0) | 4 (83.0) | 61 | 2 | 0.784 (95%) | ORD |
| 6 | `lvbench_S8vPx-u9p_A_603` | `S8vPx-u9p_A` | [541.0,552.0] | 9 (753.0) | 46 (1153.0) | 63 | 93 | 0.721 (47%) | - |
| 7 | `lvbench_S8vPx-u9p_A_604` | `S8vPx-u9p_A` | [674.0,689.0] | 22 (264.0) | 14 (279.0) | 20 | 87 | 0.807 (84%) | - |
| 8 | `lvbench_S8vPx-u9p_A_608` | `S8vPx-u9p_A` | [990.0,999.0] | 8 (311.0) | 27 (1736.0) | 8 | 34 | 0.779 (89%) | BA |
| 9 | `lvbench_S8vPx-u9p_A_614` | `S8vPx-u9p_A` | [2276.0,2290.0] | 7 (50.0) | 5 (1275.0) | 8 | 4 | 0.774 (80%) | - |
| 10 | `lvbench_S8vPx-u9p_A_617` | `S8vPx-u9p_A` | [3099.0,3110.0] | 3 (1149.0) | 3 (1769.0) | 3 | 2 | 0.826 (94%) | - |
| 11 | `lvbench_XNtNNplAwiI_786` | `XNtNNplAwiI` | [128.0,161.0] | 35 (3599.0) | 20 (3999.0) | 40 | 33 | 0.882 (97%) | - |
| 12 | `lvbench_XNtNNplAwiI_799` | `XNtNNplAwiI` | [1557.0,1578.0] | 14 (1037.0) | 23 (1037.0) | 64 | 106 | 0.727 (29%) | BA |
| 13 | `lvbench_XNtNNplAwiI_800` | `XNtNNplAwiI` | [1578.0,1592.0] | 48 (243.0) | 64 (973.0) | 42 | 102 | 0.809 (85%) | BA |
| 14 | `lvbench_XNtNNplAwiI_802` | `XNtNNplAwiI` | [1643.0,1672.0] | 18 (1123.0) | 11 (1123.0) | 38 | 75 | 0.832 (84%) | - |
| 15 | `lvbench__T2Avd3tFHc_2872` | `_T2Avd3tFHc` | [199.0,215.0] | 28 (1475.0) | 47 (1475.0) | 322 | 283 | 0.615 (81%) | BA |
| 16 | `lvbench__T2Avd3tFHc_2893` | `_T2Avd3tFHc` | [1328.0,1347.0] | 62 (238.0) | 7 (13.0) | 183 | 232 | 0.610 (46%) | BA |
| 17 | `lvbench__T2Avd3tFHc_2894` | `_T2Avd3tFHc` | [1380.0,1390.0] | 7 (1225.0) | 10 (485.0) | 4 | 13 | 0.680 (59%) | ORD |
| 18 | `lvbench_aJI8XTa_DII_1237` | `aJI8XTa_DII` | [1380.0,1395.0] | 6 (550.0) | 1 (0.0) | 5 | 2 | 0.886 (100%) | BA |
| 19 | `lvbench_aJI8XTa_DII_1243` | `aJI8XTa_DII` | [2310.0,2317.0] | 8 (2175.0) | 1 (0.0) | 28 | 8 | 0.726 (83%) | - |
| 20 | `lvbench_aJI8XTa_DII_1248` | `aJI8XTa_DII` | [2769.0,2779.0] | 2 (2064.0) | 4 (234.0) | 1 | 9 | 0.771 (90%) | BA |
| 21 | `lvbench_cWEnogdsW78_4058` | `cWEnogdsW78` | [16.0,63.0] | 11 (1182.0) | 2 (1787.0) | 15 | 5 | 0.829 (13%) | ORD |
| 22 | `lvbench_gXnhqF0TqqI_343` | `gXnhqF0TqqI` | [160.0,195.0] | 77 (1080.0) | 54 (630.0) | 130 | 30 | 0.834 (99%) | ORD |
| 23 | `lvbench_gXnhqF0TqqI_346` | `gXnhqF0TqqI` | [290.0,315.0] | 15 (135.0) | 5 (135.0) | 11 | 23 | 0.864 (98%) | ORD |
| 24 | `lvbench_gXnhqF0TqqI_354` | `gXnhqF0TqqI` | [989.0,1032.0] | 22 (1608.0) | 6 (1573.0) | 22 | 11 | 0.785 (77%) | ORD |
| 25 | `lvbench_ihfjEFGdZdc_1581` | `ihfjEFGdZdc` | [199.0,205.0] | 5 (665.0) | 1 (0.0) | 8 | 2 | 0.673 (80%) | - |
| 26 | `lvbench_ihfjEFGdZdc_1591` | `ihfjEFGdZdc` | [1295.0,1310.0] | 29 (1100.0) | 2 (10.0) | 16 | 25 | 0.802 (91%) | - |
| 27 | `lvbench_o-gLbgpzCc8_2395` | `o-gLbgpzCc8` | [170.0,170.0] | 3 (20.0) | 4 (1395.0) | 10 | 17 | 0.874 (99%) | ORD |
| 28 | `lvbench_o-gLbgpzCc8_2396` | `o-gLbgpzCc8` | [390.0,390.0] | 3 (130.0) | 21 (1215.0) | 131 | 139 | 0.844 (79%) | ORD |
| 29 | `lvbench_o-gLbgpzCc8_2401` | `o-gLbgpzCc8` | [480.0,495.0] | 72 (1890.0) | 48 (2140.0) | 267 | 76 | 0.885 (90%) | ORD |
| 30 | `lvbench_rp4NKWb7dXk_4118` | `rp4NKWb7dXk` | [440.0,445.0] | 9 (1240.0) | 19 (175.0) | 9 | 35 | 0.832 (63%) | - |
| 31 | `lvbench_rp4NKWb7dXk_4119` | `rp4NKWb7dXk` | [445.0,460.0] | 9 (230.0) | 12 (200.0) | 11 | 17 | 0.820 (47%) | ORD |
| 32 | `lvbench_rp4NKWb7dXk_4120` | `rp4NKWb7dXk` | [516.0,516.0] | 66 (426.0) | 53 (191.0) | 307 | 242 | 0.804 (56%) | ORD |
| 33 | `lvbench_rp4NKWb7dXk_4121` | `rp4NKWb7dXk` | [515.0,540.0] | 20 (755.0) | 12 (95.0) | 19 | 15 | 0.913 (87%) | BA,ID |
| 34 | `lvbench_rp4NKWb7dXk_4125` | `rp4NKWb7dXk` | [802.0,802.0] | 2 (873.0) | 20 (712.0) | 8 | 45 | 0.799 (89%) | ID |
| 35 | `lvbench_rp4NKWb7dXk_4126` | `rp4NKWb7dXk` | [818.0,818.0] | 4 (728.0) | 17 (473.0) | 36 | 182 | 0.796 (56%) | - |
| 36 | `lvbench_rp4NKWb7dXk_4130` | `rp4NKWb7dXk` | [1316.0,1316.0] | 57 (239.0) | 46 (661.0) | 197 | 184 | 0.695 (22%) | - |
| 37 | `lvbench_rp4NKWb7dXk_4133` | `rp4NKWb7dXk` | [1469.0,1469.0] | 62 (319.0) | 86 (1294.0) | 249 | 357 | 0.788 (74%) | - |
