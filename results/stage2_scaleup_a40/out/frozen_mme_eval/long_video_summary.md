# Phase 3 Long-Video Foveation Evaluation (qwen3vl, T=64, K=256)

- items: 200 / videos: 144; direct=False; wall_s=902.6

## Arms

| Arm | N | Tokens | correct | decode ms | frontend ms | llm ms | wall ms | attn ent | attn peak | uniq frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text_only | 200 | 0 | 0.220 | 0.0 | 0.0 | 40.9 | 40.9 | - | - | - |
| rect_dense_t4 | 200 | 1008 | 0.520 | 1258.3 | 73.8 | 151.7 | 227.0 | - | - | - |
| dense_t16 | 200 | 4096 | 0.540 | 1258.3 | 253.1 | 526.4 | 780.9 | - | - | - |
| sparse_sobel_b_t64 | 200 | 1024 | 0.495 | 1258.3 | 144.3 | 154.8 | 299.8 | - | - | 47.8 |
| scout_unified_kf | 200 | 1024 | 0.520 | 1258.3 | 253.3 | 153.3 | 406.8 | 0.895 | 27.87 | 8.0 |
| bitstream_unified_kf | 200 | 1024 | 0.500 | 561.9 | 283.6 | 153.3 | 437.7 | 0.908 | 17.31 | 8.0 |

## Paired video-clustered bootstrap (correct, A - B)

| A | B | Mean A | Mean B | Diff | CI95 | P(<=0) | V | Q |
|---|---|---:|---:|---:|---|---:|---:|---:|
| scout_unified_kf | text_only | 0.520 | 0.220 | +0.300 | [+0.222, +0.383] | 0.000 | 144 | 200 |
| scout_unified_kf | rect_dense_t4 | 0.520 | 0.520 | +0.000 | [-0.075, +0.074] | 0.534 | 144 | 200 |
| scout_unified_kf | dense_t16 | 0.520 | 0.540 | -0.020 | [-0.083, +0.045] | 0.742 | 144 | 200 |
| scout_unified_kf | sparse_sobel_b_t64 | 0.520 | 0.495 | +0.025 | [-0.045, +0.098] | 0.271 | 144 | 200 |
| bitstream_unified_kf | dense_t16 | 0.500 | 0.540 | -0.040 | [-0.113, +0.029] | 0.877 | 144 | 200 |
| bitstream_unified_kf | scout_unified_kf | 0.500 | 0.520 | -0.020 | [-0.078, +0.035] | 0.783 | 144 | 200 |
| bitstream_unified_kf | rect_dense_t4 | 0.500 | 0.520 | -0.020 | [-0.093, +0.057] | 0.724 | 144 | 200 |
| bitstream_unified_kf | text_only | 0.500 | 0.220 | +0.280 | [+0.205, +0.359] | 0.000 | 144 | 200 |
| dense_t16 | rect_dense_t4 | 0.540 | 0.520 | +0.020 | [-0.061, +0.101] | 0.331 | 144 | 200 |

## Per-task (correct)

| Task | N | text_only | rect_dense_t4 | dense_t16 | sparse_sobel_b_t64 | scout_unified_kf | bitstream_unified_kf |
|---|---:|---:|---:|---:|---:|---:|---:|
| change_detection | 40 | 0.275 | 0.500 | 0.600 | 0.550 | 0.525 | 0.475 |
| spatial_grounding | 40 | 0.200 | 0.625 | 0.725 | 0.650 | 0.750 | 0.775 |
| temporal_grounding | 41 | 0.146 | 0.390 | 0.415 | 0.463 | 0.415 | 0.439 |
| text_centric_qa | 40 | 0.250 | 0.650 | 0.650 | 0.500 | 0.700 | 0.525 |
| tracking | 39 | 0.231 | 0.436 | 0.308 | 0.308 | 0.205 | 0.282 |
