# Phase 6.1A: Local $0 Occurrence-Graph & Controlled Reranking Probe

- Manifest: `results/phase5a_prime_rtx6000/data/lvbench/manifest_lvbench_dev.jsonl` (190 items, 13 videos)
- Embeddings: `results/phase6_diag_prime_rtx6000/out/phase6_diag/embeddings`
- `strict_short_no_ts`: `123` | `recoverable_37`: `37` | `existing_hit_30`: `30`
- Window: `20.0s`, `min_sep=20.0s`, `distant_gap=60.0s`, `graph_topk=4`, `top_k_pool=20`
- Exported pairs for 6.1B: `123` | Wall time: `65.91s`

## 1. Corrected Depth & Within-Video Shuffled Expectation (`strict_short_no_ts`, `frame_5s`)

| Ranking | N | H@1 (shuf / Δ) | H@3 (shuf / Δ) | H@5 (shuf / Δ) | H@10 (shuf / Δ) | H@20 (shuf / Δ) |
|---|---:|---|---|---|---|---|
| B16_q | 123 | 0.220 (0.023 / +0.196) | 0.382 (0.053 / +0.329) | 0.455 (0.080 / +0.375) | 0.569 (0.136 / +0.433) | 0.667 (0.238 / +0.429) |
| SO400M_q | 123 | 0.236 (0.019 / +0.217) | 0.382 (0.046 / +0.337) | 0.472 (0.072 / +0.400) | 0.528 (0.135 / +0.393) | 0.683 (0.254 / +0.429) |
| B16_qc | 123 | 0.244 (0.020 / +0.224) | 0.382 (0.045 / +0.337) | 0.496 (0.080 / +0.416) | 0.585 (0.137 / +0.448) | 0.675 (0.245 / +0.430) |
| SO400M_qc | 123 | 0.260 (0.016 / +0.245) | 0.463 (0.047 / +0.417) | 0.537 (0.072 / +0.465) | 0.593 (0.126 / +0.467) | 0.699 (0.248 / +0.451) |
| Fusion_q | 123 | 0.260 (0.021 / +0.239) | 0.431 (0.050 / +0.381) | 0.480 (0.081 / +0.398) | 0.610 (0.135 / +0.475) | 0.715 (0.242 / +0.474) |
| Fusion_qc_mixed | 123 | 0.276 (0.017 / +0.259) | 0.472 (0.044 / +0.427) | 0.537 (0.076 / +0.461) | 0.626 (0.137 / +0.489) | 0.764 (0.253 / +0.511) |
| Fusion_qc_both | 123 | 0.317 (0.020 / +0.297) | 0.480 (0.048 / +0.431) | 0.537 (0.080 / +0.456) | 0.659 (0.139 / +0.519) | 0.756 (0.244 / +0.512) |

### Tolerance Comparison at Top-1 / Top-5 (`strict_short_no_ts`, including `exact_frame_inside` point vs interval)

| Ranking | `frame_5s` H@1 / H@5 | `strict_overlap` H@1 / H@5 | `exact_inside` (ALL) H@1 | `exact_inside` (point) H@1 | `exact_inside` (interval) H@1 |
|---|---|---|---|---|---|
| B16_q | 0.220 / 0.455 | 0.203 / 0.439 | 0.146 (n=123) | 0.000 (n=20) | 0.175 (n=103) |
| SO400M_q | 0.236 / 0.472 | 0.236 / 0.472 | 0.179 (n=123) | 0.000 (n=20) | 0.214 (n=103) |
| B16_qc | 0.244 / 0.496 | 0.220 / 0.480 | 0.187 (n=123) | 0.000 (n=20) | 0.223 (n=103) |
| SO400M_qc | 0.260 / 0.537 | 0.252 / 0.537 | 0.187 (n=123) | 0.000 (n=20) | 0.223 (n=103) |
| Fusion_q | 0.260 / 0.480 | 0.252 / 0.463 | 0.203 (n=123) | 0.000 (n=20) | 0.243 (n=103) |
| Fusion_qc_mixed | 0.276 / 0.537 | 0.260 / 0.520 | 0.211 (n=123) | 0.000 (n=20) | 0.252 (n=103) |
| Fusion_qc_both | 0.317 / 0.537 | 0.301 / 0.528 | 0.252 (n=123) | 0.000 (n=20) | 0.301 (n=103) |

### Equal-Width 20s-Window Visual-Twin Percentile

| Encoder | Subset | N | med ref_vs_top1_sim | med pct vs ALL dist 20s | frac >= 95% | med pct vs peer dist Top-1 |
|---|---|---:|---:|---:|---:|---:|
| base | strict_short_no_ts | 123 | 0.832 | 67.6% | 0.325 | 80.0% |
| base | recoverable_37 | 37 | 0.788 | 55.4% | 0.135 | 62.5% |
| strong | strict_short_no_ts | 123 | 0.882 | 86.4% | 0.350 | 87.5% |
| strong | recoverable_37 | 37 | 0.852 | 76.6% | 0.162 | 80.0% |

## 2. Soft Occurrence Graph Storage Accounting (Median per Video)

| Encoder | Compact (MiB/hr) | Full+pkt (MiB/hr) | Graph packed (KiB/hr) | Graph aligned (KiB/hr) | Mutual frac | med Top-1 twin cos | med D_ctx |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 1.07 | 2.12 | 17.59 | 19.70 | 0.388 | 0.883 | 0.286 |
| strong | 1.60 | 2.64 | 17.59 | 19.70 | 0.385 | 0.914 | 0.243 |

## 3. Controlled Rerankers — Pool: `SO400M_q` (`ANY_GO=False`)

| Reranker | H@1 (n) | H@3 | H@5 | gained | lost | net | ret% | rec/37 | vids +/- | LOVO min..max (+folds) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| baseline | 0.236 (29) | 0.382 | 0.472 | 0 | 0 | +0 | 1.00 | 3 | +0/-0 | +0..+0 (0/13) |
| ctx_dir_rerank | 0.236 (29) | 0.390 | 0.480 | 0 | 0 | +0 | 1.00 | 3 | +0/-0 | +0..+0 (0/13) |
| ctx_dir_REVERSED | 0.236 (29) | 0.382 | 0.472 | 0 | 0 | +0 | 1.00 | 3 | +0/-0 | +0..+0 (0/13) |
| ctx_dir_SHUFFLED | 0.236 (29) | 0.382 | 0.472 | 0 | 0 | +0 | 1.00 | 3 | +0/-0 | +0..+0 (0/13) |
| ordinal_rerank | 0.252 (31) | 0.382 | 0.472 | 2 | 0 | +2 | 1.00 | 4 | +2/-0 | +1..+2 (13/13) |
| ordinal_REVERSED | 0.228 (28) | 0.382 | 0.472 | 0 | 1 | -1 | 0.97 | 3 | +0/-1 | -1..+0 (0/13) |
| ordinal_SHUFFLED | 0.244 (30) | 0.382 | 0.472 | 1 | 0 | +1 | 1.00 | 4 | +1/-0 | +0..+1 (12/13) |
| ctx_distinct_rerank | 0.236 (29) | 0.390 | 0.463 | 3 | 3 | +0 | 0.90 | 1 | +2/-2 | -1..+1 (2/13) |
| ctx_distinct_SHUFFLED | 0.228 (28) | 0.382 | 0.447 | 1 | 2 | -1 | 0.93 | 2 | +1/-2 | -2..+0 (0/13) |
| combined_gated_rerank | 0.236 (29) | 0.398 | 0.472 | 3 | 3 | +0 | 0.90 | 1 | +2/-2 | -1..+1 (2/13) |
| combined_SHUFFLED_REVERSED | 0.220 (27) | 0.382 | 0.447 | 1 | 3 | -2 | 0.90 | 2 | +1/-3 | -3..-1 (0/13) |

### Astra §8A GO/NO-GO (`SO400M_q`)

- `ctx_dir_rerank`: GO=`False` | net=`+0` | LOVO_min=`+0` | vids_imp=`0` | controls=`{'ctx_dir_REVERSED': 0, 'ctx_dir_SHUFFLED': 0}`
- `ordinal_rerank`: GO=`False` | net=`+2` | LOVO_min=`+1` | vids_imp=`2` | controls=`{'ordinal_REVERSED': -1, 'ordinal_SHUFFLED': 1}`
- `ctx_distinct_rerank`: GO=`False` | net=`+0` | LOVO_min=`-1` | vids_imp=`2` | controls=`{'ctx_distinct_SHUFFLED': -1}`
- `combined_gated_rerank`: GO=`False` | net=`+0` | LOVO_min=`-1` | vids_imp=`2` | controls=`{'combined_SHUFFLED_REVERSED': -2}`

## 3. Controlled Rerankers — Pool: `Fusion_qc_mixed` (`ANY_GO=False`)

| Reranker | H@1 (n) | H@3 | H@5 | gained | lost | net | ret% | rec/37 | vids +/- | LOVO min..max (+folds) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| baseline | 0.276 (34) | 0.472 | 0.537 | 0 | 0 | +0 | 1.00 | 4 | +0/-0 | +0..+0 (0/13) |
| ctx_dir_rerank | 0.276 (34) | 0.463 | 0.528 | 0 | 0 | +0 | 1.00 | 4 | +0/-0 | +0..+0 (0/13) |
| ctx_dir_REVERSED | 0.276 (34) | 0.463 | 0.537 | 0 | 0 | +0 | 1.00 | 4 | +0/-0 | +0..+0 (0/13) |
| ctx_dir_SHUFFLED | 0.276 (34) | 0.472 | 0.537 | 0 | 0 | +0 | 1.00 | 4 | +0/-0 | +0..+0 (0/13) |
| ordinal_rerank | 0.276 (34) | 0.472 | 0.537 | 0 | 0 | +0 | 1.00 | 4 | +0/-0 | +0..+0 (0/13) |
| ordinal_REVERSED | 0.276 (34) | 0.472 | 0.537 | 0 | 0 | +0 | 1.00 | 4 | +0/-0 | +0..+0 (0/13) |
| ordinal_SHUFFLED | 0.276 (34) | 0.463 | 0.537 | 0 | 0 | +0 | 1.00 | 4 | +0/-0 | +0..+0 (0/13) |
| ctx_distinct_rerank | 0.276 (34) | 0.455 | 0.545 | 2 | 2 | +0 | 0.94 | 4 | +2/-2 | -1..+1 (2/13) |
| ctx_distinct_SHUFFLED | 0.260 (32) | 0.447 | 0.545 | 1 | 3 | -2 | 0.91 | 3 | +1/-3 | -3..-1 (0/13) |
| combined_gated_rerank | 0.276 (34) | 0.447 | 0.537 | 2 | 2 | +0 | 0.94 | 4 | +2/-2 | -1..+1 (2/13) |
| combined_SHUFFLED_REVERSED | 0.260 (32) | 0.439 | 0.545 | 1 | 3 | -2 | 0.91 | 3 | +1/-3 | -3..-1 (0/13) |

### Astra §8A GO/NO-GO (`Fusion_qc_mixed`)

- `ctx_dir_rerank`: GO=`False` | net=`+0` | LOVO_min=`+0` | vids_imp=`0` | controls=`{'ctx_dir_REVERSED': 0, 'ctx_dir_SHUFFLED': 0}`
- `ordinal_rerank`: GO=`False` | net=`+0` | LOVO_min=`+0` | vids_imp=`0` | controls=`{'ordinal_REVERSED': 0, 'ordinal_SHUFFLED': 0}`
- `ctx_distinct_rerank`: GO=`False` | net=`+0` | LOVO_min=`-1` | vids_imp=`2` | controls=`{'ctx_distinct_SHUFFLED': -2}`
- `combined_gated_rerank`: GO=`False` | net=`+0` | LOVO_min=`-1` | vids_imp=`2` | controls=`{'combined_SHUFFLED_REVERSED': -2}`
