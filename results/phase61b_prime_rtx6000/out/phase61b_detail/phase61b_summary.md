# Phase 6.1B: Pairwise Reference-vs-Distractor & 5-Way Visual-Detail Probe

- Manifest: `/workspace/data/lvbench/manifest_lvbench_dev.jsonl` | Pairs: `/workspace/jepacodec/results/phase61a_local_cpu/phase61b_pairs.json` (123 items, 13 videos)
- Encoders: base=`google/siglip-base-patch16-224`, strong=`google/siglip2-so400m-patch14-384`
- Decode: `frames_per_window=4`, `decode_max_side=1280`
- Patch alignment check: `patch_alignment_cos=0.618`, `n_patches=729`, `fallback_used=False`
- OCR: enabled=`True`, `ocr_has_text_frac=0.780`, `ocr_found_gt_cue_count=23`
- Context source: `saved_embeddings` | Wall time: `945.49s`

## Subset: `All_123` (N=123, `question_only`)

| Representation | pair_acc | Δ vs global | 5-way Top-1 | mean margin | vids +/- | corr / brok |
|---|---:|---:|---:|---:|---|---|
| global_b16 | 0.390 | +0.081 | 0.252 | -0.0063 | +6/-2 | 19 / 9 |
| global_so400m | 0.309 | +0.000 | 0.179 | -0.0110 | +0/-0 | 0 / 0 |
| crops_2x2_so400m | 0.341 | +0.033 | 0.220 | -0.0097 | +5/-5 | 12 / 8 |
| global_plus_crops_2x2 | 0.309 | +0.000 | 0.187 | -0.0104 | +2/-2 | 2 / 2 |
| crops_3x3_so400m | 0.350 | +0.041 | 0.195 | -0.0073 | +6/-3 | 14 / 9 |
| global_plus_crops_3x3 | 0.301 | -0.008 | 0.179 | -0.0092 | +3/-5 | 5 / 6 |
| patch_map_so400m | 0.439 | +0.130 | 0.203 | -0.0028 | +8/-3 | 25 / 9 |
| global_plus_patch_map | 0.350 | +0.041 | 0.187 | -0.0069 | +4/-1 | 7 / 2 |
| temporal_ctx_so400m | 0.285 | -0.024 | 0.154 | -0.0098 | +0/-2 | 0 / 3 |
| temporal_ctx_reversed | 0.301 | -0.008 | 0.163 | -0.0078 | +2/-2 | 5 / 6 |
| ocr_only | 0.504 | +0.195 | 0.065 | +0.0181 | +9/-3 | 4 / 33 |
| global_plus_ocr | 0.325 | +0.016 | 0.203 | -0.0083 | +3/-2 | 4 / 2 |
| crops_plus_ocr | 0.325 | +0.016 | 0.203 | -0.0064 | +4/-3 | 8 / 6 |

## Subset: `recoverable_37` (N=37, `question_only`)

| Representation | pair_acc | Δ vs global | 5-way Top-1 | mean margin | vids +/- | corr / brok |
|---|---:|---:|---:|---:|---|---|
| global_b16 | 0.297 | +0.135 | 0.108 | -0.0144 | +3/-1 | 8 / 3 |
| global_so400m | 0.162 | +0.000 | 0.054 | -0.0200 | +0/-0 | 0 / 0 |
| crops_2x2_so400m | 0.189 | +0.027 | 0.108 | -0.0181 | +3/-2 | 3 / 2 |
| global_plus_crops_2x2 | 0.135 | -0.027 | 0.054 | -0.0191 | +0/-1 | 0 / 1 |
| crops_3x3_so400m | 0.189 | +0.027 | 0.108 | -0.0141 | +2/-1 | 2 / 1 |
| global_plus_crops_3x3 | 0.162 | +0.000 | 0.081 | -0.0171 | +1/-1 | 1 / 1 |
| patch_map_so400m | 0.324 | +0.162 | 0.108 | -0.0055 | +5/-2 | 8 / 2 |
| global_plus_patch_map | 0.162 | +0.000 | 0.027 | -0.0128 | +1/-1 | 1 / 1 |
| temporal_ctx_so400m | 0.135 | -0.027 | 0.054 | -0.0156 | +0/-1 | 0 / 1 |
| temporal_ctx_reversed | 0.108 | -0.054 | 0.054 | -0.0136 | +0/-2 | 0 / 2 |
| ocr_only | 0.568 | +0.405 | 0.108 | +0.0526 | +11/-0 | 3 / 4 |
| global_plus_ocr | 0.243 | +0.081 | 0.162 | -0.0121 | +3/-0 | 3 / 0 |
| crops_plus_ocr | 0.243 | +0.081 | 0.162 | -0.0092 | +3/-0 | 3 / 0 |

## Subset: `SO400M_misses` (N=94, `question_only`)

| Representation | pair_acc | Δ vs global | 5-way Top-1 | mean margin | vids +/- | corr / brok |
|---|---:|---:|---:|---:|---|---|
| global_b16 | 0.298 | +0.117 | 0.149 | -0.0134 | +7/-1 | 16 / 5 |
| global_so400m | 0.181 | +0.000 | 0.043 | -0.0189 | +0/-0 | 0 / 0 |
| crops_2x2_so400m | 0.234 | +0.053 | 0.117 | -0.0156 | +5/-3 | 10 / 5 |
| global_plus_crops_2x2 | 0.170 | -0.011 | 0.053 | -0.0173 | +1/-2 | 1 / 2 |
| crops_3x3_so400m | 0.266 | +0.085 | 0.096 | -0.0122 | +8/-2 | 13 / 5 |
| global_plus_crops_3x3 | 0.202 | +0.021 | 0.074 | -0.0156 | +3/-2 | 5 / 3 |
| patch_map_so400m | 0.394 | +0.213 | 0.117 | -0.0059 | +8/-1 | 23 / 3 |
| global_plus_patch_map | 0.234 | +0.053 | 0.074 | -0.0124 | +4/-1 | 6 / 1 |
| temporal_ctx_so400m | 0.160 | -0.021 | 0.032 | -0.0160 | +0/-1 | 0 / 2 |
| temporal_ctx_reversed | 0.191 | +0.011 | 0.043 | -0.0133 | +3/-2 | 4 / 3 |
| ocr_only | 0.489 | +0.309 | 0.053 | +0.0141 | +11/-1 | 4 / 16 |
| global_plus_ocr | 0.213 | +0.032 | 0.074 | -0.0168 | +3/-1 | 4 / 1 |
| crops_plus_ocr | 0.234 | +0.053 | 0.106 | -0.0135 | +5/-1 | 8 / 3 |

## Subset: `SO400M_hits` (N=29, `question_only`)

| Representation | pair_acc | Δ vs global | 5-way Top-1 | mean margin | vids +/- | corr / brok |
|---|---:|---:|---:|---:|---|---|
| global_b16 | 0.690 | -0.034 | 0.586 | +0.0169 | +2/-3 | 3 / 4 |
| global_so400m | 0.724 | +0.000 | 0.621 | +0.0145 | +0/-0 | 0 / 0 |
| crops_2x2_so400m | 0.690 | -0.034 | 0.552 | +0.0095 | +1/-2 | 2 / 3 |
| global_plus_crops_2x2 | 0.759 | +0.034 | 0.621 | +0.0120 | +1/-0 | 1 / 0 |
| crops_3x3_so400m | 0.621 | -0.103 | 0.517 | +0.0088 | +1/-4 | 1 / 4 |
| global_plus_crops_3x3 | 0.621 | -0.103 | 0.517 | +0.0117 | +0/-3 | 0 / 3 |
| patch_map_so400m | 0.586 | -0.138 | 0.483 | +0.0073 | +2/-5 | 2 / 6 |
| global_plus_patch_map | 0.724 | +0.000 | 0.552 | +0.0109 | +1/-1 | 1 / 1 |
| temporal_ctx_so400m | 0.690 | -0.034 | 0.552 | +0.0100 | +0/-1 | 0 / 1 |
| temporal_ctx_reversed | 0.655 | -0.069 | 0.552 | +0.0102 | +1/-2 | 1 / 3 |
| ocr_only | 0.552 | -0.172 | 0.103 | +0.0312 | +3/-7 | 0 / 17 |
| global_plus_ocr | 0.690 | -0.034 | 0.621 | +0.0192 | +0/-1 | 0 / 1 |
| crops_plus_ocr | 0.621 | -0.103 | 0.517 | +0.0163 | +0/-3 | 0 / 3 |

## Subset: `has_ocr_cue` (N=34, `question_only`)

| Representation | pair_acc | Δ vs global | 5-way Top-1 | mean margin | vids +/- | corr / brok |
|---|---:|---:|---:|---:|---|---|
| global_b16 | 0.500 | +0.000 | 0.353 | +0.0009 | +2/-2 | 4 / 4 |
| global_so400m | 0.500 | +0.000 | 0.294 | -0.0025 | +0/-0 | 0 / 0 |
| crops_2x2_so400m | 0.471 | -0.029 | 0.235 | -0.0020 | +2/-4 | 3 / 4 |
| global_plus_crops_2x2 | 0.500 | +0.000 | 0.265 | -0.0023 | +0/-0 | 0 / 0 |
| crops_3x3_so400m | 0.471 | -0.029 | 0.324 | -0.0010 | +2/-2 | 3 / 4 |
| global_plus_crops_3x3 | 0.441 | -0.059 | 0.294 | -0.0017 | +1/-2 | 1 / 3 |
| patch_map_so400m | 0.500 | +0.000 | 0.206 | -0.0008 | +4/-3 | 5 / 5 |
| global_plus_patch_map | 0.471 | -0.029 | 0.235 | -0.0017 | +0/-1 | 0 / 1 |
| temporal_ctx_so400m | 0.500 | +0.000 | 0.294 | -0.0031 | +0/-0 | 0 / 0 |
| temporal_ctx_reversed | 0.471 | -0.029 | 0.294 | -0.0028 | +1/-1 | 1 / 2 |
| ocr_only | 0.515 | +0.015 | 0.235 | +0.0656 | +4/-4 | 4 / 12 |
| global_plus_ocr | 0.559 | +0.059 | 0.382 | +0.0073 | +3/-2 | 4 / 2 |
| crops_plus_ocr | 0.529 | +0.029 | 0.382 | +0.0081 | +3/-2 | 4 / 3 |

## Subset: `no_ocr_cue` (N=89, `question_only`)

| Representation | pair_acc | Δ vs global | 5-way Top-1 | mean margin | vids +/- | corr / brok |
|---|---:|---:|---:|---:|---|---|
| global_b16 | 0.348 | +0.112 | 0.213 | -0.0090 | +5/-0 | 15 / 5 |
| global_so400m | 0.236 | +0.000 | 0.135 | -0.0143 | +0/-0 | 0 / 0 |
| crops_2x2_so400m | 0.292 | +0.056 | 0.213 | -0.0126 | +4/-2 | 9 / 4 |
| global_plus_crops_2x2 | 0.236 | +0.000 | 0.157 | -0.0134 | +2/-2 | 2 / 2 |
| crops_3x3_so400m | 0.303 | +0.067 | 0.146 | -0.0097 | +5/-2 | 11 / 5 |
| global_plus_crops_3x3 | 0.247 | +0.011 | 0.135 | -0.0120 | +3/-3 | 4 / 3 |
| patch_map_so400m | 0.416 | +0.180 | 0.202 | -0.0035 | +7/-1 | 20 / 4 |
| global_plus_patch_map | 0.303 | +0.067 | 0.169 | -0.0089 | +4/-0 | 7 / 1 |
| temporal_ctx_so400m | 0.202 | -0.034 | 0.101 | -0.0124 | +0/-2 | 0 / 3 |
| temporal_ctx_reversed | 0.236 | +0.000 | 0.112 | -0.0097 | +2/-2 | 4 / 4 |
| ocr_only | 0.500 | +0.264 | 0.000 | +0.0000 | +9/-1 | 0 / 21 |
| global_plus_ocr | 0.236 | +0.000 | 0.135 | -0.0143 | +0/-0 | 0 / 0 |
| crops_plus_ocr | 0.247 | +0.011 | 0.135 | -0.0120 | +3/-3 | 4 / 3 |

## Subset: `has_before_after` (N=21, `question_only`)

| Representation | pair_acc | Δ vs global | 5-way Top-1 | mean margin | vids +/- | corr / brok |
|---|---:|---:|---:|---:|---|---|
| global_b16 | 0.286 | +0.095 | 0.238 | -0.0232 | +2/-0 | 4 / 2 |
| global_so400m | 0.190 | +0.000 | 0.048 | -0.0237 | +0/-0 | 0 / 0 |
| crops_2x2_so400m | 0.286 | +0.095 | 0.143 | -0.0213 | +2/-0 | 3 / 1 |
| global_plus_crops_2x2 | 0.238 | +0.048 | 0.048 | -0.0225 | +1/-0 | 1 / 0 |
| crops_3x3_so400m | 0.429 | +0.238 | 0.238 | -0.0143 | +3/-0 | 5 / 0 |
| global_plus_crops_3x3 | 0.238 | +0.048 | 0.143 | -0.0190 | +1/-0 | 1 / 0 |
| patch_map_so400m | 0.381 | +0.190 | 0.190 | -0.0098 | +4/-0 | 5 / 1 |
| global_plus_patch_map | 0.238 | +0.048 | 0.095 | -0.0167 | +1/-0 | 1 / 0 |
| temporal_ctx_so400m | 0.190 | +0.000 | 0.048 | -0.0186 | +0/-0 | 0 / 0 |
| temporal_ctx_reversed | 0.238 | +0.048 | 0.048 | -0.0171 | +2/-1 | 2 / 1 |
| ocr_only | 0.548 | +0.357 | 0.095 | +0.0588 | +10/-0 | 2 / 4 |
| global_plus_ocr | 0.286 | +0.095 | 0.190 | -0.0148 | +2/-0 | 2 / 0 |
| crops_plus_ocr | 0.333 | +0.143 | 0.238 | -0.0102 | +3/-0 | 3 / 0 |

## `question_plus_choices` Headline (`All_123` vs `recoverable_37`)

| Representation | All pair_acc (Δ) | All 5-way | rec37 pair_acc (Δ) | rec37 5-way | rec37 corr/brok |
|---|---|---|---|---|---|
| global_b16 | 0.455 (+0.065) | 0.309 | 0.432 (+0.108) | 0.189 | 8 / 4 |
| global_so400m | 0.390 (+0.000) | 0.276 | 0.324 (+0.000) | 0.243 | 0 / 0 |
| crops_2x2_so400m | 0.447 (+0.057) | 0.309 | 0.378 (+0.054) | 0.243 | 4 / 2 |
| global_plus_crops_2x2 | 0.415 (+0.024) | 0.268 | 0.297 (-0.027) | 0.189 | 1 / 2 |
| crops_3x3_so400m | 0.415 (+0.024) | 0.260 | 0.324 (+0.000) | 0.189 | 3 / 3 |
| global_plus_crops_3x3 | 0.398 (+0.008) | 0.268 | 0.351 (+0.027) | 0.270 | 2 / 1 |
| patch_map_so400m | 0.480 (+0.089) | 0.260 | 0.351 (+0.027) | 0.216 | 7 / 6 |
| global_plus_patch_map | 0.398 (+0.008) | 0.260 | 0.297 (-0.027) | 0.189 | 1 / 2 |
| temporal_ctx_so400m | 0.374 (-0.016) | 0.236 | 0.297 (-0.027) | 0.135 | 1 / 2 |
| temporal_ctx_reversed | 0.415 (+0.024) | 0.228 | 0.297 (-0.027) | 0.189 | 1 / 2 |
| ocr_only | 0.533 (+0.142) | 0.130 | 0.554 (+0.230) | 0.135 | 2 / 8 |
| global_plus_ocr | 0.415 (+0.024) | 0.317 | 0.378 (+0.054) | 0.351 | 2 / 0 |
| crops_plus_ocr | 0.423 (+0.033) | 0.285 | 0.378 (+0.054) | 0.297 | 3 / 1 |
