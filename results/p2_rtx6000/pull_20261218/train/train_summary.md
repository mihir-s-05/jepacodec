# Phase 2 codec training summary

- cache: `/home/ubuntu/data/p2_feature_cache` (398 train / 80 val clips); geometry {'D_p': 384, 'D_vis': 2560, 'H_m': 16, 'K_total': 256, 'R': 64, 'S': 4, 'T': 16, 'W_m': 16, 'grid_h': 8, 'grid_w': 8, 'native_size': 512, 'patch_size': 16}
- device: cuda; stub: False; wall time 1622.9 s

## Model comparison (val, best checkpoint)

| Model | Kind | Mode | Params | Steps | Best step | Loss first->last | Unobs NMSE | Unobs cos | Prev-unchanged NMSE | Prev-moved/changed NMSE | Never-obs NMSE | Post-cut NMSE | Observed NMSE | Overall NMSE | Final/DS NMSE (unobs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p | p | raw | 2,796,544 | 400 | 400 | 4.551->1.773 | 2.0599 | 0.4758 | 2.0255 | 2.0959 | 2.1124 | 2.1124 | 2.0498 | 2.0552 | 1.5403 / 2.2331 |
| c | c | raw | 2,796,544 | 0 | 0 | -->- | 1.6089 | 0.5798 | 1.2029 | 2.1143 | 2.1858 | 2.1858 | 1.0952 | 1.3685 | 1.5563 / 1.6264 |
| w | w | raw | 2,796,544 | 0 | 0 | -->- | 1.5861 | 0.6054 | 1.2495 | 1.9773 | 2.0791 | 2.0791 | 1.0952 | 1.3564 | 1.2782 / 1.6887 |
| m | m | raw | 8,158,080 | 1400 | 1400 | 3.527->1.478 | 1.7759 | 0.5482 | 1.7506 | 1.7948 | 1.8184 | 1.8184 | 0.8897 | 1.3613 | 1.4269 / 1.8922 |
| r_raw | r | raw | 8,220,071 | 1400 | 1400 | 1.644->1.397 | 1.1771 | 0.6633 | 0.9642 | 1.4853 | 1.4572 | 1.4572 | 0.8942 | 1.0448 | 1.1473 / 1.1871 |
| r_innov | r | innovation | 8,220,071 | 1400 | 1400 | 1.808->1.477 | 1.1796 | 0.6618 | 0.9669 | 1.4905 | 1.4579 | 1.4579 | 0.8947 | 1.0463 | 1.1480 / 1.1901 |

NMSE = mean ((pred - teacher) / stream RMS scale)^2 (lower is better); cos = cosine similarity.

## Gate A: anti-collapse memory interventions (val)

### `r_raw`

| Intervention | Unobs NMSE | d% | Prev-unchanged NMSE | d% | Prev-moved/changed NMSE | d% | Post-cut NMSE | Observed NMSE |
|---|---|---|---|---|---|---|---|---|
| normal | 1.1771 | +0.0% | 0.9642 | +0.0% | 1.4853 | +0.0% | 1.4572 | 0.8942 |
| zero_history | 1.4986 | +27.3% | 1.5006 | +55.6% | 1.5307 | +3.1% | 1.4776 | 0.8951 |
| disable_hidden | 1.2080 | +2.6% | 1.0117 | +4.9% | 1.4771 | -0.6% | 1.4741 | 0.8950 |
| disable_cache | 1.4599 | +24.0% | 1.4406 | +49.4% | 1.5358 | +3.4% | 1.4602 | 0.8945 |
| disable_alignment | 1.1327 | -3.8% | 0.9451 | -2.0% | 1.3611 | -8.4% | 1.4020 | 0.8939 |
| swap_history | 1.5006 | +27.5% | 1.5034 | +55.9% | 1.5322 | +3.2% | 1.4783 | 0.8956 |
| shuffle_history | 1.3642 | +15.9% | 1.2777 | +32.5% | 1.5183 | +2.2% | 1.4627 | 0.8948 |
| oracle_prev_streams | 0.8908 | -24.3% | 0.5602 | -41.9% | 1.4045 | -5.4% | 1.3070 | 0.8942 |

**Gate A verdict (r_raw): GO**

| Check | Value | Target | Result |
|---|---|---|---|
| prev_obs_unchanged_reduction_vs_m | +44.9% | >= +15% | PASS |
| prev_obs_unchanged_reduction_vs_w | +22.8% | >= +10% | PASS |
| overall_valid_unobserved_reduction_vs_m | +33.7% | >= +8% | PASS |
| prev_obs_moved_or_changed_degradation_vs_m | -17.2% | <= +5% | PASS |
| zero_history_increase_prev_obs_unchanged | +55.6% | >= +8% | PASS |

### `r_innov`

| Intervention | Unobs NMSE | d% | Prev-unchanged NMSE | d% | Prev-moved/changed NMSE | d% | Post-cut NMSE | Observed NMSE |
|---|---|---|---|---|---|---|---|---|
| normal | 1.1796 | +0.0% | 0.9669 | +0.0% | 1.4905 | +0.0% | 1.4579 | 0.8947 |
| zero_history | 1.4921 | +26.5% | 1.4959 | +54.7% | 1.5236 | +2.2% | 1.4677 | 0.8956 |
| disable_hidden | 1.2106 | +2.6% | 1.0169 | +5.2% | 1.4831 | -0.5% | 1.4694 | 0.8956 |
| disable_cache | 1.4645 | +24.2% | 1.4488 | +49.8% | 1.5379 | +3.2% | 1.4587 | 0.8954 |
| disable_alignment | 1.1348 | -3.8% | 0.9486 | -1.9% | 1.3653 | -8.4% | 1.4002 | 0.8944 |
| swap_history | 1.4948 | +26.7% | 1.4994 | +55.1% | 1.5259 | +2.4% | 1.4689 | 0.8963 |
| shuffle_history | 1.3651 | +15.7% | 1.2798 | +32.4% | 1.5239 | +2.2% | 1.4588 | 0.8954 |
| oracle_prev_streams | 0.8960 | -24.0% | 0.5699 | -41.1% | 1.4037 | -5.8% | 1.3064 | 0.8947 |

**Gate A verdict (r_innov): GO**

| Check | Value | Target | Result |
|---|---|---|---|
| prev_obs_unchanged_reduction_vs_m | +44.8% | >= +15% | PASS |
| prev_obs_unchanged_reduction_vs_w | +22.6% | >= +10% | PASS |
| overall_valid_unobserved_reduction_vs_m | +33.6% | >= +8% | PASS |
| prev_obs_moved_or_changed_degradation_vs_m | -17.0% | <= +5% | PASS |
| zero_history_increase_prev_obs_unchanged | +54.7% | >= +8% | PASS |

## Gate B (feature-level proxy of the downstream Stage 1A / 1B gates)

| Model | Observed-slot repair vs raw sparse | Canvas NMSE vs W | Verdict |
|---|---|---|---|
| r_raw | +18.3% | +23.0% | GO |
| r_innov | +18.3% | +22.9% | GO |

## Synthetic memory benchmark (real_encoders, 12 clips, T=16)

| Model | Prev-unchanged cos | Prev-moved cos | Prev-changed cos | Post-cut cos | Never-obs cos | Gap-8 cos | Stale persistence |
|---|---|---|---|---|---|---|---|
| p | 0.3684 | 0.3761 | 0.3863 | 0.3592 | 0.3792 | 0.3054 | 0.4080 |
| c | 0.6113 | 0.4250 | 0.2367 | 0.4667 | 0.4797 | 0.7049 | 0.8109 |
| w | 0.6249 | 0.4629 | 0.4506 | 0.4596 | 0.4850 | 0.6796 | 0.5995 |
| m | 0.4373 | 0.4403 | 0.4379 | 0.4280 | 0.4544 | 0.3512 | 0.4117 |
| r_raw | 0.6382 | 0.4997 | 0.5155 | 0.5124 | 0.5315 | 0.7043 | 0.5684 |
| r_innov | 0.6357 | 0.5009 | 0.5103 | 0.5057 | 0.5304 | 0.7008 | 0.5609 |
| baseline_last_obs_copy | 0.9676 | 0.5747 | 0.2510 | 0.5478 | 0.5604 | 0.7928 | 1.0000 |
| baseline_global_shift_copy | 0.9516 | 0.5665 | 0.2510 | 0.5478 | 0.0054 | 0.7928 | 1.0000 |

## Gate D: codec latency + per-video state memory

Targets: median codec_ms <= 10 ms per 16-frame clip (CUDA only), state <= 10 MiB per active video (BF16 storage).

| Model | Device | Median ms | p95 ms | State MiB (bf16) | State MiB (fp32) | Params | Latency | State |
|---|---|---|---|---|---|---|---|---|
| p | cuda | 0.44 | 0.46 | 0.000 | 0.000 | 2,796,544 | PASS | PASS |
| c | cuda | 31.83 | 32.16 | 5.189 | 5.377 | 2,796,544 | FAIL | PASS |
| w | cuda | 36.54 | 41.75 | 5.189 | 5.377 | 2,796,544 | FAIL | PASS |
| m | cuda | 2.79 | 2.84 | 0.000 | 0.000 | 8,158,080 | PASS | PASS |
| r_raw | cuda | 69.72 | 78.73 | 5.314 | 5.501 | 8,220,071 | FAIL | PASS |
| r_innov | cuda | 69.52 | 85.86 | 5.314 | 5.501 | 8,220,071 | FAIL | PASS |

**Gate D verdict: NO-GO**

## GO / NO-GO

- Gate A (r_raw): **GO**
- Gate A (r_innov): **GO**
- Gate B proxy (r_raw): **GO**
- Gate B proxy (r_innov): **GO**
- Gate D: **NO-GO**
