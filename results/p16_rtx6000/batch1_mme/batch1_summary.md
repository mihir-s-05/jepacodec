### Batch 1 arms (+ multi-seed uniform averages) and representation retention

| Arm | N | Acc | Margin | Pad | cos | cos ctr | rel L2 | norm ratio | DeepStack cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_gather_uniform_s0 | 600 | 0.505 | 1.349 | 0.497 | - | - | - | - | - |
| sparse_encode_uniform_s0 | 600 | 0.402 | -0.035 | 0.497 | 0.568 | 0.428 | 1.253 | 1.352 | 0.668 |
| dense_gather_uniform_s1 | 600 | 0.490 | 1.096 | 0.494 | - | - | - | - | - |
| sparse_encode_uniform_s1 | 600 | 0.452 | 0.045 | 0.494 | 0.570 | 0.429 | 1.245 | 1.345 | 0.670 |
| dense_gather_uniform_s2 | 600 | 0.510 | 1.159 | 0.492 | - | - | - | - | - |
| sparse_encode_uniform_s2 | 600 | 0.412 | -0.141 | 0.492 | 0.570 | 0.430 | 1.251 | 1.352 | 0.669 |
| dense_gather_uniform_valid_s0 | 600 | 0.517 | 1.270 | 0.000 | - | - | - | - | - |
| sparse_encode_uniform_valid_s0 | 600 | 0.465 | 0.544 | 0.000 | 0.650 | 0.503 | 0.989 | 1.107 | 0.680 |
| dense_gather_uniform_valid_s1 | 600 | 0.517 | 1.043 | 0.000 | - | - | - | - | - |
| sparse_encode_uniform_valid_s1 | 600 | 0.473 | 0.511 | 0.000 | 0.652 | 0.506 | 0.981 | 1.100 | 0.681 |
| dense_gather_uniform_valid_s2 | 600 | 0.522 | 1.214 | 0.000 | - | - | - | - | - |
| sparse_encode_uniform_valid_s2 | 600 | 0.480 | 0.607 | 0.000 | 0.653 | 0.506 | 0.983 | 1.102 | 0.681 |
| dense_gather_sobel_outlier_r025_all | 600 | 0.503 | 1.141 | 0.190 | - | - | - | - | - |
| sparse_encode_sobel_outlier_r025_all | 600 | 0.512 | 1.009 | 0.190 | 0.697 | 0.574 | 0.919 | 1.106 | 0.738 |
| dense_gather_sobel_outlier_r025 | 600 | 0.510 | 1.192 | 0.000 | - | - | - | - | - |
| sparse_encode_sobel_outlier_r025 | 600 | 0.528 | 0.971 | 0.000 | 0.699 | 0.562 | 0.889 | 1.046 | 0.715 |
| dense_gather_sobel_b | 600 | 0.503 | 1.257 | 0.000 | - | - | - | - | - |
| sparse_encode_sobel_b | 600 | 0.512 | 1.027 | 0.000 | 0.723 | 0.595 | 0.838 | 1.021 | 0.741 |
| dense_gather_uniform_all_avg | 600 | 0.502 | 1.201 | 0.494 | - | - | - | - | - |
| dense_gather_uniform_valid_avg | 600 | 0.518 | 1.176 | 0.000 | - | - | - | - | - |
| sparse_encode_uniform_all_avg | 600 | 0.422 | -0.044 | 0.494 | 0.569 | 0.429 | 1.249 | 1.350 | 0.668 |
| sparse_encode_uniform_valid_avg | 600 | 0.473 | 0.554 | 0.000 | 0.652 | 0.505 | 0.984 | 1.103 | 0.680 |

### L(P) = Acc(sparse_encode, P) - Acc(dense_gather, P)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse_encode_uniform_s0 | dense_gather_uniform_s0 | L(uniform_s0) | 0.402 | 0.505 | -0.103 | -0.142 | -0.067 | 424 | 600 |
| sparse_encode_uniform_s1 | dense_gather_uniform_s1 | L(uniform_s1) | 0.452 | 0.490 | -0.038 | -0.077 | -0.002 | 424 | 600 |
| sparse_encode_uniform_s2 | dense_gather_uniform_s2 | L(uniform_s2) | 0.412 | 0.510 | -0.098 | -0.136 | -0.063 | 424 | 600 |
| sparse_encode_uniform_valid_s0 | dense_gather_uniform_valid_s0 | L(uniform_valid_s0) | 0.465 | 0.517 | -0.052 | -0.087 | -0.019 | 424 | 600 |
| sparse_encode_uniform_valid_s1 | dense_gather_uniform_valid_s1 | L(uniform_valid_s1) | 0.473 | 0.517 | -0.043 | -0.077 | -0.008 | 424 | 600 |
| sparse_encode_uniform_valid_s2 | dense_gather_uniform_valid_s2 | L(uniform_valid_s2) | 0.480 | 0.522 | -0.042 | -0.076 | -0.010 | 424 | 600 |
| sparse_encode_sobel_outlier_r025_all | dense_gather_sobel_outlier_r025_all | L(sobel_outlier_r025_all) | 0.512 | 0.503 | 0.008 | -0.022 | 0.039 | 424 | 600 |
| sparse_encode_sobel_outlier_r025 | dense_gather_sobel_outlier_r025 | L(sobel_outlier_r025) | 0.528 | 0.510 | 0.018 | -0.008 | 0.045 | 424 | 600 |
| sparse_encode_sobel_b | dense_gather_sobel_b | L(sobel_b) | 0.512 | 0.503 | 0.008 | -0.019 | 0.037 | 424 | 600 |
| sparse_encode_uniform_all_avg | dense_gather_uniform_all_avg | L(uniform_all_avg) | 0.422 | 0.502 | -0.080 | -0.106 | -0.056 | 424 | 600 |
| sparse_encode_uniform_valid_avg | dense_gather_uniform_valid_avg | L(uniform_valid_avg) | 0.473 | 0.518 | -0.046 | -0.070 | -0.022 | 424 | 600 |

### Interactions I = L(P) - L(base)

| Name | Policy | Base | DiD acc | CI lo | CI hi | DiD margin | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I_original | sobel_outlier_r025_all | uniform_all_avg | 0.088 | 0.052 | 0.126 | 1.113 | 424 | 600 |
| I_valid | sobel_outlier_r025 | uniform_valid_avg | 0.064 | 0.035 | 0.093 | 0.400 | 424 | 600 |
| I_sobel_b | sobel_b | uniform_valid_avg | 0.054 | 0.023 | 0.088 | 0.391 | 424 | 600 |

### Per-task interactions

| Dataset | Task | Name | Policy | Base | DiD acc | CI lo | CI hi | DiD margin | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mme_videoocr | change_detection | I_original | sobel_outlier_r025_all | uniform_all_avg | 0.070 | -0.026 | 0.167 | 0.969 | 83 | 100 |
| mme_videoocr | change_detection | I_valid | sobel_outlier_r025 | uniform_valid_avg | 0.077 | 0.000 | 0.163 | 0.224 | 83 | 100 |
| mme_videoocr | change_detection | I_sobel_b | sobel_b | uniform_valid_avg | 0.067 | -0.024 | 0.156 | 0.280 | 83 | 100 |
| mme_videoocr | spatial_grounding | I_original | sobel_outlier_r025_all | uniform_all_avg | 0.050 | -0.029 | 0.131 | 1.366 | 80 | 100 |
| mme_videoocr | spatial_grounding | I_valid | sobel_outlier_r025 | uniform_valid_avg | 0.107 | 0.035 | 0.178 | 0.721 | 80 | 100 |
| mme_videoocr | spatial_grounding | I_sobel_b | sobel_b | uniform_valid_avg | 0.117 | 0.053 | 0.182 | 0.810 | 80 | 100 |
| mme_videoocr | temporal_grounding | I_original | sobel_outlier_r025_all | uniform_all_avg | -0.003 | -0.103 | 0.087 | 0.206 | 73 | 100 |
| mme_videoocr | temporal_grounding | I_valid | sobel_outlier_r025 | uniform_valid_avg | 0.013 | -0.049 | 0.078 | -0.009 | 73 | 100 |
| mme_videoocr | temporal_grounding | I_sobel_b | sobel_b | uniform_valid_avg | -0.017 | -0.097 | 0.064 | -0.051 | 73 | 100 |
| mme_videoocr | text_centric_qa | I_original | sobel_outlier_r025_all | uniform_all_avg | 0.158 | 0.095 | 0.223 | 1.999 | 159 | 200 |
| mme_videoocr | text_centric_qa | I_valid | sobel_outlier_r025 | uniform_valid_avg | 0.050 | -0.003 | 0.104 | 0.618 | 159 | 200 |
| mme_videoocr | text_centric_qa | I_sobel_b | sobel_b | uniform_valid_avg | 0.060 | 0.008 | 0.117 | 0.579 | 159 | 200 |
| mme_videoocr | tracking | I_original | sobel_outlier_r025_all | uniform_all_avg | 0.097 | 0.003 | 0.191 | 0.137 | 75 | 100 |
| mme_videoocr | tracking | I_valid | sobel_outlier_r025 | uniform_valid_avg | 0.087 | 0.021 | 0.153 | 0.230 | 75 | 100 |
| mme_videoocr | tracking | I_sobel_b | sobel_b | uniform_valid_avg | 0.037 | -0.046 | 0.122 | 0.148 | 75 | 100 |

### Padding eligibility vs adaptive-mask effects

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_gather_uniform_valid_avg | dense_gather_uniform_all_avg | padding eligibility (gather) | 0.518 | 0.502 | 0.017 | -0.006 | 0.041 | 424 | 600 |
| sparse_encode_uniform_valid_avg | sparse_encode_uniform_all_avg | padding eligibility (sparse) | 0.473 | 0.422 | 0.051 | 0.028 | 0.074 | 424 | 600 |
| dense_gather_sobel_outlier_r025 | dense_gather_sobel_outlier_r025_all | valid-region MAD (gather) | 0.510 | 0.503 | 0.007 | -0.017 | 0.032 | 424 | 600 |
| sparse_encode_sobel_outlier_r025 | sparse_encode_sobel_outlier_r025_all | valid-region MAD (sparse) | 0.528 | 0.512 | 0.017 | -0.015 | 0.049 | 424 | 600 |
| dense_gather_sobel_b | dense_gather_sobel_outlier_r025 | Sobel-B vs MAD (gather) | 0.503 | 0.510 | -0.007 | -0.029 | 0.015 | 424 | 600 |
| sparse_encode_sobel_b | sparse_encode_sobel_outlier_r025 | Sobel-B vs MAD (sparse) | 0.512 | 0.528 | -0.017 | -0.043 | 0.010 | 424 | 600 |
