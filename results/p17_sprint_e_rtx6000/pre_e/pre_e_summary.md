### Pre-Sprint-E lattice arms (+ archived Batch 1 controls) and retention

| Arm | N | Acc | Margin | Tok | Pad | cos | cos ctr | rel L2 | norm ratio | DeepStack cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_gather_regular_lattice_valid | 600 | 0.508 | 1.289 | 1024.000 | 0.000 | - | - | - | - | - |
| sparse_encode_regular_lattice_valid | 600 | 0.522 | 0.914 | 1024.000 | 0.000 | 0.662 | 0.519 | 0.968 | 1.099 | 0.690 |
| dense_gather_regular_lattice_valid_p1 | 600 | 0.512 | 1.255 | 1024.000 | 0.000 | - | - | - | - | - |
| sparse_encode_regular_lattice_valid_p1 | 600 | 0.508 | 0.921 | 1024.000 | 0.000 | 0.663 | 0.521 | 0.966 | 1.097 | 0.691 |
| dense_gather_sobel_outlier_r025 | 600 | 0.510 | 1.192 | 1024.000 | 0.000 | - | - | - | - | - |
| dense_gather_uniform_valid_avg | 600 | 0.518 | 1.176 | 1024.000 | 0.000 | - | - | - | - | - |
| dense_gather_uniform_valid_s0 | 600 | 0.517 | 1.270 | 1024.000 | 0.000 | - | - | - | - | - |
| dense_gather_uniform_valid_s1 | 600 | 0.517 | 1.043 | 1024.000 | 0.000 | - | - | - | - | - |
| dense_gather_uniform_valid_s2 | 600 | 0.522 | 1.214 | 1024.000 | 0.000 | - | - | - | - | - |
| sparse_encode_sobel_outlier_r025 | 600 | 0.528 | 0.971 | 1024.000 | 0.000 | 0.699 | 0.562 | 0.889 | 1.046 | 0.715 |
| sparse_encode_uniform_valid_avg | 600 | 0.473 | 0.554 | 1024.000 | 0.000 | 0.652 | 0.505 | 0.984 | 1.103 | 0.680 |
| sparse_encode_uniform_valid_s0 | 600 | 0.465 | 0.544 | 1024.000 | 0.000 | 0.650 | 0.503 | 0.989 | 1.107 | 0.680 |
| sparse_encode_uniform_valid_s1 | 600 | 0.473 | 0.511 | 1024.000 | 0.000 | 0.652 | 0.506 | 0.981 | 1.100 | 0.681 |
| sparse_encode_uniform_valid_s2 | 600 | 0.480 | 0.607 | 1024.000 | 0.000 | 0.653 | 0.506 | 0.983 | 1.102 | 0.681 |

### L(P) = Acc(sparse_encode, P) - Acc(dense_gather, P)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse_encode_regular_lattice_valid | dense_gather_regular_lattice_valid | L(regular_lattice_valid) | 0.522 | 0.508 | 0.013 | -0.018 | 0.044 | 424 | 600 |
| sparse_encode_regular_lattice_valid_p1 | dense_gather_regular_lattice_valid_p1 | L(regular_lattice_valid_p1) | 0.508 | 0.512 | -0.003 | -0.034 | 0.028 | 424 | 600 |
| sparse_encode_uniform_valid_avg | dense_gather_uniform_valid_avg | L(uniform_valid_avg) | 0.473 | 0.518 | -0.046 | -0.069 | -0.022 | 424 | 600 |
| sparse_encode_sobel_outlier_r025 | dense_gather_sobel_outlier_r025 | L(sobel_outlier_r025) | 0.528 | 0.510 | 0.018 | -0.008 | 0.046 | 424 | 600 |

### Interactions vs archived Batch 1 (needs --prior-batch1-records)

| Name | Policy | Base | DiD acc | CI lo | CI hi | DiD margin | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I_MAD | sobel_outlier_r025 | uniform_valid_avg | 0.064 | 0.036 | 0.093 | 0.400 | 424 | 600 |
| I_lattice | regular_lattice_valid | uniform_valid_avg | 0.059 | 0.028 | 0.090 | 0.247 | 424 | 600 |
| I_MAD_minus_I_lattice | sobel_outlier_r025 | regular_lattice_valid | 0.005 | -0.028 | 0.038 | 0.154 | 424 | 600 |
| I_lattice_p1 | regular_lattice_valid_p1 | uniform_valid_avg | 0.042 | 0.011 | 0.074 | 0.287 | 424 | 600 |

### Partial-mask Stage 4 native-video integrity (keep mask vs explicit gather, n=32, 0 errors)

| Mask | N | Max |dfeat| | Max |dlogit| | Agree | Mean tok | Empty groups |
|---|---:|---:|---:|---:|---:|---:|
| irregular | 32 | 0.000 | 0.000 | 1.000 | 628.750 | 0 |
| empty_mid_group | 32 | 0.000 | 0.000 | 1.000 | 542.750 | 1 |
| empty_last_group | 32 | 0.000 | 0.000 | 1.000 | 505.125 | 1 |
