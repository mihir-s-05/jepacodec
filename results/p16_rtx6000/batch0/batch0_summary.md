Answer distribution of the balanced subset: {'A': 16, 'B': 16, 'C': 16, 'D': 16}

### Part A: MCQ scoring protocols

| Arm | Protocol | N | Acc | Frac acc | Prob mass | Ties | Margin | Gen agree | Gen acc | Gen parsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text_only | legacy_split_space | 64 | 0.312 | 0.305 | 0.000 | 2 | -0.953 | - | - | - |
| text_only | answer_colon_space | 64 | 0.344 | 0.352 | 0.999 | 4 | -1.373 | 0.750 | 0.297 | 1.000 |
| text_only | no_prefix | 64 | 0.297 | 0.297 | 0.996 | 0 | -2.420 | - | - | - |
| temporal_stride_p0 | legacy_split_space | 64 | 0.625 | 0.617 | 0.000 | 1 | 1.826 | - | - | - |
| temporal_stride_p0 | answer_colon_space | 64 | 0.594 | 0.602 | 1.000 | 3 | 2.170 | 0.859 | 0.578 | 1.000 |
| temporal_stride_p0 | no_prefix | 64 | 0.578 | 0.570 | 1.000 | 2 | 2.824 | - | - | - |
| uniform_valid | legacy_split_space | 64 | 0.688 | 0.688 | 0.000 | 0 | 1.351 | - | - | - |
| uniform_valid | answer_colon_space | 64 | 0.594 | 0.586 | 1.000 | 1 | 1.494 | 0.891 | 0.562 | 1.000 |
| uniform_valid | no_prefix | 64 | 0.562 | 0.570 | 0.997 | 1 | 2.297 | - | - | - |
| sobel_b | legacy_split_space | 64 | 0.641 | 0.641 | 0.000 | 0 | 1.749 | - | - | - |
| sobel_b | answer_colon_space | 64 | 0.625 | 0.625 | 0.999 | 2 | 1.986 | 0.922 | 0.609 | 1.000 |
| sobel_b | no_prefix | 64 | 0.609 | 0.609 | 0.999 | 1 | 2.992 | - | - | - |

### Top-1 agreement between protocols

| Arm | A | B | N | Pred agreement |
|---|---:|---:|---:|---:|
| text_only | legacy_split_space | answer_colon_space | 64 | 0.641 |
| text_only | legacy_split_space | no_prefix | 64 | 0.781 |
| text_only | answer_colon_space | no_prefix | 64 | 0.750 |
| temporal_stride_p0 | legacy_split_space | answer_colon_space | 64 | 0.891 |
| temporal_stride_p0 | legacy_split_space | no_prefix | 64 | 0.844 |
| temporal_stride_p0 | answer_colon_space | no_prefix | 64 | 0.859 |
| uniform_valid | legacy_split_space | answer_colon_space | 64 | 0.891 |
| uniform_valid | legacy_split_space | no_prefix | 64 | 0.875 |
| uniform_valid | answer_colon_space | no_prefix | 64 | 0.891 |
| sobel_b | legacy_split_space | answer_colon_space | 64 | 0.906 |
| sobel_b | legacy_split_space | no_prefix | 64 | 0.953 |
| sobel_b | answer_colon_space | no_prefix | 64 | 0.922 |

### Part B: 4-stage native-video parity (n=64, 2 with a disagreement)

| Stage pair | N | Top-1 agree | Max |dlogit| | Mean |dlogit| | Max |dlogit| ctr | Mean |dlogit| ctr |
|---|---:|---:|---:|---:|---:|---:|
| stage2_hf_features_scaffold__vs__stage1_hf_native | 64 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| stage3_custom_native_dense__vs__stage1_hf_native | 64 | 0.984 | 0.762 | 0.106 | 0.500 | 0.083 |
| stage3_custom_native_dense__vs__stage2_hf_features_scaffold | 64 | 0.984 | 0.762 | 0.106 | 0.500 | 0.083 |
| stage4_fullkeep_sparse__vs__stage1_hf_native | 64 | 0.969 | 0.649 | 0.097 | 0.500 | 0.080 |
| stage4_fullkeep_sparse__vs__stage3_custom_native_dense | 64 | 0.984 | 0.488 | 0.090 | 0.313 | 0.072 |

### Paired bootstrap (resampled by video_id)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text_only@answer_colon_space | text_only@legacy_split_space | protocol answer_colon_space vs legacy_split_space | 0.344 | 0.312 | 0.031 | -0.077 | 0.141 | 56 | 64 |
| text_only@answer_colon_space | text_only@no_prefix | protocol answer_colon_space vs no_prefix | 0.344 | 0.297 | 0.047 | -0.048 | 0.143 | 56 | 64 |
| temporal_stride_p0@answer_colon_space | temporal_stride_p0@legacy_split_space | protocol answer_colon_space vs legacy_split_space | 0.594 | 0.625 | -0.031 | -0.097 | 0.017 | 56 | 64 |
| temporal_stride_p0@answer_colon_space | temporal_stride_p0@no_prefix | protocol answer_colon_space vs no_prefix | 0.594 | 0.578 | 0.016 | -0.049 | 0.081 | 56 | 64 |
| uniform_valid@answer_colon_space | uniform_valid@legacy_split_space | protocol answer_colon_space vs legacy_split_space | 0.594 | 0.688 | -0.094 | -0.169 | -0.030 | 56 | 64 |
| uniform_valid@answer_colon_space | uniform_valid@no_prefix | protocol answer_colon_space vs no_prefix | 0.594 | 0.562 | 0.031 | -0.045 | 0.109 | 56 | 64 |
| sobel_b@answer_colon_space | sobel_b@legacy_split_space | protocol answer_colon_space vs legacy_split_space | 0.625 | 0.641 | -0.016 | -0.083 | 0.048 | 56 | 64 |
| sobel_b@answer_colon_space | sobel_b@no_prefix | protocol answer_colon_space vs no_prefix | 0.625 | 0.609 | 0.016 | -0.048 | 0.081 | 56 | 64 |
