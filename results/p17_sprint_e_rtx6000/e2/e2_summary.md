### Sprint E2 direct recognition (boundary / containment / exact / edit similarity)

| Arm | N | Bound acc | Contain acc | Uni exact | Edit sim | Empty | Hit max | Tok | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text_only | 230 | 0.004 | 0.004 | 0.000 | 0.127 | 0.000 | 0.074 | 0.000 | 294.567 |
| dense_full | 230 | 0.570 | 0.570 | 0.517 | 0.650 | 0.000 | 0.000 | 4096.000 | 762.519 |
| rect_dense_t4 | 230 | 0.557 | 0.557 | 0.513 | 0.647 | 0.000 | 0.000 | 1007.600 | 232.744 |
| uniform_valid_s0 | 230 | 0.391 | 0.391 | 0.361 | 0.539 | 0.004 | 0.000 | 1024.000 | 254.980 |
| uniform_valid_s1 | 230 | 0.387 | 0.387 | 0.330 | 0.529 | 0.000 | 0.000 | 1024.000 | 245.361 |
| uniform_valid_s2 | 230 | 0.426 | 0.435 | 0.383 | 0.548 | 0.000 | 0.004 | 1024.000 | 262.033 |
| regular_lattice_valid | 230 | 0.448 | 0.448 | 0.413 | 0.555 | 0.000 | 0.004 | 1024.000 | 254.397 |
| sobel_outlier_r025 | 230 | 0.491 | 0.496 | 0.422 | 0.588 | 0.000 | 0.000 | 1024.000 | 260.486 |
| sobel_b | 230 | 0.513 | 0.517 | 0.457 | 0.596 | 0.000 | 0.004 | 1024.000 | 261.960 |
| uniform_valid_avg | 230 | 0.401 | 0.404 | 0.358 | 0.539 | 0.001 | 0.001 | 1024.000 | 254.980 |

### Paired bootstrap per metric (by video_id)

| Metric | A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| boundary_correct | sobel_outlier_r025 | uniform_valid_avg | boundary_correct: sobel_outlier_r025 vs uniform_valid_avg | 0.491 | 0.401 | 0.090 | 0.032 | 0.149 | 163 | 230 |
| boundary_correct | sobel_outlier_r025 | rect_dense_t4 | boundary_correct: sobel_outlier_r025 vs rect_dense_t4 | 0.491 | 0.557 | -0.065 | -0.134 | 0.004 | 163 | 230 |
| boundary_correct | sobel_b | uniform_valid_avg | boundary_correct: sobel_b vs uniform_valid_avg | 0.513 | 0.401 | 0.112 | 0.058 | 0.167 | 163 | 230 |
| boundary_correct | sobel_b | rect_dense_t4 | boundary_correct: sobel_b vs rect_dense_t4 | 0.513 | 0.557 | -0.043 | -0.113 | 0.026 | 163 | 230 |
| boundary_correct | regular_lattice_valid | uniform_valid_avg | boundary_correct: regular_lattice_valid vs uniform_valid_avg | 0.448 | 0.401 | 0.046 | -0.001 | 0.094 | 163 | 230 |
| boundary_correct | regular_lattice_valid | rect_dense_t4 | boundary_correct: regular_lattice_valid vs rect_dense_t4 | 0.448 | 0.557 | -0.109 | -0.169 | -0.049 | 163 | 230 |
| - | sobel_outlier_r025 | uniform_valid_avg | correct: sobel_outlier_r025 vs uniform_valid_avg | 0.496 | 0.404 | 0.091 | 0.033 | 0.150 | 163 | 230 |
| - | sobel_outlier_r025 | rect_dense_t4 | correct: sobel_outlier_r025 vs rect_dense_t4 | 0.496 | 0.557 | -0.061 | -0.129 | 0.009 | 163 | 230 |
| - | sobel_b | uniform_valid_avg | correct: sobel_b vs uniform_valid_avg | 0.517 | 0.404 | 0.113 | 0.059 | 0.168 | 163 | 230 |
| - | sobel_b | rect_dense_t4 | correct: sobel_b vs rect_dense_t4 | 0.517 | 0.557 | -0.039 | -0.108 | 0.030 | 163 | 230 |
| - | regular_lattice_valid | uniform_valid_avg | correct: regular_lattice_valid vs uniform_valid_avg | 0.448 | 0.404 | 0.043 | -0.003 | 0.091 | 163 | 230 |
| - | regular_lattice_valid | rect_dense_t4 | correct: regular_lattice_valid vs rect_dense_t4 | 0.448 | 0.557 | -0.109 | -0.169 | -0.049 | 163 | 230 |
| unicode_exact | sobel_outlier_r025 | uniform_valid_avg | unicode_exact: sobel_outlier_r025 vs uniform_valid_avg | 0.422 | 0.358 | 0.064 | 0.008 | 0.121 | 163 | 230 |
| unicode_exact | sobel_outlier_r025 | rect_dense_t4 | unicode_exact: sobel_outlier_r025 vs rect_dense_t4 | 0.422 | 0.513 | -0.091 | -0.159 | -0.026 | 163 | 230 |
| unicode_exact | sobel_b | uniform_valid_avg | unicode_exact: sobel_b vs uniform_valid_avg | 0.457 | 0.358 | 0.099 | 0.045 | 0.153 | 163 | 230 |
| unicode_exact | sobel_b | rect_dense_t4 | unicode_exact: sobel_b vs rect_dense_t4 | 0.457 | 0.513 | -0.057 | -0.122 | 0.009 | 163 | 230 |
| unicode_exact | regular_lattice_valid | uniform_valid_avg | unicode_exact: regular_lattice_valid vs uniform_valid_avg | 0.413 | 0.358 | 0.055 | 0.007 | 0.103 | 163 | 230 |
| unicode_exact | regular_lattice_valid | rect_dense_t4 | unicode_exact: regular_lattice_valid vs rect_dense_t4 | 0.413 | 0.513 | -0.100 | -0.162 | -0.038 | 163 | 230 |
| char_edit_sim | sobel_outlier_r025 | uniform_valid_avg | char_edit_sim: sobel_outlier_r025 vs uniform_valid_avg | 0.588 | 0.539 | 0.049 | 0.006 | 0.094 | 163 | 230 |
| char_edit_sim | sobel_outlier_r025 | rect_dense_t4 | char_edit_sim: sobel_outlier_r025 vs rect_dense_t4 | 0.588 | 0.647 | -0.059 | -0.112 | -0.006 | 163 | 230 |
| char_edit_sim | sobel_b | uniform_valid_avg | char_edit_sim: sobel_b vs uniform_valid_avg | 0.596 | 0.539 | 0.058 | 0.017 | 0.098 | 163 | 230 |
| char_edit_sim | sobel_b | rect_dense_t4 | char_edit_sim: sobel_b vs rect_dense_t4 | 0.596 | 0.647 | -0.051 | -0.101 | -0.001 | 163 | 230 |
| char_edit_sim | regular_lattice_valid | uniform_valid_avg | char_edit_sim: regular_lattice_valid vs uniform_valid_avg | 0.555 | 0.539 | 0.016 | -0.021 | 0.054 | 163 | 230 |
| char_edit_sim | regular_lattice_valid | rect_dense_t4 | char_edit_sim: regular_lattice_valid vs rect_dense_t4 | 0.555 | 0.647 | -0.092 | -0.144 | -0.040 | 163 | 230 |
