### Spatial coherence vs centre prior at 256 regions

| Arm | T | Keep | N | Acc | Margin | Tok | Pad | Nbrs | Centre frac | Components |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform_valid_s0@T32 | 32 | 0.125 | 200 | 0.355 | -0.806 | 1024.000 | 0.000 | 0.738 | 0.378 | 5.092 |
| sobel_b@T32 | 32 | 0.125 | 200 | 0.355 | -0.724 | 1024.000 | 0.000 | 1.935 | 0.449 | 1.885 |
| sobel_b_blocks@T32 | 32 | 0.125 | 200 | 0.330 | -0.785 | 1024.000 | 0.000 | 2.556 | 0.404 | 1.172 |
| uniform_valid_avg@T32 | 32 | 0.125 | 200 | 0.355 | -0.806 | 1024.000 | 0.000 | 0.738 | 0.378 | 5.092 |
| uniform_valid_s0@T64 | 64 | 0.062 | 200 | 0.335 | -0.817 | 1024.000 | 0.000 | 0.318 | 0.380 | 3.364 |
| sobel_b@T64 | 64 | 0.062 | 200 | 0.365 | -0.755 | 1024.000 | 0.000 | 1.456 | 0.450 | 1.700 |
| sobel_b_blocks@T64 | 64 | 0.062 | 200 | 0.355 | -0.789 | 1024.000 | 0.000 | 2.343 | 0.405 | 1.115 |
| uniform_valid_avg@T64 | 64 | 0.062 | 200 | 0.335 | -0.817 | 1024.000 | 0.000 | 0.318 | 0.380 | 3.364 |

### Paired bootstrap (resampled by video_id)

| A | B | Question | Acc A | Acc B | Diff | CI lo | CI hi | Videos | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sobel_b_blocks@T32 | sobel_b@T32 | T=32: content-driven coherence | 0.330 | 0.355 | -0.025 | -0.070 | 0.020 | 200 | 200 |
| sobel_b_blocks@T64 | sobel_b@T64 | T=64: content-driven coherence | 0.355 | 0.365 | -0.010 | -0.055 | 0.035 | 200 | 200 |
