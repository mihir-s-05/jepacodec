### Batch 4 gpu_resident (warmup=3, iters=15, device=cuda)

| Arm | Tok | decode med | decode p95 | transfer med | transfer p95 | sensor med | sensor p95 | peripheral med | peripheral p95 | router med | router p95 | select_pack med | select_pack p95 | vision med | vision p95 | llm med | llm p95 | total med | total p95 | peak_vram MB med | peak_vram MB p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regular_lattice_valid | 1024.000 | 0.000 | 0.000 | 0.013 | 0.017 | 0.000 | 0.000 | 0.000 | 0.000 | 0.801 | 0.888 | 0.174 | 0.204 | 55.912 | 59.371 | 55.706 | 59.538 | 113.919 | 121.928 | 9054.866 | 9060.652 |
| sobel_b | 1024.000 | 0.000 | 0.000 | 0.012 | 0.015 | 5.684 | 5.883 | 0.000 | 0.000 | 1.326 | 1.442 | 0.140 | 0.162 | 51.090 | 55.427 | 53.188 | 57.290 | 113.305 | 121.991 | 9290.827 | 9290.827 |

### Batch 4 host_resident (warmup=3, iters=15, device=cuda)

| Arm | Tok | decode med | decode p95 | transfer med | transfer p95 | sensor med | sensor p95 | peripheral med | peripheral p95 | router med | router p95 | select_pack med | select_pack p95 | vision med | vision p95 | llm med | llm p95 | total med | total p95 | peak_vram MB med | peak_vram MB p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regular_lattice_valid | 1024.000 | 0.000 | 0.000 | 5.232 | 5.671 | 0.000 | 0.000 | 0.000 | 0.000 | 0.859 | 0.936 | 0.210 | 0.253 | 54.296 | 56.417 | 53.481 | 54.745 | 117.615 | 121.298 | 9057.717 | 9062.593 |
| sobel_b | 1024.000 | 0.000 | 0.000 | 5.266 | 5.652 | 5.698 | 5.789 | 0.000 | 0.000 | 1.291 | 1.393 | 0.132 | 0.163 | 49.121 | 54.844 | 55.572 | 58.596 | 122.445 | 131.031 | 9290.827 | 9290.827 |

### Batch 4 file_to_answer (warmup=3, iters=15, device=cuda)

| Arm | Tok | decode med | decode p95 | transfer med | transfer p95 | sensor med | sensor p95 | peripheral med | peripheral p95 | router med | router p95 | select_pack med | select_pack p95 | vision med | vision p95 | llm med | llm p95 | total med | total p95 | peak_vram MB med | peak_vram MB p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regular_lattice_valid | 1024.000 | 946.695 | 1578.319 | 5.479 | 6.243 | 0.000 | 0.000 | 0.000 | 0.000 | 0.922 | 1.178 | 0.211 | 0.251 | 57.266 | 60.166 | 56.515 | 58.687 | 1134.499 | 1771.916 | 9057.717 | 9062.593 |
| sobel_b | 1024.000 | 998.216 | 1431.871 | 5.396 | 5.991 | 5.728 | 5.915 | 0.000 | 0.000 | 1.317 | 1.534 | 0.137 | 0.151 | 52.691 | 62.594 | 57.845 | 59.000 | 1194.166 | 1645.710 | 9290.827 | 9290.827 |
