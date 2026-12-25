# Stage 2 Dual-Stream Codec-Foveated LoRA VLM Summary

- dry_run_stub: `False`
- foveal_mode: `unified_kf`
- checkpoint_bytes: `79945317`

| Model | N | Acc | Zoom R@8 | Tokens | scout_vit ms | router ms | scout_llm ms | sparse_vit ms | llm ms | wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dual_stream_step0 | 62 | 0.500 | 0.020 | 1024.0 | 142.67 | 4.08 | 0.0 | 99.74 | 148.25 | 394.16 |
| dual_stream_trained | 62 | 0.516 | 0.137 | 1024.0 | 142.67 | 2.95 | 0.0 | 121.11 | 161.19 | 405.05 |
