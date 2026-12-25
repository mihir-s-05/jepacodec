# Stage 2 Dual-Stream Codec-Foveated LoRA VLM Summary

- dry_run_stub: `False`
- foveal_mode: `sparse_foveal`
- checkpoint_bytes: `79945317`

| Model | N | Acc | Zoom R@8 | Tokens | scout_vit ms | router ms | scout_llm ms | sparse_vit ms | llm ms | wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dual_stream_step0 | 62 | 0.468 | 0.020 | 1024.0 | 142.67 | 3.25 | 0.0 | 282.08 | 147.40 | 557.37 |
| dual_stream_trained | 62 | 0.581 | 0.141 | 1024.0 | 142.67 | 3.57 | 0.0 | 279.90 | 161.38 | 568.85 |
