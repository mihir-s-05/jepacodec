# Stage 2 Dual-Stream Codec-Foveated LoRA VLM Summary

- dry_run_stub: `False`
- foveal_mode: `uniform_dense_ctrl`
- query_embed_mode: `contextual`
- adaptive_ctx_budget: `False`
- router_phase3_lr_scale: `0.0`
- checkpoint_bytes: `79945573`

| Model | N | Acc | Zoom R@8 | Tokens | scout_vit ms | q_enc ms | router ms | scout_llm ms | sparse_vit ms | llm ms | wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dual_stream_step0 | 174 | 0.598 | 0.000 | 1024.0 | 0.00 | 0.00 | 0.00 | 0.0 | 83.74 | 143.87 | 230.30 |
| dual_stream_trained | 174 | 0.632 | 0.000 | 1024.0 | 0.00 | 0.00 | 0.00 | 0.0 | 130.32 | 154.79 | 286.27 |
| extra:mme_mcq (step0) | 200 | 0.525 | 0.000 | 1024.0 | 0.00 | 0.00 | 0.00 | 0.0 | 84.34 | 140.81 | 226.16 |
| extra:mme_mcq (trained) | 200 | 0.540 | 0.000 | 1024.0 | 0.00 | 0.00 | 0.00 | 0.0 | 133.31 | 151.91 | 285.24 |
