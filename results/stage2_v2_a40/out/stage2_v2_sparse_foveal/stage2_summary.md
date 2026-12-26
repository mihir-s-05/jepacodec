# Stage 2 Dual-Stream Codec-Foveated LoRA VLM Summary

- dry_run_stub: `False`
- foveal_mode: `sparse_foveal`
- query_embed_mode: `contextual`
- adaptive_ctx_budget: `True`
- router_phase3_lr_scale: `0.0`
- checkpoint_bytes: `79945573`
- router_warmup: epochs=`20` best_epoch=`15` best_eval_r8=`0.156`

| Model | N | Acc | Zoom R@8 | Tokens | scout_vit ms | q_enc ms | router ms | scout_llm ms | sparse_vit ms | llm ms | wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dual_stream_step0 | 174 | 0.569 | 0.037 | 1024.0 | 502.12 | 164.83 | 9.50 | 0.0 | 172.53 | 143.18 | 1015.33 |
| dual_stream_router_warmed | 174 | 0.575 | 0.156 | 1024.0 | 502.12 | 164.83 | 3.35 | 0.0 | 133.92 | 144.45 | 983.58 |
| dual_stream_trained | 174 | 0.580 | 0.156 | 1024.0 | 502.12 | 164.83 | 2.81 | 0.0 | 128.80 | 154.68 | 1003.26 |
| extra:mme_mcq (step0) | 200 | 0.385 | 0.032 | 1024.0 | 191.94 | 51.99 | 9.68 | 0.0 | 182.34 | 140.23 | 608.85 |
| extra:mme_mcq (router_warmed) | 200 | 0.445 | 0.184 | 1024.0 | 191.94 | 51.99 | 7.04 | 0.0 | 177.09 | 141.12 | 596.11 |
| extra:mme_mcq (trained) | 200 | 0.500 | 0.184 | 1024.0 | 191.94 | 51.99 | 4.32 | 0.0 | 149.12 | 151.60 | 581.03 |
