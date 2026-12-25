# Stage 2 Dual-Stream Codec-Foveated LoRA VLM Summary

- dry_run_stub: `False`
- foveal_mode: `sparse_foveal`
- checkpoint_bytes: `79945317`
- router_warmup: epochs=`20` best_epoch=`19` best_eval_r8=`0.106`

| Model | N | Acc | Zoom R@8 | Tokens | scout_vit ms | router ms | scout_llm ms | sparse_vit ms | llm ms | wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dual_stream_step0 | 174 | 0.575 | 0.038 | 1024.0 | 402.59 | 10.84 | 0.0 | 184.43 | 148.98 | 722.10 |
| dual_stream_router_warmed | 174 | 0.569 | 0.106 | 1024.0 | 402.59 | 10.17 | 0.0 | 144.27 | 148.43 | 694.75 |
| dual_stream_trained | 174 | 0.609 | 0.080 | 1024.0 | 402.59 | 3.33 | 0.0 | 112.74 | 159.49 | 676.97 |
| extra:mme_mcq (step0) | 200 | 0.370 | 0.031 | 1024.0 | 150.74 | 10.26 | 0.0 | 160.88 | 145.84 | 483.29 |
| extra:mme_mcq (router_warmed) | 200 | 0.435 | 0.166 | 1024.0 | 150.74 | 10.32 | 0.0 | 174.29 | 146.14 | 493.04 |
| extra:mme_mcq (trained) | 200 | 0.390 | 0.129 | 1024.0 | 150.74 | 8.77 | 0.0 | 100.76 | 155.15 | 414.82 |
