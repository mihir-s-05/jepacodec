# Phase 0 Benchmark & RTX PRO 6000 GPU Results (2026-12-18)

## Hardware & Environment

`	ext
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB / 96 GB VRAM), driver 580.196.07
- Host: Nebius Compute eu-south1 (gpu-rtx6000-a, 1gpu-24vcpu-218gb, 128 GiB SSD), ~.38/hr spot (~.45 spent total; ~.55 remaining)
- Software: Python 3.12.3, PyTorch 2.11.0+cu128 (bf16), transformers 5.27.1
- Local & GPU pytest: 75 passed, 0 failed
`

## 1. CPU Stub Phase 0 Pilot (Final Verified Run, --strict, Foveal ViT Enabled)

`	ext
====================================================================================================
PHASE 0 PILOT - analytical FLOP & LLM visual-token parity
====================================================================================================
### Phase 0 budget: `onevision_dinov3`

Peripheral: DINOv3 ViT-S/16 @256 | Foveal: OneVision-Encoder-L/16 @512 | LLM: Qwen2-7B (OneVision-7B LLM)  
4 FPS, 8-frame chunks, R=64, K=108 regions/chunk, per-frame varlen foveal attention, 60s prefill window

| Component | GFLOPs/frame | GFLOPs/s | % of A-strided vision | Detail |
|---|---:|---:|---:|---|
| Sobel tripwire | 0.030 | 0.119 | 0.0% | motion-compensated Y-Sobel @ 512px |
| Peripheral encoder | 12.49 | 49.97 | 8.0% | DINOv3 ViT-S/16 @256, 261 tok/frame |
| JEPA predictor | 1.26 | 5.02 | 0.8% | 4 factorised blocks, 8x64 tokens, D=384 |
| Cosine memory (E-lite) | 0.150 | 0.598 | 0.1% | bank 4096 x 256 |
| Titans memory (E) | 0.141 | 0.562 | 0.1% | MLP 256-512-256 + online update |
| Peripheral subtotal (E stack) | 13.92 | 55.68 | 8.9% | gate: < 20% of A-strided vision |
| Packed foveal ViT | 139 | 555 | 89.0% | OneVision-Encoder-L/16 @512, K=108/chunk, per-frame varlen attention |
| A-strided vision (reference) | 156 | 624 | 100.0% | 0.844 full frames/s at token parity |

**Overhead gate:** peripheral = 8.9% of A-strided vision (< 20%) -> **PASS**  
**Foveal attention:** per-frame varlen 36.69 vs cross-frame 294 GFLOPs/chunk (0.125x)

| Arm | Vision GFLOPs/s | LLM tok/s | LLM prefill GFLOPs/s | Total GFLOPs/s | Rel. cost | K headroom (varlen / cross-frame) |
|---|---:|---:|---:|---:|---:|---|
| A-dense | 2,957 | 1,024 | 25,939 | 28,896 | 7.236 | - |
| A-strided-hi-res | 624 | 216 | 3,370 | 3,994 | 1.000 | 1.00x / 1.00x |
| A-strided-hi-fps | 555 | 216 | 3,370 | 3,925 | 0.983 | 1.11x / 0.93x |
| B | 555 | 216 | 3,370 | 3,925 | 0.983 | 1.11x / 0.93x |
| D | 610 | 216 | 3,370 | 3,980 | 0.997 | 1.02x / 0.85x |
| E-lite | 611 | 216 | 3,370 | 3,981 | 0.997 | 1.02x / 0.85x |
| E | 611 | 216 | 3,370 | 3,981 | 0.997 | 1.02x / 0.85x |

Reference check: ViT-L/14@448 = 722.8 GFLOPs/frame, ViT-S/14@224 = 12.20 GFLOPs/frame, 7B prefill (60s @ 256 tok/s) = 4,117 GFLOPs/s

Generated 12 clips (3/slice x 4 slices, 32 frames @ 128px) in 0.18s
Device: cpu (fp32) | peripheral=stub foveal=stub | K=108/chunk of 8 frames (2s) | layout=per-frame varlen

  arm A-strided-hi-res  done in   1.21s (median    22.9 ms/chunk)
  arm A-strided-hi-fps  done in   1.15s (median    21.6 ms/chunk)
  arm B                 done in   2.13s (median    38.4 ms/chunk)
  arm D                 done in   7.16s (median   131.6 ms/chunk)
  arm E-lite            done in   8.73s (median   162.0 ms/chunk)
  arm E                 done in   9.47s (median   179.8 ms/chunk)

Per-arm diagnostics (matched K; Recall@K over GT cells, FP = share of budget on distractor cells,
wasted = share of regions foveated on familiar-cut frames outside GT):

| Arm | S1 micro Recall@K | S2 foliage Recall@K | S2 foliage FP | S3 cuts Recall@K | S3 wasted familiar-cut | S4 relocated Recall@K | ms / chunk | x real-time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A-strided-hi-res |   4.0% |  33.3% |  26.6% |  99.2% | 100.0% |  50.0% |     22.9 |   87.2 |
| A-strided-hi-fps |  16.0% |  16.7% |  39.4% |  21.7% |  21.9% |  16.7% |     21.6 |   92.4 |
| B |  80.0% | 100.0% |  82.4% |  45.7% |  89.8% |  50.0% |     38.4 |   52.1 |
| D |  72.0% | 100.0% |  18.1% |  50.4% | 100.0% |  50.0% |    131.6 |   15.2 |
| E-lite |  68.0% | 100.0% |  17.8% |  44.2% |  40.6% |  16.7% |    162.0 |   12.3 |
| E |  68.0% | 100.0% |   9.4% |  53.0% |  61.7% |  66.7% |    179.8 |   11.1 |

Median stage wall-clock per chunk:

| Arm | sobel ms | peripheral ms | memory ms | router ms | foveal ms | memory module |
|---|---:|---:|---:|---:|---:|---|
| A-strided-hi-res | - | - | - | 0.5 | 22.4 | - |
| A-strided-hi-fps | - | - | - | 0.4 | 21.2 | - |
| B | 12.5 | - | - | 0.6 | 22.6 | - |
| D | 12.9 | 92.0 | - | 1.0 | 25.3 | - |
| E-lite | 13.3 | 96.8 | 24.9 | 1.0 | 23.1 | CosineNoveltyBank |
| E | 23.3 | 96.7 | 32.2 | 1.1 | 24.5 | TitansMACMemory |

====================================================================================================
PHASE 0 GO / NO-GO
====================================================================================================
Gate 1 - compute budget: PASS
    [x] peripheral overhead 8.9% < 20% of A-strided vision
    [x] per-frame varlen attention = 0.125x cross-frame (< 0.25x)
Gate 2 - salient-event routing: PASS
    [x] micro_events: E recall 68.0% >= best strided 16.0% + 10%
    [x] handheld_foliage: E recall 100.0% >= best strided 33.3% + 10%
    [x] foliage FP: E 9.4% <= A-strided-hi-fps 39.4%
Gate 3 - long-term memory: PASS
    [x] familiar-cut waste: E-lite 40.6% <= 0.75 x D 100.0%
    [x] familiar-cut waste: E 61.7% <= 0.75 x D 100.0%
    [x] relocation: E 66.7% >= E-lite 16.7% + 5%

VERDICT: GO
`

## 2. Sparse-ViT Zero-Shot Retention: Qwen3-VL-4B-Instruct (512px, patch16, per-frame varlen)

`	ext
=== 1. Qwen3-VL-4B-Instruct (512px, patch16, per-frame varlen) ===

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights:  90%|████████▉ | 639/713 [00:00<00:00, 6375.50it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 6445.74it/s]
Sparse foveal ViT retention check
backbone=qwen3_vl_4b | 512px, 16px patches, 8x8 regions (16 patches -> 4 tokens/region) | T=8 (512 regions) | per-frame varlen attention (mask) | device=cuda | 2.86s

| keep ratio | K regions | region cos (mean) | region cos (min) | patch cos (mean) |
|---:|---:|---:|---:|---:|
| 1.00 | 512 | 1.0000 | 1.0000 | 1.0000 |
| 0.50 | 256 | 0.7508 | 0.0778 | 0.9624 |
| 0.25 | 128 | 0.6575 | 0.1321 | 0.9524 |
| 0.21 | 108 | 0.6636 | 0.1117 | 0.9555 |

- region cosine at keep=0.21: 0.6636 (PASS >= 0.9, WARN >= 0.8)
VERDICT: FAIL

=== 2. OneVision-Encoder-Large (448px, patch14, native 3D-RoPE visible_indices) ===
usage: check_sparse_vit_sanity.py [-h]
                                  [--backbone {stub,onevision_large,qwen3_vl_4b}]
                                  [--model-id MODEL_ID]
                                  [--image-size IMAGE_SIZE]
                                  [--patch-size PATCH_SIZE] [--grid GRID]
                                  [--num-frames NUM_FRAMES]
                                  [--slice {micro_events,handheld_foliage,recurring_cuts,relocated_object}]
                                  [--device {cpu,cuda}]
                                  [--per-frame-varlen | --cross-frame]
                                  [--attn-impl {mask,padded,flash_varlen}]
                                  [--embed-dim EMBED_DIM] [--depth DEPTH]
                                  [--num-heads NUM_HEADS] [--seed SEED]
                                  [--pass-threshold PASS_THRESHOLD]
                                  [--warn-threshold WARN_THRESHOLD] [--strict]
check_sparse_vit_sanity.py: error: unrecognized arguments: --cross-frame
`

## 3. Sparse-ViT Zero-Shot Retention: OneVision-Encoder-Large (448px, patch14, native 3D-RoPE visible_indices)

`	ext
backbone=onevision_large | 448px, 14px patches, 8x8 regions (16 patches -> 4 tokens/region) | T=8 (512 regions) | cross-frame joint attention | device=cuda | 3.01s

| keep ratio | K regions | region cos (mean) | region cos (min) | patch cos (mean) |
|---:|---:|---:|---:|---:|
| 1.00 | 512 | 1.0000 | 1.0000 | 1.0000 |
| 0.50 | 256 | 0.7159 | 0.0922 | 0.4186 |
| 0.25 | 128 | 0.7101 | 0.2679 | 0.4083 |
| 0.21 | 108 | 0.7035 | 0.3171 | 0.4063 |

- region cosine at keep=0.21: 0.7035 (PASS >= 0.9, WARN >= 0.8) -> VERDICT: FAIL
`

## 4. Real-Backbone GPU Pilots A (DINOv2-Small + OneVision-Large) & B (V-JEPA 2.1 ViT-B/16 + Qwen3-VL-4B)

`	ext
Duration: 1m10s
Command exited with code 0.

Command output:
=== CHECK DINOV3 ACCESS ===
httpx2.HTTPStatusError: Client error '403 Forbidden' for url 'https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m/resolve/114c1379950215c8b35dfcd4e90a5c251dde0d32/config.json'
For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/403

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/transformers/utils/hub.py", line 537, in cached_files
    hf_hub_download(
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/huggingface_hub/utils/_validators.py", line 89, in _inner_fn
    return fn(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/huggingface_hub/utils/_http.py", line 277, in _inner
    return fn(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/huggingface_hub/file_download.py", line 1081, in hf_hub_download
    return _hf_hub_download_to_cache_dir(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/huggingface_hub/file_download.py", line 1228, in _hf_hub_download_to_cache_dir
    _raise_on_head_call_error(head_call_error, force_download, local_files_only)
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/huggingface_hub/file_download.py", line 2021, in _raise_on_head_call_error
    raise head_call_error
huggingface_hub.errors.GatedRepoError: 403 Client Error. (Request ID: Root=1-6b24c9cc-432cb7e5358d28ed181f535b;7fb8c7b8-7a61-4353-a058-63c25b05b590)

Cannot access gated repo for url https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m/resolve/114c1379950215c8b35dfcd4e90a5c251dde0d32/config.json.
Access to model facebook/dinov3-vits16-pretrain-lvd1689m is restricted and you are not in the authorized list. Visit https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m to ask for access.

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/transformers/models/auto/auto_factory.py", line 405, in from_pretrained
    config, kwargs = AutoConfig.from_pretrained(
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/transformers/models/auto/configuration_auto.py", line 407, in from_pretrained
    config_dict, unused_kwargs = PreTrainedConfig.get_config_dict(pretrained_model_name_or_path, **kwargs)
                                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/transformers/configuration_utils.py", line 942, in get_config_dict
    config_dict, kwargs = cls._get_config_dict(pretrained_model_name_or_path, **kwargs)
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/transformers/configuration_utils.py", line 994, in _get_config_dict
    resolved_config_file = cached_file(
                           ^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/transformers/utils/hub.py", line 370, in cached_file
    file = cached_files(path_or_repo_id=path_or_repo_id, filenames=[filename], **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/transformers/utils/hub.py", line 610, in cached_files
    raise OSError(
OSError: You are trying to access a gated repo.
Make sure to have access to it at https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m.
403 Client Error. (Request ID: Root=1-6b24c9cc-432cb7e5358d28ed181f535b;7fb8c7b8-7a61-4353-a058-63c25b05b590)

Cannot access gated repo for url https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m/resolve/114c1379950215c8b35dfcd4e90a5c251dde0d32/config.json.
Access to model facebook/dinov3-vits16-pretrain-lvd1689m is restricted and you are not in the authorized list. Visit https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m to ask for access.

=== [Fallback] DINOv3 gated -> using DINOv2-Small + OneVision-Encoder-Large (GPU, 448px) ===
====================================================================================================
PHASE 0 PILOT - analytical FLOP & LLM visual-token parity
====================================================================================================
### Phase 0 budget: `onevision_dinov3`

Peripheral: DINOv3 ViT-S/16 @256 | Foveal: OneVision-Encoder-L/16 @512 | LLM: Qwen2-7B (OneVision-7B LLM)  
4 FPS, 8-frame chunks, R=64, K=108 regions/chunk, cross-frame foveal attention, 60s prefill window

| Component | GFLOPs/frame | GFLOPs/s | % of A-strided vision | Detail |
|---|---:|---:|---:|---|
| Sobel tripwire | 0.030 | 0.119 | 0.0% | motion-compensated Y-Sobel @ 512px |
| Peripheral encoder | 12.49 | 49.97 | 8.0% | DINOv3 ViT-S/16 @256, 261 tok/frame |
| JEPA predictor | 1.26 | 5.02 | 0.8% | 4 factorised blocks, 8x64 tokens, D=384 |
| Cosine memory (E-lite) | 0.150 | 0.598 | 0.1% | bank 4096 x 256 |
| Titans memory (E) | 0.141 | 0.562 | 0.1% | MLP 256-512-256 + online update |
| Peripheral subtotal (E stack) | 13.92 | 55.68 | 8.9% | gate: < 20% of A-strided vision |
| Packed foveal ViT | 171 | 684 | 109.6% | OneVision-Encoder-L/16 @512, K=108/chunk, cross-frame joint attention |
| A-strided vision (reference) | 156 | 624 | 100.0% | 0.844 full frames/s at token parity |

**Overhead gate:** peripheral = 8.9% of A-strided vision (< 20%) -> **PASS**  
**Foveal attention:** per-frame varlen 36.69 vs cross-frame 294 GFLOPs/chunk (0.125x)

| Arm | Vision GFLOPs/s | LLM tok/s | LLM prefill GFLOPs/s | Total GFLOPs/s | Rel. cost | K headroom (varlen / cross-frame) |
|---|---:|---:|---:|---:|---:|---|
| A-dense | 2,957 | 1,024 | 25,939 | 28,896 | 7.236 | - |
| A-strided-hi-res | 624 | 216 | 3,370 | 3,994 | 1.000 | 1.00x / 1.00x |
| A-strided-hi-fps | 684 | 216 | 3,370 | 4,053 | 1.015 | 1.11x / 0.93x |
| B | 684 | 216 | 3,370 | 4,054 | 1.015 | 1.11x / 0.93x |
| D | 739 | 216 | 3,370 | 4,109 | 1.029 | 1.02x / 0.85x |
| E-lite | 739 | 216 | 3,370 | 4,109 | 1.029 | 1.02x / 0.85x |
| E | 739 | 216 | 3,370 | 4,109 | 1.029 | 1.02x / 0.85x |

Reference check: ViT-L/14@448 = 722.8 GFLOPs/frame, ViT-S/14@224 = 12.20 GFLOPs/frame, 7B prefill (60s @ 256 tok/s) = 4,117 GFLOPs/s

Generated 12 clips (3/slice x 4 slices, 32 frames @ 448px) in 2.30s
Device: cuda (bf16 autocast) | peripheral=dinov3_vits16 foveal=onevision_large | K=108/chunk of 8 frames (2s) | layout=cross-frame


Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 8585.71it/s]
[transformers] `use_return_dict` is deprecated! Use `return_dict` instead!

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]  arm A-strided-hi-res  done in   4.40s (median    35.3 ms/chunk)

Loading weights: 100%|██████████| 399/399 [00:00<00:00, 9094.81it/s]
  arm A-strided-hi-fps  done in   2.31s (median    35.1 ms/chunk)

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 8225.38it/s]
  arm B                 done in   2.68s (median    38.2 ms/chunk)

Loading weights:   0%|          | 0/223 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 223/223 [00:00<00:00, 8126.66it/s]

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 7633.28it/s]
  arm D                 done in   5.08s (median    45.1 ms/chunk)

Loading weights:   0%|          | 0/223 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 223/223 [00:00<00:00, 7729.42it/s]

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 7883.81it/s]
  arm E-lite            done in   3.65s (median    57.0 ms/chunk)

Loading weights:   0%|          | 0/223 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 223/223 [00:00<00:00, 7858.92it/s]

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 10080.52it/s]
  arm E                 done in   3.61s (median    53.6 ms/chunk)

Per-arm diagnostics (matched K; Recall@K over GT cells, FP = share of budget on distractor cells,
wasted = share of regions foveated on familiar-cut frames outside GT):

| Arm | S1 micro Recall@K | S2 foliage Recall@K | S2 foliage FP | S3 cuts Recall@K | S3 wasted familiar-cut | S4 relocated Recall@K | ms / chunk | x real-time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A-strided-hi-res |   4.0% |  50.0% |  26.6% |  99.2% | 100.0% |  50.0% |     35.3 |   56.6 |
| A-strided-hi-fps |  16.0% |  16.7% |  39.5% |  21.7% |  21.9% |  16.7% |     35.1 |   57.0 |
| B | 100.0% |  16.7% |  96.0% |  33.3% |  72.9% |  58.3% |     38.2 |   52.4 |
| D |  68.0% | 100.0% |  46.1% |  50.4% | 100.0% |  58.3% |     45.1 |   44.4 |
| E-lite |  72.0% | 100.0% |  46.6% |  37.2% |   4.7% |  16.7% |     57.0 |   35.1 |
| E |  72.0% | 100.0% |  47.5% |  33.3% |   9.1% |  33.3% |     53.6 |   37.3 |

Median stage wall-clock per chunk:

| Arm | sobel ms | peripheral ms | memory ms | router ms | foveal ms | memory module |
|---|---:|---:|---:|---:|---:|---|
| A-strided-hi-res | - | - | - | 0.6 | 34.6 | - |
| A-strided-hi-fps | - | - | - | 0.5 | 34.5 | - |
| B | 2.6 | - | - | 0.8 | 34.6 | - |
| D | 2.7 | 6.3 | - | 1.4 | 34.5 | - |
| E-lite | 3.0 | 7.2 | 10.0 | 1.8 | 34.7 | CosineNoveltyBank |
| E | 3.0 | 7.2 | 7.0 | 1.8 | 34.5 | TitansMACMemory |

====================================================================================================
PHASE 0 GO / NO-GO
====================================================================================================
Gate 1 - compute budget: PASS
    [x] peripheral overhead 8.9% < 20% of A-strided vision
    [x] per-frame varlen attention = 0.125x cross-frame (< 0.25x)
Gate 2 - salient-event routing: FAIL
    [x] micro_events: E recall 72.0% >= best strided 16.0% + 10%
    [x] handheld_foliage: E recall 100.0% >= best strided 50.0% + 10%
    [ ] foliage FP: E 47.5% <= A-strided-hi-fps 39.5%
Gate 3 - long-term memory: PASS
    [x] familiar-cut waste: E-lite 4.7% <= 0.75 x D 100.0%
    [x] familiar-cut waste: E 9.1% <= 0.75 x D 100.0%
    [x] relocation: E 33.3% >= E-lite 16.7% + 5%

VERDICT: NO-GO

=== PILOT B: REAL V-JEPA 2.1 ViT-B/16 + Qwen3-VL-4B (GPU, 512px) ===
====================================================================================================
PHASE 0 PILOT - analytical FLOP & LLM visual-token parity
====================================================================================================
### Phase 0 budget: `qwen3vl_vjepa21_256`

Peripheral: V-JEPA 2.1 ViT-B/16 @256 | Foveal: Qwen3-VL ViT/16 @512 | LLM: Qwen3-4B (Qwen3-VL-4B LLM)  
4 FPS, 8-frame chunks, R=64, K=108 regions/chunk, per-frame varlen foveal attention, 60s prefill window

| Component | GFLOPs/frame | GFLOPs/s | % of A-strided vision | Detail |
|---|---:|---:|---:|---|
| Sobel tripwire | 0.030 | 0.119 | 0.0% | motion-compensated Y-Sobel @ 512px |
| Peripheral encoder | 26.95 | 108 | 17.3% | V-JEPA 2.1 ViT-B/16 @256, joint attention over 1024 tok/chunk |
| JEPA predictor | 1.26 | 5.02 | 0.8% | 4 factorised blocks, 8x64 tokens, D=384 |
| Cosine memory (E-lite) | 0.150 | 0.598 | 0.1% | bank 4096 x 256 |
| Titans memory (E) | 0.141 | 0.562 | 0.1% | MLP 256-512-256 + online update |
| Peripheral subtotal (E stack) | 28.38 | 114 | 18.2% | gate: < 20% of A-strided vision |
| Packed foveal ViT | 139 | 555 | 89.0% | Qwen3-VL ViT/16 @512, K=108/chunk, per-frame varlen attention |
| A-strided vision (reference) | 156 | 623 | 100.0% | 0.844 full frames/s at token parity |

**Overhead gate:** peripheral = 18.2% of A-strided vision (< 20%) -> **PASS**  
**Foveal attention:** per-frame varlen 36.69 vs cross-frame 294 GFLOPs/chunk (0.125x)

| Arm | Vision GFLOPs/s | LLM tok/s | LLM prefill GFLOPs/s | Total GFLOPs/s | Rel. cost | K headroom (varlen / cross-frame) |
|---|---:|---:|---:|---:|---:|---|
| A-dense | 2,955 | 1,024 | 18,969 | 21,924 | 8.137 | - |
| A-strided-hi-res | 623 | 216 | 2,071 | 2,694 | 1.000 | 1.00x / 1.00x |
| A-strided-hi-fps | 555 | 216 | 2,071 | 2,626 | 0.975 | 1.11x / 0.93x |
| B | 555 | 216 | 2,071 | 2,626 | 0.975 | 1.11x / 0.93x |
| D | 668 | 216 | 2,071 | 2,739 | 1.016 | 0.92x / 0.78x |
| E-lite | 668 | 216 | 2,071 | 2,739 | 1.017 | 0.92x / 0.78x |
| E | 668 | 216 | 2,071 | 2,739 | 1.017 | 0.92x / 0.78x |

Reference check: ViT-L/14@448 = 722.8 GFLOPs/frame, ViT-S/14@224 = 12.20 GFLOPs/frame, 7B prefill (60s @ 256 tok/s) = 4,117 GFLOPs/s

Generated 12 clips (3/slice x 4 slices, 32 frames @ 512px) in 3.63s
Device: cuda (bf16 autocast) | peripheral=vjepa21_vitb16 foveal=qwen3_vl_4b | K=108/chunk of 8 frames (2s) | layout=per-frame varlen


Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 7871.39it/s]

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]  arm A-strided-hi-res  done in   3.66s (median    16.9 ms/chunk)

Loading weights: 100%|██████████| 713/713 [00:00<00:00, 8192.25it/s]
  arm A-strided-hi-fps  done in   1.57s (median    19.2 ms/chunk)

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 7453.72it/s]
[transformers] A new version of the following files was downloaded from https://huggingface.co/apiantonio/vjepa2.1-vit-base-384:
- configuration_vjepa21.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
[transformers] A new version of the following files was downloaded from https://huggingface.co/apiantonio/vjepa2.1-vit-base-384:
- modeling_vjepa21.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
  arm B                 done in   1.90s (median    22.8 ms/chunk)

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 416/416 [00:00<00:00, 8432.80it/s]

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 7986.08it/s]
  arm D                 done in  13.44s (median    59.2 ms/chunk)

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 416/416 [00:00<00:00, 6961.72it/s]

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 9526.13it/s]
  arm E-lite            done in   4.63s (median    71.4 ms/chunk)

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 416/416 [00:00<00:00, 7174.32it/s]

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights:  85%|████████▍ | 606/713 [00:00<00:00, 6051.39it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 6141.10it/s]
  arm E                 done in   4.68s (median    68.0 ms/chunk)

Per-arm diagnostics (matched K; Recall@K over GT cells, FP = share of budget on distractor cells,
wasted = share of regions foveated on familiar-cut frames outside GT):

| Arm | S1 micro Recall@K | S2 foliage Recall@K | S2 foliage FP | S3 cuts Recall@K | S3 wasted familiar-cut | S4 relocated Recall@K | ms / chunk | x real-time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A-strided-hi-res |   4.0% |  16.7% |  26.8% |  99.2% | 100.0% |  50.0% |     16.9 |  118.7 |
| A-strided-hi-fps |  16.0% |   8.3% |  39.7% |  21.7% |  21.9% |  16.7% |     19.2 |  104.0 |
| B | 100.0% |  75.0% |  93.1% |  37.5% |  83.3% |  58.3% |     22.8 |   87.9 |
| D |  96.0% |  83.3% |  29.3% |  50.4% | 100.0% |  50.0% |     59.2 |   33.8 |
| E-lite |  92.0% |  91.7% |  24.9% |  50.4% |   2.9% |  16.7% |     71.4 |   28.0 |
| E |  92.0% | 100.0% |  27.5% |  29.7% |   1.6% |  33.3% |     68.0 |   29.4 |

Median stage wall-clock per chunk:

| Arm | sobel ms | peripheral ms | memory ms | router ms | foveal ms | memory module |
|---|---:|---:|---:|---:|---:|---|
| A-strided-hi-res | - | - | - | 0.7 | 16.1 | - |
| A-strided-hi-fps | - | - | - | 0.5 | 18.6 | - |
| B | 2.8 | - | - | 0.8 | 18.8 | - |
| D | 3.0 | 36.7 | - | 1.5 | 18.5 | - |
| E-lite | 3.1 | 37.2 | 9.8 | 1.8 | 19.3 | CosineNoveltyBank |
| E | 3.0 | 36.8 | 6.8 | 1.8 | 19.5 | TitansMACMemory |

====================================================================================================
PHASE 0 GO / NO-GO
====================================================================================================
Gate 1 - compute budget: PASS
    [x] peripheral overhead 18.2% < 20% of A-strided vision
    [x] per-frame varlen attention = 0.125x cross-frame (< 0.25x)
Gate 2 - salient-event routing: PASS
    [x] micro_events: E recall 92.0% >= best strided 16.0% + 10%
    [x] handheld_foliage: E recall 100.0% >= best strided 16.7% + 10%
    [x] foliage FP: E 27.5% <= A-strided-hi-fps 39.7%
Gate 3 - long-term memory: PASS
    [x] familiar-cut waste: E-lite 2.9% <= 0.75 x D 100.0%
    [x] familiar-cut waste: E 1.6% <= 0.75 x D 100.0%
    [x] relocation: E 33.3% >= E-lite 16.7% + 5%

VERDICT: GO
`

## 5. Real-Backbone GPU Pilot C (V-JEPA 2.1 ViT-B/16 + OneVision-Large) & Dense vs Sparse Wall-Clock Timings

`	ext
Duration: 59s
Command exited with code 0.

Command output:
================================================================================
1. PILOT C: REAL V-JEPA 2.1 ViT-B/16 + OneVision-Encoder-Large (448px, GPU)
================================================================================
====================================================================================================
PHASE 0 PILOT - analytical FLOP & LLM visual-token parity
====================================================================================================
### Phase 0 budget: `qwen3vl_vjepa21_256`

Peripheral: V-JEPA 2.1 ViT-B/16 @256 | Foveal: Qwen3-VL ViT/16 @512 | LLM: Qwen3-4B (Qwen3-VL-4B LLM)  
4 FPS, 8-frame chunks, R=64, K=108 regions/chunk, cross-frame foveal attention, 60s prefill window

| Component | GFLOPs/frame | GFLOPs/s | % of A-strided vision | Detail |
|---|---:|---:|---:|---|
| Sobel tripwire | 0.030 | 0.119 | 0.0% | motion-compensated Y-Sobel @ 512px |
| Peripheral encoder | 26.95 | 108 | 17.3% | V-JEPA 2.1 ViT-B/16 @256, joint attention over 1024 tok/chunk |
| JEPA predictor | 1.26 | 5.02 | 0.8% | 4 factorised blocks, 8x64 tokens, D=384 |
| Cosine memory (E-lite) | 0.150 | 0.598 | 0.1% | bank 4096 x 256 |
| Titans memory (E) | 0.141 | 0.562 | 0.1% | MLP 256-512-256 + online update |
| Peripheral subtotal (E stack) | 28.38 | 114 | 18.2% | gate: < 20% of A-strided vision |
| Packed foveal ViT | 171 | 683 | 109.6% | Qwen3-VL ViT/16 @512, K=108/chunk, cross-frame joint attention |
| A-strided vision (reference) | 156 | 623 | 100.0% | 0.844 full frames/s at token parity |

**Overhead gate:** peripheral = 18.2% of A-strided vision (< 20%) -> **PASS**  
**Foveal attention:** per-frame varlen 36.69 vs cross-frame 294 GFLOPs/chunk (0.125x)

| Arm | Vision GFLOPs/s | LLM tok/s | LLM prefill GFLOPs/s | Total GFLOPs/s | Rel. cost | K headroom (varlen / cross-frame) |
|---|---:|---:|---:|---:|---:|---|
| A-dense | 2,955 | 1,024 | 18,969 | 21,924 | 8.137 | - |
| A-strided-hi-res | 623 | 216 | 2,071 | 2,694 | 1.000 | 1.00x / 1.00x |
| A-strided-hi-fps | 683 | 216 | 2,071 | 2,754 | 1.022 | 1.11x / 0.93x |
| B | 683 | 216 | 2,071 | 2,754 | 1.022 | 1.11x / 0.93x |
| D | 796 | 216 | 2,071 | 2,867 | 1.064 | 0.92x / 0.78x |
| E-lite | 797 | 216 | 2,071 | 2,868 | 1.064 | 0.92x / 0.78x |
| E | 797 | 216 | 2,071 | 2,868 | 1.064 | 0.92x / 0.78x |

Reference check: ViT-L/14@448 = 722.8 GFLOPs/frame, ViT-S/14@224 = 12.20 GFLOPs/frame, 7B prefill (60s @ 256 tok/s) = 4,117 GFLOPs/s

Generated 12 clips (3/slice x 4 slices, 32 frames @ 448px) in 2.40s
Device: cuda (bf16 autocast) | peripheral=vjepa21_vitb16 foveal=onevision_large | K=108/chunk of 8 frames (2s) | layout=cross-frame


Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 8300.94it/s]
[transformers] `use_return_dict` is deprecated! Use `return_dict` instead!
  arm A-strided-hi-res  done in   4.38s (median    35.4 ms/chunk)

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 8835.85it/s]
  arm A-strided-hi-fps  done in   2.33s (median    35.2 ms/chunk)

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 8223.28it/s]
  arm B                 done in   2.50s (median    38.3 ms/chunk)

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 416/416 [00:00<00:00, 8528.22it/s]

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 8316.82it/s]

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]  arm D                 done in   4.82s (median    73.8 ms/chunk)

Loading weights: 100%|██████████| 416/416 [00:00<00:00, 8795.71it/s]

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 8299.50it/s]
  arm E-lite            done in   5.04s (median    82.5 ms/chunk)

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 416/416 [00:00<00:00, 11191.70it/s]

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 8255.85it/s]
  arm E                 done in   5.07s (median    79.8 ms/chunk)

Per-arm diagnostics (matched K; Recall@K over GT cells, FP = share of budget on distractor cells,
wasted = share of regions foveated on familiar-cut frames outside GT):

| Arm | S1 micro Recall@K | S2 foliage Recall@K | S2 foliage FP | S3 cuts Recall@K | S3 wasted familiar-cut | S4 relocated Recall@K | ms / chunk | x real-time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A-strided-hi-res |   4.0% |  50.0% |  26.6% |  99.2% | 100.0% |  50.0% |     35.4 |   56.5 |
| A-strided-hi-fps |  16.0% |  16.7% |  39.5% |  21.7% |  21.9% |  16.7% |     35.2 |   56.8 |
| B | 100.0% |  16.7% |  96.0% |  33.3% |  72.9% |  58.3% |     38.3 |   52.2 |
| D |  96.0% |  83.3% |  29.5% |  50.4% | 100.0% |  58.3% |     73.8 |   27.1 |
| E-lite |  92.0% |  75.0% |  24.7% |  50.4% |   0.5% |  25.0% |     82.5 |   24.2 |
| E |  96.0% |  83.3% |  28.5% |  30.0% |   2.1% |  50.0% |     79.8 |   25.1 |

Median stage wall-clock per chunk:

| Arm | sobel ms | peripheral ms | memory ms | router ms | foveal ms | memory module |
|---|---:|---:|---:|---:|---:|---|
| A-strided-hi-res | - | - | - | 0.7 | 34.6 | - |
| A-strided-hi-fps | - | - | - | 0.5 | 34.6 | - |
| B | 2.7 | - | - | 0.8 | 34.6 | - |
| D | 2.7 | 34.7 | - | 1.4 | 34.7 | - |
| E-lite | 2.7 | 34.4 | 8.9 | 1.6 | 34.6 | CosineNoveltyBank |
| E | 2.7 | 34.4 | 6.2 | 1.6 | 34.7 | TitansMACMemory |

====================================================================================================
PHASE 0 GO / NO-GO
====================================================================================================
Gate 1 - compute budget: PASS
    [x] peripheral overhead 18.2% < 20% of A-strided vision
    [x] per-frame varlen attention = 0.125x cross-frame (< 0.25x)
Gate 2 - salient-event routing: PASS
    [x] micro_events: E recall 96.0% >= best strided 16.0% + 10%
    [x] handheld_foliage: E recall 83.3% >= best strided 50.0% + 10%
    [x] foliage FP: E 28.5% <= A-strided-hi-fps 39.5%
Gate 3 - long-term memory: PASS
    [x] familiar-cut waste: E-lite 0.5% <= 0.75 x D 100.0%
    [x] familiar-cut waste: E 2.1% <= 0.75 x D 100.0%
    [x] relocation: E 50.0% >= E-lite 25.0% + 5%

VERDICT: GO

================================================================================
2. REAL GPU WALL-CLOCK: A-dense vs A-strided-hi-res vs Arm E (512px & 448px)
================================================================================

--- Qwen3-VL-4B (512px, per-frame varlen) + V-JEPA 2.1 ---

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 8105.82it/s]

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]  A-dense           :  43.22 ms / 2s chunk ( 46.3x real-time)

Loading weights: 100%|██████████| 713/713 [00:00<00:00, 8046.03it/s]
  A-strided-hi-res  :  16.27 ms / 2s chunk (123.0x real-time)

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 416/416 [00:00<00:00, 6531.99it/s]

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 12884.59it/s]
  E-lite            :  67.64 ms / 2s chunk ( 29.6x real-time)

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 416/416 [00:00<00:00, 8221.18it/s]

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 7445.74it/s]
  E                 :  58.58 ms / 2s chunk ( 34.1x real-time)

--- OneVision-Large (448px, 3D-RoPE sparse) + V-JEPA 2.1 ---

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 7376.14it/s]
[transformers] `use_return_dict` is deprecated! Use `return_dict` instead!

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]  A-dense           : 532.84 ms / 2s chunk (  3.8x real-time)

Loading weights: 100%|██████████| 399/399 [00:00<00:00, 7952.10it/s]
  A-strided-hi-res  :  34.80 ms / 2s chunk ( 57.5x real-time)

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 416/416 [00:00<00:00, 13559.77it/s]

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 7970.81it/s]

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]  E-lite            :  83.15 ms / 2s chunk ( 24.1x real-time)

Loading weights: 100%|██████████| 416/416 [00:00<00:00, 8197.50it/s]

Loading weights:   0%|          | 0/399 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 399/399 [00:00<00:00, 8257.28it/s]
  E                 :  75.26 ms / 2s chunk ( 26.6x real-time)

================================================================================
3. REAL Qwen3-VL-4B STAGE-1 TAYLOR LOSS-IMPACT ORACLE (GPU, 1-PASS BACKWARD)
================================================================================

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 7471.98it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Loaded V-JEPA 2.1 + Qwen3-VL-4B oracle in 5.23s (hidden=2560)

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 416/416 [00:00<00:00, 6421.88it/s]

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 8342.14it/s]
Traceback (most recent call last):
  File "<string>", line 37, in <module>
  File "/home/ubuntu/jepacodec/src/jepacodec/oracle/taylor.py", line 121, in fit_projector
    loss = _projection_loss(projector(x), y, cos_weight)
                            ^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1779, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1790, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/src/jepacodec/oracle/taylor.py", line 72, in forward
    return self.net(subpatch_latents)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1779, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1790, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/torch/nn/modules/container.py", line 253, in forward
    input = module(input)
            ^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1779, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1790, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/torch/nn/modules/normalization.py", line 229, in forward
    return F.layer_norm(
           ^^^^^^^^^^^^^
  File "/home/ubuntu/jepacodec/.venv/lib/python3.12/site-packages/torch/nn/functional.py", line 2935, in layer_norm
    return torch.layer_norm(
           ^^^^^^^^^^^^^^^^^
RuntimeError: Inference tensors cannot be saved for backward. Please do not use Tensors created in inference mode in computation tracked by autograd. To work around this, you can make a clone to get a normal tensor and use it in autograd, or use `torch.no_grad()` instead of `torch.inference_mode()`.
`

## 6. Real Qwen3-VL-4B-Instruct Stage-1 First-Order Taylor Loss-Impact Oracle (GPU, 1-Pass Backward)

`	ext
Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 8025.90it/s]
Loaded V-JEPA 2.1 + Qwen3-VL-4B oracle in 3.76s (hidden=2560)

Loading weights:   0%|          | 0/416 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 416/416 [00:00<00:00, 6266.25it/s]

Loading weights:   0%|          | 0/713 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 713/713 [00:00<00:00, 8176.23it/s]
Pre-fit Proj (80 steps): loss 1.5214 -> 0.3933
Real Qwen3-VL-4B Taylor oracle: 224.6 ms for 4 frames (1024 vis tokens) | peak VRAM: 15.73 GB
  impact stats: min=0.00000 median=0.00568 mean=0.01202 max=0.35268
  mean impact: GT object=0.01881 | foliage=0.01871 | sky/bg=0.00794 (GT/foliage=1.01x)
  router_distillation_loss=1.2212 | grad_norm=0.3212 | OK!
`
