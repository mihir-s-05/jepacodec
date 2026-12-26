#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/jepacodec /workspace/p6_embeddings /workspace/out /workspace/data/lvbench /workspace/hf_cache
exec > >(tee -a /workspace/out/run_phase61b.log) 2>&1

echo "=== [1/5] Unpacking repo & Phase 6.0 embeddings ($(date -u +%H:%M:%SZ)) ==="
tar -xzf /workspace/jepacodec_p61b.tar.gz -C /workspace/jepacodec
tar -xzf /workspace/p6_embeddings.tar.gz -C /workspace/p6_embeddings
cd /workspace/jepacodec

export HF_HOME=/workspace/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "=== [2/5] Installing Python dependencies + RapidOCR ($(date -u +%H:%M:%SZ)) ==="
pip install -q --no-cache-dir \
  "transformers>=4.57,<5" \
  "accelerate>=1.0" \
  "timm>=1.0" \
  "einops>=0.8" \
  "av>=12" \
  "huggingface_hub>=0.25" \
  "hf_transfer" \
  "pytest>=8.0" \
  "pillow" \
  "scipy" \
  "sentencepiece" \
  "protobuf" \
  "rapidocr-onnxruntime"
python -c "import cv2" 2>/dev/null || (pip uninstall -y opencv-python opencv-contrib-python 2>/dev/null || true; pip install -q --no-cache-dir opencv-python-headless)
pip install -q --no-deps -e .

python -c "import torch, transformers, av, cv2, huggingface_hub, hf_transfer, sentencepiece, google.protobuf; from rapidocr_onnxruntime import RapidOCR; _ = RapidOCR(); print('ENV_OK:', torch.__version__, torch.cuda.get_device_name(0), 'transformers=', transformers.__version__, 'av=', av.__version__, 'cv2=', cv2.__version__, 'OCR_OK')"

echo "=== [3/5] Running offline Phase 6.1 sanity tests ($(date -u +%H:%M:%SZ)) ==="
pytest tests/test_phase61_probes.py -q

echo "=== [4/5] Staging ungated LVBench chunks 8,13 ($(date -u +%H:%M:%SZ)) ==="
python scripts/stage_lvbench.py \
  --data-root /workspace/data/lvbench \
  --chunks 8,13 \
  --delete-zips \
  --min-free-gb 10 \
  --dev-video-frac 0.5 \
  --seed 42

echo "=== [5/5] Running Phase 6.1B Pairwise & 5-Way Visual-Detail Probe ($(date -u +%H:%M:%SZ)) ==="
python scripts/eval_phase61b_pairwise_detail.py \
  --manifest /workspace/data/lvbench/manifest_lvbench_dev.jsonl \
  --pairs-json /workspace/jepacodec/results/phase61a_local_cpu/phase61b_pairs.json \
  --embeddings-dir /workspace/p6_embeddings \
  --out-dir /workspace/out/phase61b_detail \
  --base-model-id google/siglip-base-patch16-224 \
  --strong-model-id google/siglip2-so400m-patch14-384 \
  --frames-per-window 4 \
  --decode-max-side 1280 \
  --enable-ocr \
  --batch-size 64 \
  --seed 42

tar -czf /workspace/out/phase61b_bundle.tar.gz -C /workspace/out phase61b_detail run_phase61b.log
ls -lh /workspace/out/phase61b_bundle.tar.gz /workspace/out/phase61b_detail/
date -u +"DONE %Y-%m-%dT%H:%M:%SZ" > /workspace/out/DONE
echo "=== PHASE 6.1B PROBE COMPLETE ($(date -u +%H:%M:%SZ)) ==="
