#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/jepacodec /workspace/out /workspace/data/lvbench /workspace/hf_cache
exec > >(tee -a /workspace/out/run_phase5b.log) 2>&1

echo "=== [1/5] Unpacking repo ($(date -u +%H:%M:%SZ)) ==="
tar -xzf /workspace/jepacodec_code.tar.gz -C /workspace/jepacodec
cd /workspace/jepacodec

export HF_HOME=/workspace/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "=== [2/5] Installing Python dependencies ($(date -u +%H:%M:%SZ)) ==="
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
  "protobuf"
pip install -q --no-deps -e .

python -c "import torch, transformers, av, huggingface_hub, hf_transfer, sentencepiece, google.protobuf; print('ENV_OK:', torch.__version__, torch.cuda.get_device_name(0), 'transformers=', transformers.__version__, 'av=', av.__version__)"

echo "=== [3/5] Running offline Phase 5B sanity tests ($(date -u +%H:%M:%SZ)) ==="
pytest tests/test_phase5b_retrieval.py -q

echo "=== [4/5] Staging ungated LVBench chunks 8,13 ($(date -u +%H:%M:%SZ)) ==="
python scripts/stage_lvbench.py \
  --data-root /workspace/data/lvbench \
  --chunks 8,13 \
  --delete-zips \
  --min-free-gb 10 \
  --dev-video-frac 0.5 \
  --seed 42

df -h /workspace
cat /workspace/data/lvbench/lvbench_staging_report.json

echo "=== [5/5] Running Phase 5B (5B.0 + 5B.1 + 5B.2) on LVBench dev ($(date -u +%H:%M:%SZ)) ==="
python scripts/eval_phase5b_retrieval.py \
  --manifest /workspace/data/lvbench/manifest_lvbench_dev.jsonl \
  --out-dir /workspace/out/phase5b_lvbench_dev \
  --stages 5b0,5b1,5b2 \
  --model-id Qwen/Qwen3-VL-4B-Instruct \
  --siglip-model-id google/siglip-base-patch16-224 \
  --sample-fps 0.2 \
  --index-mode auto \
  --max-snap-disp-sec 2.0 \
  --cost-lambda 0.08 \
  --seek-penalty-frames 12.0 \
  --bootstrap-draws 10000 \
  --seed 42 \
  --resume

date -u +"DONE %Y-%m-%dT%H:%M:%SZ" > /workspace/out/DONE
echo "=== PHASE 5B COMPLETE ($(date -u +%H:%M:%SZ)) ==="
