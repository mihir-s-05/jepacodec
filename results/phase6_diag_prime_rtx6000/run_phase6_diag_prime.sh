#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/jepacodec /workspace/out /workspace/data/lvbench /workspace/hf_cache
exec > >(tee -a /workspace/out/run_phase6_diag.log) 2>&1

echo "=== [1/5] Unpacking repo ($(date -u +%H:%M:%SZ)) ==="
tar -xzf /workspace/jepacodec_p6.tar.gz -C /workspace/jepacodec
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

echo "=== [3/5] Running offline Phase 6.0 sanity tests ($(date -u +%H:%M:%SZ)) ==="
pytest tests/test_phase6_failure_decomp.py -q

echo "=== [4/5] Staging ungated LVBench chunks 8,13 ($(date -u +%H:%M:%SZ)) ==="
python scripts/stage_lvbench.py \
  --data-root /workspace/data/lvbench \
  --chunks 8,13 \
  --delete-zips \
  --min-free-gb 10 \
  --dev-video-frac 0.5 \
  --seed 42

echo "=== [5/5] Running Phase 6.0 Retrieval Failure-Decomposition Diagnostic ($(date -u +%H:%M:%SZ)) ==="
python scripts/eval_phase6_failure_decomp.py \
  --manifest /workspace/data/lvbench/manifest_lvbench_dev.jsonl \
  --phase5b2-records /workspace/jepacodec/results/phase5b_prime_rtx6000/out/phase5b_lvbench_dev/phase5b2_records.jsonl \
  --out-dir /workspace/out/phase6_diag \
  --base-model-id google/siglip-base-patch16-224 \
  --strong-model-id google/siglip2-so400m-patch14-384 \
  --sample-fps 0.2 \
  --decode-max-side 768 \
  --window-sec 20.0 \
  --min-sep-sec 20.0 \
  --distant-min-gap-sec 60.0 \
  --distant-topk 5 \
  --distant-temp 0.1 \
  --batch-size 64 \
  --save-embeddings \
  --make-contact-sheets \
  --seed 42

tar -czf /workspace/out/phase6_diag_bundle.tar.gz -C /workspace/out phase6_diag run_phase6_diag.log
ls -lh /workspace/out/phase6_diag_bundle.tar.gz /workspace/out/phase6_diag/
date -u +"DONE %Y-%m-%dT%H:%M:%SZ" > /workspace/out/DONE
echo "=== PHASE 6.0 DIAGNOSTIC COMPLETE ($(date -u +%H:%M:%SZ)) ==="
