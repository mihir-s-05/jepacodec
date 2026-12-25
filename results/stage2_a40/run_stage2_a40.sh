#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/workspace/hf_cache
export PYTHONUNBUFFERED=1
mkdir -p /workspace/hf_cache /workspace/data/longvideobench /workspace/stage2_cache /workspace/out

echo "=== [1/6] Clone & install ($(date -u +%H:%M:%SZ)) ==="
if [ -d /workspace/jepacodec/.git ]; then
  git -C /workspace/jepacodec pull --ff-only
else
  git clone https://github.com/mihir-s-05/jepacodec.git /workspace/jepacodec
fi
cd /workspace/jepacodec
export PYTHONPATH=/workspace/jepacodec/src

pip install -q "transformers>=4.57,<5.0" accelerate timm einops av pyarrow huggingface_hub pytest
python3 -c "import transformers, av, torch; print('versions:', transformers.__version__, av.__version__, torch.__version__)"
python3 -m pytest -q tests/test_stage2_foveated_vlm.py

echo "=== [2/6] Stage LongVideoBench & split ($(date -u +%H:%M:%SZ)) ==="
python3 scripts/stage_longvideobench.py --data-root /workspace/data/longvideobench --stream-http --max-tar-parts 7 --min-free-gb 15
python3 scripts/split_manifest_by_video.py \
  --input /workspace/data/longvideobench/manifest_lvb_val_visual.jsonl \
  --train-out /workspace/data/longvideobench/manifest_train.jsonl \
  --eval-out /workspace/data/longvideobench/manifest_eval.jsonl \
  --eval-frac 0.30 --stratify-key duration_group --seed 0

echo "=== [3/6] Frozen A40 baselines ($(date -u +%H:%M:%SZ)) ==="
python3 scripts/eval_long_video_foveation.py \
  --manifest /workspace/data/longvideobench/manifest_eval.jsonl \
  --num-frames 64 --max-examples 0 \
  --arms text_only,rect_dense_t4,dense_t16,sparse_sobel_b_t64,scout_unified_kf,bitstream_unified_kf \
  --out-dir /workspace/out/frozen_a40_eval

echo "=== [4/6] Stage 2 Pilot A: sparse_foveal ($(date -u +%H:%M:%SZ)) ==="
python3 scripts/train_stage2_foveated_vlm.py \
  --train-manifest /workspace/data/longvideobench/manifest_train.jsonl \
  --eval-manifest /workspace/data/longvideobench/manifest_eval.jsonl \
  --foveal-mode sparse_foveal --num-frames 64 --epochs 2 --grad-accum 4 --lora-r 16 \
  --max-train-examples 0 --max-eval-examples 0 \
  --cache-dir /workspace/stage2_cache --seed 0 --out-dir /workspace/out/stage2_sparse_foveal

echo "=== [5/6] Stage 2 Pilot B: unified_kf ($(date -u +%H:%M:%SZ)) ==="
python3 scripts/train_stage2_foveated_vlm.py \
  --train-manifest /workspace/data/longvideobench/manifest_train.jsonl \
  --eval-manifest /workspace/data/longvideobench/manifest_eval.jsonl \
  --foveal-mode unified_kf --num-frames 64 --epochs 2 --grad-accum 4 --lora-r 16 \
  --max-train-examples 0 --max-eval-examples 0 \
  --cache-dir /workspace/stage2_cache --seed 0 --out-dir /workspace/out/stage2_unified_kf

echo "=== [6/6] Done ($(date -u +%H:%M:%SZ)) ==="
touch /workspace/out/DONE
