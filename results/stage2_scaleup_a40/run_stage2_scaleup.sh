#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/workspace/hf_cache
export PYTHONUNBUFFERED=1
D=/workspace/data
O=/workspace/out
mkdir -p "$HF_HOME" "$D/longvideobench" /workspace/stage2_cache "$O"

echo "=== [1/6] Clone & install ($(date -u +%H:%M:%SZ)) ==="
[ -d /workspace/jepacodec/.git ] && git -C /workspace/jepacodec pull --ff-only || git clone https://github.com/mihir-s-05/jepacodec.git /workspace/jepacodec
cd /workspace/jepacodec
export PYTHONPATH=/workspace/jepacodec/src

pip install -q "transformers>=4.57,<5.0" accelerate timm einops av pyarrow huggingface_hub hf_transfer pytest
python3 -c 'from huggingface_hub import HfApi; import transformers, av, hf_transfer; print("READY:", HfApi().whoami()["name"], transformers.__version__, av.__version__)'
python3 -m pytest -q tests/test_stage2_foveated_vlm.py

echo "=== [2/6] Stage LVB(16) + MME + MVBench ($(date -u +%H:%M:%SZ)) ==="
python3 scripts/stage_longvideobench.py --data-root "$D/longvideobench" --stream-http --max-tar-parts 16 --min-free-gb 20
python3 scripts/split_manifest_by_video.py --input "$D/longvideobench/manifest_lvb_val_visual.jsonl" --train-out "$D/longvideobench/manifest_train.jsonl" --eval-out "$D/longvideobench/manifest_eval.jsonl" --eval-frac 0.35 --stratify-key duration_group --seed 0
python3 scripts/stage_real_datasets.py --data-root "$D" --datasets mme_videoocr,mvbench --delete-zips --min-free-gb 20

python3 - << 'PYEOF'
import json
from pathlib import Path
src = Path("/workspace/data/mme_videoocr/manifest_eval.jsonl")
dst = Path("/workspace/data/mme_videoocr/manifest_eval_mcq.jsonl")
rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
mcq = [r for r in rows if r.get("eval_method") != "containment_match" and len(r.get("choices") or []) >= 2]
dst.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mcq) + "\n", encoding="utf-8")
print(f"Filtered MME eval MCQ: {len(mcq)}/{len(rows)}")
PYEOF

ARMS=text_only,rect_dense_t4,dense_t16,sparse_sobel_b_t64,scout_unified_kf,bitstream_unified_kf
echo "=== [3/6] Frozen LVB holdout ($(date -u +%H:%M:%SZ)) ==="
python3 scripts/eval_long_video_foveation.py --manifest "$D/longvideobench/manifest_eval.jsonl" --num-frames 64 --max-examples 200 --arms "$ARMS" --out-dir "$O/frozen_lvb_eval"

echo "=== [4/6] Frozen MME MCQ holdout ($(date -u +%H:%M:%SZ)) ==="
python3 scripts/eval_long_video_foveation.py --manifest "$D/mme_videoocr/manifest_eval_mcq.jsonl" --num-frames 64 --max-examples 200 --arms "$ARMS" --out-dir "$O/frozen_mme_eval"

echo "=== [5/6] Scaled Stage 2 sparse_foveal + 20ep warmup ($(date -u +%H:%M:%SZ)) ==="
python3 scripts/train_stage2_foveated_vlm.py \
  --train-manifest "$D/longvideobench/manifest_train.jsonl,$D/mme_videoocr/manifest_dev.jsonl,$D/mvbench/manifest_dev.jsonl" \
  --max-per-train-manifest 400 --max-train-examples 1200 \
  --eval-manifest "$D/longvideobench/manifest_eval.jsonl" --max-eval-examples 200 \
  --extra-eval-manifests "mme_mcq=$D/mme_videoocr/manifest_eval_mcq.jsonl" \
  --foveal-mode sparse_foveal --num-frames 64 --epochs 2 --grad-accum 4 --lora-r 16 \
  --router-warmup-epochs 20 --router-warmup-lr 2e-3 --router-warmup-batch-size 32 \
  --max-ram-videos 256 --decode-workers 4 --lazy-item-cache \
  --cache-dir /workspace/stage2_cache --seed 0 --out-dir "$O/stage2_sparse_foveal_scaled"

echo "=== [6/6] Done ($(date -u +%H:%M:%SZ)) ==="
touch "$O/DONE"
