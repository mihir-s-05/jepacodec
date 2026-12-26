#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/workspace/hf_cache
export PYTHONUNBUFFERED=1
D=/workspace/data
O=/workspace/out
mkdir -p "$HF_HOME" "$D/longvideobench" /workspace/stage2_cache "$O"

echo "=== [1/5] Clone & install ($(date -u +%H:%M:%SZ)) ==="
[ -d /workspace/jepacodec/.git ] && git -C /workspace/jepacodec pull --ff-only || git clone https://github.com/mihir-s-05/jepacodec.git /workspace/jepacodec
cd /workspace/jepacodec
export PYTHONPATH=/workspace/jepacodec/src

python3 -c 'from huggingface_hub import HfApi; import transformers, av, hf_transfer; print("READY:", HfApi().whoami()["name"], transformers.__version__, av.__version__)'

echo "=== [2/5] Stage MME+MVBench + LVB(16) ($(date -u +%H:%M:%SZ)) ==="
python3 scripts/stage_real_datasets.py --data-root "$D" --datasets mme_videoocr,mvbench --delete-zips --min-free-gb 10
python3 scripts/stage_longvideobench.py --data-root "$D/longvideobench" --stream-http --max-tar-parts 16 --min-free-gb 15

REF=/workspace/jepacodec/results/stage2_scaleup_a40/data
for rel in longvideobench/manifest_train.jsonl longvideobench/manifest_eval.jsonl mme_videoocr/manifest_dev.jsonl mme_videoocr/manifest_eval_mcq.jsonl mvbench/manifest_dev.jsonl; do
  cp "$REF/$rel" "$D/$rel"
done
python3 -c '
import json
from pathlib import Path
for rel in ("longvideobench/manifest_train.jsonl","longvideobench/manifest_eval.jsonl","mme_videoocr/manifest_dev.jsonl","mme_videoocr/manifest_eval_mcq.jsonl","mvbench/manifest_dev.jsonl"):
    rows = [json.loads(l) for l in (Path("/workspace/data")/rel).read_text().splitlines() if l.strip()]
    miss = sum(1 for r in rows if not Path(r["video_path"]).is_file())
    print(f"VERIFY {rel}: {len(rows)} rows, missing={miss}")
    assert miss == 0
'
df -h /workspace

TRAIN_M="$D/longvideobench/manifest_train.jsonl,$D/mme_videoocr/manifest_dev.jsonl,$D/mvbench/manifest_dev.jsonl"
COMMON=(--train-manifest "$TRAIN_M" --max-per-train-manifest 400 --max-train-examples 1200 --eval-manifest "$D/longvideobench/manifest_eval.jsonl" --max-eval-examples 200 --extra-eval-manifests "mme_mcq=$D/mme_videoocr/manifest_eval_mcq.jsonl" --query-embed-mode contextual --num-frames 64 --epochs 2 --grad-accum 8 --lora-r 16 --lr-lora 5e-5 --lr-bridge 1e-3 --select-on-combined-eval --max-ram-videos 256 --decode-workers 4 --lazy-item-cache --cache-dir /workspace/stage2_cache --seed 0)

echo "=== [3/5] Stage 2 v2: sparse_foveal ($(date -u +%H:%M:%SZ)) ==="
python3 scripts/train_stage2_foveated_vlm.py "${COMMON[@]}" \
  --foveal-mode sparse_foveal --adaptive-ctx-budget \
  --router-warmup-epochs 20 --router-warmup-lr 2e-3 --router-warmup-batch-size 32 \
  --router-phase3-lr-scale 0.0 --out-dir "$O/stage2_v2_sparse_foveal"

echo "=== [4/5] Matched LoRA Uniform Control ($(date -u +%H:%M:%SZ)) ==="
python3 scripts/train_stage2_foveated_vlm.py "${COMMON[@]}" \
  --foveal-mode uniform_dense_ctrl --router-warmup-epochs 0 \
  --out-dir "$O/stage2_v2_uniform_dense_ctrl"

echo "=== [5/5] Done ($(date -u +%H:%M:%SZ)) ==="
touch "$O/DONE"
