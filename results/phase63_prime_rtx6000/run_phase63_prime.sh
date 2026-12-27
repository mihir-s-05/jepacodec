#!/usr/bin/env bash
# Prime spot, PyTorch 2.8/CUDA 12.8 on a single RTX PRO 6000.
set -euo pipefail
export HF_HOME=/workspace/hf_cache HF_HUB_ENABLE_HF_TRANSFER=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD/scripts"
mkdir -p /workspace/out /workspace/videos
exec > >(tee -a /workspace/out/run_phase63.log) 2>&1
date -u +"Start %FT%TZ"
python -m pip install -q --no-cache-dir 'transformers==4.57.6' 'huggingface_hub==0.36.2' \
    'accelerate>=1.0,<2' 'av==18.1.1' hf_transfer pillow sentencepiece protobuf einops timm scipy
python -c "from transformers import Qwen3VLForConditionalGeneration; import av, torch, transformers; print('ENV', torch.__version__, av.__version__, transformers.__version__, torch.cuda.get_device_name())"
date -u +"Staging %FT%TZ"
python scripts/eval_phase63_qa.py stage
date -u +"QA %FT%TZ"
python scripts/eval_phase63_qa.py run --output /workspace/out
date -u +"Text query timing %FT%TZ"
python scripts/eval_phase63_qa.py profile --output /workspace/out
date -u +"Done %FT%TZ"
