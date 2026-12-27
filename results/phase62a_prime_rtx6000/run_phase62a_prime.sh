#!/usr/bin/env bash
# Run from the root of the minimal source archive on the Prime PyTorch 2.8.0 CUDA 12.8 image.
set -euo pipefail
export HF_HOME=/workspace/hf_cache HF_HUB_ENABLE_HF_TRANSFER=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD/scripts"
mkdir -p /workspace/out /workspace/videos
exec > >(tee -a /workspace/out/run_phase62a.log) 2>&1
date -u +"Start %FT%TZ"
python -m pip install -q --no-cache-dir 'transformers==4.57.6' 'huggingface_hub==0.36.2' \
    'accelerate>=1.0,<2' 'av==18.1.1' hf_transfer pillow
python -c "from transformers import Qwen3VLForConditionalGeneration; import av, torch, transformers; print('ENV', torch.__version__, av.__version__, transformers.__version__, torch.cuda.get_device_name())"
date -u +"Staging %FT%TZ"
python scripts/eval_phase62a_verifier.py stage --videos /workspace/videos
date -u +"Inference %FT%TZ"
python scripts/eval_phase62a_verifier.py run --videos /workspace/videos --output /workspace/out "$@"
date -u +"Done %FT%TZ"
