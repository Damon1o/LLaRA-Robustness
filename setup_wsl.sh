#!/usr/bin/env bash
# One-time setup for the LLaRA robustness study on an RTX 50-series GPU
# (target: RTX 5060 8 GB) inside WSL2 Ubuntu.
#
# Before running:
#   1. Windows: install the latest NVIDIA Game Ready or Studio driver
#      (do NOT install a CUDA driver inside WSL; Windows' driver is shared).
#   2. PowerShell (admin):  wsl --install -d Ubuntu-22.04   then reboot and open Ubuntu.
#   3. In Ubuntu, check the GPU is visible:  nvidia-smi
#   4. Install Miniconda: https://docs.anaconda.com/miniconda/
#   5. Clone this repo inside WSL's home folder, ~/ (not /mnt/c/: the Windows drive is slow from WSL)
#
# Then:  bash ~/LLaRA-Robustness/setup_wsl.sh
#
# Why this differs from LLaRA's README:
#   * RTX 50-series (Blackwell, sm_120) needs PyTorch >= 2.7 built with CUDA 12.8.
#     LLaRA pins torch 2.1.2, which cannot use these cards at all.
#   * So LLaVA is installed with --no-deps and its other pins added by hand.
#   * flash-attention is skipped (hard to build for sm_120; not needed).
#   * The model runs in 4-bit (bitsandbytes NF4) to fit in 8 GB (8-bit needs ~9 GB).

set -euo pipefail
PROJECT="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HOME/llara-work}"
mkdir -p "$WORK" && cd "$WORK"

# Skipped when already installed, so no sudo password is needed on a re-run
dpkg -s git build-essential libgl1 libglib2.0-0 >/dev/null 2>&1 || \
    { sudo apt-get update && sudo apt-get install -y git build-essential libgl1 libglib2.0-0; }

source "$(conda info --base)/etc/profile.d/conda.sh"
# conda-forge only: fresh Miniconda blocks its default channels until you accept Anaconda's
# Terms of Service. Skipped if the env exists, so this script is safe to re-run.
conda env list | grep -E '^llara\s' >/dev/null || \
    conda create -n llara --override-channels -c conda-forge python=3.10 -y
conda activate llara

# Old pip/setuptools first: gym 0.21 (needed by VIMA-Bench) will not install otherwise
pip install 'pip<24.1' 'setuptools<66' 'wheel<0.40'

# PyTorch for Blackwell
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

# LLaRA + its LLaVA fork, without the torch 2.1.2 pin
[ -d LLaRA ] || git clone https://github.com/LostXine/LLaRA.git
pip install --no-deps -e LLaRA/train-llava
# Fix a line that drops the last object from every scene description in hsd mode (see README)
grep -q "'</?scene>'" LLaRA/eval/vima_utils.py || git -C LLaRA apply "$PROJECT/llara_scene_fix.patch"
pip install transformers==4.37.2 tokenizers==0.15.1 sentencepiece==0.1.99 shortuuid \
    accelerate==0.21.0 peft==0.10.0 bitsandbytes==0.51.0 einops==0.6.1 einops-exts==0.0.4 \
    timm==0.6.13 protobuf scipy matplotlib pytest

# VIMA-Bench
[ -d VimaBench ] || git clone https://github.com/vimalabs/VimaBench
pip install --no-build-isolation gym==0.21.0
pip install --no-build-isolation -e VimaBench
pip install 'numpy<2' 'opencv-python<4.11'

# The pretrained LLaRA model (~14 GB download)
pip install huggingface_hub
huggingface-cli download variante/llava-1.5-7b-llara-D-inBC-Aux-B-VIMA-80k \
    --local-dir LLaRA/checkpoints/llava-1.5-7b-llara-D-inBC-Aux-B-VIMA-80k

# This project's scripts go next to LLaRA's eval script
cp "$PROJECT"/{perturb.py,eval_robust.py,run_sweep.py,run_logged.py} LLaRA/eval/

# Checks
python - <<'EOF'
import torch
print("torch", torch.__version__, "CUDA", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
assert "sm_120" in torch.cuda.get_arch_list(), "This PyTorch build cannot use RTX 50-series cards"
x = torch.randn(1024, 1024, device="cuda"); print("GPU math ok:", float((x @ x).sum()) != 0)
import bitsandbytes as bnb, torch.nn as nn
lin = bnb.nn.Linear8bitLt(64, 64, has_fp16_weights=False).cuda()
print("bitsandbytes 8-bit ok:", lin(torch.randn(2, 64, device="cuda", dtype=torch.float16)).shape)
lin4 = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.float16, quant_type="nf4").cuda()
print("bitsandbytes 4-bit ok:", lin4(torch.randn(2, 64, device="cuda", dtype=torch.float16)).shape)
EOF
cd "$PROJECT" && python -m pytest tests -q

echo
echo "Setup done. Next (README step 1):"
echo "  conda activate llara && cd $WORK/LLaRA/eval"
echo "  python3 eval_robust.py --model-path ../checkpoints/llava-1.5-7b-llara-D-inBC-Aux-B-VIMA-80k --partition L1 --num-env 1"
