#!/usr/bin/env bash
# One-time setup of a Linux GPU VM (Ubuntu, NVIDIA driver already installed).
#   bash scripts/setup_gpu_vm.sh
# PyTorch from PyPI ships with CUDA. To pick a specific CUDA build instead, set
# TORCH_INDEX_URL, e.g. TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "== system packages =="
if command -v apt-get >/dev/null; then
  sudo apt-get update -y
  sudo apt-get install -y git git-lfs python3-venv python3-pip tmux
fi
git lfs install

echo "== python env =="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  pip install torch --index-url "$TORCH_INDEX_URL"
fi
pip install -r requirements-dev.txt

python - <<'EOF'
import torch
assert torch.cuda.is_available(), "PyTorch cannot see the GPU: check the driver / CUDA build"
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0),
      "| bf16:", torch.cuda.is_bf16_supported())
EOF

echo "== checks =="
aws sts get-caller-identity >/dev/null 2>&1 && echo "AWS credentials: OK" \
  || echo "AWS credentials: NOT FOUND (attach an IAM role to the VM or run 'aws configure')"
git ls-remote https://github.com/ujjwalps/FM-Training-Team3-Wellington.git >/dev/null 2>&1 \
  && echo "artifacts repo reachable (push needs credentials: 'gh auth login' or an SSH key)" \
  || echo "artifacts repo NOT reachable"
echo "Setup done. Activate with: source .venv/bin/activate"
