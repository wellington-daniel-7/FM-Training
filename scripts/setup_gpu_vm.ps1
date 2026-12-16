# One-time setup of a Windows GPU VM (NVIDIA driver installed). From the repo folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_vm.ps1
# PyTorch on PyPI is CPU-only for Windows, so the CUDA build is installed from pytorch.org.
# -CudaTag picks it (cu128 = CUDA 12.8). `nvidia-smi` shows the highest CUDA version your driver
# supports; see https://pytorch.org/get-started/locally/ for the tags currently published.
param([string]$CudaTag = "cu128")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

Write-Host "== tools =="
git --version
git lfs version
python --version

Write-Host "== python env =="
if (-not (Test-Path .venv)) { python -m venv .venv }
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url "https://download.pytorch.org/whl/$CudaTag"
pip install -r requirements-dev.txt

python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU: try another -CudaTag'; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '|', torch.cuda.get_device_name(0), '| bf16:', torch.cuda.is_bf16_supported(), '| Muon built in:', hasattr(torch.optim, 'Muon'))"

$ErrorActionPreference = "Continue"
python -c "import flash_attn" 2>$null
if ($LASTEXITCODE -eq 0) {
  Write-Host "flash-attn: installed (varlen kernel will be used)"
} else {
  Write-Host "flash-attn: not installed. Packed attention uses the exact PyTorch fallback (same results)."
  Write-Host "  flash-attn has no official Windows wheels; install a prebuilt wheel matching your torch/CUDA to use its kernel."
}
git lfs install | Out-Null

python -c "import boto3; print('AWS identity:', boto3.client('sts').get_caller_identity()['Arn'])" 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host "AWS credentials: not found. Set `$env:AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN, or train from a local copy." }
Write-Host "Setup done. In new PowerShell windows activate with: .\.venv\Scripts\Activate.ps1"
