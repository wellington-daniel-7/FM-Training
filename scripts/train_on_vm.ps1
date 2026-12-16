# Train on the Windows GPU VM with configs\gpu.yaml:
#   data (S3 or local folder) -> preprocess -> pre-train -> fine-tune -> artifacts\<run_id>\
#   -> pushed to the GitHub artifacts repo (and S3 if -ArtifactsS3 is given).
#
#   powershell -ExecutionPolicy Bypass -File scripts\train_on_vm.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\train_on_vm.ps1 -Source "$HOME\Desktop\batch3_data_10k"
#   ... -Extra "--set","bank10k.task=fraud"          (any config override)
param(
  [string]$Source = "s3://ld-paypalb1-data-448049797912/Learning and Development/Batches/batch3_data_10k",
  [string]$ArtifactsS3 = "",
  [string]$RunId = ("pragma-" + (Get-Date -Format "yyyyMMdd-HHmmss")),
  [string[]]$Extra = @()
)
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\Activate.ps1

$pyargs = @("-m", "pragma.pipeline", "--config", "configs/gpu.yaml",
            "--set", "data.source=$Source", "--run-id", $RunId)
if ($ArtifactsS3) { $pyargs += @("--set", "artifacts.s3_uri=$ArtifactsS3") }
$pyargs += $Extra

$ErrorActionPreference = "Continue"   # warnings on stderr must not stop the run
python @pyargs *>&1 | Tee-Object -FilePath "train-$RunId.log"
