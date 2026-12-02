<#
.SYNOPSIS
Sets up the motion environment the recorded-motion and movement-AI tools run in (README, "Recorded Motion And The Movement AI").

.DESCRIPTION
Makes `.venv_motion` beside the main checkout's other folders (shared by its worktrees), with Python 3.12 and:
  - PyTorch with CUDA, from PyTorch's own package index (download.pytorch.org, cu128);
  - Meta's Sapiens2 (https://github.com/facebookresearch/sapiens2, its own Sapiens2 License: royalty-free, no
    noncommercial clause), cloned into .venv_motion\src and installed from there, and its 0.4B pose model from
    Hugging Face (1.7 GB, not gated) into .venv_motion\models\pose;
  - c3d (motion capture files), yt-dlp (videos), huggingface_hub.
Each part is skipped when it is already there. Nothing is installed outside .venv_motion, which uv's own .gitignore
keeps out of git. Needs uv and git; an NVIDIA GPU makes tracking and training fast, and both run on the CPU too.

.EXAMPLE
.\tools\motion\setup.ps1
#>
$ErrorActionPreference = 'Stop'
$common = (git -C $PSScriptRoot rev-parse --path-format=absolute --git-common-dir).Trim()
$root = Split-Path $common -Parent
$venv = Join-Path $root '.venv_motion'
$py = Join-Path $venv 'Scripts\python.exe'

if (-not (Test-Path $py)) {
    uv venv $venv --python 3.12
}
& $py -c "import torch" 2>$null
if ($LASTEXITCODE -ne 0) {
    uv pip install --python $py --compile-bytecode torch torchvision --index-url https://download.pytorch.org/whl/cu128
}
$sapiens = Join-Path $venv 'src\sapiens2'
if (-not (Test-Path $sapiens)) {
    New-Item -ItemType Directory -Force (Join-Path $venv 'src') | Out-Null
    git clone --depth 1 https://github.com/facebookresearch/sapiens2 $sapiens
}
uv pip install --python $py --compile-bytecode -e $sapiens c3d yt-dlp huggingface_hub
$model = Join-Path $venv 'models\pose\sapiens2_0.4b_pose.safetensors'
if (-not (Test-Path $model)) {
    & $py -c "from huggingface_hub import hf_hub_download; hf_hub_download('facebook/sapiens2-pose-0.4b', 'sapiens2_0.4b_pose.safetensors', local_dir=r'$(Join-Path $venv 'models\pose')')"
}
& $py -c "import torch; print('torch', torch.__version__, 'GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
Write-Host "Motion environment ready: $venv"
