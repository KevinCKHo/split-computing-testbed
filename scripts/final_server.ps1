<#
Final-report reruns, SERVER laptop (RTX 4060). Run in the repo folder with the venv active.

  .\scripts\final_server.ps1 -Step validate     # 1. GPU baseline validation (server not running)
  .\scripts\final_server.ps1 -Step serve        # 2. start the server for the edge runs (leave it open)
  .\scripts\final_server.ps1 -Step serve -KeepWarmMs 20   # optional: server kept clocked up between requests

Before step 1: AC power plugged in, Windows power mode "Best performance", NVIDIA Control
Panel > Manage 3D settings > Program settings > python.exe: "Prefer maximum performance" and
"High-performance NVIDIA processor". Close games, browsers, OneDrive.
#>
param([ValidateSet("validate", "serve")][string]$Step = "validate", [double]$KeepWarmMs = 0, [int]$Port = 50051)
$ErrorActionPreference = "Stop"
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
New-Item -ItemType Directory -Force results\final | Out-Null

if ($Step -eq "validate") {
    python -c "import torch; print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'available', torch.cuda.is_available())"
    nvidia-smi
    # cold-ish default run, then with cuDNN autotuning
    python scripts\validate_gpu.py --gaps 0 50 100 400 1000
    python scripts\validate_gpu.py --cudnn-benchmark --gaps 0 400
    Write-Host "Done. Send results\gpu_validation\* (summary.csv, env.json, nvidia_smi.csv) back for the report."
}
else {
    $tag = if ($KeepWarmMs -gt 0) { "keepwarm$KeepWarmMs" } else { "default" }
    python -m splitbench.server --host 0.0.0.0 --port $Port --keep-warm-ms $KeepWarmMs `
        --gpu-log "results\final\server_gpu_${tag}_$stamp.csv" --env-log results\final\server_env.jsonl
}
