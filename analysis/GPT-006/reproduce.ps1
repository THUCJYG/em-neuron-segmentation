# Restore data and the v3 checkpoint first. New runs require unused output paths.
$ErrorActionPreference = "Stop"
$runtime = Join-Path $env:USERPROFILE "miniconda3/envs/pytorch"
$python = Join-Path $runtime "python.exe"
$env:Path = "$runtime;$runtime/Library/bin;$env:Path"
$env:PYTHONPATH = Join-Path $env:LOCALAPPDATA "baseline-eval-deps"
$env:PYTHONUTF8 = "1"
Push-Location (Resolve-Path (Join-Path $PSScriptRoot "../.."))
try {
    if ((Test-Path runs/gpt_v4_cosine) -or (Test-Path runs/gpt_v4_final)) {
        throw "Use new v4 output directories in a clean copy."
    }
    & $python -u baseline/train.py --cosine-lr --out runs/gpt_v4_cosine --architecture residual_unet --aux-weight 0.3 --dice-weight 0.5 --long-weight 0.3 |
        Tee-Object runs/gpt_v4_cosine.log
    if ($LASTEXITCODE) { throw "Training failed" }
    & $python baseline/evaluate.py --checkpoint runs/gpt_v4_cosine/best.pt --split val --out runs/gpt_v4_cosine/val
    if ($LASTEXITCODE) { throw "Raw evaluation failed" }
    & $python analysis/GPT-006/run_comparison.py
    if ($LASTEXITCODE) { throw "Selection failed" }
    & $python baseline/evaluate.py --checkpoint runs/gpt_v4_final/best.pt --out runs/gpt_v4_final/val --split val
    if ($LASTEXITCODE) { throw "Release evaluation failed" }
    & $python analysis/GPT-006/verify_release.py
    if ($LASTEXITCODE) { throw "Verification failed" }
}
finally {
    Pop-Location
}
