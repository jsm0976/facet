$ErrorActionPreference = "Stop"
$env:PATH = "C:\Users\Administrator\facet\.venv\Scripts;" + $env:PATH
$env:USE_HUB_KERNELS = "NO"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_PROGRESS_BARS = "1"

$OutDir = "C:\Users\Administrator\facet\runs\v2.40"
$ResDir = "C:\Users\Administrator\facet\results\v2.40"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path $ResDir | Out-Null

Write-Host "=== Generating 12 synthetic VLM diagnostic PNGs ==="
python C:\Users\Administrator\facet\scripts\build_vlm_diagnostic.py --out-dir $OutDir
if ($LASTEXITCODE -ne 0) { throw "build_vlm_diagnostic failed" }

Write-Host "=== Running facet vlm-audit on Qwen/Qwen2.5-VL-3B-Instruct ==="
facet vlm-audit `
    --model "Qwen/Qwen2.5-VL-3B-Instruct" `
    --manifest "$OutDir\vlm_manifest.jsonl" `
    --max-new-tokens 48 `
    --json-out "$OutDir\qwen2-5-vl-3b_vlm.json" `
    --md-out "$OutDir\qwen2-5-vl-3b_vlm.md" `
    --html-out "$OutDir\qwen2-5-vl-3b_vlm.html"
if ($LASTEXITCODE -ne 0) { throw "vlm-audit failed" }

Copy-Item "$OutDir\qwen2-5-vl-3b_vlm.json", "$OutDir\qwen2-5-vl-3b_vlm.md", "$OutDir\qwen2-5-vl-3b_vlm.html" -Destination $ResDir -Force
Write-Host "=== v2.4.0 VLM ablation complete ==="
