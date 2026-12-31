$ErrorActionPreference = "Stop"
$env:PATH = "C:\Users\Administrator\facet\.venv\Scripts;" + $env:PATH
$env:USE_HUB_KERNELS = "NO"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_PROGRESS_BARS = "1"

$Model = "ibm-granite/granite-3.1-1b-a400m-instruct"
$OutDir = "C:\Users\Administrator\facet\runs\v2.30"
$ResDir = "C:\Users\Administrator\facet\results\v2.30"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path $ResDir | Out-Null

$Configs = @(
    @{ Name = "granite_moe_int8"; Args = @("--precision", "int8") },
    @{ Name = "granite_moe_nf4"; Args = @("--precision", "nf4") },
    @{ Name = "granite_moe_nf4_exp_int4_router_fp16"; Args = @("--precision", "nf4", "--experts-quant", "int4", "--protect-routers") },
    @{ Name = "granite_moe_nf4_exp_int4_router_int4"; Args = @("--precision", "nf4", "--experts-quant", "int4", "--router-quant", "int4") }
)

foreach ($cfg in $Configs) {
    $name = $cfg.Name
    Write-Host "=== Running $name ==="
    $cmdArgs = @(
        "moe-scan",
        "--model", $Model,
        "--prompts", "en_v2",
        "--max-prompts", "18",
        "--max-new-tokens", "32",
        "--json-out", "$OutDir\$name.json",
        "--md-out", "$OutDir\$name.md",
        "--html-out", "$OutDir\$name.html"
    ) + $cfg.Args
    facet @cmdArgs
    if ($LASTEXITCODE -ne 0) { throw "moe-scan failed for $name" }
    Copy-Item "$OutDir\$name.json", "$OutDir\$name.md", "$OutDir\$name.html" -Destination $ResDir -Force
}

Write-Host "=== All v2.3.0 MoE scans complete ==="
