$ErrorActionPreference = "Stop"
$env:PATH = "C:\Users\Administrator\facet\.venv\Scripts;" + $env:PATH
$env:USE_HUB_KERNELS = "NO"
$env:PYTHONUNBUFFERED = "1"
Set-Location C:\Users\Administrator\facet

$OutDir = "runs\v2.10"
$ResDir = "results\v2.10"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path $ResDir | Out-Null

# 1. Qwen2.5-3B-Instruct (fp16, int8, nf4, kv_int4, kv_int4_kivi_sink)
Write-Host "=== [1/3] Qwen2.5-3B-Instruct tool_v1 (30q) ==="
facet run-hf --model Qwen/Qwen2.5-3B-Instruct --prompts tool_v1 --precision fp16 --max-new-tokens 96 --out "$OutDir\qwen2-5-3b_fp16.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
foreach ($p in @("int8", "nf4")) {
  facet run-hf --model Qwen/Qwen2.5-3B-Instruct --prompts tool_v1 --precision $p --max-new-tokens 96 --out "$OutDir\qwen2-5-3b_${p}_free.jsonl"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  facet run-hf --model Qwen/Qwen2.5-3B-Instruct --prompts tool_v1 --precision $p --teacher-forcing-from "$OutDir\qwen2-5-3b_fp16.jsonl" --out "$OutDir\qwen2-5-3b_${p}_tf.jsonl"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  facet tool-audit "$OutDir\qwen2-5-3b_fp16.jsonl" "$OutDir\qwen2-5-3b_${p}_free.jsonl" --cand-tf "$OutDir\qwen2-5-3b_${p}_tf.jsonl" --out "$ResDir\qwen2-5-3b_tool_${p}.md"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  facet compare "$OutDir\qwen2-5-3b_fp16.jsonl" "$OutDir\qwen2-5-3b_${p}_tf.jsonl" --label-a fp16 --label-b $p --out "$ResDir\qwen2-5-3b_cmp_${p}.md"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
foreach ($kv in @("int4", "int4_kivi_sink")) {
  facet run-hf --model Qwen/Qwen2.5-3B-Instruct --prompts tool_v1 --precision fp16 --kv-cache $kv --max-new-tokens 96 --out "$OutDir\qwen2-5-3b_kv_${kv}_free.jsonl"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  facet run-hf --model Qwen/Qwen2.5-3B-Instruct --prompts tool_v1 --precision fp16 --kv-cache $kv --teacher-forcing-from "$OutDir\qwen2-5-3b_fp16.jsonl" --out "$OutDir\qwen2-5-3b_kv_${kv}_tf.jsonl"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  facet tool-audit "$OutDir\qwen2-5-3b_fp16.jsonl" "$OutDir\qwen2-5-3b_kv_${kv}_free.jsonl" --cand-tf "$OutDir\qwen2-5-3b_kv_${kv}_tf.jsonl" --out "$ResDir\qwen2-5-3b_tool_kv_${kv}.md"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  facet compare "$OutDir\qwen2-5-3b_fp16.jsonl" "$OutDir\qwen2-5-3b_kv_${kv}_tf.jsonl" --label-a fp16 --label-b "kv_${kv}" --out "$ResDir\qwen2-5-3b_cmp_kv_${kv}.md"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
facet recovery --baseline "$OutDir\qwen2-5-3b_fp16.jsonl" --prompts tool_v1 `
  --run "int8=$OutDir\qwen2-5-3b_int8_tf.jsonl,$OutDir\qwen2-5-3b_int8_free.jsonl" `
  --run "nf4=$OutDir\qwen2-5-3b_nf4_tf.jsonl,$OutDir\qwen2-5-3b_nf4_free.jsonl" `
  --run "fp16+kv_int4=$OutDir\qwen2-5-3b_kv_int4_tf.jsonl,$OutDir\qwen2-5-3b_kv_int4_free.jsonl" `
  --run "fp16+kv_int4_kivi_sink=$OutDir\qwen2-5-3b_kv_int4_kivi_sink_tf.jsonl,$OutDir\qwen2-5-3b_kv_int4_kivi_sink_free.jsonl" `
  --title "facet v2.1.0 tool_v1 — Qwen2.5-3B-Instruct" --out "$ResDir\qwen2-5-3b_tool_recovery.md"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 2. EXAONE-3.5-2.4B-Instruct (native)
Write-Host "=== [2/3] EXAONE-3.5-2.4B-Instruct tool_v1 (30q, native) ==="
facet run-hf --model LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct --prompts tool_v1 --precision fp16 --max-new-tokens 96 --out "$OutDir\exaone-2-4b_fp16.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
foreach ($p in @("int8", "nf4")) {
  facet run-hf --model LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct --prompts tool_v1 --precision $p --max-new-tokens 96 --out "$OutDir\exaone-2-4b_${p}_free.jsonl"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  facet run-hf --model LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct --prompts tool_v1 --precision $p --teacher-forcing-from "$OutDir\exaone-2-4b_fp16.jsonl" --out "$OutDir\exaone-2-4b_${p}_tf.jsonl"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  facet tool-audit "$OutDir\exaone-2-4b_fp16.jsonl" "$OutDir\exaone-2-4b_${p}_free.jsonl" --cand-tf "$OutDir\exaone-2-4b_${p}_tf.jsonl" --out "$ResDir\exaone-2-4b_tool_${p}.md"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
facet recovery --baseline "$OutDir\exaone-2-4b_fp16.jsonl" --prompts tool_v1 `
  --run "int8=$OutDir\exaone-2-4b_int8_tf.jsonl,$OutDir\exaone-2-4b_int8_free.jsonl" `
  --run "nf4=$OutDir\exaone-2-4b_nf4_tf.jsonl,$OutDir\exaone-2-4b_nf4_free.jsonl" `
  --title "facet v2.1.0 tool_v1 — EXAONE-3.5-2.4B-Instruct" --out "$ResDir\exaone-2-4b_tool_recovery.md"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 3. Llama-3.2-3B-Instruct
Write-Host "=== [3/3] Llama-3.2-3B-Instruct tool_v1 (30q) ==="
facet run-hf --model unsloth/Llama-3.2-3B-Instruct --prompts tool_v1 --precision fp16 --max-new-tokens 96 --out "$OutDir\llama-3-2-3b_fp16.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet run-hf --model unsloth/Llama-3.2-3B-Instruct --prompts tool_v1 --precision nf4 --max-new-tokens 96 --out "$OutDir\llama-3-2-3b_nf4_free.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet run-hf --model unsloth/Llama-3.2-3B-Instruct --prompts tool_v1 --precision nf4 --teacher-forcing-from "$OutDir\llama-3-2-3b_fp16.jsonl" --out "$OutDir\llama-3-2-3b_nf4_tf.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet tool-audit "$OutDir\llama-3-2-3b_fp16.jsonl" "$OutDir\llama-3-2-3b_nf4_free.jsonl" --cand-tf "$OutDir\llama-3-2-3b_nf4_tf.jsonl" --out "$ResDir\llama-3-2-3b_tool_nf4.md"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet compare "$OutDir\llama-3-2-3b_fp16.jsonl" "$OutDir\llama-3-2-3b_nf4_tf.jsonl" --label-a fp16 --label-b nf4 --out "$ResDir\llama-3-2-3b_cmp_nf4.md"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== ALL v2.1.0 TOOL_V1 RUNS COMPLETE ==="
Get-ChildItem $ResDir | Select-Object Name, Length | Format-Table -AutoSize
