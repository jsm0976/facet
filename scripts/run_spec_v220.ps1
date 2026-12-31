$ErrorActionPreference = "Stop"
$env:PATH = "C:\Users\Administrator\facet\.venv\Scripts;" + $env:PATH
$env:USE_HUB_KERNELS = "NO"
$env:PYTHONUNBUFFERED = "1"
Set-Location C:\Users\Administrator\facet

$OutDir = "runs\v2.20"
$ResDir = "results\v2.20"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path $ResDir | Out-Null

# 1. Balanced 24-prompt ko_v2 slice (4 per category)
$SubsetScript = "C:\Users\Administrator\.gemini\antigravity\brain\58a907ec-1165-4ce7-8e71-a51bc0636dab\scratch\make_ko24.py"
@"
import json
from collections import defaultdict
from pathlib import Path
from facet.suites import resolve_suite_path

src = resolve_suite_path("ko_v2")
buckets = defaultdict(list)
for line in src.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    if len(buckets[r["category"]]) < 4:
        buckets[r["category"]].append(r)

rows = []
for c in sorted(buckets):
    rows.extend(buckets[c])
Path("runs/v2.20/ko_v2_24q.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
print(f"wrote ko_v2_24q.jsonl ({len(rows)} prompts)")
"@ | Set-Content -Path $SubsetScript -Encoding UTF8
python $SubsetScript
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 2. Self-Speculative (Qwen2.5-3B fp16 Target <- nf4 / kv_int4 / kv_int4_kivi_sink Draft)
Write-Host "=== [1/3] Self-Speculative Qwen2.5-3B (fp16 target <- quant drafts) ==="
facet run-hf --model Qwen/Qwen2.5-3B-Instruct --prompts "$OutDir\ko_v2_24q.jsonl" --precision fp16 --max-new-tokens 64 --out "$OutDir\qwen3b_tgt_fp16.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet run-hf --model Qwen/Qwen2.5-3B-Instruct --prompts "$OutDir\ko_v2_24q.jsonl" --precision nf4 --teacher-forcing-from "$OutDir\qwen3b_tgt_fp16.jsonl" --out "$OutDir\qwen3b_dft_nf4.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet run-hf --model Qwen/Qwen2.5-3B-Instruct --prompts "$OutDir\ko_v2_24q.jsonl" --precision fp16 --kv-cache int4 --teacher-forcing-from "$OutDir\qwen3b_tgt_fp16.jsonl" --out "$OutDir\qwen3b_dft_kv4.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet run-hf --model Qwen/Qwen2.5-3B-Instruct --prompts "$OutDir\ko_v2_24q.jsonl" --precision fp16 --kv-cache int4_kivi_sink --teacher-forcing-from "$OutDir\qwen3b_tgt_fp16.jsonl" --out "$OutDir\qwen3b_dft_kivi.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

facet spec-check "$OutDir\qwen3b_tgt_fp16.jsonl" "$OutDir\qwen3b_dft_nf4.jsonl" --cost-ratio 0.25 --md-out "$ResDir\spec_self_qwen3b_nf4.md" --html-out "$ResDir\spec_self_qwen3b_nf4.html" --json-out "$ResDir\spec_self_qwen3b_nf4.json"
facet spec-check "$OutDir\qwen3b_tgt_fp16.jsonl" "$OutDir\qwen3b_dft_kv4.jsonl" --cost-ratio 0.25 --md-out "$ResDir\spec_self_qwen3b_kv4.md" --html-out "$ResDir\spec_self_qwen3b_kv4.html"
facet spec-check "$OutDir\qwen3b_tgt_fp16.jsonl" "$OutDir\qwen3b_dft_kivi.jsonl" --cost-ratio 0.25 --md-out "$ResDir\spec_self_qwen3b_kivi.md" --html-out "$ResDir\spec_self_qwen3b_kivi.html"

# 3. Cross-size Qwen2.5 (0.5B fp16 draft -> 3B fp16 target AND 0.5B / 3B fp16 drafts -> 7B nf4 target)
Write-Host "=== [2/3] Cross-size Qwen2.5 (0.5B -> 3B fp16, 0.5B/3B -> 7B nf4) ==="
facet run-hf --model Qwen/Qwen2.5-0.5B-Instruct --prompts "$OutDir\ko_v2_24q.jsonl" --precision fp16 --teacher-forcing-from "$OutDir\qwen3b_tgt_fp16.jsonl" --out "$OutDir\qwen05b_dft_for_3b.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet spec-check "$OutDir\qwen3b_tgt_fp16.jsonl" "$OutDir\qwen05b_dft_for_3b.jsonl" --cost-ratio 0.15 --md-out "$ResDir\spec_qwen05b_to_3b.md" --html-out "$ResDir\spec_qwen05b_to_3b.html" --json-out "$ResDir\spec_qwen05b_to_3b.json"

facet run-hf --model Qwen/Qwen2.5-7B-Instruct --prompts "$OutDir\ko_v2_24q.jsonl" --precision nf4 --max-new-tokens 64 --out "$OutDir\qwen7b_tgt_nf4.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet run-hf --model Qwen/Qwen2.5-0.5B-Instruct --prompts "$OutDir\ko_v2_24q.jsonl" --precision fp16 --teacher-forcing-from "$OutDir\qwen7b_tgt_nf4.jsonl" --out "$OutDir\qwen05b_dft_for_7b.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet run-hf --model Qwen/Qwen2.5-3B-Instruct --prompts "$OutDir\ko_v2_24q.jsonl" --precision fp16 --teacher-forcing-from "$OutDir\qwen7b_tgt_nf4.jsonl" --out "$OutDir\qwen3b_dft_for_7b.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet spec-check "$OutDir\qwen7b_tgt_nf4.jsonl" "$OutDir\qwen05b_dft_for_7b.jsonl" --cost-ratio 0.08 --md-out "$ResDir\spec_qwen05b_to_7b_nf4.md" --html-out "$ResDir\spec_qwen05b_to_7b_nf4.html"
facet spec-check "$OutDir\qwen7b_tgt_nf4.jsonl" "$OutDir\qwen3b_dft_for_7b.jsonl" --cost-ratio 0.25 --md-out "$ResDir\spec_qwen3b_to_7b_nf4.md" --html-out "$ResDir\spec_qwen3b_to_7b_nf4.html"

# 4. Cross-size EXAONE-3.5 (2.4B fp16 draft -> 7.8B nf4 target, native)
Write-Host "=== [3/3] Cross-size EXAONE-3.5 (2.4B fp16 -> 7.8B nf4, native) ==="
facet run-hf --model LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct --prompts "$OutDir\ko_v2_24q.jsonl" --precision nf4 --max-new-tokens 64 --out "$OutDir\exaone78b_tgt_nf4.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet run-hf --model LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct --prompts "$OutDir\ko_v2_24q.jsonl" --precision fp16 --teacher-forcing-from "$OutDir\exaone78b_tgt_nf4.jsonl" --out "$OutDir\exaone24b_dft_for_78b.jsonl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
facet spec-check "$OutDir\exaone78b_tgt_nf4.jsonl" "$OutDir\exaone24b_dft_for_78b.jsonl" --cost-ratio 0.30 --md-out "$ResDir\spec_exaone24b_to_78b_nf4.md" --html-out "$ResDir\spec_exaone24b_to_78b_nf4.html" --json-out "$ResDir\spec_exaone24b_to_78b_nf4.json"

Write-Host "=== ALL v2.2.0 SPEC-CHECK RUNS COMPLETE ==="
Get-ChildItem $ResDir | Select-Object Name, Length | Format-Table -AutoSize
