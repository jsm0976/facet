# facet compare: `fp16` → `kv_int4_kivi_sink` (Qwen/Qwen2.5-3B-Instruct)

- **Shared prompts:** 30 · **Aligned tokens:** 718
- **Mean / p95 / Max KL:** `0.0242` / `0.0015` / `13.9090` nats
- **Top-1 Flip Rate:** `0.42%` (`3/718`)
- **Throughput:** `18.91` → `166.63` tok/s (`8.81x`) · **VRAM:** `5949.5` → `5980.5` MB (`--0.5%`)

## Breakdown by Category

| Category | n | Mean KL | Max KL | Top-1 Flip Rate | Base Acc | Cand Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tool | 30 | 0.0198 | 13.9090 | 0.42% | 76.7% | - |
