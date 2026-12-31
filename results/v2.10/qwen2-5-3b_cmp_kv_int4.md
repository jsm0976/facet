# facet compare: `fp16` → `kv_int4` (Qwen/Qwen2.5-3B-Instruct)

- **Shared prompts:** 30 · **Aligned tokens:** 718
- **Mean / p95 / Max KL:** `6.6106` / `16.1181` / `16.1181` nats
- **Top-1 Flip Rate:** `52.51%` (`377/718`)
- **Throughput:** `18.91` → `163.21` tok/s (`8.63x`) · **VRAM:** `5949.5` → `5980.5` MB (`--0.5%`)

## Breakdown by Category

| Category | n | Mean KL | Max KL | Top-1 Flip Rate | Base Acc | Cand Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tool | 30 | 6.5196 | 16.1181 | 52.51% | 76.7% | - |
