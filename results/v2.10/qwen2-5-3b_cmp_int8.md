# facet compare: `fp16` → `int8` (Qwen/Qwen2.5-3B-Instruct)

- **Shared prompts:** 30 · **Aligned tokens:** 718
- **Mean / p95 / Max KL:** `0.0079` / `0.0016` / `1.6204` nats
- **Top-1 Flip Rate:** `0.56%` (`4/718`)
- **Throughput:** `18.91` → `97.93` tok/s (`5.18x`) · **VRAM:** `5949.5` → `3412.4` MB (`-42.6%`)

## Breakdown by Category

| Category | n | Mean KL | Max KL | Top-1 Flip Rate | Base Acc | Cand Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tool | 30 | 0.0132 | 1.6204 | 0.56% | 76.7% | - |
