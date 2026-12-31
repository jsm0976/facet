# facet compare: `fp16` → `nf4` (Qwen/Qwen2.5-3B-Instruct)

- **Shared prompts:** 30 · **Aligned tokens:** 718
- **Mean / p95 / Max KL:** `0.0447` / `0.0114` / `4.3910` nats
- **Top-1 Flip Rate:** `1.39%` (`10/718`)
- **Throughput:** `18.91` → `255.73` tok/s (`13.52x`) · **VRAM:** `5949.5` → `2121.7` MB (`-64.3%`)

## Breakdown by Category

| Category | n | Mean KL | Max KL | Top-1 Flip Rate | Base Acc | Cand Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tool | 30 | 0.0518 | 4.3910 | 1.39% | 76.7% | - |
