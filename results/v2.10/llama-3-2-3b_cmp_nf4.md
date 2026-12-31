# facet compare: `fp16` → `nf4` (unsloth/Llama-3.2-3B-Instruct)

- **Shared prompts:** 30 · **Aligned tokens:** 768
- **Mean / p95 / Max KL:** `0.0807` / `0.5540` / `2.1963` nats
- **Top-1 Flip Rate:** `3.26%` (`25/768`)
- **Throughput:** `25.09` → `306.02` tok/s (`12.19x`) · **VRAM:** `6210.5` → `2338.2` MB (`-62.4%`)

## Breakdown by Category

| Category | n | Mean KL | Max KL | Top-1 Flip Rate | Base Acc | Cand Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tool | 30 | 0.0496 | 2.1963 | 3.26% | 63.3% | - |
