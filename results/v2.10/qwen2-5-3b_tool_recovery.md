# facet v2.1.0 tool_v1 — Qwen2.5-3B-Instruct

| Model | Config | Mean KL | Δ KL vs Uniform | p95 KL | Max KL | Top-1 Flip | Δ Flip | Free-Gen Acc | Peak VRAM | Δ VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-3B-Instruct` | `int8` | 0.0079 | — | 0.0016 | 1.62 | 0.56% (4) | — | 83.3% | 3412 MB | — |
| `Qwen2.5-3B-Instruct` | `nf4` | 0.0447 | +465.1% | 0.0114 | 4.39 | 1.39% (10) | +0.84 pp | 83.3% | 2122 MB | -1291 MB |
| `Qwen2.5-3B-Instruct` | `fp16+kv_int4` | 6.6106 | +83388.7% | 16.1181 | 16.12 | 52.51% (377) | +51.95 pp | 0.0% | 5980 MB | +2568 MB |
| `Qwen2.5-3B-Instruct` | `fp16+kv_int4_kivi_sink` | 0.0242 | +205.6% | 0.0015 | 13.91 | 0.42% (3) | -0.14 pp | 76.7% | 5980 MB | +2568 MB |
