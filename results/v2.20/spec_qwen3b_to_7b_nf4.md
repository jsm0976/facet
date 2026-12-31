# facet Speculative Check — Qwen/Qwen2.5-3B-Instruct (fp16) → Qwen/Qwen2.5-7B-Instruct (nf4)

- **Target:** `Qwen/Qwen2.5-7B-Instruct` (`nf4`) · **Draft:** `Qwen/Qwen2.5-3B-Instruct` (`fp16`)
- **Shared prompts:** `24` · **Aligned tokens:** `499` · **Cost ratio `c`:** `0.25`
- **Mean Acceptance (`α`):** **`85.38%`** (`p10`: `32.2%`) · **Greedy Match:** `85.17%`
- **Mean KL / TV:** `0.9785` nats / `0.1462`
- **Best Draft Length (`K=4`):** `3.74` tok/step → **`1.87×`** est. speedup

## Speedup by Draft Length `K`

| `K` | Expected Tokens / Step | Est. Speedup (`c=0.25`) |
| ---: | ---: | ---: |
| 4 | 3.737 | **1.87×** |
| 5 | 4.191 | **1.86×** |
| 8 | 5.191 | **1.73×** |

## Acceptance by Category (Lowest First)

| Category | Tokens | Mean `α` | Greedy Match | Mean KL | Est. Speedup (`K=5`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `grammar` | 8 | 52.40% | 50.00% | 6.0144 | 0.91× |
| `refusal` | 52 | 77.68% | 84.62% | 1.4581 | 1.55× |
| `citation` | 29 | 78.72% | 79.31% | 2.0068 | 1.59× |
| `long_ctx` | 98 | 83.33% | 77.55% | 1.3667 | 1.77× |
| `arithmetic` | 191 | 87.49% | 87.96% | 0.5487 | 1.96× |
| `json` | 121 | 90.80% | 90.91% | 0.5572 | 2.12× |
