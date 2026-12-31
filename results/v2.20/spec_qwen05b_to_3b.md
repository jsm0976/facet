# facet Speculative Check — Qwen/Qwen2.5-0.5B-Instruct (fp16) → Qwen/Qwen2.5-3B-Instruct (fp16)

- **Target:** `Qwen/Qwen2.5-3B-Instruct` (`fp16`) · **Draft:** `Qwen/Qwen2.5-0.5B-Instruct` (`fp16`)
- **Shared prompts:** `24` · **Aligned tokens:** `596` · **Cost ratio `c`:** `0.15`
- **Mean Acceptance (`α`):** **`77.54%`** (`p10`: `17.8%`) · **Greedy Match:** `78.36%`
- **Mean KL / TV:** `1.4502` nats / `0.2246`
- **Best Draft Length (`K=4`):** `3.20` tok/step → **`2.00×`** est. speedup

## Speedup by Draft Length `K`

| `K` | Expected Tokens / Step | Est. Speedup (`c=0.15`) |
| ---: | ---: | ---: |
| 4 | 3.204 | **2.00×** |
| 5 | 3.484 | **1.99×** |
| 8 | 4.001 | **1.82×** |

## Acceptance by Category (Lowest First)

| Category | Tokens | Mean `α` | Greedy Match | Mean KL | Est. Speedup (`K=5`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `grammar` | 51 | 49.34% | 47.06% | 5.0434 | 1.11× |
| `refusal` | 44 | 62.45% | 65.91% | 3.3505 | 1.43× |
| `citation` | 50 | 71.19% | 76.00% | 1.9409 | 1.73× |
| `long_ctx` | 222 | 81.21% | 81.53% | 0.8350 | 2.17× |
| `arithmetic` | 129 | 83.04% | 84.50% | 1.0332 | 2.26× |
| `json` | 100 | 86.46% | 86.00% | 0.4395 | 2.46× |
