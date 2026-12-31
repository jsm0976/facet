# facet Speculative Check — Qwen/Qwen2.5-0.5B-Instruct (fp16) → Qwen/Qwen2.5-7B-Instruct (nf4)

- **Target:** `Qwen/Qwen2.5-7B-Instruct` (`nf4`) · **Draft:** `Qwen/Qwen2.5-0.5B-Instruct` (`fp16`)
- **Shared prompts:** `24` · **Aligned tokens:** `499` · **Cost ratio `c`:** `0.08`
- **Mean Acceptance (`α`):** **`79.29%`** (`p10`: `16.2%`) · **Greedy Match:** `79.76%`
- **Mean KL / TV:** `1.2006` nats / `0.2071`
- **Best Draft Length (`K=5`):** `3.63` tok/step → **`2.59×`** est. speedup

## Speedup by Draft Length `K`

| `K` | Expected Tokens / Step | Est. Speedup (`c=0.08`) |
| ---: | ---: | ---: |
| 4 | 3.315 | **2.51×** |
| 5 | 3.629 | **2.59×** |
| 8 | 4.231 | **2.58×** |

## Acceptance by Category (Lowest First)

| Category | Tokens | Mean `α` | Greedy Match | Mean KL | Est. Speedup (`K=5`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `grammar` | 8 | 40.42% | 50.00% | 7.3385 | 1.19× |
| `citation` | 29 | 58.87% | 62.07% | 3.5832 | 1.66× |
| `refusal` | 52 | 69.79% | 73.08% | 1.6841 | 2.09× |
| `long_ctx` | 98 | 77.58% | 76.53% | 1.3238 | 2.49× |
| `arithmetic` | 191 | 80.32% | 80.63% | 0.9622 | 2.65× |
| `json` | 121 | 90.60% | 90.08% | 0.2924 | 3.40× |
