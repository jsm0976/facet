# facet Speculative Check — Qwen/Qwen2.5-3B-Instruct (fp16+kv_int4) → Qwen/Qwen2.5-3B-Instruct (fp16)

- **Target:** `Qwen/Qwen2.5-3B-Instruct` (`fp16`) · **Draft:** `Qwen/Qwen2.5-3B-Instruct` (`fp16+kv_int4`)
- **Shared prompts:** `24` · **Aligned tokens:** `596` · **Cost ratio `c`:** `0.25`
- **Mean Acceptance (`α`):** **`18.37%`** (`p10`: `0.0%`) · **Greedy Match:** `20.30%`
- **Mean KL / TV:** `9.8066` nats / `0.8163`
- **Best Draft Length (`K=4`):** `1.22` tok/step → **`0.61×`** est. speedup

## Speedup by Draft Length `K`

| `K` | Expected Tokens / Step | Est. Speedup (`c=0.25`) |
| ---: | ---: | ---: |
| 4 | 1.225 | **0.61×** |
| 5 | 1.225 | **0.54×** |
| 8 | 1.225 | **0.41×** |

## Acceptance by Category (Lowest First)

| Category | Tokens | Mean `α` | Greedy Match | Mean KL | Est. Speedup (`K=5`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `refusal` | 44 | 15.79% | 20.45% | 11.4893 | 0.53× |
| `long_ctx` | 222 | 15.99% | 18.02% | 10.0141 | 0.53× |
| `grammar` | 51 | 16.28% | 9.80% | 10.6519 | 0.53× |
| `arithmetic` | 129 | 17.41% | 17.05% | 9.2113 | 0.54× |
| `citation` | 50 | 17.59% | 26.00% | 10.1799 | 0.54× |
| `json` | 100 | 27.48% | 32.00% | 8.7559 | 0.61× |
