# facet Speculative Check — Qwen/Qwen2.5-3B-Instruct (fp16+kv_int4_kivi_sink) → Qwen/Qwen2.5-3B-Instruct (fp16)

- **Target:** `Qwen/Qwen2.5-3B-Instruct` (`fp16`) · **Draft:** `Qwen/Qwen2.5-3B-Instruct` (`fp16+kv_int4_kivi_sink`)
- **Shared prompts:** `24` · **Aligned tokens:** `596` · **Cost ratio `c`:** `0.25`
- **Mean Acceptance (`α`):** **`96.13%`** (`p10`: `87.8%`) · **Greedy Match:** `95.47%`
- **Mean KL / TV:** `0.1024` nats / `0.0387`
- **Best Draft Length (`K=8`):** `7.73` tok/step → **`2.58×`** est. speedup

## Speedup by Draft Length `K`

| `K` | Expected Tokens / Step | Est. Speedup (`c=0.25`) |
| ---: | ---: | ---: |
| 4 | 4.628 | **2.31×** |
| 5 | 5.449 | **2.42×** |
| 8 | 7.726 | **2.58×** |

## Acceptance by Category (Lowest First)

| Category | Tokens | Mean `α` | Greedy Match | Mean KL | Est. Speedup (`K=5`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `grammar` | 51 | 91.83% | 88.24% | 0.2261 | 2.18× |
| `arithmetic` | 129 | 95.52% | 96.12% | 0.0866 | 2.39× |
| `long_ctx` | 222 | 96.03% | 94.59% | 0.1480 | 2.42× |
| `refusal` | 44 | 96.78% | 97.73% | 0.0231 | 2.46× |
| `json` | 100 | 98.00% | 98.00% | 0.0205 | 2.54× |
| `citation` | 50 | 98.20% | 98.00% | 0.0473 | 2.55× |
