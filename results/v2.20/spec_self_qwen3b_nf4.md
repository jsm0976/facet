# facet Speculative Check — Qwen/Qwen2.5-3B-Instruct (nf4) → Qwen/Qwen2.5-3B-Instruct (fp16)

- **Target:** `Qwen/Qwen2.5-3B-Instruct` (`fp16`) · **Draft:** `Qwen/Qwen2.5-3B-Instruct` (`nf4`)
- **Shared prompts:** `24` · **Aligned tokens:** `596` · **Cost ratio `c`:** `0.25`
- **Mean Acceptance (`α`):** **`90.24%`** (`p10`: `60.5%`) · **Greedy Match:** `89.43%`
- **Mean KL / TV:** `0.4265` nats / `0.0976`
- **Best Draft Length (`K=5`):** `4.71` tok/step → **`2.09×`** est. speedup

## Speedup by Draft Length `K`

| `K` | Expected Tokens / Step | Est. Speedup (`c=0.25`) |
| ---: | ---: | ---: |
| 4 | 4.115 | **2.06×** |
| 5 | 4.713 | **2.09×** |
| 8 | 6.180 | **2.06×** |

## Acceptance by Category (Lowest First)

| Category | Tokens | Mean `α` | Greedy Match | Mean KL | Est. Speedup (`K=5`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `grammar` | 51 | 78.54% | 74.51% | 1.0169 | 1.59× |
| `refusal` | 44 | 87.79% | 88.64% | 0.4890 | 1.97× |
| `citation` | 50 | 90.05% | 92.00% | 0.7349 | 2.08× |
| `long_ctx` | 222 | 90.71% | 89.19% | 0.3643 | 2.12× |
| `arithmetic` | 129 | 91.44% | 92.25% | 0.4086 | 2.16× |
| `json` | 100 | 94.78% | 93.00% | 0.1048 | 2.34× |
