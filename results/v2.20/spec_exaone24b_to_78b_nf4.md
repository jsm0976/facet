# facet Speculative Check — LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct (fp16) → LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct (nf4)

- **Target:** `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` (`nf4`) · **Draft:** `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct` (`fp16`)
- **Shared prompts:** `24` · **Aligned tokens:** `646` · **Cost ratio `c`:** `0.3`
- **Mean Acceptance (`α`):** **`90.75%`** (`p10`: `60.5%`) · **Greedy Match:** `92.26%`
- **Mean KL / TV:** `0.3910` nats / `0.0925`
- **Best Draft Length (`K=5`):** `4.77` tok/step → **`1.91×`** est. speedup

## Speedup by Draft Length `K`

| `K` | Expected Tokens / Step | Est. Speedup (`c=0.3`) |
| ---: | ---: | ---: |
| 4 | 4.156 | **1.89×** |
| 5 | 4.772 | **1.91×** |
| 8 | 6.297 | **1.85×** |

## Acceptance by Category (Lowest First)

| Category | Tokens | Mean `α` | Greedy Match | Mean KL | Est. Speedup (`K=5`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `citation` | 26 | 67.21% | 69.23% | 1.9299 | 1.11× |
| `grammar` | 60 | 80.90% | 86.67% | 1.0329 | 1.51× |
| `long_ctx` | 151 | 85.69% | 88.08% | 0.5448 | 1.69× |
| `arithmetic` | 256 | 93.55% | 93.75% | 0.2198 | 2.04× |
| `refusal` | 12 | 95.36% | 100.00% | 0.0492 | 2.14× |
| `json` | 141 | 99.21% | 100.00% | 0.0093 | 2.35× |
