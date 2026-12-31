# facet Quantization Safety Leaderboard (v3.0)

- **Entries:** `17` · **Verdicts:** SAFE `7` · CAUTION `5` · FRAGILE `2` · COLLAPSED `3`
- **Categories:** text: 9 · reasoning: 2 · tool: 3 · speculative: 1 · moe: 1 · vlm: 1

| Rank | Model | Family | Category | Suite | Quant Config | Mean KL | Top-1 Flip | Acc Δ (pp) | VRAM (MB) | Verdict |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct` | EXAONE | `text` | `ko_v2` | `GGUF Q8_0` | 0.0040 | 0.74% | +0.00 | 2986 | **SAFE** |
| 2 | `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct` | EXAONE | `tool` | `tool_v1` | `nf4` | 0.0049 | 0.34% | -3.33 | 2275 | **SAFE** |
| 3 | `Qwen/Qwen2.5-VL-3B-Instruct` | Qwen2.5-VL | `vlm` | `vlm_synth_12` | `nf4_all (vision+llm)` | 0.0118 | 3.70% | +0.00 | 2467 | **SAFE** |
| 4 | `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct` | EXAONE | `text` | `ko_v2` | `int8` | 0.0168 | 1.76% | +0.00 | 3329 | **SAFE** |
| 5 | `Qwen/Qwen2.5-3B-Instruct` | Qwen2.5 | `tool` | `tool_v1` | `fp16+kv_int4_kivi_sink` | 0.0242 | 0.42% | +0.00 | 5980 | **SAFE** |
| 6 | `Qwen/Qwen2.5-7B-Instruct-GGUF` | Qwen2.5 | `text` | `ko_v2` | `GGUF Q8_0 (official)` | 0.0271 | 1.17% | +0.00 | 7532 | **SAFE** |
| 7 | `EXAONE-2.4B -> EXAONE-7.8B` | EXAONE | `speculative` | `ko_v2` | `fp16 draft -> nf4 target` | 0.3910 | 7.74% | - | 7018 | **SAFE** |
| 8 | `Qwen/Qwen3-1.7B` | Qwen3 | `reasoning` | `ko_v2` | `fp16+kv_int4_kivi_sink` | 0.0415 | 3.21% | -5.00 | 4173 | **CAUTION** |
| 9 | `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct` | EXAONE | `text` | `ko_v2` | `GGUF IQ4_XS (en imatrix)` | 0.0491 | 3.47% | -1.70 | 1823 | **CAUTION** |
| 10 | `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` | EXAONE | `text` | `ko_v2` | `nf4` | 0.0702 | 2.93% | -1.70 | 7018 | **CAUTION** |
| 11 | `Qwen/Qwen2.5-3B-Instruct` | Qwen2.5 | `text` | `ko_v2` | `fp16+kv_int4_kivi_sink` | 0.1023 | 4.70% | +3.40 | 6048 | **CAUTION** |
| 12 | `unsloth/Llama-3.2-3B-Instruct` | Llama-3.2 | `text` | `ko_v2` | `nf4` | 0.1343 | 6.25% | -3.30 | 2383 | **CAUTION** |
| 13 | `ibm-granite/granite-3.1-1b-a400m-instruct` | GraniteMoE | `moe` | `en_v2` | `nf4+experts_int4+router_int4` | 0.1413 | 12.80% | - | 4769 | **FRAGILE** |
| 14 | `Qwen/Qwen2.5-3B-Instruct` | Qwen2.5 | `text` | `ko_v2` | `nf4` | 0.3559 | 11.11% | +3.40 | 2226 | **FRAGILE** |
| 15 | `Qwen/Qwen2.5-3B-Instruct` | Qwen2.5 | `tool` | `tool_v1` | `fp16+kv_int4` | 6.6106 | 52.51% | -76.67 | 5980 | **COLLAPSED** |
| 16 | `Qwen/Qwen2.5-3B-Instruct` | Qwen2.5 | `text` | `ko_v2` | `fp16+kv_int4` | 10.0005 | 79.15% | -60.00 | 6048 | **COLLAPSED** |
| 17 | `Qwen/Qwen3-1.7B` | Qwen3 | `reasoning` | `ko_v2` | `fp16+kv_int4` | 12.6351 | 92.58% | -60.00 | 4173 | **COLLAPSED** |
