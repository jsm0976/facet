# facet VLM Vision-vs-LLM Ablation — Qwen/Qwen2.5-VL-3B-Instruct

- **Model:** `Qwen/Qwen2.5-VL-3B-Instruct` · **Architecture:** `Qwen2_5_VLForConditionalGeneration` · **Items:** `12`
- **Dominant Drift Component:** **`LLM`**
- **KL Attribution:** Vision-only `0.0009` (`9.0%`) · LLM-only `0.0091` (`91.0%`) · Both `0.0118` · Interaction `+0.0018` nats
- **Recommendation:** LLM decoder dominates quantization drift. Quantizing the Vision encoder alone is relatively safe; focus mixed-precision recovery (e.g., FP16 sensitive LLM blocks) on the language backbone.

## 4-Way Factorial Ablation Matrix

| Condition | Mean KL | Top-1 Flip | Accuracy | VRAM (MB) | Saved (MB) | Vision Q/FP16 | LLM Q/FP16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16_all` | 0.0000 | 0.00% | 100.0% (12/12) | 7161.4 | +0.0 | 0/162 | 0/252 |
| `nf4_vision_only` | 0.0009 | 1.06% | 100.0% (12/12) | 6371.6 | +789.8 | 162/0 | 0/252 |
| `nf4_llm_only` | 0.0091 | 3.17% | 100.0% (12/12) | 3411.2 | +3750.2 | 0/162 | 252/0 |
| `nf4_all` | 0.0118 | 3.70% | 100.0% (12/12) | 2467.3 | +4694.1 | 162/0 | 252/0 |

## Accuracy by Task

| Task | n | `fp16_all` | `nf4_vision_only` | `nf4_llm_only` | `nf4_all` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bar_chart` | 3 | 100.0% | 100.0% | 100.0% | 100.0% |
| `korean_doc` | 3 | 100.0% | 100.0% | 100.0% | 100.0% |
| `ocr_receipt` | 3 | 100.0% | 100.0% | 100.0% | 100.0% |
| `table_lookup` | 3 | 100.0% | 100.0% | 100.0% | 100.0% |
