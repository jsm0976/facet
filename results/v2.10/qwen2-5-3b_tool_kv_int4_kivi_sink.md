# facet Tool-Calling Audit — Qwen/Qwen2.5-3B-Instruct (fp16 → fp16+kv_int4_kivi_sink)

- **Model:** `Qwen/Qwen2.5-3B-Instruct` (`fp16` → `fp16+kv_int4_kivi_sink`) · **Prompts:** `30`
- **Pass Rate:** `76.7%` (`23/30`) → **`76.7%`** (`23/30`, **`+0.00 pp`**)
- **Exact McNemar:** `p = 1.0000` (`discordant: 0 regressions / 0 fixes`, significant: `False`)
- **KL Split (Tool Name vs Arguments):** name `0.0002` (242 tok) · args `0.0364` (476 tok)

## Error Taxonomy

| Failure Mode | Base | Cand | Δ |
| --- | ---: | ---: | ---: |
| `valid_call` | 23 | 23 | +0 |
| `invalid_json` | 1 | 1 | +0 |
| `spurious_tool_call` | 3 | 3 | +0 |
| `wrong_arg_value` | 3 | 3 | +0 |

## Breakdown by Subtype

| Subtype | n | Base Acc | Cand Acc | Δ |
| --- | ---: | ---: | ---: | ---: |
| `disambiguation` | 6 | 83.3% (5/6) | 83.3% (5/6) | +0.0 pp |
| `korean_args` | 6 | 50.0% (3/6) | 50.0% (3/6) | +0.0 pp |
| `no_tool_refusal` | 6 | 50.0% (3/6) | 50.0% (3/6) | +0.0 pp |
| `single_call` | 6 | 100.0% (6/6) | 100.0% (6/6) | +0.0 pp |
| `type_strict` | 6 | 100.0% (6/6) | 100.0% (6/6) | +0.0 pp |
