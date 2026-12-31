# facet Tool-Calling Audit — Qwen/Qwen2.5-3B-Instruct (fp16 → fp16+kv_int4)

- **Model:** `Qwen/Qwen2.5-3B-Instruct` (`fp16` → `fp16+kv_int4`) · **Prompts:** `30`
- **Pass Rate:** `76.7%` (`23/30`) → **`0.0%`** (`0/30`, **`-76.67 pp`**)
- **Exact McNemar:** `p = 0.0000` (`discordant: 23 regressions / 0 fixes`, significant: `True`)
- **KL Split (Tool Name vs Arguments):** name `5.7311` (242 tok) · args `7.0578` (476 tok)

## Error Taxonomy

| Failure Mode | Base | Cand | Δ |
| --- | ---: | ---: | ---: |
| `valid_call` | 23 | 0 | -23 |
| `invalid_json` | 1 | 27 | +26 |
| `missing_tool_wrapper` | 0 | 1 | +1 |
| `spurious_tool_call` | 3 | 1 | -2 |
| `wrong_tool_name` | 0 | 1 | +1 |
| `wrong_arg_value` | 3 | 0 | -3 |

## Breakdown by Subtype

| Subtype | n | Base Acc | Cand Acc | Δ |
| --- | ---: | ---: | ---: | ---: |
| `disambiguation` | 6 | 83.3% (5/6) | 0.0% (0/6) | -83.3 pp |
| `korean_args` | 6 | 50.0% (3/6) | 0.0% (0/6) | -50.0 pp |
| `no_tool_refusal` | 6 | 50.0% (3/6) | 0.0% (0/6) | -50.0 pp |
| `single_call` | 6 | 100.0% (6/6) | 0.0% (0/6) | -100.0 pp |
| `type_strict` | 6 | 100.0% (6/6) | 0.0% (0/6) | -100.0 pp |
