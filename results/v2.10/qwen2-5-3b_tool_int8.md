# facet Tool-Calling Audit — Qwen/Qwen2.5-3B-Instruct (fp16 → int8)

- **Model:** `Qwen/Qwen2.5-3B-Instruct` (`fp16` → `int8`) · **Prompts:** `30`
- **Pass Rate:** `76.7%` (`23/30`) → **`83.3%`** (`25/30`, **`+6.67 pp`**)
- **Exact McNemar:** `p = 0.5000` (`discordant: 0 regressions / 2 fixes`, significant: `False`)
- **KL Split (Tool Name vs Arguments):** name `0.0081` (242 tok) · args `0.0078` (476 tok)

## Error Taxonomy

| Failure Mode | Base | Cand | Δ |
| --- | ---: | ---: | ---: |
| `valid_call` | 23 | 25 | +2 |
| `invalid_json` | 1 | 0 | -1 |
| `spurious_tool_call` | 3 | 3 | +0 |
| `wrong_arg_value` | 3 | 2 | -1 |

## Breakdown by Subtype

| Subtype | n | Base Acc | Cand Acc | Δ |
| --- | ---: | ---: | ---: | ---: |
| `disambiguation` | 6 | 83.3% (5/6) | 100.0% (6/6) | +16.7 pp |
| `korean_args` | 6 | 50.0% (3/6) | 66.7% (4/6) | +16.7 pp |
| `no_tool_refusal` | 6 | 50.0% (3/6) | 50.0% (3/6) | +0.0 pp |
| `single_call` | 6 | 100.0% (6/6) | 100.0% (6/6) | +0.0 pp |
| `type_strict` | 6 | 100.0% (6/6) | 100.0% (6/6) | +0.0 pp |
