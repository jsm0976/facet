# facet Tool-Calling Audit — unsloth/Llama-3.2-3B-Instruct (fp16 → nf4)

- **Model:** `unsloth/Llama-3.2-3B-Instruct` (`fp16` → `nf4`) · **Prompts:** `30`
- **Pass Rate:** `63.3%` (`19/30`) → **`63.3%`** (`19/30`, **`+0.00 pp`**)
- **Exact McNemar:** `p = 1.0000` (`discordant: 1 regressions / 1 fixes`, significant: `False`)
- **KL Split (Tool Name vs Arguments):** name `0.0029` (244 tok) · args `0.1170` (524 tok)

## Error Taxonomy

| Failure Mode | Base | Cand | Δ |
| --- | ---: | ---: | ---: |
| `valid_call` | 19 | 19 | +0 |
| `spurious_tool_call` | 4 | 4 | +0 |
| `wrong_arg_type` | 2 | 3 | +1 |
| `wrong_arg_value` | 5 | 4 | -1 |

## Breakdown by Subtype

| Subtype | n | Base Acc | Cand Acc | Δ |
| --- | ---: | ---: | ---: | ---: |
| `disambiguation` | 6 | 83.3% (5/6) | 66.7% (4/6) | -16.7 pp |
| `korean_args` | 6 | 33.3% (2/6) | 50.0% (3/6) | +16.7 pp |
| `no_tool_refusal` | 6 | 33.3% (2/6) | 33.3% (2/6) | +0.0 pp |
| `single_call` | 6 | 83.3% (5/6) | 83.3% (5/6) | +0.0 pp |
| `type_strict` | 6 | 83.3% (5/6) | 83.3% (5/6) | +0.0 pp |
