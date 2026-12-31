# facet Tool-Calling Audit — LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct (fp16 → int8)

- **Model:** `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct` (`fp16` → `int8`) · **Prompts:** `30`
- **Pass Rate:** `86.7%` (`26/30`) → **`83.3%`** (`25/30`, **`-3.33 pp`**)
- **Exact McNemar:** `p = 1.0000` (`discordant: 1 regressions / 0 fixes`, significant: `False`)
- **KL Split (Tool Name vs Arguments):** name `0.0002` (367 tok) · args `0.0011` (525 tok)

## Error Taxonomy

| Failure Mode | Base | Cand | Δ |
| --- | ---: | ---: | ---: |
| `valid_call` | 26 | 25 | -1 |
| `spurious_tool_call` | 3 | 3 | +0 |
| `wrong_arg_value` | 1 | 2 | +1 |

## Breakdown by Subtype

| Subtype | n | Base Acc | Cand Acc | Δ |
| --- | ---: | ---: | ---: | ---: |
| `disambiguation` | 6 | 100.0% (6/6) | 100.0% (6/6) | +0.0 pp |
| `korean_args` | 6 | 83.3% (5/6) | 66.7% (4/6) | -16.7 pp |
| `no_tool_refusal` | 6 | 50.0% (3/6) | 50.0% (3/6) | +0.0 pp |
| `single_call` | 6 | 100.0% (6/6) | 100.0% (6/6) | +0.0 pp |
| `type_strict` | 6 | 100.0% (6/6) | 100.0% (6/6) | +0.0 pp |
