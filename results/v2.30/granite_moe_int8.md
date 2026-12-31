# facet MoE Router Scan — ibm-granite/granite-3.1-1b-a400m-instruct (int8)

- **Model:** `ibm-granite/granite-3.1-1b-a400m-instruct` · **Architecture:** `GraniteMoeForCausalLM`
- **Config:** `int8` · **Experts:** `32` (top-`8`) · **Layers:** `24`
- **Prompts / Output Tokens:** `18` / `500` · **Router Decisions:** `12000`
- **Router Verdict:** **`STABLE`** · **Mean Top-1 Expert Flip:** **`2.93%`** (`351/12000`)
- **Mean Top-8 Jaccard:** `98.26%` · **Mean Router KL:** `0.000158` nats · **Entropy Δ:** `-0.000038`
- **Worst Layer:** `L5` (`4.40%` Top-1 flip, `0.000240` router KL, `98.27%` Jaccard)
- **Output Token Drift:** Mean KL `0.0044` nats · Top-1 Token Flip `2.40%` (`12/500`)
- **VRAM (FP16 → Config):** `2545.6` → `4803.9` MB (`Δ +2258.3` MB)
- **Quantization Inventory:** BnB quantized linear layers `96` · Router modules `24` (`786,432` params, protected=`False`, fake_quant=`none`) · Fused expert tensors `48` (`1,207,959,552` params, fake_quant=`none`)

> **Note:** In transformers 5.x, fused 3D MoE experts and TopKRouter modules are not nn.Linear, so standard BitsAndBytes only quantized attention/shared linear layers while keeping experts and routers in FP16.

## Per-Layer Router Stability

| Layer | Decisions | Top-1 Flip Rate | Top-8 Jaccard | Mean Router KL | Max Router KL | Entropy Δ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L0` | 500 | 0.80% | 99.24% | 0.000104 | 0.001440 | -0.001221 |
| `L1` | 500 | 0.00% | 99.11% | 0.000080 | 0.000918 | +0.000952 |
| `L2` | 500 | 2.00% | 99.29% | 0.000096 | 0.000721 | -0.001367 |
| `L3` | 500 | 1.60% | 98.40% | 0.000100 | 0.001548 | -0.000613 |
| `L4` | 500 | 3.40% | 98.76% | 0.000097 | 0.001683 | -0.000317 |
| `L5` | 500 | 4.40% | 98.27% | 0.000240 | 0.001553 | -0.000107 |
| `L6` | 500 | 1.60% | 98.89% | 0.000183 | 0.002182 | -0.002749 |
| `L7` | 500 | 4.40% | 98.00% | 0.000128 | 0.001588 | +0.000282 |
| `L8` | 500 | 2.20% | 97.56% | 0.000186 | 0.003482 | -0.000012 |
| `L9` | 500 | 3.40% | 98.27% | 0.000168 | 0.001889 | -0.000120 |
| `L10` | 500 | 1.60% | 97.87% | 0.000149 | 0.001870 | -0.001376 |
| `L11` | 500 | 3.00% | 98.40% | 0.000136 | 0.001209 | -0.000797 |
| `L12` | 500 | 3.80% | 98.36% | 0.000144 | 0.001332 | +0.000335 |
| `L13` | 500 | 3.40% | 98.36% | 0.000133 | 0.001106 | -0.000004 |
| `L14` | 500 | 3.60% | 98.58% | 0.000136 | 0.004304 | -0.000936 |
| `L15` | 500 | 4.20% | 98.42% | 0.000146 | 0.009657 | -0.000366 |
| `L16` | 500 | 4.00% | 98.41% | 0.000170 | 0.017345 | +0.000398 |
| `L17` | 500 | 3.00% | 98.27% | 0.000184 | 0.009855 | +0.001587 |
| `L18` | 500 | 2.60% | 98.18% | 0.000193 | 0.009520 | +0.001966 |
| `L19` | 500 | 3.00% | 98.00% | 0.000208 | 0.005424 | +0.001105 |
| `L20` | 500 | 3.40% | 97.48% | 0.000211 | 0.006887 | +0.000101 |
| `L21` | 500 | 4.00% | 97.08% | 0.000208 | 0.004124 | +0.000881 |
| `L22` | 500 | 3.80% | 97.38% | 0.000197 | 0.002181 | +0.000934 |
| `L23` | 500 | 3.00% | 97.64% | 0.000193 | 0.003768 | +0.000525 |
