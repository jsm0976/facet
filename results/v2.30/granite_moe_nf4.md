# facet MoE Router Scan — ibm-granite/granite-3.1-1b-a400m-instruct (nf4)

- **Model:** `ibm-granite/granite-3.1-1b-a400m-instruct` · **Architecture:** `GraniteMoeForCausalLM`
- **Config:** `nf4` · **Experts:** `32` (top-`8`) · **Layers:** `24`
- **Prompts / Output Tokens:** `18` / `500` · **Router Decisions:** `12000`
- **Router Verdict:** **`FRAGILE`** · **Mean Top-1 Expert Flip:** **`11.97%`** (`1436/12000`)
- **Mean Top-8 Jaccard:** `92.54%` · **Mean Router KL:** `0.003434` nats · **Entropy Δ:** `+0.005396`
- **Worst Layer:** `L15` (`17.80%` Top-1 flip, `0.002281` router KL, `94.93%` Jaccard)
- **Output Token Drift:** Mean KL `0.0896` nats · Top-1 Token Flip `12.00%` (`60/500`)
- **VRAM (FP16 → Config):** `2545.6` → `4769.0` MB (`Δ +2223.4` MB)
- **Quantization Inventory:** BnB quantized linear layers `96` · Router modules `24` (`786,432` params, protected=`False`, fake_quant=`none`) · Fused expert tensors `48` (`1,207,959,552` params, fake_quant=`none`)

> **Note:** In transformers 5.x, fused 3D MoE experts and TopKRouter modules are not nn.Linear, so standard BitsAndBytes only quantized attention/shared linear layers while keeping experts and routers in FP16.

## Per-Layer Router Stability

| Layer | Decisions | Top-1 Flip Rate | Top-8 Jaccard | Mean Router KL | Max Router KL | Entropy Δ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L0` | 500 | 5.40% | 94.99% | 0.002648 | 0.018732 | -0.001619 |
| `L1` | 500 | 0.00% | 94.94% | 0.002500 | 0.008382 | -0.010604 |
| `L2` | 500 | 7.20% | 93.35% | 0.003582 | 0.010208 | -0.009812 |
| `L3` | 500 | 6.40% | 93.80% | 0.003164 | 0.019990 | +0.015009 |
| `L4` | 500 | 16.00% | 94.86% | 0.002493 | 0.009883 | +0.002720 |
| `L5` | 500 | 14.60% | 91.45% | 0.006682 | 0.042332 | +0.013534 |
| `L6` | 500 | 10.80% | 91.94% | 0.004823 | 0.050709 | +0.019235 |
| `L7` | 500 | 15.20% | 92.63% | 0.003243 | 0.031999 | +0.008708 |
| `L8` | 500 | 15.40% | 90.17% | 0.004235 | 0.032627 | +0.006559 |
| `L9` | 500 | 10.40% | 91.57% | 0.003436 | 0.021933 | +0.013087 |
| `L10` | 500 | 9.80% | 92.85% | 0.003362 | 0.053639 | +0.004560 |
| `L11` | 500 | 15.60% | 93.50% | 0.002850 | 0.020691 | -0.001321 |
| `L12` | 500 | 11.60% | 93.16% | 0.003134 | 0.042057 | +0.007858 |
| `L13` | 500 | 15.60% | 93.70% | 0.002792 | 0.054856 | +0.005170 |
| `L14` | 500 | 14.20% | 92.91% | 0.002636 | 0.036030 | -0.002413 |
| `L15` | 500 | 17.80% | 94.93% | 0.002281 | 0.027294 | +0.004888 |
| `L16` | 500 | 14.40% | 94.13% | 0.002510 | 0.027581 | +0.003823 |
| `L17` | 500 | 14.20% | 93.07% | 0.003288 | 0.019469 | +0.008980 |
| `L18` | 500 | 9.60% | 91.37% | 0.003371 | 0.022103 | +0.007157 |
| `L19` | 500 | 10.60% | 91.99% | 0.003653 | 0.027384 | +0.007149 |
| `L20` | 500 | 11.60% | 91.43% | 0.003750 | 0.019961 | +0.009988 |
| `L21` | 500 | 14.00% | 89.18% | 0.003759 | 0.021898 | +0.009112 |
| `L22` | 500 | 15.80% | 88.62% | 0.003989 | 0.023147 | +0.009333 |
| `L23` | 500 | 11.00% | 90.38% | 0.004238 | 0.028211 | -0.001591 |
