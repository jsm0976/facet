# facet MoE Router Scan — ibm-granite/granite-3.1-1b-a400m-instruct (torchao_int8)

- **Model:** `ibm-granite/granite-3.1-1b-a400m-instruct` · **Architecture:** `GraniteMoeForCausalLM`
- **Config:** `torchao_int8` · **Experts:** `32` (top-`8`) · **Layers:** `24`
- **Prompts / Output Tokens:** `18` / `500` · **Router Decisions:** `12000`
- **Router Verdict:** **`STABLE`** · **Mean Top-1 Expert Flip:** **`2.62%`** (`314/12000`)
- **Mean Top-8 Jaccard:** `98.42%` · **Mean Router KL:** `0.000135` nats · **Entropy Δ:** `-0.000211`
- **Worst Layer:** `L15` (`4.60%` Top-1 flip, `0.000130` router KL, `98.49%` Jaccard)
- **Output Token Drift:** Mean KL `0.0042` nats · Top-1 Token Flip `1.80%` (`9/500`)
- **VRAM (FP16 → Config):** `2545.6` → `4803.9` MB (`Δ +2258.3` MB)
- **Quantization Inventory:** Quantized linear layers `96` · Router modules `24` (`786,432` params, protected=`False`, fake_quant=`none`) · Fused expert tensors `48` (`1,207,959,552` params, fake_quant=`none`)

> **Note:** In transformers 5.x, fused 3D MoE experts and TopKRouter modules are not nn.Linear, so torchao_int8 only quantized attention/shared linear layers while keeping experts and routers unquantized.

## Per-Layer Router Stability

| Layer | Decisions | Top-1 Flip Rate | Top-8 Jaccard | Mean Router KL | Max Router KL | Entropy Δ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L0` | 500 | 1.40% | 99.24% | 0.000096 | 0.001145 | -0.000629 |
| `L1` | 500 | 0.00% | 99.38% | 0.000069 | 0.000817 | +0.002072 |
| `L2` | 500 | 2.40% | 98.93% | 0.000070 | 0.000540 | -0.000587 |
| `L3` | 500 | 1.00% | 98.76% | 0.000082 | 0.001670 | -0.000893 |
| `L4` | 500 | 3.00% | 98.71% | 0.000082 | 0.001770 | +0.000427 |
| `L5` | 500 | 3.80% | 98.85% | 0.000186 | 0.001165 | +0.000147 |
| `L6` | 500 | 1.40% | 98.62% | 0.000138 | 0.001476 | -0.001593 |
| `L7` | 500 | 2.60% | 98.67% | 0.000120 | 0.001680 | +0.001605 |
| `L8` | 500 | 1.80% | 98.09% | 0.000146 | 0.001244 | -0.000661 |
| `L9` | 500 | 3.60% | 98.04% | 0.000133 | 0.001288 | -0.000591 |
| `L10` | 500 | 1.60% | 98.53% | 0.000147 | 0.005223 | -0.000680 |
| `L11` | 500 | 2.40% | 98.22% | 0.000127 | 0.004596 | -0.000184 |
| `L12` | 500 | 2.80% | 98.40% | 0.000138 | 0.002968 | -0.000321 |
| `L13` | 500 | 3.20% | 98.40% | 0.000133 | 0.002490 | -0.000393 |
| `L14` | 500 | 3.80% | 98.40% | 0.000124 | 0.002400 | -0.001392 |
| `L15` | 500 | 4.60% | 98.49% | 0.000130 | 0.005382 | -0.001603 |
| `L16` | 500 | 3.00% | 98.63% | 0.000144 | 0.004644 | -0.001321 |
| `L17` | 500 | 2.20% | 98.53% | 0.000156 | 0.003627 | -0.000054 |
| `L18` | 500 | 3.00% | 97.96% | 0.000160 | 0.002263 | +0.000375 |
| `L19` | 500 | 3.80% | 98.53% | 0.000182 | 0.001549 | -0.000264 |
| `L20` | 500 | 3.40% | 97.91% | 0.000178 | 0.001476 | -0.000549 |
| `L21` | 500 | 2.80% | 97.39% | 0.000176 | 0.001985 | +0.000459 |
| `L22` | 500 | 2.80% | 98.00% | 0.000174 | 0.001784 | +0.000936 |
| `L23` | 500 | 2.40% | 97.38% | 0.000158 | 0.001967 | +0.000620 |
