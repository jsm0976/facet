# facet Benchmarks (`v0.2.0` – `v3.0.0`)

Complete verified measurements collected on **NVIDIA GeForce RTX 4070 SUPER 12GB** (64 GB RAM, Ryzen 7 7800X3D) across **6 model families** (`EXAONE-3.5`, `Qwen2.5`, `Llama-3.2`, `Qwen3`, `GraniteMoE`, `Qwen2.5-VL`). Every raw report and interactive HTML viewer is checked into [`../results/`](../results/).

- **Interactive Matrix Dashboard (`44` runs · `3` model families):** https://jsm0976.github.io/demos/facet-matrix.html
- **Interactive KIVI X-ray (`Qwen2.5-3B`):** https://jsm0976.github.io/demos/facet-xray-kivi.html

---

## `v0.2.0` — 180 Korean Prompts (`ko_diagnostic_v1.jsonl`)

Full reports: [`../results/v0.20/`](../results/v0.20/).

| Model | Precision | Aligned Tokens | Mean KL | p95 KL | Max KL | Top-1 Flip | Peak VRAM | Free-Gen Acc (`n=180`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXAONE-3.5-2.4B-Instruct` | `FP16` | 3,229 | — | — | — | — | 4,644 MB | **77.8%** (140/180) |
| `EXAONE-3.5-2.4B-Instruct` | `INT8` | 3,229 | **0.0234** | 0.0855 | 2.3527 | **2.38%** (77) | 3,267 MB (`-29.7%`) | **78.9%** (142/180) |
| `EXAONE-3.5-2.4B-Instruct` | `NF4` | 3,229 | **0.1526** | 0.6961 | **13.9692** | **6.26%** (202) | 2,261 MB (`-51.3%`) | **78.9%** (142/180) |
| `Qwen2.5-3B-Instruct` | `FP16` | 4,056 | — | — | — | — | 5,973 MB | **74.4%** (134/180) |
| `Qwen2.5-3B-Instruct` | `INT8` | 4,056 | **0.1447** | 0.6927 | 12.2492 | **6.93%** (281) | 3,531 MB (`-40.9%`) | **68.9%** (124/180) |
| `Qwen2.5-3B-Instruct` | `NF4` | 4,056 | **0.3425** | 1.6297 | **16.0471** | **10.80%** (438) | 2,192 MB (`-63.3%`) | **73.3%** (132/180) |

*(Methodological note: teacher-forced runs evaluate logits in a single parallel forward pass whereas `FP16`/`BF16` baselines run autoregressive greedy decoding; raw `tok/s` in `_vs_*.md` reports is **not** cited as an autoregressive decoding speedup.)*

---

## `v0.3.0` — 60q Hard Stress Suite v2 & Scale Sweep up to 7.8B

Full reports: [`../results/v0.30/`](../results/v0.30/) ([`matrix.md`](../results/v0.30/matrix.md)).

| Run (`../examples/ko_diagnostic_v2.jsonl`) | Tokens | Mean KL | p95 KL | Max KL | Top-1 Flip | Peak VRAM | Free-Gen Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXAONE-3.5-2.4B-Instruct · INT8` | 1,760 | **0.0168** | 0.0581 | **0.92** | **1.76%** (31) | 3,329 MB (`-28.6%`) | 71.7% → 71.7% |
| `EXAONE-3.5-2.4B-Instruct · NF4` | 1,760 | 0.1023 | 0.5702 | 9.47 | 5.74% (101) | 2,322 MB (`-50.2%`) | 71.7% → 70.0% |
| `EXAONE-3.5-7.8B-Instruct · NF4` | 1,674 | **0.0702** | 0.3296 | 9.70 | **2.93%** (49) | 7,018 MB (`-29.9%`) | 70.0% → 68.3% |
| `Qwen2.5-3B-Instruct · INT8` | 1,746 | 0.1801 | 0.7917 | 16.12 | 6.36% (111) | 3,566 MB (`-40.5%`) | 63.3% → 60.0% |
| `Qwen2.5-3B-Instruct · NF4` | 1,746 | 0.3559 | 1.7169 | 16.12 | 11.11% (194) | 2,226 MB (`-62.9%`) | 63.3% → 66.7% |
| `Qwen2.5-7B-Instruct · INT8` | 1,225 | **0.0549** | 0.1239 | 16.12 | **3.51%** (43) | 8,918 MB (`-8.6%`) | 68.3% → 70.0% |
| `Qwen2.5-7B-Instruct · NF4` | 1,225 | 0.1686 | 0.5382 | 16.12 | 7.67% (94) | 5,614 MB (`-42.4%`) | 68.3% → 70.0% |

*(7B/7.8B baselines use `BF16` via CPU offload on 64 GB RAM. `EXAONE-3.5-7.8B · INT8` was omitted because available free VRAM was ~10.4 GB / 12 GB, below `bitsandbytes`'s no-offload fit threshold.)*

- **623 top-1 flip taxonomy (`v0.30`):** `byte_fallback_garble` **16.2%** (101), `korean_particle` **9.3%** (58), `digit_shift` **8.7%** (54), `markdown_format` 2.2%, `leading_whitespace` 2.2%, `eos_stop` 1.4%, `numeric_punctuation` 0.8%, `section_symbol` 0.3%, `lexical_other` 58.7%.

---

## `v0.4.0` — Layer Sensitivity, Mixed-Precision Recovery & Fixed-`α` Calibration

Full reports: [`../results/v0.40/`](../results/v0.40/) ([`matrix.md`](../results/v0.40/matrix.md)).

### Cross-Scale Layer Sensitivity (`NF4` → single group kept in `FP16`)

| Model | #1 Group (Share) | #2 Group (Share) | #3 Group (Share) | Weight VRAM / 4-layer group |
| --- | --- | --- | --- | ---: |
| [`EXAONE-3.5-2.4B-Instruct`](../results/v0.40/exaone-3-5-2-4b-instruct_layer_scan.md) | **`first_4`** (`66.3%`, `+0.0164`) | `middle` (`31.9%`, `+0.0079`) | `last_4` (`1.8%`, `+0.0005`) | `+958 MB` |
| [`Qwen2.5-3B-Instruct`](../results/v0.40/qwen2-5-3b-instruct_layer_scan.md) | **`first_4`** (`52.8%`, `+0.0779`) | `last_4` (`29.9%`, `+0.0441`) | `middle` (`17.3%`, `+0.0255`) | `+441 MB` |
| [`Qwen2.5-7B-Instruct`](../results/v0.40/qwen2-5-7b-instruct_layer_scan.md) | **`last_4`** (`49.6%`, `+0.0331`) | `first_4` (`27.8%`, `+0.0185`) | `middle` (`22.5%`, `+0.0150`) | `+1,330 MB` |

### Mixed-Precision Recovery (`--keep-fp16` · 60q v2)

| Model | Config | Mean KL | Δ vs Uniform | p95 KL | Max KL | Top-1 Flip | Δ Flip | Peak VRAM | Δ VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXAONE-3.5-2.4B` | `nf4` | 0.1023 | — | 0.5702 | 9.47 | 5.74% (101) | — | 2,322 MB | — |
| `EXAONE-3.5-2.4B` | `nf4+first_4` | **0.0776** | **`-24.2%`** | 0.4571 | **4.33** | 5.23% (92) | `-0.51 pp` | 3,272 MB | `+949 MB` |
| `EXAONE-3.5-2.4B` | `nf4+first_4+mid` | **0.0624** | **`-39.0%`** | **0.3033** | **4.34** | **4.26%** (75) | **`-1.48 pp`** | 4,220 MB | `+1,898 MB` |
| `Qwen2.5-3B` | `nf4` | 0.3559 | — | 1.7169 | 16.12 | 11.11% (194) | — | 2,226 MB | — |
| `Qwen2.5-3B` | `nf4+first_4` | **0.3230** | **`-9.3%`** | 1.5229 | 15.96 | 10.25% (179) | `-0.86 pp` | 2,660 MB | `+434 MB` |
| `Qwen2.5-3B` | `nf4+first_4+last_4` | **0.2926** | **`-17.8%`** | **1.4566** | 15.95 | **9.97%** (174) | **`-1.15 pp`** | 3,096 MB | `+870 MB` |

### KO vs. EN Calibration Ablation (Pure-PyTorch AWQ-style INT4, fixed `α=0.5`)

| Model | `rtn4` (uncalib) | `awq-en-128` | `awq-ko-128` |
| --- | ---: | ---: | ---: |
| [`EXAONE-3.5-2.4B`](../results/v0.40/exaone-2-4b_calib_ablation.md) | 0.1755 (`Max 13.07`) | 0.1235 (`-29.6%`, `Max 15.44`) | **0.0960 (`-45.3%`, `Max 4.79`)** |
| [`Qwen2.5-3B`](../results/v0.40/qwen-3b_calib_ablation.md) | 0.6130 (`15.69%` flip) | **0.3858 (`-37.1%`, `10.54%`)** | 0.4451 (`-27.4%`, `12.54%`) |

---

## `v0.5.0` — Projection Sensitivity, Pareto Recommender & AWQ MSE Grid Search

Full reports: [`../results/v0.50/`](../results/v0.50/).

### Pareto Mixed-Precision Recovery (`--preset projections` → `facet recommend`)

| Model | Config | Mean KL | Δ vs Uniform | p95 KL | Max KL | Top-1 Flip | Peak VRAM | Δ VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXAONE-3.5-2.4B` | `nf4` | 0.1023 | — | 0.5702 | 9.47 | 5.74% (101) | 2,322 MB | — |
| `EXAONE-3.5-2.4B` | **`nf4+first_4:down_proj,o_proj`** | **0.0825** | **`-19.4%`** | **0.4164** | **4.16** | **5.06%** (89) | 2,653 MB | **`+331 MB`** |
| `EXAONE-3.5-2.4B` | `nf4+first_4` (full block) | 0.0776 | `-24.2%` | 0.4571 | 4.33 | 5.23% (92) | 3,272 MB | `+949 MB` |
| `Qwen2.5-3B` | `nf4` | 0.3559 | — | 1.7169 | 16.12 | 11.11% (194) | 2,226 MB | — |
| `Qwen2.5-3B` | **`nf4+first_4:attn,last_4:attn`** | **0.3290** | **`-7.6%`** | 1.5805 | **15.62** | 10.65% (186) | 2,328 MB | **`+103 MB`** |
| `Qwen2.5-3B` | `nf4+first_4` (full block) | 0.3230 | `-9.3%` | 1.5229 | 15.96 | 10.25% (179) | 2,660 MB | `+434 MB` |

### AWQ Per-Layer MSE Grid-Search Calibration (`KO` vs `EN` vs `KO+EN` 50:50)

| Model | `rtn4` | `awq-en-128` | `awq-ko-128` | `awq-ko-en-128` |
| --- | ---: | ---: | ---: | ---: |
| [`EXAONE-3.5-2.4B`](../results/v0.50/exaone-2-4b_grid_calib_ablation.md) | 0.1755 (`6.82%` flip) | 0.1211 (`-31.0%`, `5.97%`) | 0.1053 (`-40.0%`, `5.62%`, **`Max 5.81`**) | **0.1028 (`-41.4%`, `p95 0.5137`, `5.23%` flip)** |
| [`Qwen2.5-3B`](../results/v0.50/qwen-3b_grid_calib_ablation.md) | 0.6130 (`15.69%` flip) | 0.4452 (`-27.4%`, `12.31%`) | **0.3579 (`-41.6%`, `12.03%`)** | 0.3995 (`-34.8%`, **`p95 1.7180`, `11.34%` flip**) |

---

## `v0.6.0` — Real GGUF (`llama.cpp b13747`) & `llama-imatrix IQ4_XS`

Full reports: [`../results/v0.60/`](../results/v0.60/) ([`matrix.md`](../results/v0.60/matrix.md)).

### Real GGUF vs `bitsandbytes` (`60q v2`)

| Model | Format / Quant | Mean KL | p95 KL | Max KL | Top-1 Flip | VRAM Delta | Free-Gen Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXAONE-3.5-2.4B` | `GGUF Q8_0` | **0.0040** | **0.0044** | **0.66** | **0.74%** (13) | 2,986 MB (`-41.9%`) | 71.7% → **71.7%** |
| `EXAONE-3.5-2.4B` | `GGUF Q5_K_M` | 0.0279 | 0.0860 | 8.31 | 2.78% (49) | 2,196 MB (`-57.3%`) | 71.7% → 68.3% |
| `EXAONE-3.5-2.4B` | `GGUF IQ4_XS (en imatrix)` | **0.0491** | 0.2558 | **2.75** | **3.47%** (61) | 1,823 MB (`-64.5%`) | 71.7% → 70.0% |
| `EXAONE-3.5-2.4B` | `GGUF Q4_K_M` | 0.1111 | 0.2889 | 16.12 | 4.43% (78) | 1,970 MB (`-61.7%`) | 71.7% → 70.0% |
| `Qwen2.5-3B` | `GGUF Q8_0` | **0.0369** | **0.0348** | **7.76** | **2.12%** (32) | 3,526 MB (`-43.7%`) | 65.0% → 61.7% |
| `Qwen2.5-3B` | `GGUF Q5_K_M` | 0.1262 | 0.3582 | 16.12 | 4.38% (66) | 2,494 MB (`-60.2%`) | 65.0% → **65.0%** |
| `Qwen2.5-3B` | `GGUF Q4_K_M` | **0.2257** | 0.9148 | 16.12 | **6.83%** (103) | 2,240 MB (`-64.2%`) | 65.0% → 63.3% |

### Packed `llama-imatrix IQ4_XS` Ablation (`EXAONE-3.5-2.4B`, `1.40 GB`, `4.53 BPW`)

| Config ([`exaone-2-4b_imatrix_recovery.md`](../results/v0.60/exaone-2-4b_imatrix_recovery.md)) | Mean KL | Δ vs `none` | p95 KL | Max KL | Top-1 Flip | Free-Gen Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `iq4_xs_none` | 0.0912 | — | 0.4167 | 16.12 | 4.09% (72) | 66.7% |
| **`iq4_xs_en`** | **0.0491** | **`-46.2%`** | **0.2558** | **2.75** | **3.47%** (61) | **70.0%** |
| `iq4_xs_ko` | 0.0559 | `-38.7%` | 0.2646 | 9.73 | 3.92% (69) | 66.7% |
| `iq4_xs_ko_en` | 0.0587 | `-35.6%` | 0.2924 | 9.22 | 4.43% (78) | **70.0%** |

---

## `v0.7.0` – `v0.8.0` — KV-Cache Quantization, KIVI Recovery & `7B`/`7.8B` GGUF

Full reports: [`../results/v0.70/`](../results/v0.70/) and [`../results/v0.80/`](../results/v0.80/).

### Simulated Per-Token vs KIVI Per-Channel KV-Cache (`--kv-cache`)

*(Methodological note: PyTorch fake quantization stores dequantized FP16 tensors in `DynamicCache`, isolating **precision/accuracy impact**; see `v0.9.5` below for real packed CUDA KV VRAM savings.)*

| Model | Suite | Config | Mean KL | Δ vs `kv_int4` | p95 KL | Max KL | Top-1 Flip | Free-Gen Acc | Peak VRAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXAONE-3.5-2.4B` | `long_ctx` (18q) | `fp16+kv_int8` | **0.0000** | — | 0.0002 | 0.00 | **0.00%** (0) | **100.0%** | 7,757 MB |
| `EXAONE-3.5-2.4B` | `long_ctx` (18q) | `fp16+kv_int4` | **0.0031** | — | 0.0237 | 0.05 | **0.00%** (0) | **100.0%** | 7,757 MB |
| `EXAONE-3.5-2.4B` | `long_ctx` (18q) | `nf4+kv_int4` | **0.0095** | — | 0.0500 | 0.22 | **0.00%** (0) | **100.0%** | 5,688 MB (`-2,069 MB`) |
| `EXAONE-3.5-2.4B` | `60q v2` | `fp16+kv_int8` | **0.0015** | — | 0.0015 | 0.57 | **0.28%** (5) | **71.7%** | 4,698 MB |
| `EXAONE-3.5-2.4B` | `60q v2` | `fp16+kv_int4` | 0.1202 | — | 0.6056 | 8.58 | 5.74% (101) | 61.7% | 4,698 MB |
| `EXAONE-3.5-2.4B` | `60q v2` | **`fp16+kv_int4_kivi_sink`** | **0.0196** | **`-83.7%`** | **0.0695** | **1.64** | **1.88%** (33) | **68.3%** | 4,698 MB |
| `EXAONE-3.5-2.4B` | `60q v2` | `nf4+kv_int4` | 0.2294 | `+90.8%` | 1.1240 | 13.89 | 7.56% (133) | 65.0% | 2,243 MB (`-2,455 MB`) |
| `EXAONE-3.5-2.4B` | `60q v2` | **`nf4+kv_int4_kivi_sink`** | **0.1184** | **`-1.5%`** | 0.6254 | 10.48 | 5.97% (105) | 65.0% | 2,243 MB (`-2,455 MB`) |
| `Qwen2.5-3B` | `long_ctx` (18q) | `fp16+kv_int8` | **0.0001** | — | 0.0001 | 0.00 | **0.00%** (0) | **100.0%** | 9,094 MB |
| `Qwen2.5-3B` | `long_ctx` (18q) | `fp16+kv_int4` | 15.8555 | — | 16.1181 | 16.12 | 100.00% (107) | 0.0% | 9,094 MB |
| `Qwen2.5-3B` | `long_ctx` (18q) | `fp16+kv_int4_sink` | 16.1150 | `+1.6%` | 16.1181 | 16.12 | 100.00% (107) | 0.0% | 9,089 MB |
| `Qwen2.5-3B` | `long_ctx` (18q) | **`fp16+kv_int4_kivi`** | **0.0019** | **`-100.0%`** | **0.0051** | **0.09** | **0.00%** (0) | **100.0%** | 9,094 MB |
| `Qwen2.5-3B` | `long_ctx` (18q) | **`fp16+kv_int4_kivi_sink`** | **0.0020** | **`-100.0%`** | 0.0106 | **0.08** | **0.00%** (0) | **100.0%** | 9,094 MB |
| `Qwen2.5-3B` | `long_ctx` (18q) | **`nf4+kv_int4_kivi_sink`** | **0.0009** | **`-100.0%`** | **0.0056** | **0.04** | **0.00%** (0) | **100.0%** | **5,174 MB** (`-3,920 MB`) |
| `Qwen2.5-3B` | `60q v2` | `fp16+kv_int8` | **0.0277** | — | 0.0398 | 16.12 | **1.95%** (34) | **68.3%** | 6,048 MB |
| `Qwen2.5-3B` | `60q v2` | `fp16+kv_int4` | 10.0005 | — | 16.1181 | 16.12 | 79.15% (1,382) | 3.3% | 6,048 MB |
| `Qwen2.5-3B` | `60q v2` | `fp16+kv_int4_sink` | 9.5547 | `-4.5%` | 16.1180 | 16.12 | 77.78% (1,358) | 0.0% | 6,048 MB |
| `Qwen2.5-3B` | `60q v2` | `fp16+kv_int4_kivi` | 0.1296 | `-98.7%` | 0.5224 | 15.19 | 5.50% (96) | **70.0%** | 6,048 MB |
| `Qwen2.5-3B` | `60q v2` | **`fp16+kv_int4_kivi_sink`** | **0.1023** | **`-99.0%`** | **0.4413** | 14.87 | **4.70%** (82) | 66.7% | 6,048 MB |
| `Qwen2.5-3B` | `60q v2` | `nf4+kv_int4_kivi_sink` | 0.3687 | `-96.3%` | 1.6919 | 16.03 | 12.08% (211) | 65.0% | **2,132 MB** (`-3,916 MB`) |

### `7B` / `7.8B` Real GGUF (`60q v2`, `-ngl 99`, `-c 2048`) & Live Ollama

| Model | Source / Quant | Mean KL | p95 KL | Max KL | Top-1 Flip | Est. VRAM | Free-Gen Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXAONE-3.5-7.8B-GGUF` | `Q8_0` (`LGAI-EXAONE`) | **0.0136** | **0.0023** | 14.30 | **0.48%** (8) | 8,021 MB | 70.0% → **70.0%** |
| `EXAONE-3.5-7.8B-GGUF` | `Q4_K_M` (`LGAI-EXAONE`) | **0.0917** | 0.2037 | 16.12 | **3.45%** (58) | **4,817 MB** | 70.0% → **73.3%** |
| `EXAONE-3.5-7.8B-GGUF` | `IQ4_XS` (`LGAI-EXAONE`) | 0.0986 | 0.2167 | 16.12 | 4.04% (68) | **4,441 MB** | 70.0% → 70.0% |
| `Qwen2.5-7B-GGUF` | `Q8_0` (`bartowski` cross-source) | 0.1952 | 0.2420 | 16.12 | 4.33% (52) | 7,537 MB | 71.7% → 70.0% |
| `Qwen2.5-7B-GGUF` | `Q4_K_M` (`bartowski` cross-source) | 0.2495 | 0.5019 | 16.12 | 6.91% (83) | **4,668 MB** | 71.7% → 70.0% |
| `Qwen2.5-7B-GGUF` | `IQ4_XS` (`bartowski` cross-source) | 0.3238 | 0.7283 | 16.12 | 7.91% (95) | **4,138 MB** | 71.7% → 70.0% |

- **Live local Ollama (`qwen2.5:7b`, `60q v2`, `32.8s`):** **`41/60` (`68.3%`)**, `60/60` logprobs (`fallback=0`), **`42.1 tok/s`** ([`ollama_qwen2-5-7b_v2_score.md`](../results/v0.80/ollama_qwen2-5-7b_v2_score.md)).

---

## `v0.9.5` — Native `llama.cpp` KV-Cache, Official Same-Source `Qwen2.5-7B` & `Llama-3.2-3B`

Full reports & unified **44-run** dashboard: [`../results/v0.95/`](../results/v0.95/) ([`all_formats_matrix.md`](../results/v0.95/all_formats_matrix.md), [`all_formats_matrix.html`](../results/v0.95/all_formats_matrix.html)).

### Native Packed `llama.cpp` KV-Cache (`-fa on -c 8192`, `ko_longctx` 18q)

| Model (`Q8_0` weights) | KV Type (`-ctk/-ctv`) | Mean KL | p95 KL | Max KL | Top-1 Flip | Free-Gen Acc | Server VRAM (Δ) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-3B-GGUF` (`head_dim=128`) | `f16` | 0.0000 | 0.0000 | 0.00 | 0.00% (0) | **100.0%** | 3,682 MB |
| `Qwen2.5-3B-GGUF` (`head_dim=128`) | **`q8_0`** | **0.0010** | **0.0011** | **0.06** | 1.87% (2) | **100.0%** | **3,567 MB (`-115 MB`)** |
| `Qwen2.5-3B-GGUF` (`head_dim=128`) | **`q4_0`** | **3.3519** | **16.1181** | **16.12** | **32.71%** (35) | **38.9%** | **3,470 MB (`-212 MB`)** |

*(Compatibility note: `EXAONE-3.5-2.4B` has `head_dim=80`, rejected by `llama.cpp` block size `32` (`n_embd_head_k=80`).)*

### Official Same-Source `Qwen/Qwen2.5-7B-Instruct-GGUF` (`60q v2`)

| Source / Quant | Mean KL | p95 KL | Max KL | Top-1 Flip | Est. VRAM | Free-Gen Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Q8_0`** (official `Qwen` vs official `FP16`) | **0.0271** | **0.0057** | 16.12 | **1.17%** (14) | **7,532 MB** | 71.7% → **71.7%** |
| **`Q4_K_M`** (official `Qwen` vs official `FP16`) | **0.1804** | 0.4134 | 16.12 | **5.00%** (60) | **4,615 MB** | 71.7% → 66.7% |

### Third Architecture — `unsloth/Llama-3.2-3B-Instruct` (`60q v2` + `long_ctx` + Layer Scan)

| Suite | Config | Mean KL | p95 KL | Max KL | Top-1 Flip | Free-Gen Acc | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `60q v2` | `int8` | **0.0479** | 0.1875 | 11.13 | 3.12% (45) | **65.0%** | 3,686 MB |
| `60q v2` | `nf4` | 0.1343 | 0.6583 | 9.94 | 6.25% (90) | 60.0% | **2,383 MB** |
| `60q v2` | `fp16+kv_int4` | 0.0980 | 0.4831 | 5.77 | 5.35% (77) | 63.3% | 6,298 MB |
| `60q v2` | **`fp16+kv_int4_kivi_sink`** | **0.0300** (`-69.4%`) | **0.1333** | 8.97 | **2.22%** (32) | 61.7% | 6,298 MB |
| `long_ctx` (18q) | `fp16+kv_int4` | 0.0312 | 0.2182 | 0.94 | 2.22% (2) | **100.0%** | 10,081 MB |
| `long_ctx` (18q) | **`fp16+kv_int4_kivi_sink`** | **0.0116** (`-62.8%`) | **0.0298** | **0.73** | **0.00%** (0) | **100.0%** | 10,080 MB |

- **Layer sensitivity (`NF4`, 24q):** `first_4` **`73.4%`** (`+0.0369` KL drop, `+579 MB`) > `middle` `25.1%` > `last_4` `1.5%` ([`llama-3-2-3b_layer_scan.md`](../results/v0.95/llama-3-2-3b_layer_scan.md)).

---

## `v1.2.0` — Reasoning `<think>` Collapse & Multilingual `Qwen3-1.7B` (4th Architecture)

Full reports & matrix dashboard: [`../results/v1.20/`](../results/v1.20/) ([`qwen3_v120_matrix.md`](../results/v1.20/qwen3_v120_matrix.md), [`qwen3_v120_matrix.html`](../results/v1.20/qwen3_v120_matrix.html)). Native `<think>...</think>` CoT runs (`max_new_tokens=256`) on `Qwen/Qwen3-1.7B` across Korean (`ko_v2`, 60q), English (`en_v2`, 60q), and Code (`code_v1`, 30q).

### Weight & KV-Cache Quantization Matrix (`Qwen/Qwen3-1.7B`)

| Suite | Config | Aligned Tokens | Mean KL | p95 KL | Max KL | Top-1 Flip | Free-Gen Acc | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ko_v2` (60q) | `int8` | 14,533 | **0.0382** | 0.1226 | 16.12 | 3.35% (487) | 60.0% → 53.3% | 2,831 MB |
| `ko_v2` (60q) | `nf4` | 14,533 | 0.2708 | 1.3090 | 16.12 | 10.39% (1,510) | 60.0% → 58.3% | **2,179 MB** |
| `ko_v2` (60q) | **`fp16+kv_int4`** | 14,533 | **12.6351** | **16.1181** | 16.12 | **92.58%** (13,454) | **60.0% → 0.0%** | 4,173 MB |
| `ko_v2` (60q) | **`fp16+kv_int4_kivi_sink`** | 14,533 | **0.0415** (`-99.67%`) | **0.1202** | 16.12 | **3.21%** (466) | 60.0% → **55.0%** | 4,173 MB |
| `en_v2` (60q) | `nf4` | 14,024 | 0.2422 | 1.2110 | 16.01 | 10.73% (1,505) | 63.3% → 55.0% | **2,179 MB** |
| `en_v2` (60q) | **`fp16+kv_int4_kivi_sink`** | 14,024 | **0.0232** (`-90.4%`) | **0.0901** | **13.36** | **2.90%** (407) | 63.3% → 55.0% | 4,173 MB |
| `code_v1` (30q) | `nf4` | 7,680 | 0.2837 | 1.5363 | 16.11 | 11.32% (869) | 56.7% → **60.0%** | **2,179 MB** |

### `<think>` vs Final Answer Asymmetry (`facet reasoning`)

| Suite | Config | Think Share | Unclosed `<think>` | Think Mean KL | Answer Mean KL | KL Ratio (`Think / Answer`) | Mean First Flip |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ko_v2` (60q) | `int8` | 98.6% | 42/60 | 0.0387 | 0.0009 | **`43.11×`** | `13.4%` |
| `ko_v2` (60q) | `nf4` | 98.6% | 42/60 | 0.2747 | 0.0022 | **`122.29×`** | `6.0%` |
| `ko_v2` (60q) | `kv_int4` | 98.6% | 42/60 | 12.6111 | 14.2977 | `0.88×` | `0.0%` |
| `ko_v2` (60q) | `kv_int4_kivi_sink` | 98.6% | 42/60 | 0.0421 | 0.0003 | **`157.00×`** | `12.4%` |
| `en_v2` (60q) | `nf4` | 97.0% | 38/60 | 0.2468 | 0.0983 | `2.51×` | `8.6%` |
| `en_v2` (60q) | `kv_int4_kivi_sink` | 97.0% | 38/60 | 0.0236 | 0.0113 | `2.10×` | `18.3%` |
| `code_v1` (30q) | `nf4` | 100.0% | 30/30 | 0.2837 | — | — | `8.3%` |

- **Takeaway:** Naive `kv_int4` collapses `Qwen3-1.7B` just like `Qwen2.5-3B` (`12.6351` KL, `92.58%` flips, `0.0%` Acc), and KIVI+Sink restores it (`0.0415` KL, `-99.67%`). Under weight/KIVI quantization, Korean reasoning errors concentrate overwhelmingly inside `<think>` (`43×`–`157×` higher KL than final answer tokens) with the first flip occurring only `6.0%`–`13.4%` into the thought chain.

---

## `v1.3.0` — Token-Level Logit-Lens Layer Attribution

Full interactive HTML/SVG reports, JSON trajectories, and Markdown summaries: [`../results/v1.30/`](../results/v1.30/). Intermediate hidden states (`li < L - 1`) are projected through the model's final RMSNorm + `lm_head`; `out.hidden_states[-1]` is already RMSNormed in `transformers 5.27.1` and projected directly through `lm_head` (verified via final-layer `max|Δ|`).

| Model | Config | Layers | Mean Origin ℓ\* (Depth) | Dominant Band (`E / M / L`) | Band Mean KL (`early / middle / late`) | Sanity `max|Δ|` | Recommended `--keep-fp16` |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| `Qwen3-1.7B` | `nf4` | 28 | **`L1.5 / 27`** (`5.6%`) | `early` (`6 / 0 / 0`) | `0.4860 / 0.8259 / 0.8900` | `0.125` | `first_4` |
| `Qwen2.5-3B-Instruct` | `nf4` | 36 | **`L0.83 / 35`** (`2.4%`) | `early` (`6 / 0 / 0`) | `0.5032 / 0.7054 / 1.8751` | `0.0625` | `first_4` |
| `Qwen2.5-3B-Instruct` | `fp16+kv_int4` | 36 | **`L0.0 / 35`** (`0.0%`) | `early` (`6 / 0 / 0`) | **`5.5801` / `4.8395` / `8.8103`** | `0.015625` | `first_4` |
| `EXAONE-3.5-2.4B-Instruct` | `nf4` (native) | 30 | **`L19.5 / 29`** (`67.2%`) | `late` (`1 / 1 / 4`) | `0.0604 / 0.1073 / 0.4730` | `0.007812` | `last_4` |

- **Takeaway:** On `Qwen2.5-3B` `kv_int4`, every structural collapse flip (`}` → `,`, `0` → `[`, `4` → `",`, `0` → ` `) originates at **Layer 0** (`5.5801` KL in `L0–L11`). By contrast, `EXAONE-3.5-2.4B` `nf4` shows late-band flip origins (`L23` `citation` `,` → `[|endofturn|]`, `L25` `long_ctx` `BUG` → `L`, `L15` `grammar` `이` → `가`). *(Note: some `Qwen` byte-fallback `\ufffd` tokens decode to identical replacement strings and show `0.0000` Final KL under string-keyed union support; `EXAONE-2.4B` and `Qwen2.5-3B kv_int4` have zero replacement-char collisions.)*

---

## `v2.0.0` — Zero-Install Browser Playground & Major Production Release

- **Live Zero-Install Browser Playground:** [`https://jsm0976.github.io/demos/facet-playground.html`](https://jsm0976.github.io/demos/facet-playground.html) (source artifact: [`../results/v2.00/facet-playground.html`](../results/v2.00/facet-playground.html), `83.4 KB` self-contained HTML/JS, zero server / zero data upload).
- **Live Logit-Lens Layer Attribution Demo:** [`https://jsm0976.github.io/demos/facet-lens.html`](https://jsm0976.github.io/demos/facet-lens.html) (`EXAONE-3.5-2.4B` `NF4`, `max|Δ| = 0.007812`).
- **Model Families Verified (RTX 4070 SUPER 12GB):** `LGAI-EXAONE` (`2.4B`, `7.8B`), `Qwen2.5` (`3B`, `7B`), `Meta Llama-3.2` (`3B`), and `Qwen3` (`1.7B` native `<think>` CoT).
- **Reusable GitHub Action:** `uses: jsm0976/facet@v2` (and `@v2.0.0`).

---

## `v2.0.1` — Multi-Preset Playground & Clean `token_id`-Keyed Logit-Lens

Full reports & upgraded multi-preset playground (`651.9 KB`, 4 presets): [`../results/v2.01/`](../results/v2.01/). Fixed U+FFFD byte-fallback key collision in `facet lens` by keying layer distributions on `token_id` and prioritizing clean text flips in `select_lens_targets()`.

| Model | Config | Layers | Mean Origin ℓ\* (Depth) | Dominant Band (`E / M / L`) | Band Mean KL (`early / middle / late`) | Sanity `max\|Δ\|` | Top Clean Flip Example |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| `Qwen2.5-3B-Instruct` | `nf4` | 36 | **`L2.67 / 35`** (`7.6%`) | `early` (`6 / 0 / 0`) | `0.4938 / 0.7179 / 1.6428` | `0.125` | `HC01` `5` → `2` (`6.0137` KL, **`L0`**) |
| `Qwen3-1.7B` | `nf4` | 28 | **`L1.33 / 27`** (`4.9%`) | `early` (`6 / 0 / 0`) | `0.2656 / 0.7689 / 4.1553` | `0.125` | `HR01` ` free` → ` the` (`15.0434` KL, **`L0`**) |

---

## `v2.1.0` — Agent Tool-Calling Collapse Suite (`tool_v1`, 30q)

Full reports: [`../results/v2.10/`](../results/v2.10/). Bilingual 30-prompt schema-strict suite (`single_call`, `type_strict`, `korean_args`, `disambiguation`, `no_tool_refusal`, `max_new_tokens=96`).

| Model | Config | Mean KL | Top-1 Flip | Tool Pass Rate (`n=30`) | Exact McNemar | Tool Name KL vs Args KL | Peak VRAM |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| `Qwen2.5-3B-Instruct` | `int8` | 0.0079 | 0.56% (4) | 76.7% → **83.3%** (`+6.67 pp`) | `p = 0.5000` (`0 / 2`) | `0.0081` vs `0.0078` | 3,412 MB |
| `Qwen2.5-3B-Instruct` | `nf4` | 0.0447 | 1.39% (10) | 76.7% → **83.3%** (`+6.67 pp`) | `p = 0.5000` (`0 / 2`) | `0.0064` vs **`0.0643` (`10.0×`)** | **2,122 MB** |
| `Qwen2.5-3B-Instruct` | **`fp16+kv_int4`** | **6.6106** | **52.51%** (377) | **76.7% → 0.0%** (`-76.67 pp`, `invalid_json: 1→27`) | **`p = 0.0000`** (`23 / 0`) | `5.7311` vs `7.0578` | 5,980 MB |
| `Qwen2.5-3B-Instruct` | **`fp16+kv_int4_kivi_sink`** | **0.0242** (`-99.6%`) | **0.42%** (3) | 76.7% → **76.7%** (`+0.00 pp`) | `p = 1.0000` (`0 / 0`) | `0.0002` vs **`0.0364` (`182×`)** | 5,980 MB |
| `EXAONE-3.5-2.4B` (native) | `int8` | **0.0008** | **0.00%** (0) | 86.7% → **83.3%** | — | — | 3,281 MB |
| `EXAONE-3.5-2.4B` (native) | `nf4` | **0.0049** | **0.34%** (3) | 86.7% → **83.3%** (`-3.33 pp`) | `p = 1.0000` (`1 / 0`) | `0.0024` vs **`0.0067` (`2.8×`)** | **2,275 MB** |
| `Llama-3.2-3B-Instruct` | `nf4` | 0.0807 | 3.26% (25) | 63.3% → 63.3% (`+0.00 pp`) | `p = 1.0000` (`1 / 1`) | `0.0029` vs **`0.1170` (`40.3×`)** | **2,338 MB** |

- **Takeaway:** Under `NF4`, quantization breaks **argument extraction far more than tool selection** across all 3 families (`EXAONE` `2.8×`, `Qwen2.5-3B` `10.0×`, `Llama-3.2-3B` `40.3×`). Naive `kv_int4` wipes out `Qwen2.5-3B` tool calling (`76.7% → 0.0%`, `27/30 invalid_json`, `p = 0.0000`), while `KIVI+Sink` restores it (`0.0242` KL, `0` regressions). On `korean_args`, `EXAONE-3.5-2.4B` leads (`83.3%`) vs `Qwen2.5-3B` (`50.0%`) and `Llama-3.2-3B` (`33.3%`).

---

## `v2.2.0` — Speculative Decoding Compatibility (`facet spec-check`, `ko_v2` 24q)

Full reports & inline SVG dashboards: [`../results/v2.20/`](../results/v2.20/). Exact Leviathan et al. (2023) acceptance `α = Σ min(P, Q)` and speedup `E[#tok] / (K·c + 1)`.

| Draft → Target | Tokens | Mean `α` | Greedy Match | Mean KL | Cost Ratio `c` | Best `K` (Est. Speedup) | Weakest Axis (`α`) | Strongest Axis (`α`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `Qwen2.5-3B (nf4)` → `3B (fp16)` | 596 | **90.24%** | 89.43% | 0.4265 | 0.25 | `K=5` (**`2.09×`**) | `grammar` (`78.54%`) | `json` (`94.78%`) |
| `Qwen2.5-3B (fp16+kv_int4)` → `3B (fp16)` | 596 | **`18.37%`** | 20.30% | **9.8066** | 0.25 | `K=4` (**`0.61×`**, slower!) | `refusal` (`15.79%`) | `json` (`27.48%`) |
| **`Qwen2.5-3B (fp16+kv_int4_kivi_sink)` → `3B (fp16)`** | 596 | **`96.13%`** | **95.47%** | **0.1024** | 0.25 | `K=8` (**`2.58×`**) | `grammar` (`91.83%`) | `citation` (`98.20%`) |
| `Qwen2.5-0.5B (fp16)` → `3B (fp16)` | 596 | 77.54% | 78.36% | 1.4502 | 0.15 | `K=4` (`2.00×`) | `grammar` (`49.34%`) | `json` (`86.46%`) |
| **`Qwen2.5-0.5B (fp16)` → `7B (nf4)`** | 499 | 79.29% | 79.76% | 1.2006 | 0.08 | `K=5` (**`2.59×`**) | `grammar` (`40.42%`) | `json` (**`90.60%`**) |
| `Qwen2.5-3B (fp16)` → `7B (nf4)` | 499 | 85.38% | 85.17% | 0.9785 | 0.25 | `K=4` (`1.87×`) | `grammar` (`52.40%`) | `json` (`90.80%`) |
| **`EXAONE-2.4B (fp16)` → `7.8B (nf4)`** (native) | 646 | **`90.75%`** | **92.26%** | **0.3910** | 0.30 | `K=5` (`1.91×`) | `citation` (`67.21%`) | `json` (**`99.21%`**) |

- **Takeaway:** Naive `kv_int4` makes self-speculative decoding **slower than baseline (`0.61×`, `α=18.37%`)**; `KIVI+Sink` flips it to **`2.58×` (`α=96.13%`)**. Across sizes, **Korean `grammar` is the speculative bottleneck** (`40.4%–52.4%` for Qwen2.5 drafts), whereas **`json` reaches `90.6%–99.2%`**. At realistic step cost ratio, **`Qwen2.5-0.5B` (`2.59×` at `c=0.08`) beats `3B` (`1.87×` at `c=0.25`)** as a draft for `7B`.

---

## `v2.3.0` — MoE Router Collapse & Expert Flip Analyzer (`facet moe-scan`)

Full reports & per-layer SVG dashboards: [`../results/v2.30/`](../results/v2.30/). Model: `ibm-granite/granite-3.1-1b-a400m-instruct` (`GraniteMoeForCausalLM`, 24 layers, 32 experts, top-8, `en_v2` 18q = 500 output tokens, **12,000 router decisions** per config).

| Config | Top-1 Expert Flip | Top-8 Jaccard | Mean Router KL | Entropy Δ | Output Token KL (Flip) | Worst Layer | VRAM (FP16 → Config) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `int8` (BnB attn only) | `2.93%` (`351/12000`) | 98.26% | `0.000158` | `-0.000038` | `0.0044` (`2.40%`) | `L5` (`4.40%`) | `2545.6 → 4803.9` MB |
| `nf4` (BnB attn only) | **`11.97%`** (`1436/12000`) | 92.54% | `0.003434` | `+0.005396` | `0.0896` (`12.00%`) | `L15` (`17.80%`) | `2545.6 → 4769.0` MB |
| `nf4+experts_int4+protect_routers` | **`14.88%`** (`1785/12000`) | 90.77% | `0.005417` | `+0.008185` | `0.1433` (`13.20%`) | `L15` (`22.00%`) | `2545.6 → 4769.0` MB |
| `nf4+experts_int4+router_int4` | **`18.97%`** (`2276/12000`) | 89.26% | `0.007473` | `+0.007124` | `0.1413` (`12.80%`) | **`L15` (`30.00%`)** | `2545.6 → 4769.0` MB |

- **Takeaway 1 (Quantization Quirk in `transformers 5.x`):** Fused 3D expert tensors (`48` tensors, `1,207,959,552` params) and `TopKRouter` modules (`24` modules, `786,432` params) are not `nn.Linear`, so standard `BitsAndBytesConfig` only quantized `96` attention linear layers and **increased VRAM (`2.55 GB → 4.77 GB`)** due to unquantized fused experts being loaded outside FP16!
- **Takeaway 2 (Expert Flip Amplification):** Even before quantizing experts/routers, attention-only `NF4` flips **`11.97%`** of Top-1 expert choices (`4.1×` higher than `INT8` `2.93%`). Quantizing fused experts (`int4`) pushes flips to **`14.88%`**, and quantizing routers too pushes it to **`18.97%`** (**`30.00%` at `L15`**), while top-8 averaging cushions Jaccard (`89.26%`) and output token KL (`0.1413`).

---

## `v2.4.0` — Multimodal (VLM) Vision-vs-LLM Quantization Split (`facet vlm-audit`)

Full report & interactive HTML/SVG dashboard: [`../results/v2.40/`](../results/v2.40/). Model: `Qwen/Qwen2.5-VL-3B-Instruct` (`Qwen2_5_VLForConditionalGeneration`), 12 synthetic 640×420 PNGs (`ocr_receipt`, `bar_chart`, `table_lookup`, `korean_doc`, 3 each).

| Condition | Mean KL | Top-1 Flip | Accuracy (`n=12`) | VRAM (MB) | Saved (MB) | Vision Q/FP16 | LLM Q/FP16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16_all` | `0.0000` | `0.00%` | `100.0%` (12/12) | `7161.4` | `+0.0` | `0/162` | `0/252` |
| `nf4_vision_only` | **`0.0009`** (`9.0%`) | `1.06%` | `100.0%` (12/12) | `6371.6` | **`+789.8`** | `162/0` | `0/252` |
| `nf4_llm_only` | **`0.0091`** (`91.0%`) | `3.17%` | `100.0%` (12/12) | `3411.2` | **`+3750.2`** | `0/162` | `252/0` |
| `nf4_all` | **`0.0118`** | `3.70%` | `100.0%` (12/12) | **`2467.3`** | **`+4694.1` (`-65.5%`)** | `162/0` | `252/0` |

- **Takeaway:** On `Qwen2.5-VL-3B-Instruct`, the **LLM decoder drives `91.0%` of additive quantization KL** (`0.0091` vs Vision `0.0009`, interaction `+0.0018` nats). Quantizing the Vision encoder alone saves `789.8 MB` with near-zero drift (`0.0009` KL, `1.06%` flip) and `100%` accuracy across all 4 tasks including `korean_doc`. Full `nf4_all` cuts VRAM from `7.16 GB` down to **`2.47 GB` (`-65.5%`)**.

---

## `v3.0.0` — Community Quantization Safety Leaderboard & Kaggle `T4 × 2` Notebook

- **Live Safety Leaderboard (`17` verified entries, `6` categories):** [`https://jsm0976.github.io/demos/facet-leaderboard.html`](https://jsm0976.github.io/demos/facet-leaderboard.html) (source: [`../results/v3.00/`](../results/v3.00/), entries: [`../leaderboard/entries/`](../leaderboard/entries/)).
- **Live Domain Dashboards:** [MoE (`GraniteMoE`)](https://jsm0976.github.io/demos/facet-moe.html) · [VLM (`Qwen2.5-VL-3B`)](https://jsm0976.github.io/demos/facet-vlm.html) · [Spec-Check (`EXAONE 2.4B→7.8B`)](https://jsm0976.github.io/demos/facet-spec.html) · [Playground](https://jsm0976.github.io/demos/facet-playground.html).
- **One-Click Kaggle `T4 × 2` (32 GB) 14B Notebook:** [`../notebooks/facet_kaggle_14b.ipynb`](../notebooks/facet_kaggle_14b.ipynb).
- **Reusable GitHub Action:** `uses: jsm0976/facet@v3` (and `@v3.0.0`).

---

## `v3.1.0` — Shared GPU/HTML Refactor, `ruff` CI & Packed MoE Backends (`TorchAO` / `HQQ`)

Full report & SVG dashboard: [`../results/v3.10/`](../results/v3.10/). Refactored shared lazy-GPU (`src/facet/_hf_utils.py`) and HTML/CSS/JS (`src/facet/_html.py`) helpers across 5 GPU runners and 6 report modules, eliminated `torch_dtype` / `min_pixels` deprecation warnings, split `tests/` into 4 cohesive modules (`51/51 OK`), and added `ruff` static linting to CI.

### MoE Quantization Backend Comparison (`ibm-granite/granite-3.1-1b-a400m-instruct`, `en_v2` 18q, 12,000 decisions)

| Backend (`--precision`) | Status (`transformers 5.27.1`, `torch 2.11+cu128`) | Quantized Linear | Top-1 Expert Flip | Top-8 Jaccard | Router KL | Output KL (Flip) | VRAM (FP16 → Config) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `int8` (BitsAndBytes) | OK | 96 | `2.93%` (`351/12000`) | `98.26%` | `0.000158` | `0.0044` (`2.40%`) | `2545.6 → 4803.9` MB |
| **`torchao_int8`** (`0.18.0`) | **OK** | 96 | **`2.62%`** (`314/12000`) | **`98.42%`** | **`0.000135`** | **`0.0042` (`1.80%`)** | `2545.6 → 4803.9` MB |
| `torchao_int4` (`group=128`) | `ImportError: Requires mslk >= 1.0.0` | — | — | — | — | — | — |
| `hqq_int4` (`0.2.8.post2`) | `NotImplementedError` (`HQQ` unsupported in `5.27.1`) | — | — | — | — | — | — |

- **Takeaway:** `torchao_int8` edges out BitsAndBytes `int8` across every stability metric (`-0.31 pp` Top-1 expert flip, `-0.60 pp` output token flip), **and independently confirms** that in `transformers 5.x`, non-`nn.Linear` fused 3D MoE experts (`48` tensors, `1.21B` params) and `TopKRouter` modules are skipped by **both** BitsAndBytes and TorchAO, causing identical VRAM expansion (`2.55 GB → 4.80 GB`).
