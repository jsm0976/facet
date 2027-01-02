# facet

[![PyPI](https://img.shields.io/pypi/v/facet-llm?color=1d3557)](https://pypi.org/project/facet-llm/)
[![CI](https://github.com/jsm0976/facet/actions/workflows/ci.yml/badge.svg)](https://github.com/jsm0976/facet/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/facet-llm)](https://pypi.org/project/facet-llm/)
[![License: MIT](https://img.shields.io/badge/license-MIT-1e6b52.svg)](LICENSE)

> **Korean LLM quantization collapse analyzer & interactive token-probability X-ray.**

Average benchmark scores hide where quantized models actually break. `facet` compares a full-precision baseline (`FP16`/`BF16`) against quantized runs (`INT8`/`NF4`/`AWQ`/`GGUF`/`KV-cache`) at the **token probability level** — pinpointing which diagnostic axis (arithmetic, citation, grammar particles, JSON schema, refusal, long-context) flips first, diagnosing root causes, recommending Pareto-optimal mixed-precision recipes, and gating regressions in CI.

- **Zero runtime dependencies** — all 11 diagnostic, calibration, and sample trace suites (`ko_v1`, `ko_v2`, `ko_longctx`, `en_v2`, `code_v1`, `calib_*`, `sample_*`) are **bundled inside the PyPI wheel** (`pip install facet-llm` works without `git clone`).
- **Live Interactive Demos (`RTX 4070 SUPER 12GB` · 4 Model Families) & Write-up:**
  - **[Engineering Write-up (Korean): 평균 점수는 괜찮은데 왜 실전에서 망가질까 — `facet` 제작·실측기](https://jsm0976.github.io/posts/facet.html)**
  - **[Zero-Install Browser Playground (`facet-playground.html` · 4 presets including real GPU traces)](https://jsm0976.github.io/demos/facet-playground.html)**
  - **[Logit-Lens Layer Attribution (`EXAONE-3.5-2.4B` `NF4` · `L0–L29` SVG)](https://jsm0976.github.io/demos/facet-lens.html)**
  - [Unified Matrix Dashboard (`44` runs · `3` model families · Pareto + Layer Heatmap)](https://jsm0976.github.io/demos/facet-matrix.html)
  - [`Qwen2.5-3B` `FP16` vs `KIVI+Sink INT4 KV` X-ray](https://jsm0976.github.io/demos/facet-xray-kivi.html)
  - [`EXAONE-3.5-2.4B` `FP16` vs `NF4` X-ray (180q)](https://jsm0976.github.io/demos/facet-xray.html)
  - [`Qwen2.5-3B` `FP16` vs `NF4` X-ray (180q)](https://jsm0976.github.io/demos/facet-xray-qwen.html)

<p align="center">
  <img src="docs/assets/playground.png" alt="facet v2.0.1 Zero-Install Browser Playground showing real Qwen2.5-3B KV-cache INT4 collapse and P0 KIVI diagnosis" width="880" />
</p>
<p align="center">
  <img src="docs/assets/logit-lens.png" alt="facet Logit-Lens layer attribution for EXAONE-3.5-2.4B NF4 showing late-band origin layers" width="880" />
</p>

---

## Key Verified Findings (`RTX 4070 SUPER 12GB` · 4 Model Families)

Full version-by-version tables, methodology, and raw reports live in [`docs/benchmarks.md`](docs/benchmarks.md) and [`results/`](results/).

| Finding | Evidence (Exact Verified Numbers) |
| --- | --- |
| **Native `llama.cpp` KV `q4_0` collapses `Qwen2.5-3B`** | On `ko_longctx` (18q, `-fa on -c 8192`): `kv_q8_0` **`0.0010` KL (`100.0%`, `-115 MB` real VRAM)** vs `kv_q4_0` **`3.3519` KL (`32.71%` flip, `38.9%` Acc, `-212 MB`)** — confirming `v0.7.0` fake-quant collapse (`15.86` KL, `0.0%`) on real CUDA buffers. |
| **KIVI per-channel Key fixes `INT4` KV across 3 families** | `EXAONE-3.5-2.4B` (`60q v2`): `0.1202 → 0.0196` (**`-83.7%`**) · `Qwen2.5-3B` (`60q v2` / `long_ctx`): `10.0005 → 0.1023` (**`-99.0%`**) / `15.8555 → 0.0019` (`0` flips, `100.0%`) · `Llama-3.2-3B` (`60q v2` / `long_ctx`): `0.0980 → 0.0300` (**`-69.4%`**) / `0.0312 → 0.0116` (**`-62.8%`**). |
| **Official `GGUF Q8_0` beats `bitsandbytes LLM.int8()`** | `EXAONE-2.4B`: `0.0040` vs `0.0168` (**`4.2×` lower KL**) · `Qwen2.5-3B`: `0.0369` vs `0.1801` (**`4.9×`**) · `Qwen2.5-7B` (same-source): `0.0271` vs `0.0549` (**`2.0×` lower KL, `3.0×` fewer flips, `-1,386 MB` VRAM**). |
| **Projection-level FP16 beats full-block recovery** | `EXAONE-2.4B` `first_4:down_proj,o_proj` (`+331 MB`, **`-65%` VRAM** vs full `first_4`) beats full `first_4` on `p95` (`0.4164` vs `0.4571`), `Max` (`4.16` vs `4.33`), and flips (`89` vs `92`). `Qwen2.5-3B` `first_4:attn,last_4:attn` recovers `82%` of full `first_4` in `+103 MB`. |
| **Reasoning `<think>` collapse (`Qwen3-1.7B`)** | Naive `kv_int4` collapses the 4th family on `ko_v2` (**`12.6351` KL, `92.58%` flip, `0.0%` Acc**); KIVI+Sink cuts KL **`-99.67%` → `0.0415`**. Under `int8`/`nf4`/KIVI, Korean KL concentrates inside `<think>` (**`43.11×` / `122.29×` / `157.00×`** vs final answer, first flip at `6.0%`–`13.4%`). |
| **Speculative decoding compatibility (`spec-check`)** | Self-spec `Qwen2.5-3B` `kv_int4` drops to **`α=18.37%` (`0.61×` slower!)** while `KIVI+Sink` hits **`α=96.13%` (`2.58×`)**. Cross-size `EXAONE 2.4B→7.8B` hits **`α=90.75%`** (`json 99.21%`); Korean `grammar` is the weakest axis (`40.4%–52.4%`). |
| **Agent Tool-Calling collapse (`tool_v1`, 30q)** | Under `NF4`, **argument KL is `2.8×–40.3×` higher** than tool-name KL (`Llama-3.2-3B` `0.1170` vs `0.0029`, `Qwen2.5-3B` `0.0643` vs `0.0064`). Naive `kv_int4` kills `Qwen2.5-3B` (`76.7% → 0.0%`, `27/30 invalid_json`, `p=0.0000`); KIVI+Sink restores **`76.7%` (`0` regressions)**. |
| **Logit-Lens origin layer differs by architecture** | On `Qwen2.5-3B` `kv_int4`, all 6 top flips start at **`L0.0 / 35` (`early` band KL `5.5801`)**; `Qwen3-1.7B` `nf4` at **`L1.5 / 27`** (`5.6%`). On `EXAONE-3.5-2.4B` `nf4`, flips originate late (**`L19.5 / 29`, `67.2%`**, `early 0.0604 → late 0.4730`). |
| **Layer bottleneck flips with scale** | On 2–3B models, **`first_4`** dominates `NF4` recovery (`EXAONE-2.4B` `66.3%`, `Qwen2.5-3B` `52.8%`, `Llama-3.2-3B` `73.4%`); on `Qwen2.5-7B`, it flips to **`last_4` (`49.6%`)**. |

---

## Install

```bash
# Standalone PyPI package (zero runtime deps, 11 bundled suites)
pip install facet-llm

# Optional local HuggingFace GPU runner
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "facet-llm[gpu]"
```

---

## 60-Second Quickstart

```bash
# 1. Inspect bundled suites & validate (no git clone needed)
facet suites
facet validate ko_v2

# 2. One-command end-to-end audit (compare + X-ray + diagnose + gate + matrix)
facet audit --baseline sample_fp16 --candidate int4=sample_int4 --max-mean-kl 0.15 --out-dir out/audit

# 3. Auto-diagnose any report (PASS/FAIL + P0/P1/P2 CLI fixes)
facet diagnose --from-report results/v0.95/qwen-3b_native_kv_f16_vs_kv_q4_0.html --out out/diagnose.md

# 4. Zero-dep API runners (llama.cpp GGUF / Ollama / vLLM)
facet run-api --backend llama-cpp --base-url http://127.0.0.1:8080 --model Qwen/Qwen2.5-7B-Instruct-GGUF --precision q4_k_m --prompts ko_v2 --teacher-forcing-from out/base.jsonl --out out/q4_tf.jsonl
facet run-api --backend ollama --base-url http://127.0.0.1:11434 --model qwen2.5:7b --precision ollama_q4 --prompts ko_v2 --out out/ollama.jsonl
facet run-api --backend vllm --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct-AWQ --precision awq4 --prompts ko_v2 --teacher-forcing-from out/vllm_fp16.jsonl --out out/vllm_tf.jsonl

# 5. Local HF GPU: layer scan, Pareto budget recommendation & KIVI KV-cache
facet layer-scan --model Qwen/Qwen2.5-3B-Instruct --baseline base.jsonl --preset projections --precision nf4 --json-out out/proj_scan.json
facet recommend out/proj_scan.json --budget-mb 500 --num-layers 36 --out out/recommend.md
facet run-hf --model Qwen/Qwen2.5-3B-Instruct --prompts ko_longctx --precision nf4 --kv-cache int4_kivi_sink --teacher-forcing-from base_lc.jsonl --out out/kivi_tf.jsonl

# 6. CI regression gate with exact McNemar significance, reasoning split & custom suite packs
facet gate --from-report results/v0.60/exaone-2-4b-gguf_v2_bf16_vs_q8_0.html --max-mean-kl 0.05 --max-flip-rate 0.02 --max-axis-kl citation=0.05
facet gate base.jsonl cand.jsonl --autoscore --max-acc-drop-pp 2.0 --require-significant --alpha 0.05
facet reasoning base_qwen3.jsonl nf4_tf_qwen3.jsonl --out out/reasoning.md
facet lens --model Qwen/Qwen2.5-3B-Instruct --baseline base.jsonl --candidate kv_tf.jsonl --precision fp16 --kv-cache int4 --html-out out/lens.html
facet playground --preset "My Model=base.jsonl,cand.jsonl,lens.json" --preset "Sample=sample_fp16,sample_int4" --out out/playground.html
facet audit --suite-pack my_pack.json --baseline sample_fp16 --candidate int4=sample_int4 --out-dir out/pack_audit
```

---

## Reusable GitHub Action (`uses: jsm0976/facet@v3`)

```yaml
- uses: jsm0976/facet@v3
  with:
    report: reports/fp16_vs_q4.html
    max-mean-kl: "0.15"
    max-flip-rate: "0.05"
    max-axis-kl: "citation=0.20,json=0.10"
    post-comment: "true"
```

- **Live Safety Leaderboard (17 verified entries across 6 families):** https://jsm0976.github.io/demos/facet-leaderboard.html
- **Live Playground:** https://jsm0976.github.io/demos/facet-playground.html · **MoE:** https://jsm0976.github.io/demos/facet-moe.html · **VLM:** https://jsm0976.github.io/demos/facet-vlm.html · **Spec-Check:** https://jsm0976.github.io/demos/facet-spec.html
- **Free Kaggle `T4 × 2` (32 GB) 14B Notebook:** [`notebooks/facet_kaggle_14b.ipynb`](notebooks/facet_kaggle_14b.ipynb)

Outputs `passed`, `gate-report`, and `diagnose-report`, writes directly to `$GITHUB_STEP_SUMMARY`, and optionally comments on PRs.

---

## CLI Commands

| Command | Purpose |
| --- | --- |
| `facet suites` | List or resolve the 12 bundled suites (`ko_seed`, `ko_v1`, `ko_v2`, `ko_longctx`, `en_v2`, `code_v1`, `tool_v1`, `calib_*`, `sample_*`). |
| `facet validate` | Schema & category-balance check for prompt JSONLs. |
| `facet score` | Axis-aware Korean free-gen scorer (`arithmetic`, `citation`, `grammar`, `json`, `long_ctx`, `refusal`). |
| `facet compare` | Aligned token-level `KL` / `JS` / entropy / top-1 flip report (`md` / `json`). |
| `facet xray` | Standalone 3-column interactive HTML token-probability diff viewer. |
| `facet diagnose` | Automated severity classification + prioritized (`P0`/`P1`/`P2`) recovery commands. |
| `facet gate` | CI regression gate returning exit code `0` (PASS) or `1` (FAIL). |
| `facet audit` | One-command pipeline: compare + X-ray + diagnose + gate + matrix. |
| `facet matrix` | Cross-model Pareto SVG + axis/layer sensitivity heatmap dashboard (`md` / `json` / `html`). |
| `facet reasoning` | Separate `<think>` vs final-answer KL/flip asymmetry and detect unclosed CoT loops. |
| `facet lens` | Token-level Logit-Lens layer attribution (`L0..L-1` KL & probability SVG curves). |
| `facet playground` | Generate a 100% client-side, zero-install HTML quantization X-ray playground. |
| `facet tool-audit` | Audit Agent Tool-Calling schema regressions (`invalid_json`, `wrong_arg_type`, KL split). |
| `facet spec-check` | Exact Leviathan speculative decoding acceptance (`α`), greedy match & speedup curve. |
| `facet moe-scan` | MoE per-layer router collapse, Top-1 expert flip rate, Top-k Jaccard & fused-expert ablation. |
| `facet vlm-audit` | 4-way Vision-vs-LLM NF4 factorial ablation on multimodal VLMs (KL share, task accuracy & VRAM). |
| `facet leaderboard` | Validate JSON entries & render interactive Community Quantization Safety Leaderboard (`md`/`html`/`json`). |
| `facet layer-scan` | GPU sensitivity scan (`--preset blocks|projections`) measuring static VRAM & KL drop. |
| `facet recommend` | Budget-constrained Pareto `--keep-fp16` & `llama.cpp --override-tensor` recommender. |
| `facet recovery` | Compare uniform vs mixed-precision / KV-cache recovery runs (`label=tf[,free]`). |
| `facet run-api` | Zero-dep HTTP runner for `llama-cpp`, `ollama`, `vllm`, and `openai` servers. |
| `facet run-hf` | Optional local HuggingFace runner (`fp16`/`bf16`/`int8`/`nf4`, `--keep-fp16`, `--kv-cache`). |

---

## Release History

- **`v3.1.0`**: Shared lazy-GPU (`_hf_utils.py`) & HTML/CSS/JS (`_html.py`) refactor, zero `torch_dtype`/`min_pixels` deprecation warnings, modularized `tests/` (4 files, `51/51 OK`), `ruff` CI lint gate (caught & fixed `_free_gpu` bug in `moe.py`), and `torchao_int8` / `torchao_int4` / `hqq_int4` backend support verified on `GraniteMoe`.
- **`v3.0.0`**: Community Quantization Safety Leaderboard (`facet leaderboard`, 17 verified entries, `.github/workflows/leaderboard.yml` PR validator), Kaggle Free `T4 × 2` 14B one-click notebook (`notebooks/facet_kaggle_14b.ipynb`), live Leaderboard/MoE/VLM/Spec-Check demos, and `v3` reusable Action tag.
- **`v2.4.0`**: Multimodal VLM Vision-vs-LLM quantization ablation (`facet vlm-audit`, 4-way factorial matrix, synthetic PNG generator) verified on `Qwen/Qwen2.5-VL-3B-Instruct` (`LLM` `91.0%` vs `Vision` `9.0%` KL share, `-65.5%` VRAM, `12/12` accuracy).
- **`v2.3.0`**: MoE router collapse & expert flip analyzer (`facet moe-scan`, Top-1 flip, Top-k Jaccard, router KL, fused-expert/router INT4 fake-quant ablation) verified on `ibm-granite/granite-3.1-1b-a400m-instruct` (24L, 32 experts, 12,000 router decisions).
- **`v2.2.0`**: Speculative decoding compatibility & speedup analyzer (`facet spec-check`, exact Leviathan `α`, per-axis bars & `K` curve SVG) verified across self-speculative `Qwen2.5-3B` and cross-size `Qwen2.5` (`0.5B/3B→7B`) + `EXAONE` (`2.4B→7.8B`).
- **`v2.1.0`**: Agent Tool-Calling collapse suite (`tool_v1`, 30q, 12th bundled suite) + `facet tool-audit` (9-mode schema failure taxonomy, tool-name vs arguments KL split, exact McNemar test) verified across `Qwen2.5-3B`, native `EXAONE-3.5-2.4B`, and `Llama-3.2-3B`.
- **`v2.0.1`**: Multi-preset Browser Playground (`--preset`, 3 real GPU presets + synthetic sample, `kv_cache` label & `P0` KIVI diagnosis fix), `token_id`-keyed Logit-Lens KL + clean flip target selection, README screenshots, and engineering write-up.
- **`v2.0.0`**: Zero-install client-side Browser Playground (`facet playground`, 100% local drag-and-drop KL/JS, bootstrap CI, flip taxonomy, `<think>` split, live CI Gate simulator & Logit-Lens tab), live GitHub Pages demos, `v2` reusable Action tag.
- **`v1.3.0`**: Token-level Logit-Lens layer attribution (`facet lens`, inline SVG KL & probability curves, final-layer RMSNorm sanity check) across `Qwen3-1.7B`, `Qwen2.5-3B` (`NF4`/`kv_int4`), and native `EXAONE-3.5-2.4B`.
- **`v1.2.0`**: `<think>...</think>` CoT divergence analyzer (`facet reasoning`), think-stripped scoring, 4th architecture `Qwen/Qwen3-1.7B` benchmarks across `ko_v2`, `en_v2`, and `code_v1`.
- **`v1.1.0`**: Global `en_v2` (60q) & `code_v1` (30q) bundled suites (11 total), custom `--suite-pack` manifests, zero-dep bootstrap 95% CI & exact McNemar significance (`--require-significant`).
- **`v1.0.0`**: Stable API (`Production/Stable`), `diagnose` native `kv_q4_0` rule, slimmed README + [`docs/benchmarks.md`](docs/benchmarks.md), `v1` reusable Action tag.
- **`v0.9.5`**: Native packed `llama.cpp` KV-cache (`-ctk/-ctv q8_0/q4_0`), official same-source `Qwen2.5-7B-GGUF`, 3rd family `Llama-3.2-3B-Instruct`.
- **`v0.9.0`**: Wheel-bundled suites (`src/facet/data/`), `facet diagnose`, `facet audit`, `action.yml`, Python `3.11–3.14` CI.
- **`v0.8.0`**: Causal KIVI per-channel Key + attention sink KV-cache recovery, `7B`/`7.8B` GGUF, `ollama`/`vllm` backends.
- **`v0.7.0`**: `--kv-cache int8|int4`, `ko_longctx` (18q), `facet gate`, Matrix v2 Pareto/heatmap.
- **`v0.6.0`**: Zero-dep `facet run-api` (`llama-cpp`), real `GGUF` & `llama-imatrix IQ4_XS` ablation.
- **`v0.5.0`**: Projection scan (`--preset projections`), `facet recommend`, AWQ MSE grid-search calibration.
- **`v0.4.0` / `v0.4.1`**: Cross-scale layer scan, `--keep-fp16`, `facet recovery`.
- **`v0.3.0`**: 60q stress suite v2, `7B`/`7.8B` sweep, KO vs EN calibration ablation.
- **`v0.1.0` – `v0.2.2`**: Core divergence math, X-ray HTML workbench, `facet matrix`, 180q suite, PyPI Trusted Publishing.

---

## Development

```bash
git clone https://github.com/jsm0976/facet.git
cd facet
pip install -e .
python -m unittest discover -s tests -v
```

## License

MIT © 2026 Seongmin Jang ([@jsm0976](https://github.com/jsm0976))
