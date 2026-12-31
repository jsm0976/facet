"""MoE Router Collapse & Expert Flip Analyzer for facet (v2.3.0).

Pure Python standard library at import time — zero core runtime dependencies.
Heavy GPU libraries (`torch`, `transformers`, `bitsandbytes`) are lazily imported
only inside `run_moe_router_scan_hf()`.

Measures per-layer Mixture-of-Experts routing stability between FP16 and quantized
models:
- Top-1 expert flip rate
- Top-k routed expert Jaccard similarity
- Router probability KL divergence (`KL(P_fp16 || P_quant)`)
- Router entropy delta (sharpening vs uniform collapse)
- Output token KL divergence & Top-1 flip rate

Also supports fake-quantization of fused 3D expert tensors (`experts.gate_up_proj`,
`experts.down_proj`) and `TopKRouter.weight` parameters so MoE ablation works cleanly
even on `transformers 5.x` where BitsAndBytes skips non-`nn.Linear` fused MoE modules.
"""

from __future__ import annotations

import html
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from facet.divergence import entropy, kl_divergence
from facet.scoring import load_prompts

QuantPrecision = Literal["fp16", "bf16", "int8", "nf4"]
FakeQuantMode = Literal["none", "int8", "int4"]


def _normalize_probs(probs: Sequence[float], floor: float = 1e-9) -> dict[str, float]:
    vals = [max(floor, float(p)) for p in probs]
    total = sum(vals)
    if total <= 0.0:
        n = max(1, len(vals))
        return {str(i): 1.0 / n for i in range(n)}
    return {str(i): v / total for i, v in enumerate(vals)}


def _topk_indices(probs: Sequence[float], k: int) -> list[int]:
    kk = max(1, min(int(k), len(probs)))
    indexed = sorted(enumerate(probs), key=lambda x: (-float(x[1]), x[0]))
    return [idx for idx, _ in indexed[:kk]]


def compare_router_probs(
    base_probs: Sequence[float],
    cand_probs: Sequence[float],
    *,
    top_k: int = 2,
    floor: float = 1e-9,
) -> dict[str, Any]:
    """Compare FP16 (`base_probs`) vs quantized (`cand_probs`) router distributions."""
    n = min(len(base_probs), len(cand_probs))
    if n <= 0:
        return {
            "top1_flip": False,
            "base_top1": -1,
            "cand_top1": -1,
            "topk_jaccard": 1.0,
            "router_kl": 0.0,
            "base_entropy": 0.0,
            "cand_entropy": 0.0,
            "entropy_delta": 0.0,
        }

    b_slice = [float(x) for x in base_probs[:n]]
    c_slice = [float(x) for x in cand_probs[:n]]
    p_dist = _normalize_probs(b_slice, floor=floor)
    q_dist = _normalize_probs(c_slice, floor=floor)

    b_topk = _topk_indices(b_slice, top_k)
    c_topk = _topk_indices(c_slice, top_k)
    b_set = set(b_topk)
    c_set = set(c_topk)
    union = b_set | c_set
    jaccard = len(b_set & c_set) / len(union) if union else 1.0

    b_ent = entropy(p_dist)
    c_ent = entropy(q_dist)
    r_kl = kl_divergence(p_dist, q_dist, floor=floor)

    return {
        "top1_flip": b_topk[0] != c_topk[0],
        "base_top1": b_topk[0],
        "cand_top1": c_topk[0],
        "topk_jaccard": round(jaccard, 6),
        "router_kl": round(r_kl, 6),
        "base_entropy": round(b_ent, 6),
        "cand_entropy": round(c_ent, 6),
        "entropy_delta": round(c_ent - b_ent, 6),
    }


def summarize_moe_routing(
    layer_records: Sequence[Mapping[str, Any]],
    *,
    num_experts: int,
    top_k: int,
) -> dict[str, Any]:
    """Aggregate per-layer MoE routing comparison records into a summary."""
    buckets: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in layer_records:
        buckets[int(rec["layer"])].append(rec)

    by_layer: list[dict[str, Any]] = []
    all_flips = 0
    all_count = 0
    all_jacc = 0.0
    all_kl = 0.0
    all_ent_delta = 0.0

    for layer_idx in sorted(buckets.keys()):
        rows = buckets[layer_idx]
        n = len(rows)
        flips = sum(1 for r in rows if r.get("top1_flip"))
        jacc = sum(float(r.get("topk_jaccard", 1.0)) for r in rows) / n
        rkl = sum(float(r.get("router_kl", 0.0)) for r in rows) / n
        max_rkl = max(float(r.get("router_kl", 0.0)) for r in rows)
        ed = sum(float(r.get("entropy_delta", 0.0)) for r in rows) / n

        all_flips += flips
        all_count += n
        all_jacc += sum(float(r.get("topk_jaccard", 1.0)) for r in rows)
        all_kl += sum(float(r.get("router_kl", 0.0)) for r in rows)
        all_ent_delta += sum(float(r.get("entropy_delta", 0.0)) for r in rows)

        by_layer.append(
            {
                "layer": layer_idx,
                "tokens": n,
                "top1_flips": flips,
                "top1_flip_rate": round(flips / n, 6),
                "mean_topk_jaccard": round(jacc, 6),
                "mean_router_kl": round(rkl, 6),
                "max_router_kl": round(max_rkl, 6),
                "mean_entropy_delta": round(ed, 6),
            }
        )

    mean_flip_rate = all_flips / all_count if all_count else 0.0
    mean_jacc = all_jacc / all_count if all_count else 1.0
    mean_kl = all_kl / all_count if all_count else 0.0
    mean_ed = all_ent_delta / all_count if all_count else 0.0

    worst_layer = (
        max(by_layer, key=lambda r: (r["top1_flip_rate"], r["mean_router_kl"]))
        if by_layer
        else None
    )
    router_fragile = bool(mean_flip_rate >= 0.10 or mean_kl >= 0.05)

    return {
        "num_experts": int(num_experts),
        "top_k": int(top_k),
        "num_layers_scanned": len(by_layer),
        "total_router_decisions": all_count,
        "mean_top1_flip_rate": round(mean_flip_rate, 6),
        "total_top1_flips": all_flips,
        "mean_topk_jaccard": round(mean_jacc, 6),
        "mean_router_kl": round(mean_kl, 6),
        "mean_entropy_delta": round(mean_ed, 6),
        "worst_layer": worst_layer,
        "router_fragile": router_fragile,
        "by_layer": by_layer,
    }


def render_moe_md(report: Mapping[str, Any], *, title: str | None = None) -> str:
    """Render a concise Markdown MoE router stability report."""
    s = report["summary"]
    inv = report.get("inventory") or {}
    out_m = report.get("output_metrics") or {}
    heading = title or (
        f"facet MoE Router Scan — {report.get('model', 'model')} ({report.get('config_label', report.get('precision', 'quant'))})"
    )
    status = "FRAGILE" if s.get("router_fragile") else "STABLE"
    worst = s.get("worst_layer")
    lines = [
        f"# {heading}",
        "",
        f"- **Model:** `{report.get('model', 'unknown')}` · **Architecture:** `{report.get('architecture', 'unknown')}`",
        f"- **Config:** `{report.get('config_label', report.get('precision', 'nf4'))}` · **Experts:** `{s['num_experts']}` (top-`{s['top_k']}`) · **Layers:** `{s['num_layers_scanned']}`",
        f"- **Prompts / Output Tokens:** `{report.get('prompts_scanned', 0)}` / `{out_m.get('total_tokens', 0)}` · **Router Decisions:** `{s['total_router_decisions']}`",
        f"- **Router Verdict:** **`{status}`** · **Mean Top-1 Expert Flip:** **`{s['mean_top1_flip_rate'] * 100:.2f}%`** (`{s['total_top1_flips']}/{s['total_router_decisions']}`)",
        f"- **Mean Top-{s['top_k']} Jaccard:** `{s['mean_topk_jaccard'] * 100:.2f}%` · **Mean Router KL:** `{s['mean_router_kl']:.6f}` nats · **Entropy Δ:** `{s['mean_entropy_delta']:+.6f}`",
    ]
    if worst:
        lines.append(
            f"- **Worst Layer:** `L{worst['layer']}` (`{worst['top1_flip_rate'] * 100:.2f}%` Top-1 flip, `{worst['mean_router_kl']:.6f}` router KL, `{worst['mean_topk_jaccard'] * 100:.2f}%` Jaccard)"
        )
    if out_m:
        lines.append(
            f"- **Output Token Drift:** Mean KL `{out_m.get('mean_kl', 0.0):.4f}` nats · Top-1 Token Flip `{out_m.get('top1_flip_rate', 0.0) * 100:.2f}%` (`{out_m.get('top1_flips', 0)}/{out_m.get('total_tokens', 0)}`)"
        )
    if inv:
        lines += [
            f"- **VRAM (FP16 → Config):** `{inv.get('base_vram_mb', 0.0):.1f}` → `{inv.get('cand_vram_mb', 0.0):.1f}` MB (`Δ {inv.get('cand_vram_mb', 0.0) - inv.get('base_vram_mb', 0.0):+.1f}` MB)",
            f"- **Quantization Inventory:** BnB quantized linear layers `{inv.get('quantized_linear_count', 0)}` · Router modules `{inv.get('router_module_count', 0)}` (`{inv.get('router_param_count', 0):,}` params, protected=`{inv.get('protect_routers', False)}`, fake_quant=`{inv.get('router_quant', 'none')}`) · Fused expert tensors `{inv.get('expert_tensor_count', 0)}` (`{inv.get('expert_param_count', 0):,}` params, fake_quant=`{inv.get('experts_quant', 'none')}`)",
        ]
        if inv.get("bnb_skip_modules"):
            lines.append(f"- **BnB Skipped Router/Head Modules:** `{len(inv['bnb_skip_modules'])}`")
        if inv.get("note"):
            lines += ["", f"> **Note:** {inv['note']}"]

    lines += [
        "",
        "## Per-Layer Router Stability",
        "",
        f"| Layer | Decisions | Top-1 Flip Rate | Top-{s['top_k']} Jaccard | Mean Router KL | Max Router KL | Entropy Δ |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in s.get("by_layer") or []:
        lines.append(
            f"| `L{row['layer']}` | {row['tokens']} | {row['top1_flip_rate'] * 100:.2f}% | "
            f"{row['mean_topk_jaccard'] * 100:.2f}% | {row['mean_router_kl']:.6f} | "
            f"{row['max_router_kl']:.6f} | {row['mean_entropy_delta']:+.6f} |"
        )
    return "\n".join(lines) + "\n"


def render_moe_html(report: Mapping[str, Any], *, title: str | None = None) -> str:
    """Render a standalone zero-dependency HTML/SVG MoE router stability viewer."""
    s = report["summary"]
    inv = report.get("inventory") or {}
    out_m = report.get("output_metrics") or {}
    model_short = str(report.get("model", "model")).split("/")[-1]
    page_title = title or f"facet MoE Scan — {model_short} ({report.get('config_label', report.get('precision', 'quant'))})"
    esc_title = html.escape(page_title)
    safe_json = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    verdict = "FRAGILE" if s.get("router_fragile") else "STABLE"
    v_color = "#dc2626" if s.get("router_fragile") else "#0f766e"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{esc_title}</title>
<style>
body {{ margin: 0; font-family: ui-sans-serif, system-ui, sans-serif; background: #f6f8fb; color: #16202e; }}
header {{ background: #fff; border-bottom: 1px solid #dce3ec; padding: 16px 24px; }}
header h1 {{ margin: 0 0 4px; font-size: 20px; }}
.sub {{ font-size: 13px; color: #5b6778; }}
.wrap {{ max-width: 1120px; margin: 0 auto; padding: 20px 24px 48px; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 16px; }}
.card {{ background: #fff; border: 1px solid #dce3ec; border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }}
.klbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: .04em; color: #5b6778; }}
.kval {{ font-size: 22px; font-weight: 700; margin-top: 3px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; }}
svg {{ width: 100%; height: auto; display: block; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
th, td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
.mono {{ font-family: ui-monospace, SFMono-Regular, monospace; }}
</style>
</head>
<body>
<header>
  <h1>{esc_title}</h1>
  <div class="sub"><code>{html.escape(str(report.get('model', '')))}</code> · <code>{html.escape(str(report.get('config_label', report.get('precision', ''))))}</code> · {s['num_experts']} experts (top-{s['top_k']}) · {s['num_layers_scanned']} layers</div>
</header>
<div class="wrap">
  <div class="kpis">
    <div class="card" style="margin:0"><div class="klbl">Router Status</div><div class="kval" style="color:{v_color}">{verdict}</div></div>
    <div class="card" style="margin:0"><div class="klbl">Top-1 Expert Flip</div><div class="kval">{s['mean_top1_flip_rate']*100:.2f}%</div></div>
    <div class="card" style="margin:0"><div class="klbl">Mean Router KL</div><div class="kval">{s['mean_router_kl']:.4f}</div></div>
    <div class="card" style="margin:0"><div class="klbl">Top-{s['top_k']} Jaccard</div><div class="kval">{s['mean_topk_jaccard']*100:.1f}%</div></div>
    <div class="card" style="margin:0"><div class="klbl">Output Token KL</div><div class="kval">{out_m.get('mean_kl', 0.0):.4f}</div></div>
  </div>
  <div class="grid">
    <div class="card"><h3 style="margin:0 0 8px;font-size:15px">Per-Layer Top-1 Expert Flip Rate (%)</h3><svg id="flip-svg" viewBox="0 0 520 250"></svg></div>
    <div class="card"><h3 style="margin:0 0 8px;font-size:15px">Per-Layer Mean Router KL (nats)</h3><svg id="kl-svg" viewBox="0 0 520 250"></svg></div>
  </div>
  <div class="card">
    <h3 style="margin:0 0 8px;font-size:15px">Layer Breakdown</h3>
    <table><thead><tr><th>Layer</th><th>Decisions</th><th>Top-1 Flip</th><th>Top-{s['top_k']} Jaccard</th><th>Mean KL</th><th>Max KL</th><th>Entropy Δ</th></tr></thead><tbody id="layer-body"></tbody></table>
  </div>
  <div class="card" style="font-size:12.5px;color:#475569">
    <strong>Inventory:</strong> BnB linear={inv.get('quantized_linear_count', 0)} · routers={inv.get('router_module_count', 0)} ({inv.get('router_param_count', 0):,} params, protected={inv.get('protect_routers', False)}, quant={inv.get('router_quant', 'none')}) · experts={inv.get('expert_tensor_count', 0)} ({inv.get('expert_param_count', 0):,} params, quant={inv.get('experts_quant', 'none')}) · VRAM {inv.get('base_vram_mb', 0.0):.1f} → {inv.get('cand_vram_mb', 0.0):.1f} MB
  </div>
</div>
<script>
const MOE = {safe_json};
function drawBars(svgId, rows, valFn, fmtFn, color) {{
  const svg = document.getElementById(svgId);
  const W = 520, H = 250, pL = 46, pR = 14, pT = 18, pB = 34;
  const maxV = Math.max(0.001, ...rows.map(valFn)) * 1.15;
  const bw = Math.max(4, (W - pL - pR) / Math.max(1, rows.length) - 3);
  let out = `<line x1="${{pL}}" y1="${{H-pB}}" x2="${{W-pR}}" y2="${{H-pB}}" stroke="#cbd5e1"/>`;
  out += `<text x="${{pL-6}}" y="${{pT+6}}" text-anchor="end" font-size="10" fill="#64748b">${{fmtFn(maxV)}}</text>`;
  out += `<text x="${{pL-6}}" y="${{H-pB}}" text-anchor="end" font-size="10" fill="#64748b">0</text>`;
  rows.forEach((r, i) => {{
    const v = valFn(r);
    const h = Math.max(1, (v / maxV) * (H - pT - pB));
    const x = pL + i * ((W - pL - pR) / Math.max(1, rows.length)) + 1.5;
    const y = H - pB - h;
    out += `<rect x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{bw.toFixed(1)}}" height="${{h.toFixed(1)}}" rx="2" fill="${{color}}"><title>L${{r.layer}}: ${{fmtFn(v)}}</title></rect>`;
    if (rows.length <= 16 || i % Math.ceil(rows.length / 12) === 0 || i === rows.length - 1) {{
      out += `<text x="${{(x + bw/2).toFixed(1)}}" y="${{H-16}}" text-anchor="middle" font-size="10" fill="#64748b">L${{r.layer}}</text>`;
    }}
  }});
  svg.innerHTML = out;
}}
const rows = (MOE.summary && MOE.summary.by_layer) || [];
drawBars("flip-svg", rows, r => r.top1_flip_rate * 100, v => v.toFixed(1) + "%", "#d97706");
drawBars("kl-svg", rows, r => r.mean_router_kl, v => v.toFixed(3), "#1d4ed8");
document.getElementById("layer-body").innerHTML = rows.map(r =>
  `<tr><td class="mono">L${{r.layer}}</td><td>${{r.tokens}}</td><td>${{(r.top1_flip_rate*100).toFixed(2)}}%</td><td>${{(r.mean_topk_jaccard*100).toFixed(2)}}%</td><td class="mono">${{r.mean_router_kl.toFixed(6)}}</td><td class="mono">${{r.max_router_kl.toFixed(6)}}</td><td class="mono">${{(r.mean_entropy_delta >= 0 ? "+" : "") + r.mean_entropy_delta.toFixed(6)}}</td></tr>`
).join("");
</script>
</body>
</html>
"""


def _format_prompt(tokenizer: Any, text: str, use_chat_template: bool) -> str:
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return text


def _discover_router_modules(model: Any) -> tuple[list[tuple[str, Any]], list[str]]:
    """Return `(all_router_modules, linear_router_names)` for MoE models."""
    routers: list[tuple[str, Any]] = []
    linear_names: list[str] = []
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__.lower()
        low = name.lower()
        if "shared_expert" in low:
            continue
        is_router = (
            "topkrouter" in cls_name
            or "router" in low.split(".")[-1]
            or (low.endswith(".mlp.gate") and "gate_proj" not in low)
        )
        if not is_router:
            continue
        # Only keep leaf modules carrying router weights.
        if hasattr(mod, "weight") and mod.weight is not None and mod.weight.ndim == 2:
            routers.append((name, mod))
            if cls_name == "linear":
                linear_names.append(name)
    return routers, linear_names


def _discover_expert_tensors(model: Any) -> list[tuple[str, Any]]:
    """Find fused 3D expert weight Parameters (transformers 5.x GraniteMoe/OLMoE/Qwen2Moe)."""
    out: list[tuple[str, Any]] = []
    for name, param in model.named_parameters():
        if "experts." in name and param.ndim == 3:
            out.append((name, param))
    return out


def _fake_quant_tensor_inplace(param: Any, mode: FakeQuantMode, *, group_size: int = 128) -> None:
    """Apply symmetric/asymmetric per-group fake quantization to a weight tensor in place."""
    if mode == "none":
        return
    import torch

    qmax = 255.0 if mode == "int8" else 15.0
    orig_dtype = param.dtype
    with torch.no_grad():
        w = param.data.float()
        last = w.shape[-1]
        if last >= group_size and last % group_size == 0:
            flat = w.view(*w.shape[:-1], last // group_size, group_size)
            tmin = flat.amin(dim=-1, keepdim=True)
            tmax = flat.amax(dim=-1, keepdim=True)
            scale = (tmax - tmin).clamp(min=1e-8) / qmax
            q = torch.round((flat - tmin) / scale).clamp(0.0, qmax)
            dq = (q * scale + tmin).view_as(w)
        else:
            tmin = w.amin(dim=-1, keepdim=True)
            tmax = w.amax(dim=-1, keepdim=True)
            scale = (tmax - tmin).clamp(min=1e-8) / qmax
            q = torch.round((w - tmin) / scale).clamp(0.0, qmax)
            dq = q * scale + tmin
        param.data.copy_(dq.to(orig_dtype))


def _count_bnb_linear(model: Any) -> int:
    cnt = 0
    for mod in model.modules():
        cls = type(mod).__name__
        if cls in ("Linear4bit", "Linear8bitLt"):
            cnt += 1
    return cnt


def _collect_router_probs(
    out: Any,
    captured_hooks: list[Any],
    *,
    num_layers: int,
    gen_len: int,
    torch_mod: Any,
) -> list[list[list[float]]]:
    """Return `[layer_idx][tok_pos][expert_idx]` probabilities for the generated slice."""
    raw = getattr(out, "router_logits", None)
    if raw is not None and len(raw) > 0:
        seq_list = list(raw)
    else:
        seq_list = captured_hooks
    per_layer: list[list[list[float]]] = []
    for li in range(min(num_layers, len(seq_list))):
        rl = seq_list[li]
        if rl is None:
            per_layer.append([])
            continue
        if isinstance(rl, tuple):
            rl = rl[0]
        if rl.ndim == 3:
            rl = rl[0]
        # Take the last `gen_len` positions (predicting each generated token).
        sl = rl[-gen_len:, :].float()
        probs = torch_mod.softmax(sl, dim=-1).cpu().tolist()
        per_layer.append(probs)
    return per_layer


def run_moe_router_scan_hf(
    model_id: str,
    prompts_path: str | Path,
    *,
    precision: QuantPrecision = "nf4",
    protect_routers: bool = False,
    router_quant: FakeQuantMode = "none",
    experts_quant: FakeQuantMode = "none",
    max_prompts: int = 18,
    max_new_tokens: int = 32,
    use_chat_template: bool = True,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Run paired FP16 vs quantized MoE router scan on a local HuggingFace GPU model."""
    import gc
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    prompts = load_prompts(prompts_path)[: max(1, int(max_prompts))]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    arch = (cfg.architectures or [type(cfg).__name__])[0]
    num_layers = int(getattr(cfg, "num_hidden_layers", 0))
    num_experts = int(getattr(cfg, "num_local_experts", getattr(cfg, "num_experts", 0)))
    top_k = int(getattr(cfg, "num_experts_per_tok", getattr(cfg, "num_selected_experts", 2)))

    def _free_gpu() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass 1: FP16 baseline greedy decode + teacher-forced router/logits capture
    _free_gpu()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    base_model.eval()
    base_vram_mb = (
        torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    )

    routers_base, linear_router_names = _discover_router_modules(base_model)
    expert_tensors_base = _discover_expert_tensors(base_model)
    router_param_count = sum(int(m.weight.numel()) for _, m in routers_base)
    expert_param_count = sum(int(p.numel()) for _, p in expert_tensors_base)
    if num_experts == 0 and routers_base:
        num_experts = int(routers_base[0][1].weight.shape[0])

    # Pre-run greedy decode and teacher-forced router capture on CPU buffers.
    cached_items: list[dict[str, Any]] = []
    with torch.inference_mode():
        for rec in prompts:
            formatted = _format_prompt(tokenizer, rec["prompt"], use_chat_template)
            enc = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
            p_ids = enc["input_ids"].to(base_model.device)
            p_len = int(p_ids.shape[1])
            gen = base_model.generate(
                p_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            gen_ids = gen[:, p_len:]
            if gen_ids.shape[1] == 0:
                continue
            full_ids = torch.cat([p_ids, gen_ids], dim=1)
            hook_buf: list[Any] = []
            handles = []
            try:
                out = base_model(input_ids=full_ids, output_router_logits=True, use_cache=False)
            except TypeError:
                for _, rmod in routers_base:
                    handles.append(rmod.register_forward_hook(lambda _m, _i, o: hook_buf.append(o)))
                out = base_model(input_ids=full_ids, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            g_len = int(gen_ids.shape[1])
            # Logits at positions p_len-1 .. p_len+g_len-2 predict gen_ids[0..g_len-1]
            logit_slice = out.logits[0, p_len - 1 : p_len - 1 + g_len, :].float()
            topk_vals, topk_idx = torch.topk(torch.log_softmax(logit_slice, dim=-1), k=5, dim=-1)
            r_probs = _collect_router_probs(
                out,
                hook_buf,
                num_layers=num_layers,
                gen_len=g_len,
                torch_mod=torch,
            )
            # Align router positions strictly to logit_slice (shift by -1 token).
            r_probs_aligned: list[list[list[float]]] = []
            raw_r = getattr(out, "router_logits", None)
            seq_r = list(raw_r) if (raw_r is not None and len(raw_r) > 0) else hook_buf
            for li in range(min(num_layers, len(seq_r))):
                rl = seq_r[li]
                if isinstance(rl, tuple):
                    rl = rl[0]
                if rl.ndim == 3:
                    rl = rl[0]
                sl = rl[p_len - 1 : p_len - 1 + g_len, :].float()
                r_probs_aligned.append(torch.softmax(sl, dim=-1).cpu().tolist())
            if r_probs_aligned:
                r_probs = r_probs_aligned

            cached_items.append(
                {
                    "id": rec["id"],
                    "category": rec.get("category", "general"),
                    "prompt_ids": p_ids.cpu(),
                    "gen_ids": gen_ids.cpu(),
                    "base_top5_idx": topk_idx.cpu().tolist(),
                    "base_top5_prob": torch.exp(topk_vals).cpu().tolist(),
                    "base_router_probs": r_probs,
                }
            )

    del base_model
    _free_gpu()

    # Pass 2: Load quantized candidate
    bnb_skip: list[str] = []
    if protect_routers:
        bnb_skip = sorted(set(linear_router_names + ["lm_head"]))

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": trust_remote_code,
    }
    if precision in ("fp16", "bf16"):
        load_kwargs["torch_dtype"] = torch.float16 if precision == "fp16" else torch.bfloat16
    elif precision == "int8":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=bnb_skip if bnb_skip else None,
        )
    elif precision == "nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=bnb_skip if bnb_skip else None,
        )
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    cand_model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    cand_model.eval()
    routers_cand, _ = _discover_router_modules(cand_model)
    expert_tensors_cand = _discover_expert_tensors(cand_model)

    if router_quant != "none" and not protect_routers:
        for _, rmod in routers_cand:
            _fake_quant_tensor_inplace(rmod.weight, router_quant, group_size=128)
    if experts_quant != "none":
        for _, eparam in expert_tensors_cand:
            _fake_quant_tensor_inplace(eparam, experts_quant, group_size=128)

    cand_vram_mb = (
        torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    )
    bnb_linear_count = _count_bnb_linear(cand_model)

    layer_records: list[dict[str, Any]] = []
    out_kls: list[float] = []
    out_flips = 0
    out_total = 0

    with torch.inference_mode():
        for item in cached_items:
            p_ids = item["prompt_ids"].to(cand_model.device)
            gen_ids = item["gen_ids"].to(cand_model.device)
            p_len = int(p_ids.shape[1])
            g_len = int(gen_ids.shape[1])
            full_ids = torch.cat([p_ids, gen_ids], dim=1)

            hook_buf = []
            handles = []
            try:
                out = cand_model(input_ids=full_ids, output_router_logits=True, use_cache=False)
            except TypeError:
                for _, rmod in routers_cand:
                    handles.append(rmod.register_forward_hook(lambda _m, _i, o: hook_buf.append(o)))
                out = cand_model(input_ids=full_ids, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            # Output token KL & Top-1 flip (strictly aligned via token_id)
            logit_slice = out.logits[0, p_len - 1 : p_len - 1 + g_len, :].float()
            cand_log_probs = torch.log_softmax(logit_slice, dim=-1)
            cand_top1 = torch.argmax(cand_log_probs, dim=-1).cpu().tolist()
            for ti in range(g_len):
                b_idx = item["base_top5_idx"][ti]
                b_pr = item["base_top5_prob"][ti]
                c_pr = torch.exp(cand_log_probs[ti, b_idx]).cpu().tolist()
                p_dist = {str(k): float(v) for k, v in zip(b_idx, b_pr)}
                q_dist = {str(k): float(v) for k, v in zip(b_idx, c_pr)}
                out_kls.append(kl_divergence(p_dist, q_dist))
                if int(cand_top1[ti]) != int(b_idx[0]):
                    out_flips += 1
                out_total += 1

            # Router probability comparison
            raw_r = getattr(out, "router_logits", None)
            seq_r = list(raw_r) if (raw_r is not None and len(raw_r) > 0) else hook_buf
            base_r = item["base_router_probs"]
            for li in range(min(len(base_r), len(seq_r))):
                rl = seq_r[li]
                if isinstance(rl, tuple):
                    rl = rl[0]
                if rl.ndim == 3:
                    rl = rl[0]
                c_probs_all = torch.softmax(rl[p_len - 1 : p_len - 1 + g_len, :].float(), dim=-1).cpu().tolist()
                for ti in range(min(len(base_r[li]), len(c_probs_all))):
                    cmp_r = compare_router_probs(base_r[li][ti], c_probs_all[ti], top_k=top_k)
                    cmp_r["layer"] = li
                    cmp_r["prompt_id"] = item["id"]
                    cmp_r["pos"] = ti
                    layer_records.append(cmp_r)

    del cand_model
    _free_gpu()

    summary = summarize_moe_routing(layer_records, num_experts=num_experts, top_k=top_k)
    parts = [precision]
    if experts_quant != "none":
        parts.append(f"experts_{experts_quant}")
    if router_quant != "none" and not protect_routers:
        parts.append(f"router_{router_quant}")
    if protect_routers:
        parts.append("protect_routers")
    config_label = "+".join(parts)

    note = ""
    if expert_param_count > 0 and bnb_linear_count > 0 and experts_quant == "none":
        note = (
            "In transformers 5.x, fused 3D MoE experts and TopKRouter modules are not nn.Linear, "
            "so standard BitsAndBytes only quantized attention/shared linear layers while keeping experts and routers in FP16."
        )

    return {
        "model": model_id,
        "architecture": arch,
        "precision": precision,
        "config_label": config_label,
        "prompts_scanned": len(cached_items),
        "summary": summary,
        "output_metrics": {
            "total_tokens": out_total,
            "mean_kl": round(sum(out_kls) / len(out_kls), 6) if out_kls else 0.0,
            "top1_flips": out_flips,
            "top1_flip_rate": round(out_flips / out_total, 6) if out_total else 0.0,
        },
        "inventory": {
            "base_vram_mb": round(base_vram_mb, 1),
            "cand_vram_mb": round(cand_vram_mb, 1),
            "quantized_linear_count": bnb_linear_count,
            "router_module_count": len(routers_base),
            "router_param_count": router_param_count,
            "router_modules_protected": len(bnb_skip),
            "bnb_skip_modules": bnb_skip,
            "protect_routers": protect_routers,
            "router_quant": "none" if protect_routers else router_quant,
            "expert_tensor_count": len(expert_tensors_base),
            "expert_param_count": expert_param_count,
            "experts_quant": experts_quant,
            "note": note,
        },
    }
