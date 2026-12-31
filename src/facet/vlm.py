"""Multimodal (VLM) Vision-vs-LLM Quantization Split Analyzer for facet (v2.4.0).

Pure Python standard library at import time — zero core runtime dependencies.
Heavy GPU/image libraries (`torch`, `transformers`, `bitsandbytes`, `PIL`) are lazily
imported only inside `run_vlm_ablation_hf()`.

Runs a 4-way factorial ablation across Vision encoder vs LLM decoder:
1. `fp16_all`        — baseline (Vision FP16 + LLM FP16)
2. `nf4_vision_only` — Vision NF4 + LLM FP16
3. `nf4_llm_only`    — Vision FP16 + LLM NF4
4. `nf4_all`         — Vision NF4 + LLM NF4

Computes exact KL attribution (`vision_kl_share_pct`, `llm_kl_share_pct`,
`interaction_kl`), per-task accuracy, VRAM delta, and logs exact quantized vs FP16
linear layer counts for both Vision and LLM towers.
"""

from __future__ import annotations

import gc
import html
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from facet.divergence import kl_divergence

CONDITION_ORDER = ("fp16_all", "nf4_vision_only", "nf4_llm_only", "nf4_all")


def _norm_text(s: str) -> str:
    return re.sub(r"[\s,원%$₩]+", "", str(s or "").strip().lower())


def _score_vlm_item(output: str, expected: str, *, meta: Mapping[str, Any] | None = None) -> bool:
    """Deterministic substring / numeric-normalized matcher for VLM diagnostic items."""
    out = str(output or "").strip()
    if not out:
        return False
    m = dict(meta or {})
    must = m.get("must_contain")
    if isinstance(must, list) and must:
        low_out = out.lower()
        norm_out = _norm_text(out)
        for req in must:
            r_str = str(req)
            if r_str.lower() in low_out or _norm_text(r_str) in norm_out:
                continue
            return False
        return True
    accepted = [expected] + [str(x) for x in (m.get("accepted") or []) if str(x)]
    norm_out = _norm_text(out)
    return any(_norm_text(a) in norm_out for a in accepted if a)


def summarize_vlm_ablation(runs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize 4-way Vision-vs-LLM quantization ablation results."""
    v_run = runs.get("nf4_vision_only") or {}
    l_run = runs.get("nf4_llm_only") or {}
    b_run = runs.get("nf4_all") or {}
    f_run = runs.get("fp16_all") or {}

    vision_kl = float(v_run.get("mean_kl", 0.0))
    llm_kl = float(l_run.get("mean_kl", 0.0))
    both_kl = float(b_run.get("mean_kl", 0.0))
    additive = vision_kl + llm_kl
    if additive > 1e-12:
        vision_share = vision_kl / additive * 100.0
        llm_share = llm_kl / additive * 100.0
    else:
        vision_share = 0.0
        llm_share = 0.0
    interaction_kl = both_kl - additive

    if vision_share >= 60.0:
        dominant = "vision"
        recommendation = (
            "Vision encoder dominates quantization drift. Keep the Vision tower/projector in FP16 "
            "(`nf4_llm_only`) to preserve OCR/chart fidelity while capturing most VRAM savings."
        )
    elif llm_share >= 60.0:
        dominant = "llm"
        recommendation = (
            "LLM decoder dominates quantization drift. Quantizing the Vision encoder alone is relatively safe; "
            "focus mixed-precision recovery (e.g., FP16 sensitive LLM blocks) on the language backbone."
        )
    else:
        dominant = "balanced"
        recommendation = (
            "Vision and LLM contribute comparably to quantization drift. Test `nf4_llm_only` vs `nf4_all` "
            "per target task (OCR/Korean doc vs reasoning) before deploying full 4-bit."
        )

    # Per-task accuracy matrix across conditions
    tasks: set[str] = set()
    for cond in CONDITION_ORDER:
        bt = (runs.get(cond) or {}).get("by_task") or {}
        tasks.update(bt.keys())

    by_task: list[dict[str, Any]] = []
    for task in sorted(tasks):
        row: dict[str, Any] = {"task": task}
        for cond in CONDITION_ORDER:
            info = ((runs.get(cond) or {}).get("by_task") or {}).get(task) or {}
            row[cond] = info.get("accuracy")
            if "count" not in row and "count" in info:
                row["count"] = info["count"]
        by_task.append(row)

    base_vram = float(f_run.get("vram_mb", 0.0))
    conditions_table = []
    for cond in CONDITION_ORDER:
        if cond not in runs:
            continue
        r = runs[cond]
        vram = float(r.get("vram_mb", 0.0))
        conditions_table.append(
            {
                "condition": cond,
                "mean_kl": round(float(r.get("mean_kl", 0.0)), 6),
                "top1_flip_rate": round(float(r.get("top1_flip_rate", 0.0)), 6),
                "accuracy": round(float(r.get("accuracy", 0.0)), 6),
                "passed": int(r.get("passed", 0)),
                "total": int(r.get("total", 0)),
                "vram_mb": round(vram, 1),
                "vram_saved_mb": round(base_vram - vram, 1) if base_vram > 0 else 0.0,
                "vision_quantized_layers": int(r.get("vision_quantized_layers", 0)),
                "vision_fp16_layers": int(r.get("vision_fp16_layers", 0)),
                "llm_quantized_layers": int(r.get("llm_quantized_layers", 0)),
                "llm_fp16_layers": int(r.get("llm_fp16_layers", 0)),
            }
        )

    return {
        "vision_kl": round(vision_kl, 6),
        "llm_kl": round(llm_kl, 6),
        "both_kl": round(both_kl, 6),
        "vision_kl_share_pct": round(vision_share, 2),
        "llm_kl_share_pct": round(llm_share, 2),
        "interaction_kl": round(interaction_kl, 6),
        "dominant_component": dominant,
        "recommendation": recommendation,
        "conditions": conditions_table,
        "by_task": by_task,
    }


def render_vlm_md(report: Mapping[str, Any], *, title: str | None = None) -> str:
    """Render a concise Markdown VLM Vision-vs-LLM quantization ablation report."""
    s = report["summary"]
    heading = title or f"facet VLM Vision-vs-LLM Ablation — {report.get('model', 'model')}"
    lines = [
        f"# {heading}",
        "",
        f"- **Model:** `{report.get('model', 'unknown')}` · **Architecture:** `{report.get('architecture', 'unknown')}` · **Items:** `{report.get('items_count', 0)}`",
        f"- **Dominant Drift Component:** **`{s['dominant_component'].upper()}`**",
        f"- **KL Attribution:** Vision-only `{s['vision_kl']:.4f}` (`{s['vision_kl_share_pct']:.1f}%`) · LLM-only `{s['llm_kl']:.4f}` (`{s['llm_kl_share_pct']:.1f}%`) · Both `{s['both_kl']:.4f}` · Interaction `{s['interaction_kl']:+.4f}` nats",
        f"- **Recommendation:** {s['recommendation']}",
        "",
        "## 4-Way Factorial Ablation Matrix",
        "",
        "| Condition | Mean KL | Top-1 Flip | Accuracy | VRAM (MB) | Saved (MB) | Vision Q/FP16 | LLM Q/FP16 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in s.get("conditions") or []:
        lines.append(
            f"| `{c['condition']}` | {c['mean_kl']:.4f} | {c['top1_flip_rate'] * 100:.2f}% | "
            f"{c['accuracy'] * 100:.1f}% ({c['passed']}/{c['total']}) | {c['vram_mb']:.1f} | "
            f"{c['vram_saved_mb']:+.1f} | {c['vision_quantized_layers']}/{c['vision_fp16_layers']} | "
            f"{c['llm_quantized_layers']}/{c['llm_fp16_layers']} |"
        )

    lines += [
        "",
        "## Accuracy by Task",
        "",
        "| Task | n | `fp16_all` | `nf4_vision_only` | `nf4_llm_only` | `nf4_all` |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    def _fmt(v: Any) -> str:
        return f"{float(v) * 100:.1f}%" if v is not None else "-"
    for row in s.get("by_task") or []:
        lines.append(
            f"| `{row['task']}` | {row.get('count', '-')} | {_fmt(row.get('fp16_all'))} | "
            f"{_fmt(row.get('nf4_vision_only'))} | {_fmt(row.get('nf4_llm_only'))} | {_fmt(row.get('nf4_all'))} |"
        )
    return "\n".join(lines) + "\n"


def render_vlm_html(report: Mapping[str, Any], *, title: str | None = None) -> str:
    """Render a standalone zero-dependency HTML/SVG VLM Vision-vs-LLM ablation dashboard."""
    s = report["summary"]
    model_short = str(report.get("model", "model")).split("/")[-1]
    page_title = title or f"facet VLM Ablation — {model_short}"
    esc_title = html.escape(page_title)
    safe_json = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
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
.rec {{ background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; padding: 10px 14px; font-size: 13px; color: #1e3a8a; margin-bottom: 14px; }}
</style>
</head>
<body>
<header>
  <h1>{esc_title}</h1>
  <div class="sub"><code>{html.escape(str(report.get('model', '')))}</code> · <code>{html.escape(str(report.get('architecture', '')))}</code> · {report.get('items_count', 0)} multimodal items</div>
</header>
<div class="wrap">
  <div class="rec"><strong>Recommendation:</strong> {html.escape(s['recommendation'])}</div>
  <div class="kpis">
    <div class="card" style="margin:0"><div class="klbl">Dominant Component</div><div class="kval">{html.escape(s['dominant_component'].upper())}</div></div>
    <div class="card" style="margin:0"><div class="klbl">Vision-Only KL</div><div class="kval">{s['vision_kl']:.4f} <span style="font-size:13px;color:#64748b">({s['vision_kl_share_pct']:.1f}%)</span></div></div>
    <div class="card" style="margin:0"><div class="klbl">LLM-Only KL</div><div class="kval">{s['llm_kl']:.4f} <span style="font-size:13px;color:#64748b">({s['llm_kl_share_pct']:.1f}%)</span></div></div>
    <div class="card" style="margin:0"><div class="klbl">Both NF4 KL</div><div class="kval">{s['both_kl']:.4f}</div></div>
    <div class="card" style="margin:0"><div class="klbl">Interaction Δ KL</div><div class="kval">{s['interaction_kl']:+.4f}</div></div>
  </div>
  <div class="grid">
    <div class="card"><h3 style="margin:0 0 8px;font-size:15px">Mean KL Divergence by Condition (nats)</h3><svg id="kl-svg" viewBox="0 0 520 230"></svg></div>
    <div class="card"><h3 style="margin:0 0 8px;font-size:15px">VRAM Footprint by Condition (MB)</h3><svg id="vram-svg" viewBox="0 0 520 230"></svg></div>
  </div>
  <div class="card">
    <h3 style="margin:0 0 8px;font-size:15px">4-Way Factorial Matrix</h3>
    <table><thead><tr><th>Condition</th><th>Mean KL</th><th>Top-1 Flip</th><th>Accuracy</th><th>VRAM (MB)</th><th>Vision Q/FP16</th><th>LLM Q/FP16</th></tr></thead><tbody id="cond-body"></tbody></table>
  </div>
  <div class="card">
    <h3 style="margin:0 0 8px;font-size:15px">Accuracy by Task</h3>
    <table><thead><tr><th>Task</th><th>n</th><th>fp16_all</th><th>nf4_vision_only</th><th>nf4_llm_only</th><th>nf4_all</th></tr></thead><tbody id="task-body"></tbody></table>
  </div>
</div>
<script>
const VLM = {safe_json};
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}}[c]));
const COLORS = {{ fp16_all: "#0f766e", nf4_vision_only: "#d97706", nf4_llm_only: "#2563eb", nf4_all: "#dc2626" }};
function drawCondBars(id, fn, fmt) {{
  const svg = document.getElementById(id);
  const rows = (VLM.summary && VLM.summary.conditions) || [];
  const W = 520, H = 230, pL = 130, pR = 64, pT = 18, pB = 18;
  const maxV = Math.max(0.001, ...rows.map(fn)) * 1.15;
  const bh = Math.max(20, (H - pT - pB) / Math.max(1, rows.length) - 10);
  let out = "";
  rows.forEach((r, i) => {{
    const y = pT + i * (bh + 12);
    const v = fn(r);
    const w = Math.max(2, (v / maxV) * (W - pL - pR));
    out += `<text x="${{pL-8}}" y="${{y+bh/2+4}}" text-anchor="end" font-size="12" font-family="monospace" fill="#334155">${{esc(r.condition)}}</text>`;
    out += `<rect x="${{pL}}" y="${{y}}" width="${{W-pL-pR}}" height="${{bh}}" rx="4" fill="#eef2f6"/>`;
    out += `<rect x="${{pL}}" y="${{y}}" width="${{w.toFixed(1)}}" height="${{bh}}" rx="4" fill="${{COLORS[r.condition]||'#475569'}}"/>`;
    out += `<text x="${{pL+w+6}}" y="${{y+bh/2+4}}" font-size="12" fill="#0f172a">${{fmt(v)}}</text>`;
  }});
  svg.innerHTML = out;
}}
drawCondBars("kl-svg", r => r.mean_kl, v => v.toFixed(4));
drawCondBars("vram-svg", r => r.vram_mb, v => v.toFixed(0) + " MB");
document.getElementById("cond-body").innerHTML = ((VLM.summary && VLM.summary.conditions) || []).map(r =>
  `<tr><td class="mono">${{esc(r.condition)}}</td><td>${{r.mean_kl.toFixed(4)}}</td><td>${{(r.top1_flip_rate*100).toFixed(2)}}%</td><td>${{(r.accuracy*100).toFixed(1)}}% (${{r.passed}}/${{r.total}})</td><td>${{r.vram_mb.toFixed(1)}}</td><td>${{r.vision_quantized_layers}}/${{r.vision_fp16_layers}}</td><td>${{r.llm_quantized_layers}}/${{r.llm_fp16_layers}}</td></tr>`
).join("");
const fmtPct = v => v == null ? "-" : (v * 100).toFixed(1) + "%";
document.getElementById("task-body").innerHTML = ((VLM.summary && VLM.summary.by_task) || []).map(r =>
  `<tr><td class="mono">${{esc(r.task)}}</td><td>${{r.count ?? "-"}}</td><td>${{fmtPct(r.fp16_all)}}</td><td>${{fmtPct(r.nf4_vision_only)}}</td><td>${{fmtPct(r.nf4_llm_only)}}</td><td>${{fmtPct(r.nf4_all)}}</td></tr>`
).join("");
</script>
</body>
</html>
"""


def _classify_vlm_linear_modules(model: Any) -> tuple[list[str], list[str], list[str]]:
    """Classify all `nn.Linear` module names into `(vision, llm, other)`."""
    import torch

    vision: list[str] = []
    llm: list[str] = []
    other: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        low = name.lower()
        if any(k in low for k in (".visual", "vision_tower", "vision_model", "multi_modal_projector", ".merger")):
            vision.append(name)
        elif low == "lm_head" or low.endswith(".lm_head"):
            other.append(name)
        elif any(k in low for k in ("language_model", ".layers.", "model.layers.")):
            llm.append(name)
        else:
            other.append(name)
    return vision, llm, other


def _count_vlm_quant_state(model: Any) -> dict[str, int]:
    """Count exact BitsAndBytes quantized vs FP16 Linear modules per tower."""
    vq = vf = lq = lf = 0
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if cls not in ("Linear", "Linear4bit", "Linear8bitLt"):
            continue
        low = name.lower()
        is_vis = any(k in low for k in (".visual", "vision_tower", "vision_model", "multi_modal_projector", ".merger"))
        is_llm = (not is_vis) and any(k in low for k in ("language_model", ".layers.", "model.layers."))
        is_q = cls in ("Linear4bit", "Linear8bitLt")
        if is_vis:
            vq += int(is_q)
            vf += int(not is_q)
        elif is_llm:
            lq += int(is_q)
            lf += int(not is_q)
    return {
        "vision_quantized_layers": vq,
        "vision_fp16_layers": vf,
        "llm_quantized_layers": lq,
        "llm_fp16_layers": lf,
    }


def _load_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    p = Path(manifest_path)
    items: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        img_p = Path(obj["image"])
        if not img_p.is_absolute():
            img_p = p.parent / img_p
        obj["_image_path"] = img_p
        items.append(obj)
    return items


def run_vlm_ablation_hf(
    model_id: str,
    manifest_path: str | Path,
    *,
    max_new_tokens: int = 48,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Run 4-way Vision-vs-LLM NF4 factorial ablation on a HuggingFace VLM."""
    import torch
    from PIL import Image
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    items = _load_manifest(manifest_path)
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    arch = (cfg.architectures or [type(cfg).__name__])[0]
    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )

    def _free() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _encode_item(item: dict[str, Any]) -> dict[str, Any]:
        img = Image.open(item["_image_path"]).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": item["prompt"]},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return processor(text=[text], images=[img], return_tensors="pt", padding=True)

    def _build_tf_inputs(enc_dev: dict[str, Any], gen_ids: Any, device: Any) -> dict[str, Any]:
        g_len = int(gen_ids.shape[1])
        tf_inputs = dict(enc_dev)
        tf_inputs["input_ids"] = torch.cat([enc_dev["input_ids"], gen_ids], dim=1)
        if "attention_mask" in tf_inputs:
            ones = torch.ones((1, g_len), dtype=tf_inputs["attention_mask"].dtype, device=device)
            tf_inputs["attention_mask"] = torch.cat([tf_inputs["attention_mask"], ones], dim=1)
        for key in ("mm_token_type_ids", "token_type_ids"):
            if key in tf_inputs and tf_inputs[key] is not None:
                zeros = torch.zeros((1, g_len), dtype=tf_inputs[key].dtype, device=device)
                tf_inputs[key] = torch.cat([tf_inputs[key], zeros], dim=1)
        return tf_inputs

    # First pass (FP16) discovers exact vision/LLM module names and records baseline traces.
    _free()
    base_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    base_model.eval()
    base_vram = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    vis_names, llm_names, other_names = _classify_vlm_linear_modules(base_model)
    base_counts = _count_vlm_quant_state(base_model)

    cached_base: list[dict[str, Any]] = []
    base_task_buckets: dict[str, list[bool]] = defaultdict(list)
    with torch.inference_mode():
        for item in items:
            enc = _encode_item(item)
            enc_dev = {k: v.to(base_model.device) if hasattr(v, "to") else v for k, v in enc.items()}
            p_len = int(enc_dev["input_ids"].shape[1])
            gen = base_model.generate(
                **enc_dev,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
            gen_ids = gen[:, p_len:]
            decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
            ok = _score_vlm_item(decoded, str(item.get("expected", "")), meta=item.get("meta"))
            base_task_buckets[item.get("task", "general")].append(ok)

            # Teacher-forced baseline distributions at generated token positions.
            g_len = int(gen_ids.shape[1])
            b_top5_idx: list[list[int]] = []
            b_top5_prob: list[list[float]] = []
            if g_len > 0:
                tf_inputs = _build_tf_inputs(enc_dev, gen_ids, base_model.device)
                out = base_model(**tf_inputs, use_cache=False)
                l_slice = out.logits[0, p_len - 1 : p_len - 1 + g_len, :].float()
                vals, idx = torch.topk(torch.log_softmax(l_slice, dim=-1), k=5, dim=-1)
                b_top5_idx = idx.cpu().tolist()
                b_top5_prob = torch.exp(vals).cpu().tolist()

            cached_base.append(
                {
                    "item": item,
                    "gen_ids": gen_ids.cpu(),
                    "output": decoded,
                    "passed": ok,
                    "base_top5_idx": b_top5_idx,
                    "base_top5_prob": b_top5_prob,
                }
            )

    del base_model
    _free()

    runs: dict[str, dict[str, Any]] = {
        "fp16_all": {
            "mean_kl": 0.0,
            "top1_flip_rate": 0.0,
            "passed": sum(1 for r in cached_base if r["passed"]),
            "total": len(cached_base),
            "accuracy": sum(1 for r in cached_base if r["passed"]) / len(cached_base) if cached_base else 0.0,
            "vram_mb": round(base_vram, 1),
            "by_task": {
                t: {"count": len(vs), "passed": sum(vs), "accuracy": sum(vs) / len(vs)}
                for t, vs in base_task_buckets.items()
            },
            "samples": [
                {"id": r["item"]["id"], "task": r["item"]["task"], "passed": r["passed"], "output": r["output"]}
                for r in cached_base
            ],
            **base_counts,
        }
    }

    skip_map = {
        "nf4_vision_only": sorted(set(llm_names + other_names + ["lm_head"])),
        "nf4_llm_only": sorted(set(vis_names + other_names + ["lm_head"])),
        "nf4_all": sorted(set(other_names + ["lm_head"])),
    }

    for cond in ("nf4_vision_only", "nf4_llm_only", "nf4_all"):
        _free()
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=skip_map[cond],
        )
        c_model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=trust_remote_code,
        )
        c_model.eval()
        c_vram = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        c_counts = _count_vlm_quant_state(c_model)

        kls: list[float] = []
        flips = 0
        total_toks = 0
        task_buckets: dict[str, list[bool]] = defaultdict(list)
        samples: list[dict[str, Any]] = []

        with torch.inference_mode():
            for row in cached_base:
                item = row["item"]
                enc = _encode_item(item)
                enc_dev = {k: v.to(c_model.device) if hasattr(v, "to") else v for k, v in enc.items()}
                p_len = int(enc_dev["input_ids"].shape[1])

                gen = c_model.generate(
                    **enc_dev,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
                decoded = processor.batch_decode(gen[:, p_len:], skip_special_tokens=True)[0].strip()
                ok = _score_vlm_item(decoded, str(item.get("expected", "")), meta=item.get("meta"))
                task_buckets[item.get("task", "general")].append(ok)
                samples.append({"id": item["id"], "task": item["task"], "passed": ok, "output": decoded})

                gen_ids = row["gen_ids"].to(c_model.device)
                g_len = int(gen_ids.shape[1])
                if g_len > 0:
                    tf_inputs = _build_tf_inputs(enc_dev, gen_ids, c_model.device)
                    out = c_model(**tf_inputs, use_cache=False)
                    l_slice = out.logits[0, p_len - 1 : p_len - 1 + g_len, :].float()
                    cand_lp = torch.log_softmax(l_slice, dim=-1)
                    cand_top1 = torch.argmax(cand_lp, dim=-1).cpu().tolist()
                    for ti in range(g_len):
                        b_idx = row["base_top5_idx"][ti]
                        b_pr = row["base_top5_prob"][ti]
                        c_pr = torch.exp(cand_lp[ti, b_idx]).cpu().tolist()
                        kls.append(
                            kl_divergence(
                                {str(k): float(v) for k, v in zip(b_idx, b_pr)},
                                {str(k): float(v) for k, v in zip(b_idx, c_pr)},
                            )
                        )
                        if int(cand_top1[ti]) != int(b_idx[0]):
                            flips += 1
                        total_toks += 1

        del c_model
        _free()

        passed = sum(1 for s_row in samples if s_row["passed"])
        runs[cond] = {
            "mean_kl": round(sum(kls) / len(kls), 6) if kls else 0.0,
            "top1_flip_rate": round(flips / total_toks, 6) if total_toks else 0.0,
            "top1_flips": flips,
            "total_tokens": total_toks,
            "passed": passed,
            "total": len(samples),
            "accuracy": round(passed / len(samples), 6) if samples else 0.0,
            "vram_mb": round(c_vram, 1),
            "by_task": {
                t: {"count": len(vs), "passed": sum(vs), "accuracy": sum(vs) / len(vs)}
                for t, vs in task_buckets.items()
            },
            "samples": samples,
            **c_counts,
        }

    return {
        "model": model_id,
        "architecture": arch,
        "items_count": len(items),
        "vision_linear_modules": len(vis_names),
        "llm_linear_modules": len(llm_names),
        "other_linear_modules": len(other_names),
        "runs": runs,
        "summary": summarize_vlm_ablation(runs),
    }
