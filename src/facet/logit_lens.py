"""Token-level Logit-Lens layer attribution for quantization flips (v1.3.0).

Pure Python standard library for target selection, origin-layer attribution,
Markdown reporting, and standalone interactive HTML/SVG rendering. Heavy GPU
dependencies (`torch`, `transformers`, `bitsandbytes`) are imported lazily only
inside `run_logit_lens_hf()`.
"""

from __future__ import annotations

import gc
import html
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from facet._hf_utils import build_hf_load_kwargs, free_gpu_memory
from facet._html import JS_ESC, safe_json_for_html
from facet.divergence import compare_runs, kl_divergence
from facet.schemas import load_traces

_OTHER_KEY = "<__other__>"


def _band_for_layer(layer: int, num_layers: int) -> str:
    if num_layers <= 0:
        return "early"
    t1 = num_layers / 3.0
    t2 = (2.0 * num_layers) / 3.0
    if layer < t1:
        return "early"
    if layer < t2:
        return "middle"
    return "late"


def _recommended_keep_for_band(band: str) -> str:
    if band == "early":
        return "first_4"
    if band == "middle":
        return "middle"
    return "last_4"


def select_lens_targets(
    comp: Mapping[str, Any],
    *,
    top_flips: int = 6,
    prompt_ids: Sequence[str] | None = None,
    max_per_prompt: int = 2,
    prefer_clean_tokens: bool = True,
) -> list[dict[str, Any]]:
    """Select the highest-divergence flipped tokens across prompts for Logit-Lens."""
    allowed = set(prompt_ids) if prompt_ids else None
    clean_flipped: list[dict[str, Any]] = []
    garbled_flipped: list[dict[str, Any]] = []
    fallback_pool: list[dict[str, Any]] = []

    for p in comp.get("prompts") or []:
        pid = str(p.get("id", ""))
        if allowed is not None and pid not in allowed:
            continue
        cat = str(p.get("category", "uncategorized"))
        for td in p.get("tokens") or []:
            b_tok = str(td.get("base_top1") or td.get("base_token", ""))
            c_tok = str(td.get("cand_top1") or td.get("cand_token", ""))
            item = {
                "prompt_id": pid,
                "category": cat,
                "pos": int(td.get("pos", 0)),
                "base_token": b_tok,
                "cand_token": c_tok,
                "final_kl": round(float(td.get("kl", 0.0)), 6),
                "base_top1_prob": round(float(td.get("base_top1_prob", 0.0)), 6),
                "cand_top1_prob": round(float(td.get("cand_top1_prob", 0.0)), 6),
                "top1_flip": bool(td.get("top1_flip")),
            }
            if item["top1_flip"]:
                if prefer_clean_tokens and ("\ufffd" in b_tok or "\ufffd" in c_tok):
                    garbled_flipped.append(item)
                else:
                    clean_flipped.append(item)
            fallback_pool.append(item)

    if clean_flipped or garbled_flipped:
        clean_flipped.sort(key=lambda x: (-x["final_kl"], x["prompt_id"], x["pos"]))
        garbled_flipped.sort(key=lambda x: (-x["final_kl"], x["prompt_id"], x["pos"]))
        pool = clean_flipped + garbled_flipped
    else:
        fallback_pool.sort(key=lambda x: (-x["final_kl"], x["prompt_id"], x["pos"]))
        pool = fallback_pool

    selected: list[dict[str, Any]] = []
    per_prompt: Counter[str] = Counter()
    overflow: list[dict[str, Any]] = []

    for item in pool:
        if len(selected) >= top_flips:
            break
        pid = item["prompt_id"]
        if per_prompt[pid] < max_per_prompt:
            selected.append(item)
            per_prompt[pid] += 1
        else:
            overflow.append(item)

    if len(selected) < top_flips:
        for item in overflow:
            if len(selected) >= top_flips:
                break
            selected.append(item)

    return selected


def summarize_lens_origins(
    tokens: Sequence[Mapping[str, Any]],
    *,
    num_layers: int,
    kl_jump_threshold: float = 0.25,
) -> dict[str, Any]:
    """Identify the origin layer l* and peak-jump layer for each token trajectory."""
    n_layers = max(1, int(num_layers))
    per_token_origins: list[dict[str, Any]] = []
    layer_kl_sums = [0.0] * n_layers
    layer_flip_sums = [0.0] * n_layers
    layer_counts = [0] * n_layers
    band_counts: Counter[str] = Counter({"early": 0, "middle": 0, "late": 0})

    for t in tokens:
        layers = sorted(list(t.get("layers") or []), key=lambda x: int(x.get("layer", 0)))
        if not layers:
            continue

        kls = [float(x.get("kl", 0.0)) for x in layers]
        flips = [bool(x.get("flipped")) for x in layers]
        final_flipped = flips[-1]

        # Peak jump layer: argmax(kl[l] - kl[l-1]).
        best_jump_layer = int(layers[0].get("layer", 0))
        best_jump_val = kls[0]
        for i in range(1, len(layers)):
            delta = kls[i] - kls[i - 1]
            if delta > best_jump_val:
                best_jump_val = delta
                best_jump_layer = int(layers[i].get("layer", i))

        # Origin layer: first layer staying flipped through the output OR crossing threshold.
        persist_flip_idx: int | None = None
        if final_flipped:
            persist_flip_idx = len(layers) - 1
            while persist_flip_idx > 0 and flips[persist_flip_idx - 1]:
                persist_flip_idx -= 1

        origin_layer: int | None = None
        for i, row in enumerate(layers):
            li = int(row.get("layer", i))
            if float(row.get("kl", 0.0)) >= kl_jump_threshold:
                origin_layer = li
                break
            if persist_flip_idx is not None and i == persist_flip_idx:
                origin_layer = li
                break
        if origin_layer is None:
            origin_layer = best_jump_layer

        band = _band_for_layer(origin_layer, n_layers)
        band_counts[band] += 1

        for row in layers:
            li = int(row.get("layer", 0))
            if 0 <= li < n_layers:
                layer_kl_sums[li] += float(row.get("kl", 0.0))
                layer_flip_sums[li] += 1.0 if row.get("flipped") else 0.0
                layer_counts[li] += 1

        per_token_origins.append(
            {
                "prompt_id": str(t.get("prompt_id", "")),
                "category": str(t.get("category", "")),
                "pos": int(t.get("pos", 0)),
                "base_token": str(t.get("base_token", "")),
                "cand_token": str(t.get("cand_token", "")),
                "final_kl": round(kls[-1], 6),
                "origin_layer": origin_layer,
                "origin_pct": round((origin_layer / max(1, n_layers - 1)) * 100.0, 1),
                "peak_jump_layer": best_jump_layer,
                "peak_jump_kl": round(best_jump_val, 6),
                "band": band,
            }
        )

    mean_kl_by_layer = [
        round(layer_kl_sums[i] / layer_counts[i], 6) if layer_counts[i] else 0.0
        for i in range(n_layers)
    ]
    mean_flip_by_layer = [
        round(layer_flip_sums[i] / layer_counts[i], 6) if layer_counts[i] else 0.0
        for i in range(n_layers)
    ]

    t1 = max(1, round(n_layers / 3.0))
    t2 = max(t1 + 1, round((2.0 * n_layers) / 3.0))
    band_ranges = {
        "early": (0, min(t1, n_layers)),
        "middle": (min(t1, n_layers), min(t2, n_layers)),
        "late": (min(t2, n_layers), n_layers),
    }
    band_mean_kl = {}
    for bname, (lo, hi) in band_ranges.items():
        seg = mean_kl_by_layer[lo:hi]
        band_mean_kl[bname] = round(sum(seg) / len(seg), 6) if seg else 0.0

    dominant_band = max(("early", "middle", "late"), key=lambda b: (band_counts[b], band_mean_kl[b]))
    mean_origin = (
        round(sum(x["origin_layer"] for x in per_token_origins) / len(per_token_origins), 2)
        if per_token_origins
        else 0.0
    )

    return {
        "num_layers": n_layers,
        "kl_jump_threshold": kl_jump_threshold,
        "inspected_tokens": len(per_token_origins),
        "mean_origin_layer": mean_origin,
        "mean_origin_pct": round((mean_origin / max(1, n_layers - 1)) * 100.0, 1),
        "band_counts": dict(band_counts),
        "band_mean_kl": band_mean_kl,
        "band_ranges": {k: [v[0], v[1] - 1] for k, v in band_ranges.items()},
        "dominant_band": dominant_band,
        "recommended_keep_fp16": _recommended_keep_for_band(dominant_band),
        "mean_kl_by_layer": mean_kl_by_layer,
        "mean_flip_rate_by_layer": mean_flip_by_layer,
        "origins": per_token_origins,
    }


def _fmt_tok(tok: str) -> str:
    return repr(tok)[1:-1].replace("|", "\\|")


def render_lens_md(report: Mapping[str, Any], *, title: str | None = None) -> str:
    """Render a concise Markdown Logit-Lens layer attribution report."""
    s = report["summary"]
    model = str(report.get("model", "unknown"))
    precision = str(report.get("precision", "nf4"))
    kv = str(report.get("kv_cache", "none"))
    cfg = f"{precision}+{kv}" if kv != "none" else precision
    heading = title or f"facet Logit-Lens — {model} ({cfg})"
    lines = [
        f"# {heading}",
        "",
        f"- **Model:** `{model}` (`fp16` → `{cfg}`) · **Layers:** `{s['num_layers']}` · **Inspected flips:** `{s['inspected_tokens']}`",
        f"- **Mean Origin Layer (ℓ\\*):** `{s['mean_origin_layer']}` / `{s['num_layers'] - 1}` (`{s['mean_origin_pct']}%` depth)",
        f"- **Dominant Origin Band:** `{s['dominant_band']}` → **Recommended `--keep-fp16`:** `{s['recommended_keep_fp16']}`",
        f"- **KL Jump Threshold:** `{s['kl_jump_threshold']}` nats",
    ]
    if report.get("sanity_max_abs_diff") is not None:
        lines.append(f"- **Final-Layer Logit Sanity `max|Δ|`:** `{report['sanity_max_abs_diff']}`")
    lines += [
        "",
        "## Per-Token Origin Attribution",
        "",
        "| Prompt | Axis | Pos | FP16 → Quant | Final KL | Origin ℓ* | Peak Jump ℓ | ΔKL Jump | Band |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for o in s.get("origins") or []:
        lines.append(
            f"| `{o['prompt_id']}` | `{o['category']}` | {o['pos']} | "
            f"`{_fmt_tok(o['base_token'])}` → `{_fmt_tok(o['cand_token'])}` | "
            f"{o['final_kl']:.4f} | **L{o['origin_layer']}** ({o['origin_pct']}%) | "
            f"L{o['peak_jump_layer']} | +{o['peak_jump_kl']:.4f} | `{o['band']}` |"
        )
    lines += [
        "",
        "## Layer Band Summary",
        "",
        "| Band | Layer Range | Flip Origins | Mean KL |",
        "| --- | --- | ---: | ---: |",
    ]
    for b in ("early", "middle", "late"):
        lo, hi = s["band_ranges"][b]
        lines.append(
            f"| `{b}` | L{lo}–L{hi} | {s['band_counts'].get(b, 0)} | {s['band_mean_kl'].get(b, 0.0):.4f} |"
        )
    return "\n".join(lines) + "\n"


def render_lens_html(report: Mapping[str, Any], *, title: str | None = None) -> str:
    """Render a zero-external-dep interactive HTML/SVG Logit-Lens workbench."""
    s = report["summary"]
    model = str(report.get("model", "unknown"))
    precision = str(report.get("precision", "nf4"))
    kv = str(report.get("kv_cache", "none"))
    cfg = f"{precision}+{kv}" if kv != "none" else precision
    page_title = title or f"facet Logit-Lens — {model.split('/')[-1]} ({cfg})"
    safe_json = safe_json_for_html(report)
    esc_title = html.escape(page_title)
    esc_model = html.escape(model)
    esc_cfg = html.escape(cfg)
    esc_band = html.escape(str(s["dominant_band"]))
    esc_keep = html.escape(str(s["recommended_keep_fp16"]))

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{esc_title}</title>
<style>
:root {{
  --bg: #f6f7f9; --surface: #ffffff; --border: #dce2ea; --text: #18202c; --muted: #5a6778;
  --accent: #1d4ed8; --danger: #c0392b; --warn: #d97706; --ok: #0f766e; --band-e: rgba(29,78,216,.07);
  --band-m: rgba(217,119,6,.07); --band-l: rgba(15,118,110,.07);
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }}
header {{ background: var(--surface); border-bottom: 1px solid var(--border); padding: 16px 24px; }}
header h1 {{ margin: 0 0 6px; font-size: 20px; }}
.sub {{ color: var(--muted); font-size: 13px; }}
.wrap {{ max-width: 1240px; margin: 0 auto; padding: 20px 24px 48px; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 20px; }}
.card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
.kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin-bottom: 4px; }}
.kpi-val {{ font-size: 22px; font-weight: 700; }}
.grid {{ display: grid; grid-template-columns: 320px 1fr; gap: 16px; margin-bottom: 16px; }}
@media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
.tok-btn {{ width: 100%; text-align: left; border: 1px solid var(--border); background: var(--surface); border-radius: 8px; padding: 10px 12px; margin-bottom: 8px; cursor: pointer; font-family: inherit; }}
.tok-btn:hover {{ border-color: var(--accent); }}
.tok-btn.active {{ border-color: var(--accent); background: #eff6ff; }}
.tok-head {{ display: flex; justify-content: space-between; font-size: 12px; font-weight: 600; margin-bottom: 3px; }}
.tok-pair {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; color: var(--danger); }}
.badge {{ display: inline-block; padding: 1px 7px; border-radius: 99px; font-size: 11px; font-weight: 600; background: #e2e8f0; color: var(--text); }}
.badge.early {{ background: #dbeafe; color: #1e40af; }}
.badge.middle {{ background: #fef3c7; color: #92400e; }}
.badge.late {{ background: #ccfbf1; color: #115e59; }}
svg {{ width: 100%; height: auto; display: block; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
th, td {{ border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: right; }}
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2), th:nth-child(3), td:nth-child(3) {{ text-align: left; }}
tr.origin-row {{ background: #fef2f2; font-weight: 600; }}
.mono {{ font-family: ui-monospace, SFMono-Regular, monospace; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--muted); margin-top: 6px; }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
</style>
</head>
<body>
<header>
  <h1>{esc_title}</h1>
  <div class="sub">Model: <code>{esc_model}</code> · <code>fp16</code> → <code>{esc_cfg}</code> · Zero-dependency interactive layer attribution</div>
</header>
<div class="wrap">
  <div class="kpis">
    <div class="card"><div class="kpi-label">Mean Origin Layer (ℓ*)</div><div class="kpi-val">L{s['mean_origin_layer']} / {s['num_layers'] - 1}</div></div>
    <div class="card"><div class="kpi-label">Depth %</div><div class="kpi-val">{s['mean_origin_pct']}%</div></div>
    <div class="card"><div class="kpi-label">Dominant Band</div><div class="kpi-val"><span class="badge {esc_band}">{esc_band}</span></div></div>
    <div class="card"><div class="kpi-label">Recommended --keep-fp16</div><div class="kpi-val mono" style="font-size:18px">{esc_keep}</div></div>
    <div class="card"><div class="kpi-label">Inspected Flips</div><div class="kpi-val">{s['inspected_tokens']}</div></div>
  </div>

  <div class="card" style="margin-bottom:16px">
    <h3 style="margin:0 0 8px;font-size:15px">Layer 0–{s['num_layers'] - 1} KL Trajectory (Mean + Individual Flips)</h3>
    <svg id="kl-svg" viewBox="0 0 960 280"></svg>
    <div class="legend" id="kl-legend"></div>
  </div>

  <div class="grid">
    <div class="card">
      <h3 style="margin:0 0 10px;font-size:15px">Flipped Tokens</h3>
      <div id="token-list"></div>
    </div>
    <div>
      <div class="card" style="margin-bottom:16px">
        <h3 style="margin:0 0 8px;font-size:15px" id="prob-title">FP16 Target Token Probability by Layer</h3>
        <svg id="prob-svg" viewBox="0 0 720 220"></svg>
        <div class="legend">
          <span><span class="dot" style="background:#1d4ed8"></span>FP16 P(target)</span>
          <span><span class="dot" style="background:#c0392b"></span>Quant P(target)</span>
          <span><span class="dot" style="background:#111827"></span>Origin Layer ℓ*</span>
        </div>
      </div>
      <div class="card" style="overflow-x:auto">
        <h3 style="margin:0 0 8px;font-size:15px">Per-Layer Top-1 Progression</h3>
        <table>
          <thead><tr><th>Layer</th><th>FP16 Top-1</th><th>Quant Top-1</th><th>KL (nats)</th><th>Base P (FP16 → Q)</th><th>Rank (Q)</th></tr></thead>
          <tbody id="layer-tbody"></tbody>
        </table>
      </div>
    </div>
  </div>
</div>
<script>
const LENS_DATA = {safe_json};
const PALETTE = ["#2563eb","#dc2626","#059669","#d97706","#7c3aed","#0891b2","#be185d","#4b5563"];
{JS_ESC}
const fmtTok = s => esc(JSON.stringify(String(s ?? "")).slice(1,-1));

function drawKlChart(activeIdx) {{
  const svg = document.getElementById("kl-svg");
  const s = LENS_DATA.summary;
  const L = s.num_layers;
  const W = 960, H = 280, padL = 52, padR = 20, padT = 18, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  let maxKl = Math.max(0.5, ...s.mean_kl_by_layer);
  for (const t of LENS_DATA.tokens) for (const r of t.layers) if (r.kl > maxKl) maxKl = r.kl;
  maxKl *= 1.08;
  const x = l => padL + (L > 1 ? (l / (L - 1)) * plotW : plotW / 2);
  const y = v => padT + plotH - (Math.min(v, maxKl) / maxKl) * plotH;

  let parts = [];
  const br = s.band_ranges;
  const bands = [["early","rgba(29,78,216,0.06)"],["middle","rgba(217,119,6,0.06)"],["late","rgba(15,118,110,0.06)"]];
  for (const [bn, col] of bands) {{
    const x0 = x(br[bn][0]), x1 = x(Math.min(L - 1, br[bn][1] + (bn === "late" ? 0 : 1)));
    parts.push(`<rect x="${{x0}}" y="${{padT}}" width="${{Math.max(1, x1 - x0)}}" height="${{plotH}}" fill="${{col}}"/>`);
    parts.push(`<text x="${{(x0 + x1)/2}}" y="${{padT + 13}}" text-anchor="middle" font-size="11" fill="#64748b">${{bn}}</text>`);
  }}
  for (let i = 0; i <= 4; i++) {{
    const val = maxKl * (i / 4);
    const yy = y(val);
    parts.push(`<line x1="${{padL}}" y1="${{yy}}" x2="${{W - padR}}" y2="${{yy}}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${{padL - 8}}" y="${{yy + 4}}" text-anchor="end" font-size="11" fill="#64748b">${{val.toFixed(val >= 2 ? 1 : 2)}}</text>`);
  }}
  const step = Math.max(1, Math.ceil(L / 12));
  for (let l = 0; l < L; l += step) {{
    parts.push(`<text x="${{x(l)}}" y="${{H - 12}}" text-anchor="middle" font-size="11" fill="#64748b">L${{l}}</text>`);
  }}
  if ((L - 1) % step !== 0) {{
    parts.push(`<text x="${{x(L-1)}}" y="${{H - 12}}" text-anchor="middle" font-size="11" fill="#64748b">L${{L-1}}</text>`);
  }}
  LENS_DATA.tokens.forEach((t, idx) => {{
    const col = PALETTE[idx % PALETTE.length];
    const pts = t.layers.map(r => `${{x(r.layer).toFixed(1)}},${{y(r.kl).toFixed(1)}}`).join(" ");
    const op = idx === activeIdx ? "1" : "0.35";
    const sw = idx === activeIdx ? "2.6" : "1.4";
    parts.push(`<polyline fill="none" stroke="${{col}}" stroke-width="${{sw}}" opacity="${{op}}" points="${{pts}}"/>`);
    const orig = s.origins[idx];
    if (orig) {{
      const ox = x(orig.origin_layer);
      parts.push(`<line x1="${{ox}}" y1="${{padT}}" x2="${{ox}}" y2="${{padT+plotH}}" stroke="${{col}}" stroke-dasharray="4 3" opacity="${{idx === activeIdx ? 0.9 : 0.25}}"/>`);
    }}
  }});
  const meanPts = s.mean_kl_by_layer.map((v, l) => `${{x(l).toFixed(1)}},${{y(v).toFixed(1)}}`).join(" ");
  parts.push(`<polyline fill="none" stroke="#111827" stroke-width="2.5" stroke-dasharray="6 3" points="${{meanPts}}"/>`);
  svg.innerHTML = parts.join("");

  const leg = document.getElementById("kl-legend");
  leg.innerHTML = `<span><span class="dot" style="background:#111827"></span>Mean KL</span>` +
    LENS_DATA.tokens.map((t, idx) => `<span><span class="dot" style="background:${{PALETTE[idx % PALETTE.length]}}"></span>${{esc(t.prompt_id)}}[${{t.pos}}] (${{fmtTok(t.base_token)}}→${{fmtTok(t.cand_token)}})</span>`).join("");
}}

function selectToken(idx) {{
  const t = LENS_DATA.tokens[idx];
  const orig = LENS_DATA.summary.origins[idx];
  if (!t) return;
  document.querySelectorAll(".tok-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
  drawKlChart(idx);
  document.getElementById("prob-title").textContent = `${{t.prompt_id}}[pos ${{t.pos}}] — P(base top-1: "${{t.base_token}}") by Layer`;
  const svg = document.getElementById("prob-svg");
  const L = LENS_DATA.summary.num_layers;
  const W = 720, H = 220, padL = 46, padR = 16, padT = 16, padB = 30;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const x = l => padL + (L > 1 ? (l / (L - 1)) * plotW : plotW / 2);
  const y = v => padT + plotH - Math.max(0, Math.min(1, v)) * plotH;
  let parts = [];
  for (let i = 0; i <= 4; i++) {{
    const val = i / 4;
    const yy = y(val);
    parts.push(`<line x1="${{padL}}" y1="${{yy}}" x2="${{W - padR}}" y2="${{yy}}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${{padL - 8}}" y="${{yy + 4}}" text-anchor="end" font-size="11" fill="#64748b">${{(val * 100).toFixed(0)}}%</text>`);
  }}
  if (orig) {{
    const ox = x(orig.origin_layer);
    parts.push(`<line x1="${{ox}}" y1="${{padT}}" x2="${{ox}}" y2="${{padT + plotH}}" stroke="#111827" stroke-dasharray="4 3" stroke-width="1.5"/>`);
    parts.push(`<text x="${{ox + 4}}" y="${{padT + 12}}" font-size="11" fill="#111827">ℓ*=L${{orig.origin_layer}}</text>`);
  }}
  const pBase = t.layers.map(r => `${{x(r.layer).toFixed(1)}},${{y(r.base_prob_fp16).toFixed(1)}}`).join(" ");
  const pQuant = t.layers.map(r => `${{x(r.layer).toFixed(1)}},${{y(r.base_prob_quant).toFixed(1)}}`).join(" ");
  parts.push(`<polyline fill="none" stroke="#1d4ed8" stroke-width="2.4" points="${{pBase}}"/>`);
  parts.push(`<polyline fill="none" stroke="#c0392b" stroke-width="2.2" stroke-dasharray="5 3" points="${{pQuant}}"/>`);
  svg.innerHTML = parts.join("");

  const tbody = document.getElementById("layer-tbody");
  tbody.innerHTML = t.layers.map(r => {{
    const cls = orig && r.layer === orig.origin_layer ? ' class="origin-row"' : "";
    const rk = r.base_rank_quant ? `#${{r.base_rank_quant}}` : ">16";
    return `<tr${{cls}}><td>L${{r.layer}}</td><td class="mono">${{fmtTok(r.top1_fp16)}}</td><td class="mono">${{fmtTok(r.top1_quant)}}</td><td>${{r.kl.toFixed(4)}}</td><td>${{(r.base_prob_fp16*100).toFixed(1)}}% → ${{(r.base_prob_quant*100).toFixed(1)}}%</td><td>${{rk}}</td></tr>`;
  }}).join("");
}}

const listEl = document.getElementById("token-list");
listEl.innerHTML = LENS_DATA.tokens.map((t, i) => {{
  const o = LENS_DATA.summary.origins[i];
  return `<button class="tok-btn" onclick="selectToken(${{i}})">
    <div class="tok-head"><span>${{esc(t.prompt_id)}} · ${{esc(t.category)}} [${{t.pos}}]</span><span class="badge ${{o.band}}">ℓ*=L${{o.origin_layer}}</span></div>
    <div class="tok-pair">"${{fmtTok(t.base_token)}}" → "${{fmtTok(t.cand_token)}}"</div>
    <div style="font-size:11px;color:#64748b;margin-top:2px">Final KL: ${{o.final_kl.toFixed(4)}} · Peak jump: L${{o.peak_jump_layer}}</div>
  </button>`;
}}).join("");
if (LENS_DATA.tokens.length > 0) selectToken(0);
</script>
</body>
</html>
"""


def _resolve_norm_and_head(model):
    """Locate final RMSNorm/LayerNorm and LM head across Llama, Qwen2/3, and EXAONE."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError("Could not locate lm_head / output embeddings on model.")

    norm = None
    for parent_name, norm_name in (("model", "norm"), ("transformer", "ln_f"), ("transformer", "norm")):
        parent = getattr(model, parent_name, None)
        if parent is not None and hasattr(parent, norm_name):
            norm = getattr(parent, norm_name)
            break
    if norm is None:
        raise RuntimeError("Could not locate final layer norm (model.norm / transformer.ln_f).")
    return norm, lm_head


def _collect_hidden_lens(
    model,
    tokenizer,
    norm,
    lm_head,
    *,
    prompt_groups: Mapping[str, list[dict[str, Any]]],
    base_trace_map: Mapping[str, Any],
    device,
    use_chat_template: bool,
    kv_cache: str = "none",
    top_k: int = 16,
) -> tuple[dict[tuple[str, int], list[dict[str, Any]]], int, float]:
    import torch
    from facet.runner_hf import _format_prompt, build_kv_cache

    results: dict[tuple[str, int], list[dict[str, Any]]] = {}
    num_layers = 0
    max_abs_diff = 0.0

    for pid, targets in prompt_groups.items():
        tr = base_trace_map[pid]
        max_pos = max(int(t["pos"]) for t in targets)
        raw_steps = list(tr.tokens)[: max_pos + 1]
        if all(s.token_id is not None for s in raw_steps):
            target_ids = [int(s.token_id) for s in raw_steps]
        else:
            raw_toks = [s.token for s in raw_steps]
            target_ids = tokenizer.convert_tokens_to_ids(raw_toks)
            if any(tid is None or tid == tokenizer.unk_token_id for tid in target_ids):
                target_ids = tokenizer("".join(raw_toks), add_special_tokens=False)["input_ids"]

        formatted = _format_prompt(tokenizer, tr.prompt, use_chat_template)
        enc = tokenizer(formatted, return_tensors="pt").to(device)
        prompt_len = int(enc["input_ids"].shape[1])
        target_tensor = torch.tensor([target_ids], device=device, dtype=torch.long)

        with torch.no_grad():
            if kv_cache != "none":
                cache = build_kv_cache(kv_cache)  # type: ignore[arg-type]
                if prompt_len > 1:
                    model(input_ids=enc["input_ids"][:, :-1], past_key_values=cache, use_cache=True)
                step_in = torch.cat([enc["input_ids"][:, -1:], target_tensor], dim=1)
                out = model(
                    input_ids=step_in,
                    past_key_values=cache,
                    use_cache=True,
                    output_hidden_states=True,
                )
                hs_offset = 0
            else:
                combined = torch.cat([enc["input_ids"], target_tensor], dim=1)
                out = model(input_ids=combined, output_hidden_states=True)
                hs_offset = prompt_len - 1

            # hidden_states[0] is token embeddings; [1..L] are transformer block outputs.
            hidden_states = out.hidden_states[1:]
            num_layers = len(hidden_states)
            norm_param = next(norm.parameters(), None)
            norm_dev = norm_param.device if norm_param is not None else device
            head_param = next(lm_head.parameters(), None)
            head_dev = head_param.device if head_param is not None else norm_dev

            # Only apply final norm to intermediate layers (li < num_layers - 1);
            # transformers already applies final norm to out.hidden_states[-1].
            for t in targets:
                pos = int(t["pos"])
                seq_idx = hs_offset + pos
                base_tid = int(raw_steps[pos].token_id) if raw_steps[pos].token_id is not None else None
                per_layer: list[dict[str, Any]] = []
                for li, h in enumerate(hidden_states):
                    vec = h[0, seq_idx : seq_idx + 1, :].to(norm_dev)
                    normed = vec if li == num_layers - 1 else norm(vec)
                    logits = lm_head(normed.to(head_dev)).float()[0]
                    if li == num_layers - 1 and out.logits is not None:
                        ref_logits = out.logits[0, seq_idx].float().to(logits.device)
                        diff = float((logits - ref_logits).abs().max().item())
                        if diff > max_abs_diff:
                            max_abs_diff = diff
                    probs = torch.softmax(logits, dim=-1)
                    k = min(top_k, int(probs.shape[-1]))
                    top_vals, top_idxs = torch.topk(probs, k=k)
                    top_list = [
                        {"token": tokenizer.decode([int(ix)]), "token_id": int(ix), "prob": float(val)}
                        for val, ix in zip(top_vals.tolist(), top_idxs.tolist())
                    ]
                    base_prob = float(probs[base_tid].item()) if base_tid is not None else float(top_list[0]["prob"])
                    base_rank = None
                    if base_tid is not None:
                        for ri, entry in enumerate(top_list, start=1):
                            if entry["token_id"] == base_tid:
                                base_rank = ri
                                break
                    per_layer.append(
                        {
                            "layer": li,
                            "top_k": top_list,
                            "top1": top_list[0]["token"],
                            "top1_id": top_list[0]["token_id"],
                            "base_prob": base_prob,
                            "base_rank": base_rank,
                        }
                    )
                results[(pid, pos)] = per_layer

        if torch.cuda.is_available():
            out = None
            hidden_states = None
            torch.cuda.empty_cache()

    return results, num_layers, max_abs_diff


def run_logit_lens_hf(
    model_id: str,
    baseline_path: str | Path,
    candidate_path: str | Path,
    *,
    precision: str = "nf4",
    kv_cache: str = "none",
    top_flips: int = 6,
    prompt_ids: Sequence[str] | None = None,
    use_chat_template: bool = True,
    trust_remote_code: bool = False,
    kl_jump_threshold: float = 0.25,
) -> dict[str, Any]:
    """Run paired FP16 vs quantized Logit-Lens layer attribution on GPU."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "GPU dependencies are not installed. Install with: pip install -e '.[gpu]'"
        ) from exc

    base_traces = load_traces(baseline_path)
    cand_traces = load_traces(candidate_path)
    comp = compare_runs(base_traces, cand_traces, label_base="fp16", label_cand=f"{precision}+{kv_cache}" if kv_cache != "none" else precision)
    targets = select_lens_targets(comp, top_flips=top_flips, prompt_ids=prompt_ids)
    if not targets:
        raise ValueError("No target tokens available for Logit-Lens analysis.")

    base_trace_map = {t.id: t for t in base_traces}
    prompt_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in targets:
        prompt_groups[t["prompt_id"]].append(t)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)

    # Pass 1: FP16 baseline hidden states.
    free_gpu_memory()
    base_kwargs = build_hf_load_kwargs("fp16", trust_remote_code=trust_remote_code)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, **base_kwargs)
    base_model.eval()
    base_norm, base_head = _resolve_norm_and_head(base_model)
    base_lens, num_layers, base_diff = _collect_hidden_lens(
        base_model,
        tokenizer,
        base_norm,
        base_head,
        prompt_groups=prompt_groups,
        base_trace_map=base_trace_map,
        device=next(base_model.parameters()).device,
        use_chat_template=use_chat_template,
        kv_cache="none",
    )
    del base_model, base_norm, base_head
    free_gpu_memory()

    # Pass 2: Candidate quantized (weight and/or KV-cache) hidden states.
    cand_kwargs = build_hf_load_kwargs(precision, trust_remote_code=trust_remote_code)
    cand_model = AutoModelForCausalLM.from_pretrained(model_id, **cand_kwargs)
    cand_model.eval()
    cand_norm, cand_head = _resolve_norm_and_head(cand_model)
    cand_lens, _, cand_diff = _collect_hidden_lens(
        cand_model,
        tokenizer,
        cand_norm,
        cand_head,
        prompt_groups=prompt_groups,
        base_trace_map=base_trace_map,
        device=next(cand_model.parameters()).device,
        use_chat_template=use_chat_template,
        kv_cache=kv_cache,
    )
    del cand_model, cand_norm, cand_head
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Combine per-layer KL & probability curves.
    tokens_out: list[dict[str, Any]] = []
    for t in targets:
        key = (t["prompt_id"], t["pos"])
        b_layers = base_lens[key]
        c_layers = cand_lens[key]
        merged: list[dict[str, Any]] = []
        for bl, cl in zip(b_layers, c_layers):
            # Key by token_id so distinct byte-fallback tokens that decode to U+FFFD never collide.
            p_raw = {str(e["token_id"]): e["prob"] for e in bl["top_k"]}
            q_raw = {str(e["token_id"]): e["prob"] for e in cl["top_k"]}
            p_mass = sum(p_raw.values())
            q_mass = sum(q_raw.values())
            if p_mass < 1.0 - 1e-9:
                p_raw[_OTHER_KEY] = 1.0 - p_mass
            if q_mass < 1.0 - 1e-9:
                q_raw[_OTHER_KEY] = 1.0 - q_mass
            layer_kl = kl_divergence(p_raw, q_raw)
            merged.append(
                {
                    "layer": bl["layer"],
                    "kl": round(layer_kl, 6),
                    "base_prob_fp16": round(bl["base_prob"], 6),
                    "base_prob_quant": round(cl["base_prob"], 6),
                    "base_rank_quant": cl["base_rank"],
                    "top1_fp16": bl["top1"],
                    "top1_quant": cl["top1"],
                    "flipped": bl["top1_id"] != cl["top1_id"],
                }
            )
        tokens_out.append(
            {
                "prompt_id": t["prompt_id"],
                "category": t["category"],
                "pos": t["pos"],
                "base_token": t["base_token"],
                "cand_token": t["cand_token"],
                "final_kl": t["final_kl"],
                "layers": merged,
            }
        )

    summary = summarize_lens_origins(tokens_out, num_layers=num_layers, kl_jump_threshold=kl_jump_threshold)
    return {
        "model": model_id,
        "precision": precision,
        "kv_cache": kv_cache,
        "num_layers": num_layers,
        "sanity_max_abs_diff": round(max(base_diff, cand_diff), 6),
        "summary": summary,
        "tokens": tokens_out,
    }
