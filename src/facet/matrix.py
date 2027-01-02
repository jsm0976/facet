"""Cross-model / cross-precision comparison matrix & failure taxonomy for facet.

Zero runtime dependencies — reads saved comparison JSONs or standalone X-ray HTMLs
and produces unified Markdown + interactive HTML matrix dashboards.
"""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from facet._html import safe_json_for_html
from pathlib import Path
from typing import Any, Sequence

_DATA_RE = re.compile(r"const DATA = (\{.*?\});\s*\n", re.S)
_SCORE_RE = re.compile(r"\|\s*([a-z_]+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)%\s*\|")
_SCORE_TOTAL_RE = re.compile(r"\*\*Scored:\*\*\s*(\d+)/(\d+)\s*\(`([\d.]+)%`\)")


def classify_flip(base_tok: str, cand_tok: str, expected: str = "", category: str = "") -> str:
    """Heuristically tag a top-1 token flip for aggregate failure taxonomy."""
    b = base_tok or ""
    c = cand_tok or ""
    if "§" in b or "§" in expected and b.strip() in {"§", "제", "조", "항"}:
        return "section_symbol"
    if any(sp in b for sp in ("<|im_end|>", "<|endofturn|>", "</s>", "<|eot_id|>")):
        return "eos_stop"
    if b in {",", ".", "%", ":"} and category in {"arithmetic", "json"}:
        return "numeric_punctuation"
    if "\ufffd" in b or "\ufffd" in c:
        return "byte_fallback_garble"
    if b.strip() == c.strip() and b != c:
        return "leading_whitespace"
    if b.strip().isdigit() or c.strip().isdigit():
        return "digit_shift"
    if b in {"은", "는", "이", "가", "을", "를", "의", "에", "로", "으로", "와", "과"}:
        return "korean_particle"
    if b in {"*", "**", "###", "-", "#", ">"} or c in {"*", "**", "###", "-", "#", ">"}:
        return "markdown_format"
    return "lexical_other"


def _load_comparison(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".html":
        m = _DATA_RE.search(raw)
        if not m:
            raise ValueError(f"Could not locate embedded DATA JSON in {path}")
        return json.loads(m.group(1))
    return json.loads(raw)


def _parse_score_md(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    tm = _SCORE_TOTAL_RE.search(text)
    if not tm:
        return None
    by_cat: dict[str, float] = {}
    for cat, _p, _t, acc in _SCORE_RE.findall(text):
        by_cat[cat] = float(acc) / 100.0
    return {
        "passed": int(tm.group(1)),
        "total": int(tm.group(2)),
        "accuracy": float(tm.group(3)) / 100.0,
        "by_category": by_cat,
    }


def _short_model(model_id: str) -> str:
    return model_id.split("/")[-1]


def build_matrix(
    inputs: Sequence[str | Path],
    *,
    score_dir: str | Path | None = None,
    pattern: str = "*_v1_fp16_vs_*.html",
    top_spikes: int = 12,
) -> dict[str, Any]:
    """Aggregate multiple comparison reports (or a directory of reports) into a matrix."""
    paths: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            found = sorted(p.glob(pattern))
            if not found:
                found = sorted(p.glob("*_fp16_vs_*.html"))
            if not found:
                found = sorted(p.glob("*_bf16_vs_*.html"))
            paths.extend(found)
        else:
            paths.append(p)
    if not paths:
        raise ValueError("No comparison files found for matrix.")

    runs: list[dict[str, Any]] = []
    all_cats: set[str] = set()
    taxonomy: Counter[str] = Counter()
    spikes: list[dict[str, Any]] = []

    for path in paths:
        comp = _load_comparison(path)
        s = comp["summary"]
        lb = comp["labels"]
        short_m = _short_model(lb["model"])
        run_label = f"{short_m} · {lb['cand'].upper()}"
        cats = {c["category"]: c for c in comp.get("by_category", [])}
        all_cats.update(cats.keys())

        # Optional sibling free-gen score markdown lookup (e.g. *_v1_nf4_score.md)
        sdir = Path(score_dir) if score_dir else path.parent
        base_score = None
        cand_score = None
        stem = path.stem  # e.g. exaone-3-5-2-4b-instruct_v1_fp16_vs_nf4
        if "_fp16_vs_" in stem:
            prefix, mode = stem.split("_fp16_vs_", 1)
            base_score = _parse_score_md(sdir / f"{prefix}_fp16_score.md")
            cand_score = _parse_score_md(sdir / f"{prefix}_{mode}_score.md")
            if cand_score is None:
                cand_score = _parse_score_md(path.parent / f"{prefix}_{mode}_score.md")
        elif "_bf16_vs_" in stem:
            prefix, mode = stem.split("_bf16_vs_", 1)
            base_score = _parse_score_md(sdir / f"{prefix}_bf16_score.md")
            cand_score = _parse_score_md(sdir / f"{prefix}_{mode}_score.md")
            if cand_score is None:
                cand_score = _parse_score_md(path.parent / f"{prefix}_{mode}_score.md")
        if base_score is None and sdir.exists():
            slug_hint = short_m.lower().split("-instruct")[0]
            for suffix in ("_fp16_score.md", "_bf16_score.md"):
                matches = sorted(sdir.glob(f"*{slug_hint}*{suffix}"))
                if matches:
                    base_score = _parse_score_md(matches[0])
                    break

        for pr in comp.get("prompts", []):
            for tk in pr.get("tokens", []):
                if tk.get("top1_flip"):
                    tag = classify_flip(
                        tk.get("base_top1", ""),
                        tk.get("cand_top1", ""),
                        expected=pr.get("expected", ""),
                        category=pr.get("category", ""),
                    )
                    taxonomy[tag] += 1
                    spikes.append(
                        {
                            "run": run_label,
                            "source_file": path.name,
                            "id": pr["id"],
                            "category": pr["category"],
                            "expected": pr.get("expected", ""),
                            "pos": tk["pos"],
                            "kl": round(float(tk["kl"]), 3),
                            "base_top1": tk.get("base_top1", ""),
                            "cand_top1": tk.get("cand_top1", ""),
                            "base_prob": round(float(tk.get("base_top1_prob", 0.0)), 4),
                            "cand_prob": round(float(tk.get("cand_top1_prob", 0.0)), 4),
                            "taxonomy": tag,
                        }
                    )

        cat_rows: dict[str, dict[str, Any]] = {}
        for cname, cdata in cats.items():
            b_acc = base_score["by_category"].get(cname) if base_score else cdata.get("base_pass_rate")
            c_acc = cand_score["by_category"].get(cname) if cand_score else cdata.get("cand_pass_rate")
            cat_rows[cname] = {
                "mean_kl": cdata["mean_kl"],
                "max_kl": cdata["max_kl"],
                "flip_rate": cdata["flip_rate"],
                "base_acc": b_acc,
                "cand_acc": c_acc,
                "acc_delta_pp": round((c_acc - b_acc) * 100.0, 1) if (b_acc is not None and c_acc is not None) else None,
            }

        runs.append(
            {
                "label": run_label,
                "model": lb["model"],
                "model_short": short_m,
                "base": lb["base"],
                "cand": lb["cand"],
                "source_file": path.name,
                "shared_prompts": s["shared_prompts"],
                "total_tokens": s["total_tokens"],
                "mean_kl": s["mean_kl"],
                "p95_kl": s.get("p95_kl", 0.0),
                "max_kl": s.get("max_kl", 0.0),
                "top1_flips": s["top1_flips"],
                "top1_flip_rate": s["top1_flip_rate"],
                "base_vram_mb": s["base_vram_mb"],
                "cand_vram_mb": s["cand_vram_mb"],
                "vram_saved_pct": s.get("vram_saved_pct"),
                "base_acc": base_score["accuracy"] if base_score else None,
                "cand_acc": cand_score["accuracy"] if cand_score else None,
                "categories": cat_rows,
            }
        )

    runs.sort(key=lambda r: (r["model_short"], r["mean_kl"]))
    spikes.sort(key=lambda x: -x["kl"])

    # Sort categories by worst mean KL across runs
    categories = sorted(
        all_cats,
        key=lambda c: -max((r["categories"].get(c, {}).get("mean_kl", 0.0) for r in runs), default=0.0),
    )

    return {
        "runs": runs,
        "categories": categories,
        "taxonomy": [{"tag": k, "count": v} for k, v in taxonomy.most_common()],
        "total_flips": sum(taxonomy.values()),
        "top_spikes": spikes[:top_spikes],
    }


def render_matrix_md(matrix: dict[str, Any]) -> str:
    """Render unified Markdown matrix report."""
    lines = [
        "# facet matrix — Cross-Model / Precision Comparison",
        "",
        "## Summary",
        "",
        "| Run | Tokens | Mean KL | p95 KL | Max KL | Top-1 Flip | VRAM | Free-Gen Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in matrix["runs"]:
        vram = (
            f"{round(r['cand_vram_mb'])} MB (-{r['vram_saved_pct']}%)"
            if r["vram_saved_pct"] is not None
            else "-"
        )
        acc = (
            f"{r['base_acc']*100:.1f}% → {r['cand_acc']*100:.1f}%"
            if (r["base_acc"] is not None and r["cand_acc"] is not None)
            else "-"
        )
        lines.append(
            f"| `{r['label']}` | {r['total_tokens']:,} | {r['mean_kl']:.4f} | {r['p95_kl']:.4f} | "
            f"**{r['max_kl']:.2f}** | {r['top1_flip_rate']*100:.2f}% ({r['top1_flips']}) | {vram} | {acc} |"
        )

    lines += ["", "## Axis Mean KL Heatmap (nats)", ""]
    header = "| Axis | " + " | ".join(f"`{r['label']}`" for r in matrix["runs"]) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in matrix["runs"]) + " |"
    lines += [header, sep]
    for cat in matrix["categories"]:
        vals = [f"{r['categories'].get(cat, {}).get('mean_kl', 0.0):.4f}" for r in matrix["runs"]]
        lines.append(f"| `{cat}` | " + " | ".join(vals) + " |")

    lines += [
        "",
        f"## Flip Taxonomy ({matrix['total_flips']:,} total top-1 flips)",
        "",
        "| Pattern | Count | Share |",
        "| --- | ---: | ---: |",
    ]
    denom = max(1, matrix["total_flips"])
    for item in matrix["taxonomy"]:
        lines.append(f"| `{item['tag']}` | {item['count']} | {item['count']*100/denom:.1f}% |")

    lines += [
        "",
        "## Top Worst Token Spikes",
        "",
        "| Run | ID | Axis | KL | Flip (`Base → Q`) | Tag |",
        "| --- | --- | --- | ---: | --- | --- |",
    ]
    for sp in matrix["top_spikes"]:
        lines.append(
            f"| `{sp['run']}` | `{sp['id']}` | `{sp['category']}` | **{sp['kl']:.2f}** | "
            f"`{sp['base_top1']}` → `{sp['cand_top1']}` | `{sp['taxonomy']}` |"
        )
    return "\n".join(lines) + "\n"


def render_matrix_html(
    matrix: dict[str, Any],
    *,
    title: str = "facet Matrix — Korean LLM Quantization Comparison",
    xray_links: dict[str, str] | None = None,
    layer_scans: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Render standalone warm-editorial HTML matrix dashboard v2 (with Pareto SVG & layer heatmap)."""
    payload = safe_json_for_html(
        {**matrix, "xray_links": xray_links or {}, "layer_scans": list(layer_scans or [])}
    )

    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #faf9f6; --surface: #fff; --sub: #f2f0ec; --border: #e4e1db;
    --text: #181816; --text-sub: #4a4843; --muted: #76726a;
    --navy: #1d3557; --teal: #1e6b52; --amber: #b45309; --red: #a63434;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: "Inter", "Noto Sans KR", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--text); font: 14.5px/1.55 var(--sans); }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 34px 22px 60px; }}
  .kicker {{ font: 600 11.5px/1 var(--mono); color: var(--navy); letter-spacing: .08em; text-transform: uppercase; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; }}
  h1 {{ margin: 8px 0 6px; font-size: 26px; letter-spacing: -.025em; }}
  .sub {{ margin: 0 0 22px; color: var(--muted); font-size: 13.5px; }}
  .nav-links {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .btn-link {{
    font: 500 12px/1 var(--mono); color: var(--navy); text-decoration: none;
    border: 1px solid var(--border); background: var(--surface); padding: 7px 11px; border-radius: 5px;
  }}
  .btn-link:hover {{ border-color: var(--navy); }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 7px;
    padding: 18px 20px; margin-bottom: 20px; overflow-x: auto;
  }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }}
  h2 {{ margin: 0; font-size: 14.5px; color: var(--navy); }}
  .toggle {{ display: inline-flex; border: 1px solid var(--border); border-radius: 5px; overflow: hidden; background: var(--bg); }}
  .toggle button {{
    border: 0; background: transparent; padding: 5px 10px; font: 500 11.5px/1 var(--mono);
    color: var(--text-sub); cursor: pointer;
  }}
  .toggle button.active {{ background: var(--navy); color: #fff; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ font: 600 11.5px/1.2 var(--mono); color: var(--muted); text-transform: uppercase; letter-spacing: .04em; background: var(--bg); }}
  td.num, th.num {{ text-align: right; font-family: var(--mono); }}
  tr:last-child td {{ border-bottom: 0; }}
  .heat-cell {{ text-align: center; font-family: var(--mono); font-weight: 600; border-radius: 4px; }}
  .mono {{ font-family: var(--mono); }}
  .grid2 {{ display: grid; grid-template-columns: minmax(0, 0.95fr) minmax(0, 1.35fr); gap: 18px; align-items: start; }}
  .tax-row {{ display: grid; grid-template-columns: 155px minmax(0, 1fr) 54px 52px; gap: 10px; align-items: center; margin: 7px 0; font-size: 12.5px; }}
  .track {{ height: 9px; background: var(--sub); border-radius: 2px; overflow: hidden; }}
  .fill {{ height: 100%; background: var(--navy); border-radius: 2px; }}
  .tag {{ font: 600 10.5px/1 var(--mono); padding: 3px 6px; border-radius: 3px; background: var(--sub); color: var(--text-sub); }}
  .spike-link {{ color: var(--navy); font-weight: 600; text-decoration: none; }}
  .spike-link:hover {{ text-decoration: underline; }}
  .foot {{ margin-top: 20px; font-size: 12px; color: var(--muted); border-top: 1px solid var(--border); padding-top: 12px; }}
  @media (max-width: 900px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <div class="kicker">facet · cross-model matrix dashboard</div>
      <h1>{html.escape(title)}</h1>
      <p class="sub" id="sub"></p>
    </div>
    <div class="nav-links">
      <a class="btn-link" href="https://jsm0976.github.io/" target="_blank" rel="noopener">Portfolio</a>
      <a class="btn-link" href="https://github.com/jsm0976/facet" target="_blank" rel="noopener">GitHub</a>
    </div>
  </div>

  <div class="card">
    <div class="card-head"><h2>Summary — Model × Precision</h2></div>
    <table id="summary-table"></table>
  </div>

  <div class="card" id="pareto-card" style="display:none">
    <div class="card-head">
      <h2>VRAM vs. Mean KL — Pareto Frontier</h2>
      <span class="mono" style="font-size:11.5px;color:var(--teal)">lower-left is better · teal line = non-dominated frontier</span>
    </div>
    <div id="pareto-wrap"></div>
  </div>

  <div class="card" id="layer-card" style="display:none">
    <div class="card-head">
      <h2>Layer / Projection Sensitivity Heatmap (KL Drop when kept FP16)</h2>
      <span class="mono" style="font-size:11.5px;color:var(--muted)">higher green = bigger recovery</span>
    </div>
    <table id="layer-table"></table>
  </div>

  <div class="card">
    <div class="card-head">
      <h2>6-Axis Collapse Heatmap</h2>
      <div class="toggle" id="metric-toggle">
        <button type="button" data-m="mean_kl" class="active">Mean KL</button>
        <button type="button" data-m="flip_rate">Top-1 Flip %</button>
        <button type="button" data-m="acc_delta_pp">Free-Gen Acc Δ (pp)</button>
      </div>
    </div>
    <table id="heat-table"></table>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="card-head"><h2>Top-1 Flip Taxonomy</h2><span class="mono" id="tax-total" style="font-size:12px;color:var(--muted)"></span></div>
      <div id="tax-bars"></div>
    </div>

    <div class="card">
      <div class="card-head"><h2>Worst Token Flips Across All Runs</h2></div>
      <table id="spikes-table"></table>
    </div>
  </div>

  <p class="foot">Generated by <code>facet matrix</code> (pure Python stdlib, zero runtime dependencies) · Teacher-forced aligned KL/JS divergence paired with free-generation pass@1 accuracy.</p>
</div>

<script>
const M = {payload};
function esc(s) {{ return String(s).replace(/[&<>"']/g, m => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[m])); }}
function fmtTok(raw) {{ return esc(raw).replace(/\\n/g, "↵").replace(/ /g, "␣"); }}

document.getElementById("sub").textContent =
  `${{M.runs.length}} quantized runs · ${{M.categories.length}} Korean diagnostic axes · ${{M.total_flips.toLocaleString()}} total top-1 flips analyzed`;

document.getElementById("summary-table").innerHTML = `
  <thead><tr>
    <th>Run</th><th class="num">Tokens</th><th class="num">Mean KL</th><th class="num">p95 KL</th>
    <th class="num">Max KL</th><th class="num">Top-1 Flip</th><th class="num">VRAM</th><th class="num">Free-Gen Acc</th>
  </tr></thead>
  <tbody>${{M.runs.map(r => `<tr>
    <td class="mono"><strong>${{esc(r.label)}}</strong></td>
    <td class="num">${{r.total_tokens.toLocaleString()}}</td>
    <td class="num">${{r.mean_kl.toFixed(4)}}</td>
    <td class="num">${{r.p95_kl.toFixed(4)}}</td>
    <td class="num" style="color:${{r.max_kl>=10?'var(--red)':'inherit'}};font-weight:700">${{r.max_kl.toFixed(2)}}</td>
    <td class="num">${{(r.top1_flip_rate*100).toFixed(2)}}% (${{r.top1_flips}})</td>
    <td class="num">${{r.vram_saved_pct!==null ? `${{Math.round(r.cand_vram_mb)}} MB (-${{r.vram_saved_pct}}%)` : "—"}}</td>
    <td class="num">${{r.base_acc!==null && r.cand_acc!==null ? `${{(r.base_acc*100).toFixed(1)}}% → ${{(r.cand_acc*100).toFixed(1)}}%` : "—"}}</td>
  </tr>`).join("")}}</tbody>`;

function cellColor(metric, val) {{
  if (val === null || val === undefined) return "background:#f6f5f2;color:var(--muted)";
  if (metric === "acc_delta_pp") {{
    if (val <= -10) return "background:#f8d2d2;color:#7a1f1f";
    if (val < 0) return "background:#fdecd8;color:#7a4408";
    if (val > 0) return "background:#dff0e8;color:#14503d";
    return "background:#f2f0ec;color:var(--text-sub)";
  }}
  const hi = metric === "mean_kl" ? 0.55 : 0.20;
  const ratio = Math.max(0, Math.min(1, val / hi));
  if (ratio > 0.65) return "background:#f7cfcf;color:#7a1f1f";
  if (ratio > 0.30) return "background:#fce9cf;color:#7a4408";
  if (ratio > 0.08) return "background:#eef2f7;color:#1d3557";
  return "background:#e8f3ee;color:#14503d";
}}

function renderHeat(metric) {{
  const head = `<thead><tr><th>Axis</th>${{M.runs.map(r => `<th class="num" style="text-align:center">${{esc(r.label)}}</th>`).join("")}}</tr></thead>`;
  const body = M.categories.map(cat => `<tr>
    <td class="mono"><strong>${{esc(cat)}}</strong></td>
    ${{M.runs.map(r => {{
      const cell = r.categories[cat] || {{}};
      const v = cell[metric];
      let txt = "—";
      if (v !== null && v !== undefined) {{
        if (metric === "mean_kl") txt = v.toFixed(4);
        else if (metric === "flip_rate") txt = (v * 100).toFixed(2) + "%";
        else txt = (v > 0 ? "+" : "") + v.toFixed(1) + " pp";
      }}
      return `<td class="heat-cell" style="${{cellColor(metric, v)}}">${{txt}}</td>`;
    }}).join("")}}
  </tr>`).join("");
  document.getElementById("heat-table").innerHTML = head + `<tbody>${{body}}</tbody>`;
}}

document.querySelectorAll("#metric-toggle button").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#metric-toggle button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderHeat(btn.dataset.m);
  }});
}});
renderHeat("mean_kl");

const maxTax = Math.max(1, ...M.taxonomy.map(t => t.count));
document.getElementById("tax-total").textContent = `${{M.total_flips.toLocaleString()}} flips`;
document.getElementById("tax-bars").innerHTML = M.taxonomy.map(t => {{
  const pct = (t.count / maxTax) * 100;
  const share = (t.count * 100 / Math.max(1, M.total_flips)).toFixed(1);
  return `<div class="tax-row">
    <span class="mono">${{esc(t.tag)}}</span>
    <div class="track"><div class="fill" style="width:${{pct.toFixed(1)}}%"></div></div>
    <span class="mono" style="text-align:right">${{t.count}}</span>
    <span class="mono" style="text-align:right;color:var(--muted)">${{share}}%</span>
  </div>`;
}}).join("");

document.getElementById("spikes-table").innerHTML = `
  <thead><tr><th>Run</th><th>ID</th><th class="num">KL</th><th>Flip</th><th>Tag</th></tr></thead>
  <tbody>${{M.top_spikes.map(sp => {{
    const link = M.xray_links[sp.source_file];
    const idHtml = link ? `<a class="spike-link" href="${{esc(link)}}#${{encodeURIComponent(sp.id)}}" target="_blank" rel="noopener">${{esc(sp.id)}}</a>` : esc(sp.id);
    return `<tr>
      <td class="mono" style="font-size:11.5px">${{esc(sp.run)}}</td>
      <td class="mono">${{idHtml}}</td>
      <td class="num" style="color:var(--red);font-weight:700">${{sp.kl.toFixed(2)}}</td>
      <td class="mono" style="font-size:11.5px">${{fmtTok(sp.base_top1)}} → ${{fmtTok(sp.cand_top1)}}</td>
      <td><span class="tag">${{esc(sp.taxonomy)}}</span></td>
    </tr>`;
  }}).join("")}}</tbody>`;

// --- Pareto Frontier SVG (VRAM vs Mean KL) ---
const pts = M.runs.filter(r => typeof r.cand_vram_mb === "number" && r.cand_vram_mb > 0);
if (pts.length >= 2) {{
  document.getElementById("pareto-card").style.display = "block";
  const W = 820, H = 300, PL = 64, PR = 26, PT = 22, PB = 42;
  const xs = pts.map(p => p.cand_vram_mb), ys = pts.map(p => p.mean_kl);
  const minX = Math.max(0, Math.min(...xs) * 0.9), maxX = Math.max(...xs) * 1.08;
  const minY = 0, maxY = Math.max(0.05, Math.max(...ys) * 1.15);
  const sx = x => PL + ((x - minX) / Math.max(1, maxX - minX)) * (W - PL - PR);
  const sy = y => H - PB - ((y - minY) / Math.max(1e-6, maxY - minY)) * (H - PT - PB);
  const sorted = [...pts].sort((a, b) => a.cand_vram_mb - b.cand_vram_mb || a.mean_kl - b.mean_kl);
  const frontier = [];
  let bestKl = Infinity;
  for (const p of sorted) {{
    if (p.mean_kl < bestKl - 1e-9) {{ frontier.push(p); bestKl = p.mean_kl; }}
  }}
  const poly = frontier.map(p => `${{sx(p.cand_vram_mb).toFixed(1)}},${{sy(p.mean_kl).toFixed(1)}}`).join(" ");
  const grid = [0, 0.25, 0.5, 0.75, 1].map(t => {{
    const yv = minY + t * (maxY - minY), yy = sy(yv);
    return `<line x1="${{PL}}" y1="${{yy.toFixed(1)}}" x2="${{W-PR}}" y2="${{yy.toFixed(1)}}" stroke="#e4e1db" stroke-dasharray="3,3"/>` +
           `<text x="${{PL-8}}" y="${{(yy+4).toFixed(1)}}" text-anchor="end" font-size="10.5" fill="#76726a" font-family="monospace">${{yv.toFixed(2)}}</text>`;
  }}).join("");
  const xticks = [0, 0.25, 0.5, 0.75, 1].map(t => {{
    const xv = minX + t * (maxX - minX), xx = sx(xv);
    return `<text x="${{xx.toFixed(1)}}" y="${{H-PB+18}}" text-anchor="middle" font-size="10.5" fill="#76726a" font-family="monospace">${{Math.round(xv)}} MB</text>`;
  }}).join("");
  const fSet = new Set(frontier.map(p => p.label));
  const dots = pts.map(p => {{
    const cx = sx(p.cand_vram_mb), cy = sy(p.mean_kl), onF = fSet.has(p.label);
    const shortLbl = p.label.replace("-Instruct-GGUF", "").replace("-Instruct", "");
    return `<g><title>${{esc(p.label)}}: ${{Math.round(p.cand_vram_mb)}} MB, Mean KL=${{p.mean_kl.toFixed(4)}}, Flip=${{(p.top1_flip_rate*100).toFixed(2)}}%</title>` +
           `<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{onF?6:4.5}}" fill="${{onF?'#1e6b52':'#1d3557'}}" stroke="#fff" stroke-width="1.5"/>` +
           `<text x="${{(cx+7).toFixed(1)}}" y="${{(cy-5).toFixed(1)}}" font-size="9.5" fill="#4a4843" font-family="monospace">${{esc(shortLbl)}}</text></g>`;
  }}).join("");
  document.getElementById("pareto-wrap").innerHTML =
    `<svg id="pareto-svg" viewBox="0 0 ${{W}} ${{H}}" style="width:100%;max-width:${{W}}px;height:auto;display:block">` +
    `${{grid}}<line x1="${{PL}}" y1="${{PT}}" x2="${{PL}}" y2="${{H-PB}}" stroke="#b5b0a6"/>` +
    `<line x1="${{PL}}" y1="${{H-PB}}" x2="${{W-PR}}" y2="${{H-PB}}" stroke="#b5b0a6"/>` +
    `${{xticks}}<text x="${{(PL+W-PR)/2}}" y="${{H-6}}" text-anchor="middle" font-size="11" fill="#4a4843">Candidate Peak / Loaded VRAM (MB)</text>` +
    `<text transform="rotate(-90 15 ${{(PT+H-PB)/2}})" x="15" y="${{(PT+H-PB)/2}}" text-anchor="middle" font-size="11" fill="#4a4843">Mean KL (nats)</text>` +
    `<polyline fill="none" stroke="#1e6b52" stroke-width="2" stroke-dasharray="5,3" points="${{poly}}"/>` +
    `${{dots}}</svg>`;
}}

// --- Optional Layer Sensitivity Heatmap ---
if (M.layer_scans && M.layer_scans.length > 0) {{
  document.getElementById("layer-card").style.display = "block";
  const allGroups = [];
  M.layer_scans.forEach(s => (s.rows || []).forEach(r => {{ if (!allGroups.includes(r.group)) allGroups.push(r.group); }}));
  const maxDrop = Math.max(0.001, ...M.layer_scans.flatMap(s => (s.rows || []).map(r => r.kl_drop || 0)));
  const head = `<thead><tr><th>Group</th>${{M.layer_scans.map(s => `<th class="num" style="text-align:center">${{esc(s.label)}}</th>`).join("")}}</tr></thead>`;
  const body = allGroups.map(g => `<tr><td class="mono"><strong>${{esc(g)}}</strong></td>` +
    M.layer_scans.map(s => {{
      const row = (s.rows || []).find(r => r.group === g);
      if (!row) return `<td class="heat-cell" style="background:#f6f5f2;color:var(--muted)">—</td>`;
      const d = row.kl_drop || 0;
      const bg = d <= 0 ? "#f8d2d2" : (d / maxDrop > 0.65 ? "#bfe3d1" : (d / maxDrop > 0.30 ? "#dff0e8" : "#eef6f2"));
      const fg = d <= 0 ? "#7a1f1f" : "#14503d";
      return `<td class="heat-cell" style="background:${{bg}};color:${{fg}}">${{d>=0?'+':''}}${{d.toFixed(4)}}<br><span style="font-size:10px;font-weight:400">+${{Math.round(row.extra_vram_mb||0)}} MB</span></td>`;
    }}).join("") + `</tr>`).join("");
  document.getElementById("layer-table").innerHTML = head + `<tbody>${{body}}</tbody>`;
}}
</script>
</body>
</html>
"""
