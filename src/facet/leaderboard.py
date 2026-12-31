"""Community Quantization Safety Leaderboard for facet (v3.0.0).

Pure Python standard library — zero runtime dependencies.
Validates JSON leaderboard entries, aggregates cross-family safety metrics
(text, reasoning, tool, speculative, moe, vlm), and renders ranked Markdown +
standalone interactive HTML/JS/SVG dashboards with VRAM-vs-KL scatter plots.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

REQUIRED_FIELDS = (
    "id",
    "model",
    "family",
    "params_b",
    "suite",
    "category",
    "quant_config",
    "mean_kl",
    "top1_flip_rate",
    "vram_mb",
    "hardware",
    "facet_version",
    "verdict",
    "submitted_by",
)

VALID_CATEGORIES = ("text", "reasoning", "tool", "speculative", "moe", "vlm")
VALID_VERDICTS = ("SAFE", "CAUTION", "FRAGILE", "COLLAPSED")
_VERDICT_RANK = {"SAFE": 0, "CAUTION": 1, "FRAGILE": 2, "COLLAPSED": 3}


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def validate_leaderboard_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a single leaderboard JSON entry against the v3.0 schema."""
    errors: list[str] = []
    if not isinstance(entry, Mapping):
        return {"valid": False, "errors": ["Entry must be a JSON object."]}

    for field in REQUIRED_FIELDS:
        if field not in entry or entry[field] is None or entry[field] == "":
            errors.append(f"Missing or empty required field: '{field}'.")

    cat = entry.get("category")
    if cat not in VALID_CATEGORIES:
        errors.append(f"Invalid category {cat!r}; expected one of {VALID_CATEGORIES}.")

    verdict = entry.get("verdict")
    if verdict not in VALID_VERDICTS:
        errors.append(f"Invalid verdict {verdict!r}; expected one of {VALID_VERDICTS}.")

    if "params_b" in entry and entry["params_b"] is not None:
        if not _is_num(entry["params_b"]) or float(entry["params_b"]) <= 0:
            errors.append("'params_b' must be a number > 0.")

    if "mean_kl" in entry and entry["mean_kl"] is not None:
        if not _is_num(entry["mean_kl"]) or float(entry["mean_kl"]) < 0:
            errors.append("'mean_kl' must be a number >= 0.")

    if "top1_flip_rate" in entry and entry["top1_flip_rate"] is not None:
        if not _is_num(entry["top1_flip_rate"]) or not (0.0 <= float(entry["top1_flip_rate"]) <= 1.0):
            errors.append("'top1_flip_rate' must be a number in [0, 1].")

    if "vram_mb" in entry and entry["vram_mb"] is not None:
        if not _is_num(entry["vram_mb"]) or float(entry["vram_mb"]) < 0:
            errors.append("'vram_mb' must be a number >= 0.")

    if "acc_drop_pp" in entry and entry["acc_drop_pp"] is not None and not _is_num(entry["acc_drop_pp"]):
        errors.append("'acc_drop_pp' must be numeric when provided.")

    return {"valid": len(errors) == 0, "errors": errors}


def load_leaderboard(entries_dir: str | Path) -> dict[str, Any]:
    """Load and validate all `*.json` leaderboard entries from a directory."""
    d = Path(entries_dir)
    if not d.exists():
        return {"entries": [], "valid": False, "total": 0, "invalid_count": 0, "errors": [f"Directory not found: {d}"]}

    entries: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    files = sorted(d.glob("*.json"))

    for fp in files:
        try:
            obj = json.loads(fp.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            errors.append(f"{fp.name}: invalid JSON ({exc})")
            continue
        res = validate_leaderboard_entry(obj)
        if not res["valid"]:
            for err in res["errors"]:
                errors.append(f"{fp.name}: {err}")
            continue
        eid = str(obj["id"])
        if eid in seen_ids:
            errors.append(f"{fp.name}: duplicate entry id '{eid}'")
            continue
        seen_ids.add(eid)
        rec = dict(obj)
        rec["_file"] = fp.name
        entries.append(rec)

    entries.sort(
        key=lambda e: (
            _VERDICT_RANK.get(str(e.get("verdict")), 9),
            float(e.get("mean_kl", 0.0)),
            float(e.get("top1_flip_rate", 0.0)),
            str(e.get("id", "")),
        )
    )
    return {
        "entries": entries,
        "valid": len(errors) == 0,
        "total": len(files),
        "valid_count": len(entries),
        "invalid_count": len(errors),
        "errors": errors,
    }


def render_leaderboard_md(entries: Sequence[Mapping[str, Any]], *, title: str | None = None) -> str:
    """Render a ranked Markdown table of quantization safety leaderboard entries."""
    heading = title or "facet Quantization Safety Leaderboard (v3.0)"
    by_verdict = {v: sum(1 for e in entries if e.get("verdict") == v) for v in VALID_VERDICTS}
    by_cat = {c: sum(1 for e in entries if e.get("category") == c) for c in VALID_CATEGORIES}
    cat_summary = " · ".join(f"{c}: {n}" for c, n in by_cat.items() if n > 0)
    lines = [
        f"# {heading}",
        "",
        f"- **Entries:** `{len(entries)}` · **Verdicts:** SAFE `{by_verdict['SAFE']}` · CAUTION `{by_verdict['CAUTION']}` · FRAGILE `{by_verdict['FRAGILE']}` · COLLAPSED `{by_verdict['COLLAPSED']}`",
        f"- **Categories:** {cat_summary or 'none'}",
        "",
        "| Rank | Model | Family | Category | Suite | Quant Config | Mean KL | Top-1 Flip | Acc Δ (pp) | VRAM (MB) | Verdict |",
        "| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for i, e in enumerate(entries, start=1):
        ad = e.get("acc_drop_pp")
        ad_str = f"{float(ad):+.2f}" if _is_num(ad) else "-"
        lines.append(
            f"| {i} | `{e['model']}` | {e['family']} | `{e['category']}` | `{e['suite']}` | "
            f"`{e['quant_config']}` | {float(e['mean_kl']):.4f} | {float(e['top1_flip_rate']) * 100:.2f}% | "
            f"{ad_str} | {float(e['vram_mb']):.0f} | **{e['verdict']}** |"
        )
    return "\n".join(lines) + "\n"


def render_leaderboard_html(entries: Sequence[Mapping[str, Any]], *, title: str | None = None) -> str:
    """Render a standalone zero-dependency HTML/JS/SVG leaderboard dashboard."""
    page_title = title or "facet — Community Quantization Safety Leaderboard"
    esc_title = html.escape(page_title)
    clean_entries = [{k: v for k, v in e.items() if not str(k).startswith("_")} for e in entries]
    safe_json = json.dumps(clean_entries, ensure_ascii=False).replace("</", "<\\/")
    sample_submission = html.escape(
        json.dumps(
            {
                "id": "my-model-nf4-ko-v2",
                "model": "org/model-name",
                "family": "Family",
                "params_b": 7.0,
                "suite": "ko_v2",
                "category": "text",
                "quant_config": "nf4",
                "mean_kl": 0.042,
                "top1_flip_rate": 0.015,
                "acc_drop_pp": -1.67,
                "vram_mb": 4800,
                "hardware": "Kaggle T4x2",
                "facet_version": "3.0.0",
                "verdict": "SAFE",
                "submitted_by": "your-github-handle",
                "notes": "Optional brief finding or link to report.",
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{esc_title}</title>
<style>
:root {{ --bg:#f5f7fb; --card:#fff; --line:#dce3ec; --ink:#16202e; --muted:#5b6778; --blue:#1d4ed8; --safe:#0f766e; --caution:#d97706; --fragile:#ea580c; --collapsed:#dc2626; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--ink); }}
header {{ background:#fff; border-bottom:1px solid var(--line); padding:18px 24px; }}
header h1 {{ margin:0 0 4px; font-size:21px; }}
.sub {{ font-size:13px; color:var(--muted); }}
.wrap {{ max-width:1280px; margin:0 auto; padding:20px 24px 56px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:16px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin-bottom:16px; }}
.klbl {{ font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }}
.kval {{ font-size:24px; font-weight:700; margin-top:3px; }}
.filters {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:12px; }}
.filters input, .filters select {{ padding:7px 10px; border:1px solid var(--line); border-radius:7px; font-size:13px; background:#fff; }}
.filters input {{ min-width:220px; flex:1; }}
table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
th, td {{ border-bottom:1px solid #e6ebf2; padding:8px 8px; text-align:right; white-space:nowrap; }}
th:nth-child(1), td:nth-child(1), th:nth-child(2), td:nth-child(2), th:nth-child(3), td:nth-child(3), th:nth-child(4), td:nth-child(4), th:nth-child(5), td:nth-child(5) {{ text-align:left; }}
th.sortable {{ cursor:pointer; user-select:none; }}
th.sortable:hover {{ color:var(--blue); }}
.mono {{ font-family:ui-monospace,SFMono-Regular,monospace; }}
.badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; color:#fff; }}
.b-SAFE {{ background:var(--safe); }} .b-CAUTION {{ background:var(--caution); }} .b-FRAGILE {{ background:var(--fragile); }} .b-COLLAPSED {{ background:var(--collapsed); }}
.cat {{ display:inline-block; padding:2px 7px; border-radius:5px; font-size:11px; background:#eef2f7; color:#334155; font-weight:600; }}
.table-wrap {{ overflow-x:auto; }}
svg {{ width:100%; height:auto; display:block; }}
pre {{ background:#0f172a; color:#e2e8f0; padding:12px; border-radius:8px; overflow:auto; font-size:12px; margin:8px 0 0; }}
button {{ background:var(--blue); color:#fff; border:none; border-radius:7px; padding:6px 12px; font-size:12.5px; cursor:pointer; }}
button:hover {{ opacity:.92; }}
.row-note {{ font-size:11px; color:var(--muted); max-width:260px; white-space:normal; line-height:1.35; }}
</style>
</head>
<body>
<header>
  <h1>{esc_title}</h1>
  <div class="sub">Cross-family, verified quantization safety benchmarks across <code>text</code>, <code>reasoning</code>, <code>tool</code>, <code>speculative</code>, <code>moe</code> &amp; <code>vlm</code>. Zero telemetry · 100% static client-side dashboard.</div>
</header>
<div class="wrap">
  <div class="kpis" id="kpis"></div>
  <div class="card">
    <h3 style="margin:0 0 8px;font-size:15px">VRAM vs Mean KL Safety Frontier (log-scaled KL)</h3>
    <svg id="scatter-svg" viewBox="0 0 920 280"></svg>
  </div>
  <div class="card">
    <div class="filters">
      <input id="q" type="search" placeholder="Search model, family, suite, quant config..." />
      <select id="f-cat"><option value="">All categories</option></select>
      <select id="f-fam"><option value="">All families</option></select>
      <select id="f-ver"><option value="">All verdicts</option></select>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Family</th>
            <th>Category</th>
            <th>Suite</th>
            <th>Quant Config</th>
            <th class="sortable" data-sort="mean_kl">Mean KL ⇅</th>
            <th class="sortable" data-sort="top1_flip_rate">Top-1 Flip ⇅</th>
            <th class="sortable" data-sort="acc_drop_pp">Acc Δ (pp) ⇅</th>
            <th class="sortable" data-sort="vram_mb">VRAM (MB) ⇅</th>
            <th>Verdict</th>
          </tr>
        </thead>
        <tbody id="tbody"></tbody>
      </table>
    </div>
  </div>
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
      <div><strong>Submit Your Model via GitHub PR</strong> <span style="color:var(--muted);font-size:12.5px">Drop a JSON file under <code>leaderboard/entries/</code> — CI validates automatically with <code>facet leaderboard --validate</code>.</span></div>
      <button id="copy-btn" type="button">Copy JSON Template</button>
    </div>
    <pre id="tmpl">{sample_submission}</pre>
  </div>
</div>
<script>
const ENTRIES = {safe_json};
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}}[c]));
const VCOL = {{ SAFE:"#0f766e", CAUTION:"#d97706", FRAGILE:"#ea580c", COLLAPSED:"#dc2626" }};
let sortKey = "mean_kl", sortAsc = true;

function populateSelect(id, vals) {{
  const el = document.getElementById(id);
  vals.forEach(v => {{
    const o = document.createElement("option");
    o.value = v; o.textContent = v;
    el.appendChild(o);
  }});
}}
populateSelect("f-cat", [...new Set(ENTRIES.map(e => e.category))].sort());
populateSelect("f-fam", [...new Set(ENTRIES.map(e => e.family))].sort());
populateSelect("f-ver", ["SAFE","CAUTION","FRAGILE","COLLAPSED"].filter(v => ENTRIES.some(e => e.verdict === v)));

function filtered() {{
  const q = document.getElementById("q").value.trim().toLowerCase();
  const cat = document.getElementById("f-cat").value;
  const fam = document.getElementById("f-fam").value;
  const ver = document.getElementById("f-ver").value;
  return ENTRIES.filter(e => {{
    if (cat && e.category !== cat) return false;
    if (fam && e.family !== fam) return false;
    if (ver && e.verdict !== ver) return false;
    if (q) {{
      const blob = `${{e.model}} ${{e.family}} ${{e.suite}} ${{e.quant_config}} ${{e.notes||""}}`.toLowerCase();
      if (!blob.includes(q)) return false;
    }}
    return true;
  }}).sort((a, b) => {{
    const av = a[sortKey], bv = b[sortKey];
    const an = typeof av === "number" ? av : (sortAsc ? 1e12 : -1e12);
    const bn = typeof bv === "number" ? bv : (sortAsc ? 1e12 : -1e12);
    return sortAsc ? an - bn : bn - an;
  }});
}}

function renderKpis(rows) {{
  const cnt = v => rows.filter(r => r.verdict === v).length;
  const fams = new Set(rows.map(r => r.family)).size;
  document.getElementById("kpis").innerHTML = [
    ["Entries Shown", rows.length, "#16202e"],
    ["Families", fams, "#1d4ed8"],
    ["SAFE", cnt("SAFE"), "#0f766e"],
    ["CAUTION", cnt("CAUTION"), "#d97706"],
    ["FRAGILE", cnt("FRAGILE"), "#ea580c"],
    ["COLLAPSED", cnt("COLLAPSED"), "#dc2626"],
  ].map(([l, v, c]) => `<div class="card" style="margin:0"><div class="klbl">${{l}}</div><div class="kval" style="color:${{c}}">${{v}}</div></div>`).join("");
}}

function renderScatter(rows) {{
  const svg = document.getElementById("scatter-svg");
  const W = 920, H = 280, pL = 62, pR = 26, pT = 18, pB = 42;
  const maxV = Math.max(2000, ...rows.map(r => Number(r.vram_mb) || 0)) * 1.1;
  const xOf = v => pL + (Math.max(0, Number(v) || 0) / maxV) * (W - pL - pR);
  const logK = k => Math.log10(Math.max(1e-4, Number(k) || 1e-4) + 1e-4);
  const minL = -4, maxL = 1.4;
  const yOf = k => pT + (H - pT - pB) - ((Math.min(maxL, Math.max(minL, logK(k))) - minL) / (maxL - minL)) * (H - pT - pB);

  let out = "";
  [0.001, 0.01, 0.05, 0.25, 1.0, 10.0].forEach(tick => {{
    const y = yOf(tick);
    out += `<line x1="${{pL}}" y1="${{y.toFixed(1)}}" x2="${{W-pR}}" y2="${{y.toFixed(1)}}" stroke="#e2e8f0" stroke-dasharray="${{tick === 0.25 ? '4 3' : ''}}"/>`;
    out += `<text x="${{pL-8}}" y="${{(y+4).toFixed(1)}}" text-anchor="end" font-size="11" fill="#64748b">${{tick}}</text>`;
  }});
  out += `<line x1="${{pL}}" y1="${{H-pB}}" x2="${{W-pR}}" y2="${{H-pB}}" stroke="#94a3b8"/>`;
  out += `<text x="${{(W+pL-pR)/2}}" y="${{H-10}}" text-anchor="middle" font-size="11.5" fill="#475569">VRAM Footprint (MB) — further left = smaller GPU</text>`;
  out += `<text x="16" y="${{(H-pB+pT)/2}}" text-anchor="middle" font-size="11.5" fill="#475569" transform="rotate(-90 16 ${{(H-pB+pT)/2}})">Mean KL (nats, log)</text>`;

  rows.forEach(r => {{
    const cx = xOf(r.vram_mb), cy = yOf(r.mean_kl);
    const col = VCOL[r.verdict] || "#475569";
    const lbl = `${{r.model}} [${{r.quant_config}}] (${{r.category}}): KL=${{Number(r.mean_kl).toFixed(4)}}, flip=${{(Number(r.top1_flip_rate)*100).toFixed(2)}}%, VRAM=${{r.vram_mb}} MB (${{r.verdict}})`;
    out += `<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="6.5" fill="${{col}}" fill-opacity="0.82" stroke="#fff" stroke-width="1.5"><title>${{esc(lbl)}}</title></circle>`;
  }});
  svg.innerHTML = out;
}}

function render() {{
  const rows = filtered();
  renderKpis(rows);
  renderScatter(rows);
  document.getElementById("tbody").innerHTML = rows.map(e => {{
    const ad = typeof e.acc_drop_pp === "number" ? (e.acc_drop_pp >= 0 ? "+" : "") + e.acc_drop_pp.toFixed(2) : "-";
    const note = e.notes ? `<div class="row-note">${{esc(e.notes)}}</div>` : "";
    return `<tr>
      <td><div class="mono" style="font-weight:600">${{esc(e.model)}}</div>${{note}}</td>
      <td>${{esc(e.family)}}</td>
      <td><span class="cat">${{esc(e.category)}}</span></td>
      <td class="mono">${{esc(e.suite)}}</td>
      <td class="mono">${{esc(e.quant_config)}}</td>
      <td class="mono">${{Number(e.mean_kl).toFixed(4)}}</td>
      <td class="mono">${{(Number(e.top1_flip_rate)*100).toFixed(2)}}%</td>
      <td class="mono">${{ad}}</td>
      <td class="mono">${{Math.round(Number(e.vram_mb))}}</td>
      <td><span class="badge b-${{esc(e.verdict)}}">${{esc(e.verdict)}}</span></td>
    </tr>`;
  }}).join("");
}}

["q","f-cat","f-fam","f-ver"].forEach(id => document.getElementById(id).addEventListener("input", render));
document.querySelectorAll("th.sortable").forEach(th => {{
  th.addEventListener("click", () => {{
    const k = th.dataset.sort;
    if (sortKey === k) sortAsc = !sortAsc; else {{ sortKey = k; sortAsc = k !== "acc_drop_pp"; }}
    render();
  }});
}});
document.getElementById("copy-btn").addEventListener("click", () => {{
  navigator.clipboard?.writeText(document.getElementById("tmpl").textContent);
  const btn = document.getElementById("copy-btn");
  btn.textContent = "Copied!";
  setTimeout(() => btn.textContent = "Copy JSON Template", 1500);
}});
render();
</script>
</body>
</html>
"""
