"""Standalone interactive HTML X-ray viewer for quantization collapse traces.

Zero runtime dependencies — pure Python standard library.
"""

from __future__ import annotations

import html
from typing import Any

from facet._html import safe_json_for_html


def render_xray_html(comparison: dict[str, Any], *, title: str | None = None) -> str:
    """Render a zero-dependency interactive HTML viewer inspecting FP16 vs quantized tokens."""
    labels = comparison["labels"]
    page_title = title or f"facet X-ray — {labels['base']} vs {labels['cand']}"
    payload_json = safe_json_for_html(comparison)
    synthetic_banner = (
        '<div class="syn-banner"><strong>PREVIEW (SYNTHETIC TRACE):</strong> '
        "This demo uses a small synthetic trace to preview the X-ray interface before "
        "uploading real GPU quantization runs.</div>"
        if comparison.get("synthetic")
        else ""
    )

    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(page_title)}</title>
<style>
  :root {{
    --bg: #faf9f6;
    --surface: #ffffff;
    --sub: #f2f0ec;
    --border: #e4e1db;
    --border-strong: #cbc6bc;
    --text: #181816;
    --text-sub: #4a4843;
    --muted: #76726a;
    --navy: #1d3557;
    --navy-soft: #eef2f7;
    --teal: #1e6b52;
    --teal-bg: #e8f3ee;
    --amber: #b45309;
    --amber-bg: #fef3dc;
    --red: #a63434;
    --red-bg: #fceaea;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: "Inter", "Noto Sans KR", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--text); font: 14.5px/1.55 var(--sans); }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 30px 22px 56px; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; }}
  .kicker {{ font: 600 11.5px/1 var(--mono); color: var(--navy); letter-spacing: .08em; text-transform: uppercase; }}
  h1 {{ margin: 7px 0 5px; font-size: 25px; letter-spacing: -.025em; }}
  .sub {{ margin: 0; color: var(--muted); font-size: 13.5px; }}
  .back-link {{
    font: 500 12.5px/1 var(--mono); color: var(--navy); text-decoration: none;
    border: 1px solid var(--border); background: var(--surface); padding: 7px 11px; border-radius: 5px;
    white-space: nowrap;
  }}
  .back-link:hover {{ border-color: var(--navy); }}
  .syn-banner {{
    margin: 16px 0 0; padding: 10px 14px; border: 1px solid #e7c98f;
    background: #fdf6e7; color: #7a4c08; border-radius: 6px; font-size: 13px;
  }}
  .kpis {{
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px;
    padding: 15px 0; border-top: 1px solid var(--border); border-bottom: 1px solid var(--border);
    margin: 18px 0 20px;
  }}
  .kpi-val {{ font: 700 20px/1.2 var(--mono); color: var(--text); }}
  .kpi-val.hi {{ color: var(--red); }}
  .kpi-lbl {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
  .cat-panel {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 7px;
    padding: 14px 18px; margin-bottom: 20px;
  }}
  .cat-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }}
  .cat-panel h2 {{ margin: 0; font-size: 13.5px; font-weight: 700; color: var(--navy); }}
  .cat-hint {{ font-size: 11.5px; color: var(--muted); }}
  .cat-row {{
    display: grid; grid-template-columns: 116px minmax(0, 1fr) 78px 86px;
    gap: 10px; align-items: center; padding: 5px 7px; margin: 2px -7px;
    border-radius: 5px; font-size: 12.5px; cursor: pointer; transition: background .1s ease;
    border: 1px solid transparent;
  }}
  .cat-row:hover {{ background: var(--bg); }}
  .cat-row.active {{ background: var(--navy-soft); border-color: #c3d0e0; }}
  .track {{ height: 8px; background: var(--sub); border-radius: 2px; overflow: hidden; }}
  .fill {{ height: 100%; background: var(--navy); border-radius: 2px; }}
  .fill.hi {{ background: var(--red); }}
  .fill.md {{ background: var(--amber); }}
  .mono {{ font-family: var(--mono); }}

  /* Main 3-column workbench on wide screens: Browser | Token Stream | Inspector */
  .workbench {{
    display: grid;
    grid-template-columns: 270px minmax(0, 1.15fr) 310px;
    gap: 16px;
    align-items: start;
  }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 7px; padding: 14px 16px; }}
  .browser-card {{ padding: 12px; }}
  .controls {{ display: flex; flex-direction: column; gap: 8px; margin-bottom: 10px; }}
  .search-input, .sort-select {{
    width: 100%; border: 1px solid var(--border); background: var(--bg); color: var(--text);
    border-radius: 5px; padding: 6px 9px; font: 400 12.5px/1.3 var(--sans);
  }}
  .search-input:focus, .sort-select:focus {{ outline: 2px solid var(--navy); outline-offset: -1px; background: #fff; }}
  .ctrl-row {{ display: flex; gap: 8px; align-items: center; justify-content: space-between; font-size: 12px; color: var(--text-sub); }}
  .ctrl-row label {{ display: inline-flex; align-items: center; gap: 5px; cursor: pointer; white-space: nowrap; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 4px; }}
  .chip {{
    border: 1px solid var(--border); background: var(--bg); color: var(--text-sub);
    padding: 3px 7px; border-radius: 99px; font: 500 11px/1.2 var(--mono); cursor: pointer;
  }}
  .chip.active {{ background: var(--navy); color: #fff; border-color: var(--navy); }}
  .count-line {{ font: 500 11px/1.2 var(--mono); color: var(--muted); display: flex; justify-content: space-between; margin: 4px 0 6px; }}
  .prompt-list {{
    max-height: 460px; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; padding-right: 2px;
  }}
  .p-item {{
    display: block; width: 100%; text-align: left; border: 1px solid var(--border);
    border-left: 3px solid var(--border); background: var(--bg); border-radius: 5px;
    padding: 7px 9px; cursor: pointer; color: var(--text); transition: border-color .1s ease, background .1s ease;
  }}
  .p-item:hover {{ background: #fff; border-color: var(--border-strong); }}
  .p-item.sev-hi {{ border-left-color: var(--red); }}
  .p-item.sev-md {{ border-left-color: var(--amber); }}
  .p-item.sev-lo {{ border-left-color: var(--teal); }}
  .p-item.active {{ background: var(--navy-soft); border-color: var(--navy); border-left-color: var(--navy); }}
  .p-item-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; font: 600 11.5px/1.2 var(--mono); }}
  .p-item-cat {{ color: var(--muted); font-weight: 500; }}
  .p-kl {{ font: 700 11px/1 var(--mono); padding: 2px 5px; border-radius: 3px; background: var(--sub); color: var(--text-sub); }}
  .p-kl.hi {{ background: var(--red-bg); color: var(--red); }}
  .p-kl.md {{ background: var(--amber-bg); color: var(--amber); }}
  .p-item-exp {{
    margin-top: 3px; font-size: 11.5px; color: var(--text-sub);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  .p-item-meta {{ margin-top: 2px; font: 400 10.5px/1.2 var(--mono); color: var(--muted); display: flex; justify-content: space-between; }}

  .detail-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }}
  .detail-title {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .id-badge {{ font: 700 12.5px/1 var(--mono); background: var(--navy); color: #fff; padding: 4px 8px; border-radius: 4px; }}
  .cat-badge {{ font: 500 11.5px/1 var(--mono); background: var(--sub); color: var(--text-sub); padding: 4px 7px; border-radius: 4px; }}
  .copy-btn {{
    font: 500 11px/1 var(--mono); border: 1px solid var(--border); background: var(--bg);
    color: var(--text-sub); padding: 4px 8px; border-radius: 4px; cursor: pointer;
  }}
  .copy-btn:hover {{ border-color: var(--navy); color: var(--navy); }}
  .prompt-box {{
    padding: 10px 12px; background: var(--sub); border-radius: 5px;
    font-size: 13px; color: var(--text); margin-bottom: 10px; white-space: pre-wrap; word-break: break-word;
  }}
  .io-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-bottom: 12px; }}
  .io-box {{ border: 1px solid var(--border); background: var(--bg); border-radius: 5px; padding: 7px 9px; font-size: 12px; }}
  .io-lbl {{ font: 600 10.5px/1.2 var(--mono); color: var(--muted); text-transform: uppercase; margin-bottom: 3px; display: flex; justify-content: space-between; align-items: center; }}
  .io-val {{ font-family: var(--mono); font-size: 12px; color: var(--text); word-break: break-word; }}
  .pass-tag {{ font: 700 10px/1 var(--mono); padding: 2px 5px; border-radius: 3px; }}
  .pass-tag.ok {{ background: var(--teal-bg); color: var(--teal); }}
  .pass-tag.fail {{ background: var(--red-bg); color: var(--red); }}

  .stream-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 11.5px; color: var(--muted); }}
  .stream {{
    display: flex; flex-wrap: wrap; gap: 5px 4px; padding: 11px;
    border: 1px solid var(--border); border-radius: 5px; background: var(--bg);
    min-height: 76px; max-height: 290px; overflow-y: auto; line-height: 1.6;
  }}
  .tok {{
    display: inline-flex; flex-direction: column; align-items: center;
    padding: 3px 6px; border-radius: 4px; border: 1px solid var(--border);
    background: #fff; cursor: pointer; font: 500 13px/1.25 var(--mono);
    transition: transform .06s ease, border-color .1s ease;
  }}
  .tok:hover {{ border-color: var(--navy); transform: translateY(-1px); }}
  .tok.selected {{ outline: 2px solid var(--navy); outline-offset: 1px; }}
  .tok.low {{ background: #eef4f1; border-color: #c7ddd3; }}
  .tok.mid {{ background: var(--amber-bg); border-color: #e6c684; }}
  .tok.high {{ background: var(--red-bg); border-color: #e0a6a6; color: var(--red); font-weight: 700; }}
  .tok small {{ font-size: 9.5px; color: var(--muted); font-weight: 400; margin-top: 1px; }}
  .tok.high small {{ color: var(--red); }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 11.5px; color: var(--muted); margin-top: 9px; align-items: center; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; border: 1px solid rgba(0,0,0,.1); }}
  .kbd {{ font: 500 10.5px/1 var(--mono); border: 1px solid var(--border); background: var(--bg); padding: 2px 5px; border-radius: 3px; }}

  .inspector {{ position: sticky; top: 14px; }}
  .inspector h3 {{ margin: 0 0 10px; font-size: 14px; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .flip-badge {{ font: 700 11px/1.2 var(--mono); padding: 3px 7px; border-radius: 3px; background: var(--red-bg); color: var(--red); }}
  .ok-badge {{ font: 700 11px/1.2 var(--mono); padding: 3px 7px; border-radius: 3px; background: var(--teal-bg); color: var(--teal); }}
  .stat-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; margin-bottom: 13px; }}
  .stat {{ background: var(--bg); border: 1px solid var(--border); border-radius: 5px; padding: 7px 8px; }}
  .stat .v {{ font: 700 13.5px/1.2 var(--mono); }}
  .stat .l {{ font-size: 10.5px; color: var(--muted); }}
  .dist-head {{ font: 600 11px/1.4 var(--mono); color: var(--navy); margin: 11px 0 5px; text-transform: uppercase; letter-spacing: .04em; }}
  .bar-row {{ display: grid; grid-template-columns: 88px minmax(0, 1fr) 46px; gap: 7px; align-items: center; margin: 4px 0; font: 500 11.5px/1.25 var(--mono); }}
  .bar-row .t {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .ws {{ color: var(--muted); }}
  .btrack {{ height: 9px; background: var(--sub); border-radius: 2px; overflow: hidden; }}
  .bfill {{ height: 100%; background: var(--navy); }}
  .bfill.cand {{ background: var(--amber); }}
  .bfill.flip {{ background: var(--red); }}
  .tok-note {{ font-size: 12px; color: var(--muted); margin: 13px 0 0; line-height: 1.5; }}
  .empty {{ padding: 24px 12px; text-align: center; color: var(--muted); font-size: 12.5px; }}
  .footer-note {{ margin-top: 24px; font-size: 12px; color: var(--muted); border-top: 1px solid var(--border); padding-top: 12px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}

  @media (max-width: 1080px) {{
    .workbench {{ grid-template-columns: 240px minmax(0, 1fr); }}
    .inspector {{ grid-column: 1 / -1; position: static; }}
  }}
  @media (max-width: 760px) {{
    .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .workbench {{ grid-template-columns: 1fr; }}
    .io-grid {{ grid-template-columns: 1fr; }}
    .prompt-list {{ max-height: 220px; }}
    .cat-row {{ grid-template-columns: 88px minmax(0, 1fr) 68px 70px; font-size: 11.5px; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <div class="kicker">facet · quantization collapse x-ray</div>
      <h1>{html.escape(page_title)}</h1>
      <p class="sub" id="subtitle"></p>
    </div>
    <a class="back-link" href="https://github.com/jsm0976/facet" target="_blank" rel="noopener">github.com/jsm0976/facet</a>
  </div>
  {synthetic_banner}

  <div class="kpis" id="kpis"></div>

  <div class="cat-panel">
    <div class="cat-head">
      <h2>Collapse by Korean Diagnostic Axis (mean KL divergence)</h2>
      <span class="cat-hint">Click any axis bar to filter prompts</span>
    </div>
    <div id="cats"></div>
  </div>

  <div class="workbench">
    <aside class="card browser-card" aria-label="Prompt browser">
      <div class="controls">
        <input id="search" class="search-input" type="search" placeholder="Search ID, prompt, expected..." aria-label="Search prompts">
        <div class="ctrl-row">
          <select id="sort" class="sort-select" aria-label="Sort prompts">
            <option value="max_kl">Sort: Highest Max KL</option>
            <option value="flips">Sort: Most Flips</option>
            <option value="mean_kl">Sort: Highest Mean KL</option>
            <option value="id">Sort: ID Order</option>
          </select>
        </div>
        <div class="ctrl-row">
          <label><input id="flips-only" type="checkbox"> Flips only</label>
          <span id="shown-count" class="mono" style="color:var(--muted)"></span>
        </div>
        <div class="chips" id="chips"></div>
      </div>
      <div class="prompt-list" id="prompt-list"></div>
    </aside>

    <section class="card" aria-label="Token stream viewer">
      <div class="detail-head">
        <div class="detail-title" id="detail-title"></div>
        <button type="button" class="copy-btn" id="copy-link">Copy link</button>
      </div>
      <div class="prompt-box" id="prompt-box"></div>
      <div class="io-grid" id="io-grid"></div>
      <div class="stream-head">
        <span>Aligned baseline token stream (<code>{html.escape(labels['base'])}</code>)</span>
        <span><span class="kbd">↑</span>/<span class="kbd">↓</span> prompt · <span class="kbd">←</span>/<span class="kbd">→</span> token</span>
      </div>
      <div class="stream" id="stream"></div>
      <div class="legend">
        <span><i class="dot" style="background:#eef4f1"></i>Stable (&lt;0.10)</span>
        <span><i class="dot" style="background:#fef3dc"></i>Shift (0.10–0.25)</span>
        <span><i class="dot" style="background:#fceaea"></i>Collapse / Flip (≥0.25)</span>
        <span style="margin-left:auto"><code class="ws">␣</code> space · <code class="ws">↵</code> newline</span>
      </div>
    </section>

    <aside class="card inspector" id="inspector" aria-label="Token probability inspector">
      <h3>Select a token</h3>
      <p style="color:var(--muted);font-size:13px;">Click a token to compare top-5 probability distributions.</p>
    </aside>
  </div>

  <p class="footer-note">
    <span>Generated by <code>facet</code> (pure Python stdlib, zero runtime dependencies) · Teacher-forced aligned KL/JS divergence.</span>
    <span><code>␣</code> denotes leading space · <code>↵</code> denotes newline.</span>
  </p>
</div>

<script>
const DATA = {payload_json};
const s = DATA.summary;
const lb = DATA.labels;
const KL_TH = DATA.kl_threshold ?? 0.25;

document.getElementById("subtitle").textContent =
  `Model: ${{lb.model}} · Comparing ${{lb.base}} (baseline) vs ${{lb.cand}} (quantized) · ${{s.shared_prompts}} prompts / ${{s.total_tokens}} aligned tokens`;

// Research-grade comparable KPIs (avoids mixing teacher-forced prefill tok/s with autoregressive greedy tok/s).
const kpis = [
  [s.mean_kl.toFixed(3), "Mean KL (nats)", ""],
  [(s.p95_kl ?? 0).toFixed(3), "p95 KL (nats)", ""],
  [(s.max_kl ?? 0).toFixed(2), "Max KL Spike (nats)", (s.max_kl ?? 0) >= 5 ? "hi" : ""],
  [(s.top1_flip_rate * 100).toFixed(1) + "%", `Top-1 Flip (${{s.top1_flips}}/${{s.total_tokens}})`, ""],
  [s.vram_saved_pct !== null ? "-" + s.vram_saved_pct.toFixed(1) + "%" : "—", `Peak VRAM (${{Math.round(s.base_vram_mb)}} → ${{Math.round(s.cand_vram_mb)}} MB)`, ""]
];
document.getElementById("kpis").innerHTML = kpis.map(
  ([v, l, c]) => `<div><div class="kpi-val ${{c}}">${{v}}</div><div class="kpi-lbl">${{l}}</div></div>`
).join("");

function esc(str) {{
  return String(str).replace(/[&<>"']/g, m => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[m]));
}}

// Make leading spaces, newlines, and tabs visually explicit so 'API' vs ' API' never look identical.
function fmtTok(raw) {{
  if (raw === "") return '<span class="ws">∅</span>';
  let out = esc(raw);
  out = out.replace(/\\n/g, '<span class="ws">↵</span>');
  out = out.replace(/\\t/g, '<span class="ws">⇥</span>');
  out = out.replace(/ /g, '<span class="ws">␣</span>');
  return out;
}}

let filterCat = "all";
let query = "";
let sortBy = "max_kl";
let flipsOnly = false;
let filtered = [];
let activeId = null;
let activeTok = 0;

function renderCats() {{
  const maxCatKl = Math.max(0.01, ...DATA.by_category.map(c => c.mean_kl));
  document.getElementById("cats").innerHTML = DATA.by_category.map(c => {{
    const pct = Math.max(3, (c.mean_kl / maxCatKl) * 100);
    const cls = c.mean_kl >= 0.25 ? "hi" : (c.mean_kl >= 0.10 ? "md" : "");
    const active = filterCat === c.category ? "active" : "";
    return `<div class="cat-row ${{active}}" data-cat="${{esc(c.category)}}" role="button" tabindex="0">
      <span class="mono">${{esc(c.category)}}</span>
      <div class="track"><div class="fill ${{cls}}" style="width:${{pct.toFixed(1)}}%"></div></div>
      <span class="mono" style="text-align:right">KL ${{c.mean_kl.toFixed(3)}}</span>
      <span class="mono" style="text-align:right;color:var(--muted)">${{(c.flip_rate*100).toFixed(1)}}% flip</span>
    </div>`;
  }}).join("");
  document.querySelectorAll(".cat-row").forEach(el => {{
    const toggle = () => {{
      const c = el.dataset.cat;
      filterCat = filterCat === c ? "all" : c;
      applyFilters(true);
    }};
    el.addEventListener("click", toggle);
    el.addEventListener("keydown", e => {{ if (e.key === "Enter" || e.key === " ") {{ e.preventDefault(); toggle(); }} }});
  }});
}}

function renderChips() {{
  const cats = ["all", ...DATA.by_category.map(c => c.category).sort()];
  document.getElementById("chips").innerHTML = cats.map(c => {{
    const lbl = c === "all" ? "all" : c;
    return `<button type="button" class="chip ${{filterCat===c?'active':''}}" data-chip="${{esc(c)}}">${{esc(lbl)}}</button>`;
  }}).join("");
  document.querySelectorAll(".chip").forEach(btn => {{
    btn.addEventListener("click", () => {{
      filterCat = btn.dataset.chip;
      applyFilters(true);
    }});
  }});
}}

function pickWorstTok(prompt) {{
  const toks = prompt?.tokens || [];
  let best = 0;
  for (let i = 1; i < toks.length; i++) {{
    if (toks[i].kl > toks[best].kl) best = i;
  }}
  return best;
}}

function activePrompt() {{
  return DATA.prompts.find(p => p.id === activeId) || filtered[0] || DATA.prompts[0];
}}

function renderList() {{
  const listEl = document.getElementById("prompt-list");
  document.getElementById("shown-count").textContent = `${{filtered.length}}/${{DATA.prompts.length}}`;
  if (!filtered.length) {{
    listEl.innerHTML = `<div class="empty">No matching prompts.<br>Clear search or filters.</div>`;
    return;
  }}
  listEl.innerHTML = filtered.map(p => {{
    const sev = p.max_kl >= 2.0 ? "sev-hi" : (p.max_kl >= KL_TH ? "sev-md" : "sev-lo");
    const klCls = p.max_kl >= 2.0 ? "hi" : (p.max_kl >= KL_TH ? "md" : "");
    const active = p.id === activeId ? "active" : "";
    const exp = p.expected ? `Exp: ${{p.expected}}` : p.prompt.slice(0, 36);
    return `<button type="button" class="p-item ${{sev}} ${{active}}" data-id="${{esc(p.id)}}">
      <div class="p-item-top">
        <span>${{esc(p.id)}} <span class="p-item-cat">· ${{esc(p.category)}}</span></span>
        <span class="p-kl ${{klCls}}">KL ${{p.max_kl.toFixed(2)}}</span>
      </div>
      <div class="p-item-exp">${{esc(exp)}}</div>
      <div class="p-item-meta">
        <span>${{p.flip_count}}/${{p.token_count}} flip</span>
        <span>mean ${{p.mean_kl.toFixed(3)}}</span>
      </div>
    </button>`;
  }}).join("");

  listEl.querySelectorAll(".p-item").forEach(btn => {{
    btn.addEventListener("click", () => selectPrompt(btn.dataset.id, true));
  }});
}}

function selectPrompt(id, updateHash = false) {{
  activeId = id;
  const p = activePrompt();
  if (!p) return;
  activeTok = pickWorstTok(p);
  if (updateHash && history.replaceState) {{
    history.replaceState(null, "", "#" + encodeURIComponent(id));
  }}
  renderList();
  renderPrompt();
  renderInspector();
  const activeBtn = document.querySelector(`.p-item.active`);
  if (activeBtn) activeBtn.scrollIntoView({{ block: "nearest" }});
}}

function renderBars(rows, cls) {{
  return rows.map(r => {{
    const w = Math.max(1, Math.min(100, r.prob * 100));
    return `<div class="bar-row">
      <span class="t" title="${{esc(r.token)}}">${{fmtTok(r.token)}}</span>
      <div class="btrack"><div class="bfill ${{cls}}" style="width:${{w.toFixed(1)}}%"></div></div>
      <span style="text-align:right">${{(r.prob * 100).toFixed(1)}}%</span>
    </div>`;
  }}).join("");
}}

function renderInspector() {{
  const p = activePrompt();
  const t = p?.tokens?.[activeTok];
  if (!t) return;
  const badge = t.top1_flip
    ? `<span class="flip-badge">FLIP: ${{fmtTok(t.base_top1)}} → ${{fmtTok(t.cand_top1)}}</span>`
    : `<span class="ok-badge">MATCH</span>`;
  document.getElementById("inspector").innerHTML = `
    <h3><span>Token #${{t.pos}}</span>${{badge}}</h3>
    <div class="stat-grid">
      <div class="stat"><div class="v">${{t.kl.toFixed(3)}}</div><div class="l">KL (nats)</div></div>
      <div class="stat"><div class="v">${{t.js.toFixed(3)}}</div><div class="l">JS (nats)</div></div>
      <div class="stat"><div class="v">${{(t.entropy_delta >= 0 ? "+" : "") + t.entropy_delta.toFixed(3)}}</div><div class="l">Δ Entropy</div></div>
    </div>
    <div class="dist-head">${{esc(lb.base)}} Top-5 Distribution</div>
    ${{renderBars(t.base_top_k, "")}}
    <div class="dist-head">${{esc(lb.cand)}} Top-5 Distribution</div>
    ${{renderBars(t.cand_top_k, t.top1_flip ? "flip" : "cand")}}
    <p class="tok-note">
      Baseline top-1 <code>${{fmtTok(t.base_top1)}}</code> probability shifted from
      <strong>${{(t.base_top1_prob*100).toFixed(1)}}%</strong> →
      <strong>${{(t.cand_prob_of_base_top1*100).toFixed(1)}}%</strong>
      ${{t.cand_rank_of_base_top1 ? `(rank #${{t.cand_rank_of_base_top1}})` : "(dropped outside top-k)"}}.
    </p>
  `;
}}

function passTag(val) {{
  if (val === true) return `<span class="pass-tag ok">PASS</span>`;
  if (val === false) return `<span class="pass-tag fail">FAIL</span>`;
  return "";
}}

function renderPrompt() {{
  const p = activePrompt();
  if (!p) return;
  document.getElementById("detail-title").innerHTML =
    `<span class="id-badge">${{esc(p.id)}}</span>` +
    `<span class="cat-badge">${{esc(p.category)}}</span>` +
    `<span class="mono" style="font-size:12px;color:var(--muted)">max KL ${{p.max_kl.toFixed(2)}} · ${{p.flip_count}}/${{p.token_count}} flip</span>`;
  document.getElementById("prompt-box").textContent = p.prompt;
  document.getElementById("io-grid").innerHTML = `
    <div class="io-box">
      <div class="io-lbl"><span>Expected</span></div>
      <div class="io-val">${{p.expected ? esc(p.expected) : "—"}}</div>
    </div>
    <div class="io-box">
      <div class="io-lbl"><span>${{esc(lb.base)}} output</span>${{passTag(p.base_passed)}}</div>
      <div class="io-val">${{p.base_output ? esc(p.base_output) : "—"}}</div>
    </div>
  `;
  document.getElementById("stream").innerHTML = p.tokens.map((t, i) => {{
    const cls = (t.top1_flip || t.kl >= KL_TH) ? "high" : (t.kl >= 0.10 ? "mid" : "low");
    const sel = i === activeTok ? "selected" : "";
    const tag = t.top1_flip ? "FLIP" : t.kl.toFixed(2);
    return `<button type="button" class="tok ${{cls}} ${{sel}}" data-i="${{i}}">
      <span>${{fmtTok(t.base_token)}}</span><small>${{tag}}</small>
    </button>`;
  }}).join("");
  document.querySelectorAll(".tok").forEach(btn => {{
    btn.addEventListener("click", () => {{
      activeTok = Number(btn.dataset.i);
      renderPrompt();
      renderInspector();
    }});
  }});
}}

function applyFilters(keepActiveIfPossible = false) {{
  const q = query.trim().toLowerCase();
  filtered = DATA.prompts.filter(p => {{
    if (filterCat !== "all" && p.category !== filterCat) return false;
    if (flipsOnly && p.flip_count === 0) return false;
    if (q) {{
      const hay = `${{p.id}} ${{p.category}} ${{p.prompt}} ${{p.expected}} ${{p.base_output}}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  if (sortBy === "max_kl") filtered.sort((a, b) => b.max_kl - a.max_kl || b.flip_count - a.flip_count);
  else if (sortBy === "flips") filtered.sort((a, b) => b.flip_count - a.flip_count || b.max_kl - a.max_kl);
  else if (sortBy === "mean_kl") filtered.sort((a, b) => b.mean_kl - a.mean_kl);
  else filtered.sort((a, b) => a.id.localeCompare(b.id));

  if (!keepActiveIfPossible || !filtered.some(p => p.id === activeId)) {{
    activeId = filtered[0]?.id || null;
    activeTok = activeId ? pickWorstTok(activePrompt()) : 0;
  }}

  renderCats();
  renderChips();
  renderList();
  if (filtered.length) {{
    renderPrompt();
    renderInspector();
  }}
}}

document.getElementById("search").addEventListener("input", e => {{
  query = e.target.value;
  applyFilters(true);
}});
document.getElementById("sort").addEventListener("change", e => {{
  sortBy = e.target.value;
  applyFilters(true);
}});
document.getElementById("flips-only").addEventListener("change", e => {{
  flipsOnly = e.target.checked;
  applyFilters(true);
}});
document.getElementById("copy-link").addEventListener("click", async () => {{
  const btn = document.getElementById("copy-link");
  const url = `${{location.origin}}${{location.pathname}}#${{encodeURIComponent(activeId || "")}}`;
  try {{
    await navigator.clipboard.writeText(url);
    btn.textContent = "Copied!";
  }} catch {{
    btn.textContent = activeId || "Copy link";
  }}
  setTimeout(() => btn.textContent = "Copy link", 1400);
}});

document.addEventListener("keydown", e => {{
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (!filtered.length) return;
  const idx = filtered.findIndex(p => p.id === activeId);
  if (e.key === "ArrowDown" || e.key === "j") {{
    e.preventDefault();
    const next = filtered[Math.min(filtered.length - 1, idx + 1)];
    if (next) selectPrompt(next.id, true);
  }} else if (e.key === "ArrowUp" || e.key === "k") {{
    e.preventDefault();
    const prev = filtered[Math.max(0, idx - 1)];
    if (prev) selectPrompt(prev.id, true);
  }} else if (e.key === "ArrowRight") {{
    const p = activePrompt();
    if (p && activeTok < p.tokens.length - 1) {{
      e.preventDefault();
      activeTok++;
      renderPrompt();
      renderInspector();
    }}
  }} else if (e.key === "ArrowLeft") {{
    if (activeTok > 0) {{
      e.preventDefault();
      activeTok--;
      renderPrompt();
      renderInspector();
    }}
  }}
}});

// Initial load: honor URL hash (#CI11) if present, else open highest Max KL spike!
const hashId = decodeURIComponent((location.hash || "").replace(/^#/, ""));
if (hashId && DATA.prompts.some(p => p.id === hashId)) {{
  activeId = hashId;
  applyFilters(true);
}} else {{
  applyFilters(false);
}}
</script>
</body>
</html>
"""
