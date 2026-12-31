"""Zero-install client-side Browser Playground generator for facet (v2.0.0).

Pure Python standard library — emits a single 100% self-contained HTML/JS app
that performs aligned KL/JS divergence, bootstrap 95% CI, flip taxonomy,
`<think>` reasoning analysis, automated P0/P1/P2 diagnosis, live CI Gate
simulation, 3-column token-probability X-ray, and Logit-Lens SVG plotting
entirely in the browser with zero server and zero data upload.
"""

from __future__ import annotations

import html
import json
from typing import Any, Mapping, Sequence

from facet.schemas import PromptTrace, load_traces
from facet.suites import resolve_suite_path


def _serialize_traces(traces: Sequence[PromptTrace]) -> list[dict[str, Any]]:
    return [t.to_dict() if hasattr(t, "to_dict") else dict(t) for t in traces]


def render_playground_html(
    *,
    demo_base_traces: Sequence[PromptTrace] | None = None,
    demo_cand_traces: Sequence[PromptTrace] | None = None,
    demo_lens_report: Mapping[str, Any] | None = None,
    presets: Sequence[Mapping[str, Any]] | None = None,
    title: str = "facet Playground — Zero-Install LLM Quantization X-Ray",
) -> str:
    """Render a standalone zero-server client-side interactive HTML playground."""
    preset_list: list[dict[str, Any]] = []
    if presets:
        for pr in presets:
            b_raw = pr.get("base") or []
            c_raw = pr.get("cand") or []
            lens_raw = pr.get("lens")
            preset_list.append(
                {
                    "name": str(pr.get("name", "Preset")),
                    "description": str(pr.get("description", "")),
                    "base": _serialize_traces(b_raw),
                    "cand": _serialize_traces(c_raw),
                    "lens": dict(lens_raw) if lens_raw is not None else None,
                }
            )
    else:
        if demo_base_traces is None:
            demo_base_traces = load_traces(resolve_suite_path("sample_fp16"))
        if demo_cand_traces is None:
            demo_cand_traces = load_traces(resolve_suite_path("sample_int4"))
        preset_list.append(
            {
                "name": "Built-in Demo",
                "description": "",
                "base": _serialize_traces(demo_base_traces),
                "cand": _serialize_traces(demo_cand_traces),
                "lens": dict(demo_lens_report) if demo_lens_report is not None else None,
            }
        )

    payload = {
        "presets": preset_list,
    }
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    esc_title = html.escape(title)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{esc_title}</title>
<style>
:root {{
  --bg: #f4f6fa; --surface: #ffffff; --border: #dbe2ec; --text: #151e2b; --muted: #5b6778;
  --accent: #1d4ed8; --accent-soft: #eff6ff; --ok: #0f766e; --ok-soft: #ccfbf1;
  --warn: #b45309; --warn-soft: #fef3c7; --bad: #b91c1c; --bad-soft: #fee2e2;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}
header {{ background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 100%); color: #fff; padding: 18px 24px; }}
header h1 {{ margin: 0 0 4px; font-size: 21px; letter-spacing: -.01em; }}
.header-row {{ max-width: 1320px; margin: 0 auto; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }}
.sub {{ font-size: 13px; color: #cbd5e1; }}
.privacy-pill {{ background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.26); border-radius: 99px; padding: 5px 12px; font-size: 12px; font-weight: 600; }}
.wrap {{ max-width: 1320px; margin: 0 auto; padding: 18px 24px 56px; }}
.drop-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; margin-bottom: 14px; }}
.drop {{ background: var(--surface); border: 2px dashed #cbd5e1; border-radius: 10px; padding: 14px 16px; transition: .15s; cursor: pointer; }}
.drop:hover, .drop.drag {{ border-color: var(--accent); background: var(--accent-soft); }}
.drop strong {{ display: block; font-size: 13px; margin-bottom: 2px; }}
.drop small {{ color: var(--muted); font-size: 12px; }}
.toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 16px; }}
.btn {{ border: 1px solid var(--border); background: var(--surface); color: var(--text); border-radius: 8px; padding: 8px 13px; font-size: 13px; font-weight: 600; cursor: pointer; font-family: inherit; }}
.btn:hover {{ border-color: var(--accent); }}
.btn.primary {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
.tabs {{ display: flex; flex-wrap: wrap; gap: 6px; border-bottom: 1px solid var(--border); margin-bottom: 16px; }}
.tab {{ border: none; background: transparent; padding: 10px 14px; font-size: 13.5px; font-weight: 600; color: var(--muted); border-bottom: 2px solid transparent; cursor: pointer; }}
.tab.active {{ color: var(--accent); border-bottom-color: var(--accent); }}
.panel {{ display: none; }}
.panel.active {{ display: block; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 16px; }}
.card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }}
.kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin-bottom: 3px; }}
.kpi-val {{ font-size: 22px; font-weight: 700; }}
.kpi-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 700; }}
.badge.ok {{ background: var(--ok-soft); color: var(--ok); }}
.badge.warn {{ background: var(--warn-soft); color: var(--warn); }}
.badge.bad {{ background: var(--bad-soft); color: var(--bad); }}
.badge.info {{ background: var(--accent-soft); color: var(--accent); }}
.grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; }}
.xray-grid {{ display: grid; grid-template-columns: 270px 1fr 330px; gap: 12px; }}
@media (max-width: 1080px) {{ .xray-grid {{ grid-template-columns: 1fr; }} }}
.p-item {{ width: 100%; text-align: left; border: 1px solid var(--border); background: var(--surface); border-radius: 8px; padding: 8px 10px; margin-bottom: 6px; cursor: pointer; font-family: inherit; }}
.p-item.active {{ border-color: var(--accent); background: var(--accent-soft); }}
.tok-strip {{ display: flex; flex-wrap: wrap; gap: 4px; }}
.tok {{ font-family: var(--mono); font-size: 12.5px; padding: 3px 6px; border-radius: 5px; border: 1px solid transparent; cursor: pointer; white-space: pre; }}
.tok.sel {{ border-color: #0f172a; box-shadow: 0 0 0 1px #0f172a; }}
.tok.flip {{ text-decoration: underline wavy #b91c1c; }}
.bar-row {{ margin-bottom: 6px; }}
.bar-head {{ display: flex; justify-content: space-between; font-size: 12px; font-family: var(--mono); }}
.bar-bg {{ height: 9px; background: #e2e8f0; border-radius: 99px; overflow: hidden; }}
.bar-fill {{ height: 100%; background: var(--accent); border-radius: 99px; }}
.bar-fill.cand {{ background: #dc2626; }}
.bar-fill.tax {{ background: #334155; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
th, td {{ border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
.mono {{ font-family: var(--mono); }}
pre {{ background: #0f172a; color: #e2e8f0; padding: 12px 14px; border-radius: 8px; overflow-x: auto; font-size: 12px; font-family: var(--mono); }}
.slider-row {{ display: grid; grid-template-columns: 180px 1fr 78px; gap: 10px; align-items: center; margin-bottom: 10px; font-size: 13px; }}
svg {{ width: 100%; height: auto; display: block; }}
</style>
</head>
<body>
<header>
  <div class="header-row">
    <div>
      <h1>{esc_title}</h1>
      <div class="sub">Zero-install client-side quantization divergence, CoT &lt;think&gt; split, CI gate simulator &amp; Logit-Lens viewer</div>
    </div>
    <div class="privacy-pill">100% Local · Zero Data Uploaded</div>
  </div>
</header>

<div class="wrap">
  <div class="drop-grid">
    <label class="drop" id="drop-base">
      <strong>1. Baseline Trace (`.jsonl`)</strong>
      <small id="lbl-base">Drop FP16/BF16 JSONL or click to browse</small>
      <input type="file" accept=".jsonl,.json" hidden onchange="loadFile('base', this.files[0])" />
    </label>
    <label class="drop" id="drop-cand">
      <strong>2. Candidate Trace (`.jsonl`)</strong>
      <small id="lbl-cand">Drop INT8/NF4/GGUF/KV JSONL or click to browse</small>
      <input type="file" accept=".jsonl,.json" hidden onchange="loadFile('cand', this.files[0])" />
    </label>
    <label class="drop" id="drop-lens">
      <strong>3. Optional Logit-Lens (`.json`)</strong>
      <small id="lbl-lens">Drop `facet lens --json-out` file or click to browse</small>
      <input type="file" accept=".json" hidden onchange="loadFile('lens', this.files[0])" />
    </label>
  </div>

  <div class="toolbar">
    <select id="preset-select" class="btn" aria-label="Built-in preset" onchange="loadPreset(Number(this.value))" style="max-width:440px"></select>
    <button class="btn primary" onclick="loadBuiltinDemo()">Load Selected Preset</button>
    <button class="btn" onclick="runAll()">Recompute</button>
    <span class="sub" id="status-msg" style="color:var(--muted)">Ready.</span>
  </div>

  <div class="tabs">
    <button class="tab active" data-tab="overview" onclick="switchTab('overview')">Overview &amp; Diagnosis</button>
    <button class="tab" data-tab="xray" onclick="switchTab('xray')">3-Column Token X-Ray</button>
    <button class="tab" data-tab="reasoning" onclick="switchTab('reasoning')">&lt;think&gt; Reasoning Split</button>
    <button class="tab" data-tab="gate" onclick="switchTab('gate')">CI Gate Simulator</button>
    <button class="tab" data-tab="lens" onclick="switchTab('lens')">Logit-Lens Layers</button>
  </div>

  <div class="panel active" id="panel-overview">
    <div class="kpis" id="kpi-row"></div>
    <div class="grid-2">
      <div class="card">
        <h3 style="margin:0 0 8px;font-size:15px">Automated Diagnosis &amp; Fixes</h3>
        <div id="diag-box"></div>
      </div>
      <div class="card">
        <h3 style="margin:0 0 8px;font-size:15px">Flip Taxonomy</h3>
        <div id="tax-box"></div>
      </div>
    </div>
    <div class="card" style="overflow-x:auto">
      <h3 style="margin:0 0 8px;font-size:15px">Breakdown by Category</h3>
      <table>
        <thead><tr><th>Category</th><th>n</th><th>Mean KL</th><th>Max KL</th><th>Top-1 Flip</th><th>Base Acc</th><th>Cand Acc</th></tr></thead>
        <tbody id="cat-tbody"></tbody>
      </table>
    </div>
  </div>

  <div class="panel" id="panel-xray">
    <div class="xray-grid">
      <div class="card" style="max-height:560px;overflow-y:auto">
        <h3 style="margin:0 0 8px;font-size:14px">Prompts (sorted by Mean KL)</h3>
        <div id="prompt-list"></div>
      </div>
      <div class="card">
        <div id="xray-meta" style="margin-bottom:8px;font-size:13px;color:var(--muted)"></div>
        <div class="tok-strip" id="tok-strip"></div>
      </div>
      <div class="card">
        <h3 style="margin:0 0 8px;font-size:14px">Token Probability Diff</h3>
        <div id="tok-detail"></div>
      </div>
    </div>
  </div>

  <div class="panel" id="panel-reasoning">
    <div class="card" id="reas-box"></div>
  </div>

  <div class="panel" id="panel-gate">
    <div class="grid-2">
      <div class="card">
        <h3 style="margin:0 0 10px;font-size:15px">Interactive Thresholds</h3>
        <div class="slider-row">
          <label>max_mean_kl (nats)</label>
          <input type="range" id="g-mean" min="0.01" max="5.0" step="0.01" value="0.15" oninput="evaluateGate()" />
          <span class="mono" id="g-mean-v">0.15</span>
        </div>
        <div class="slider-row">
          <label>max_p95_kl (nats)</label>
          <input type="range" id="g-p95" min="0.05" max="16.2" step="0.05" value="0.80" oninput="evaluateGate()" />
          <span class="mono" id="g-p95-v">0.80</span>
        </div>
        <div class="slider-row">
          <label>max_flip_rate (%)</label>
          <input type="range" id="g-flip" min="0.5" max="50.0" step="0.5" value="5.0" oninput="evaluateGate()" />
          <span class="mono" id="g-flip-v">5.0%</span>
        </div>
        <div id="gate-result" style="margin-top:12px"></div>
      </div>
      <div class="card">
        <h3 style="margin:0 0 8px;font-size:15px">Copyable CLI &amp; GitHub Action (`@v2`)</h3>
        <pre id="gate-snippet"></pre>
      </div>
    </div>
  </div>

  <div class="panel" id="panel-lens">
    <div class="card" id="lens-box"></div>
  </div>
</div>

<script>
const BUILTIN = {safe_json};
const OTHER_KEY = "<__other__>";
let STATE = {{ base: null, cand: null, lens: null, comp: null, selPrompt: 0, selTok: 0 }};

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}}[c]));
const fmtTok = s => String(s ?? "").replace(/\\n/g, "↵").replace(/\\t/g, "→");

function mulberry32(seed) {{
  let a = seed >>> 0;
  return () => {{
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }};
}}

function normalizeDist(raw) {{
  let total = 0;
  const out = {{}};
  for (const [k, v] of Object.entries(raw)) {{
    const x = Math.max(0, Number(v) || 0);
    out[k] = x; total += x;
  }}
  if (total <= 0) return {{}};
  for (const k of Object.keys(out)) out[k] /= total;
  return out;
}}

function toDist(step) {{
  const raw = {{}};
  if (Array.isArray(step.top_k) && step.top_k.length) {{
    for (const e of step.top_k) raw[String(e.token)] = Math.max(0, Number(e.prob) || 0);
  }} else {{
    raw[String(step.token)] = Math.max(0, Math.min(1, Number(step.prob) || 0));
  }}
  let mass = 0;
  for (const v of Object.values(raw)) mass += v;
  if (mass < 1 - 1e-9) raw[OTHER_KEY] = 1 - mass;
  return normalizeDist(raw);
}}

function alignDistributions(pRaw, qRaw, floor = 1e-7) {{
  const keys = new Set([...Object.keys(pRaw), ...Object.keys(qRaw)]);
  if (!keys.size) return [{{}}, {{}}];
  const p = {{}}, q = {{}};
  for (const k of keys) {{
    p[k] = Math.max(floor, Number(pRaw[k]) || 0);
    q[k] = Math.max(floor, Number(qRaw[k]) || 0);
  }}
  return [normalizeDist(p), normalizeDist(q)];
}}

function klDivergence(pRaw, qRaw, floor = 1e-7) {{
  const [p, q] = alignDistributions(pRaw, qRaw, floor);
  let s = 0;
  for (const [k, pv] of Object.entries(p)) if (pv > 0) s += pv * Math.log(pv / q[k]);
  return Math.max(0, s);
}}

function jsDivergence(pRaw, qRaw, floor = 1e-7) {{
  const [p, q] = alignDistributions(pRaw, qRaw, floor);
  let s1 = 0, s2 = 0;
  for (const k of Object.keys(p)) {{
    const m = 0.5 * (p[k] + q[k]);
    if (p[k] > 0) s1 += p[k] * Math.log(p[k] / m);
    if (q[k] > 0) s2 += q[k] * Math.log(q[k] / m);
  }}
  return 0.5 * (s1 + s2);
}}

function entropy(dist) {{
  const p = normalizeDist(dist);
  let h = 0;
  for (const v of Object.values(p)) if (v > 0) h -= v * Math.log(v);
  return h;
}}

function percentile(arr, q) {{
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.floor(s.length * q)))];
}}

function bootstrapCi(values, nResamples = 1000, alpha = 0.05, seed = 42) {{
  if (!values.length) return {{ mean: 0, ci_low: 0, ci_high: 0 }};
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  if (values.length === 1) return {{ mean, ci_low: mean, ci_high: mean }};
  const rng = mulberry32(seed);
  const means = [];
  for (let r = 0; r < nResamples; r++) {{
    let acc = 0;
    for (let i = 0; i < values.length; i++) acc += values[Math.floor(rng() * values.length)];
    means.push(acc / values.length);
  }}
  means.sort((a, b) => a - b);
  return {{
    mean,
    ci_low: means[Math.floor((alpha / 2) * (means.length - 1))],
    ci_high: means[Math.floor((1 - alpha / 2) * (means.length - 1))],
  }};
}}

function classifyFlip(baseTok, candTok, expected = "", category = "") {{
  const b = String(baseTok || ""), c = String(candTok || "");
  if (b.includes("§") || (String(expected).includes("§") && ["§","제","조","항"].includes(b.trim()))) return "section_symbol";
  if (["<|im_end|>","<|endofturn|>","</s>","<|eot_id|>"].some(sp => b.includes(sp))) return "eos_stop";
  if ([",",".","%",":"].includes(b) && ["arithmetic","json"].includes(category)) return "numeric_punctuation";
  if (b.includes("\\ufffd") || c.includes("\\ufffd")) return "byte_fallback_garble";
  if (b.trim() === c.trim() && b !== c) return "leading_whitespace";
  if (/^\\d+$/.test(b.trim()) || /^\\d+$/.test(c.trim())) return "digit_shift";
  if (["은","는","이","가","을","를","의","에","로","으로","와","과"].includes(b)) return "korean_particle";
  if (["*","**","###","-","#",">"].includes(b) || ["*","**","###","-","#",">"].includes(c)) return "markdown_format";
  return "lexical_other";
}}

function splitReasoning(tokens, openTag = "<think>", closeTag = "</think>") {{
  const op = openTag.toLowerCase(), cl = closeTag.toLowerCase();
  const think = [], answer = [];
  let buf = "", state = "before", seen = false, closed = false;
  for (const td of tokens) {{
    buf += String(td.base_token || "");
    const low = buf.toLowerCase();
    if (state === "before") {{
      if (low.includes(op)) {{
        seen = true;
        if (low.slice(low.indexOf(op) + op.length).includes(cl)) {{ state = "after"; closed = true; }}
        else state = "inside";
        think.push(td);
      }} else answer.push(td);
    }} else if (state === "inside") {{
      think.push(td);
      if (low.slice(low.lastIndexOf(op) + op.length).includes(cl)) {{ state = "after"; closed = true; }}
    }} else answer.push(td);
  }}
  if (!seen) return {{ think: [], answer: [...tokens], closed: true }};
  return {{ think, answer, closed }};
}}

function traceLabel(t) {{
  if (!t) return "unknown";
  const prec = t.precision || "unknown";
  const kv = t.meta && t.meta.kv_cache && t.meta.kv_cache !== "none" ? `+kv_${{t.meta.kv_cache}}` : "";
  return `${{prec}}${{kv}}`;
}}

function compareRuns(baseTraces, candTraces) {{
  const candMap = new Map(candTraces.map(t => [t.id, t]));
  const shared = baseTraces.filter(t => candMap.has(t.id));
  const prompts = [];
  const allKls = [], promptMeans = [], taxCounts = {{}};
  let totalFlips = 0, totalTokens = 0;
  const cats = {{}};

  for (const bt of shared) {{
    const ct = candMap.get(bt.id);
    const n = Math.min((bt.tokens || []).length, (ct.tokens || []).length);
    const diffs = [];
    const kls = [];
    let flips = 0;
    for (let i = 0; i < n; i++) {{
      const pRaw = toDist(bt.tokens[i]), qRaw = toDist(ct.tokens[i]);
      const kl = klDivergence(pRaw, qRaw);
      const js = jsDivergence(pRaw, qRaw);
      const bTop = Object.entries(pRaw).filter(([k]) => k !== OTHER_KEY).sort((a, b) => b[1] - a[1]);
      const cTop = Object.entries(qRaw).filter(([k]) => k !== OTHER_KEY).sort((a, b) => b[1] - a[1]);
      const b1 = bTop[0] ? bTop[0][0] : bt.tokens[i].token;
      const c1 = cTop[0] ? cTop[0][0] : ct.tokens[i].token;
      const flip = b1 !== c1;
      const tag = flip ? classifyFlip(b1, c1, bt.expected, bt.category) : null;
      if (flip) {{ flips++; taxCounts[tag] = (taxCounts[tag] || 0) + 1; }}
      kls.push(kl); allKls.push(kl);
      diffs.push({{
        pos: i, base_token: bt.tokens[i].token, cand_token: ct.tokens[i].token,
        base_top1: b1, cand_top1: c1, kl, js, top1_flip: flip, tag,
        h_base: entropy(pRaw), h_cand: entropy(qRaw),
        base_top_k: bTop.slice(0, 5).map(([token, prob]) => ({{ token, prob }})),
        cand_top_k: cTop.slice(0, 5).map(([token, prob]) => ({{ token, prob }})),
      }});
    }}
    totalFlips += flips; totalTokens += n;
    const meanKl = kls.length ? kls.reduce((a, b) => a + b, 0) / kls.length : 0;
    promptMeans.push(meanKl);
    const cat = bt.category || "uncategorized";
    if (!cats[cat]) cats[cat] = {{ category: cat, count: 0, kls: [], max_kl: 0, flips: 0, toks: 0, bp: [], cp: [] }};
    cats[cat].count++; cats[cat].kls.push(...kls); cats[cat].flips += flips; cats[cat].toks += n;
    const pMax = kls.length ? Math.max(...kls) : 0;
    if (pMax > cats[cat].max_kl) cats[cat].max_kl = pMax;
    if (typeof bt.passed === "boolean") cats[cat].bp.push(bt.passed ? 1 : 0);
    if (typeof ct.passed === "boolean") cats[cat].cp.push(ct.passed ? 1 : 0);
    prompts.push({{
      id: bt.id, category: cat, prompt: bt.prompt, expected: bt.expected || "",
      base_output: bt.output || "", cand_output: ct.output || "",
      mean_kl: meanKl, max_kl: pMax, flips, flip_rate: n ? flips / n : 0, tokens: diffs,
    }});
  }}
  prompts.sort((a, b) => b.mean_kl - a.mean_kl);
  const meanKlAll = allKls.length ? allKls.reduce((a, b) => a + b, 0) / allKls.length : 0;
  const ci = bootstrapCi(promptMeans);
  return {{
    labels: {{
      model: shared[0] ? shared[0].model : "unknown",
      base: shared[0] ? traceLabel(shared[0]) : "fp16",
      cand: shared[0] ? traceLabel(candMap.get(shared[0].id)) : "quant",
    }},
    summary: {{
      shared_prompts: shared.length, total_tokens: totalTokens,
      mean_kl: meanKlAll, p95_kl: percentile(allKls, 0.95),
      max_kl: allKls.length ? Math.max(...allKls) : 0,
      top1_flips: totalFlips, top1_flip_rate: totalTokens ? totalFlips / totalTokens : 0,
      kl_ci95: ci,
    }},
    by_category: Object.values(cats).map(c => ({{
      category: c.category, count: c.count,
      mean_kl: c.kls.length ? c.kls.reduce((a, b) => a + b, 0) / c.kls.length : 0,
      max_kl: c.max_kl, flip_rate: c.toks ? c.flips / c.toks : 0,
      base_acc: c.bp.length ? c.bp.reduce((a, b) => a + b, 0) / c.bp.length : null,
      cand_acc: c.cp.length ? c.cp.reduce((a, b) => a + b, 0) / c.cp.length : null,
    }})).sort((a, b) => b.mean_kl - a.mean_kl),
    taxonomy: Object.entries(taxCounts).sort((a, b) => b[1] - a[1]),
    prompts,
  }};
}}

function diagnose(comp) {{
  const s = comp.summary;
  const cand = String(comp.labels.cand || "").toLowerCase();
  let severity = "HEALTHY", cls = "ok";
  const recs = [];
  if (s.mean_kl >= 2.0 || s.top1_flip_rate >= 0.25) {{ severity = "COLLAPSED"; cls = "bad"; }}
  else if (s.mean_kl >= 0.15 || s.top1_flip_rate >= 0.05) {{ severity = "DEGRADED"; cls = "warn"; }}
  if (severity === "COLLAPSED" && cand.includes("kv") && cand.includes("int4")) {{
    recs.push(["P0", "Enable KIVI per-channel Key + Sink KV-cache", "--kv-cache int4_kivi_sink"]);
  }} else if (severity === "COLLAPSED" && cand.includes("q4_0")) {{
    recs.push(["P0", "Upgrade native llama.cpp KV-cache to q8_0", "-ctk q8_0 -ctv q8_0"]);
  }} else if (severity !== "HEALTHY") {{
    recs.push(["P1", "Run projection sensitivity scan & keep sensitive blocks FP16", "facet layer-scan --preset projections --precision nf4"]);
    recs.push(["P2", "Attribute worst flips to origin layers with Logit-Lens", "facet lens --model <MODEL> --baseline base.jsonl --candidate cand_tf.jsonl"]);
  }} else {{
    recs.push(["OK", "Divergence is within safe production thresholds.", "facet gate base.jsonl cand.jsonl --max-mean-kl 0.05"]);
  }}
  return {{ severity, cls, recs }};
}}

function evaluateGate() {{
  if (!STATE.comp) return;
  const mm = Number(document.getElementById("g-mean").value);
  const mp = Number(document.getElementById("g-p95").value);
  const mf = Number(document.getElementById("g-flip").value) / 100;
  document.getElementById("g-mean-v").textContent = mm.toFixed(2);
  document.getElementById("g-p95-v").textContent = mp.toFixed(2);
  document.getElementById("g-flip-v").textContent = (mf * 100).toFixed(1) + "%";
  const s = STATE.comp.summary;
  const checks = [
    ["mean_kl", s.mean_kl, mm, s.mean_kl <= mm],
    ["p95_kl", s.p95_kl, mp, s.p95_kl <= mp],
    ["top1_flip_rate", s.top1_flip_rate, mf, s.top1_flip_rate <= mf],
  ];
  const passed = checks.every(c => c[3]);
  document.getElementById("gate-result").innerHTML =
    `<div style="margin-bottom:8px"><span class="badge ${{passed ? 'ok' : 'bad'}}">${{passed ? 'PASS' : 'FAIL'}}</span></div>` +
    `<table><thead><tr><th>Check</th><th>Actual</th><th>Limit</th><th>Status</th></tr></thead><tbody>` +
    checks.map(c => `<tr><td>${{c[0]}}</td><td>${{c[0].includes('rate') ? (c[1]*100).toFixed(2)+'%' : c[1].toFixed(4)}}</td><td>${{c[0].includes('rate') ? (c[2]*100).toFixed(1)+'%' : c[2].toFixed(2)}}</td><td><span class="badge ${{c[3] ? 'ok' : 'bad'}}">${{c[3] ? 'OK' : 'FAIL'}}</span></td></tr>`).join("") +
    `</tbody></table>`;
  document.getElementById("gate-snippet").textContent =
`# CLI Gate
facet gate baseline.jsonl candidate.jsonl \\\\
  --max-mean-kl ${{mm.toFixed(2)}} \\\\
  --max-p95-kl ${{mp.toFixed(2)}} \\\\
  --max-flip-rate ${{mf.toFixed(3)}} \\\\
  --require-significant

# GitHub Action (v2)
- uses: jsm0976/facet@v3
  with:
    report: reports/fp16_vs_cand.html
    max-mean-kl: "${{mm.toFixed(2)}}"
    max-flip-rate: "${{mf.toFixed(3)}}"`;
}}

function renderOverview() {{
  const c = STATE.comp, s = c.summary, diag = diagnose(c);
  document.getElementById("kpi-row").innerHTML = [
    ["Mean KL (nats)", s.mean_kl.toFixed(4), `95% CI [${{s.kl_ci95.ci_low.toFixed(3)}}, ${{s.kl_ci95.ci_high.toFixed(3)}}]`],
    ["p95 / Max KL", `${{s.p95_kl.toFixed(3)}} / ${{s.max_kl.toFixed(2)}}`, `${{s.total_tokens}} aligned tokens`],
    ["Top-1 Flip Rate", `${{(s.top1_flip_rate*100).toFixed(2)}}%`, `${{s.top1_flips}} / ${{s.total_tokens}} flips`],
    ["Severity", `<span class="badge ${{diag.cls}}">${{diag.severity}}</span>`, `${{esc(c.labels.base)}} → ${{esc(c.labels.cand)}}`],
    ["Model", `<span style="font-size:15px">${{esc(String(c.labels.model).split('/').pop())}}</span>`, `${{s.shared_prompts}} shared prompts`],
  ].map(k => `<div class="card" style="margin:0"><div class="kpi-label">${{k[0]}}</div><div class="kpi-val">${{k[1]}}</div><div class="kpi-sub">${{k[2]}}</div></div>`).join("");

  document.getElementById("diag-box").innerHTML = diag.recs.map(r =>
    `<div style="margin-bottom:8px"><span class="badge ${{r[0]==='P0'?'bad':r[0]==='OK'?'ok':'warn'}}">${{r[0]}}</span> <strong>${{esc(r[1])}}</strong><div class="mono" style="font-size:11.5px;color:var(--muted);margin-top:2px">${{esc(r[2])}}</div></div>`
  ).join("");

  const maxTax = c.taxonomy.length ? c.taxonomy[0][1] : 1;
  document.getElementById("tax-box").innerHTML = c.taxonomy.length ? c.taxonomy.slice(0, 7).map(([k, n]) =>
    `<div class="bar-row"><div class="bar-head"><span>${{esc(k)}}</span><span>${{n}} (${{((n/Math.max(1,s.top1_flips))*100).toFixed(1)}}%)</span></div><div class="bar-bg"><div class="bar-fill tax" style="width:${{(n/maxTax)*100}}%"></div></div></div>`
  ).join("") : `<div style="color:var(--muted)">Zero top-1 flips detected.</div>`;

  document.getElementById("cat-tbody").innerHTML = c.by_category.map(r =>
    `<tr><td><code>${{esc(r.category)}}</code></td><td>${{r.count}}</td><td>${{r.mean_kl.toFixed(4)}}</td><td>${{r.max_kl.toFixed(3)}}</td><td>${{(r.flip_rate*100).toFixed(2)}}%</td><td>${{r.base_acc===null?'-':(r.base_acc*100).toFixed(1)+'%'}}</td><td>${{r.cand_acc===null?'-':(r.cand_acc*100).toFixed(1)+'%'}}</td></tr>`
  ).join("");
}}

function renderXray() {{
  const c = STATE.comp;
  const list = document.getElementById("prompt-list");
  list.innerHTML = c.prompts.map((p, idx) =>
    `<button class="p-item ${{idx===STATE.selPrompt?'active':''}}" onclick="selectPrompt(${{idx}})">
      <div style="display:flex;justify-content:space-between;font-size:12px;font-weight:700"><span>${{esc(p.id)}} · ${{esc(p.category)}}</span><span>${{p.mean_kl.toFixed(3)}}</span></div>
      <div style="font-size:11px;color:var(--muted)">Flips: ${{p.flips}} (${{(p.flip_rate*100).toFixed(1)}}%) · Max KL: ${{p.max_kl.toFixed(2)}}</div>
    </button>`
  ).join("");
  const p = c.prompts[STATE.selPrompt];
  if (!p) return;
  document.getElementById("xray-meta").innerHTML = `<strong>${{esc(p.id)}}</strong> · Prompt: ${{esc(p.prompt)}}`;
  document.getElementById("tok-strip").innerHTML = p.tokens.map((t, i) => {{
    const alpha = Math.min(0.85, Math.max(0.06, Math.log1p(t.kl) / Math.log1p(6)));
    const bg = t.kl < 0.02 ? "#f1f5f9" : `rgba(220,38,38,${{alpha.toFixed(2)}})`;
    const fg = alpha > 0.5 ? "#fff" : "#111827";
    return `<span class="tok ${{i===STATE.selTok?'sel':''}} ${{t.top1_flip?'flip':''}}" style="background:${{bg}};color:${{fg}}" onclick="selectTok(${{i}})">${{esc(fmtTok(t.base_token))}}</span>`;
  }}).join("");
  const td = p.tokens[STATE.selTok];
  if (!td) return;
  const bars = (arr, cls) => arr.map(e =>
    `<div class="bar-row"><div class="bar-head"><span>${{esc(fmtTok(e.token))}}</span><span>${{(e.prob*100).toFixed(1)}}%</span></div><div class="bar-bg"><div class="bar-fill ${{cls}}" style="width:${{Math.min(100,e.prob*100)}}%"></div></div></div>`
  ).join("");
  document.getElementById("tok-detail").innerHTML =
    `<div style="margin-bottom:8px;font-size:12.5px">Pos <strong>${{td.pos}}</strong> · KL <strong>${{td.kl.toFixed(4)}}</strong> · JS ${{td.js.toFixed(4)}} ${{td.top1_flip ? `<span class="badge bad">${{esc(td.tag)}}</span>` : '<span class="badge ok">aligned</span>'}}</div>
     <div style="font-size:11.5px;color:var(--muted);margin-bottom:4px">Entropy: ${{td.h_base.toFixed(3)}} → ${{td.h_cand.toFixed(3)}} nats</div>
     <div style="font-weight:700;font-size:12px;margin:8px 0 4px">Baseline Top-K</div>${{bars(td.base_top_k, '')}}
     <div style="font-weight:700;font-size:12px;margin:10px 0 4px">Candidate Top-K</div>${{bars(td.cand_top_k, 'cand')}}`;
}}

function renderReasoning() {{
  const box = document.getElementById("reas-box");
  let tKls = [], aKls = [], tFlips = 0, aFlips = 0, pThink = 0, bUnc = 0, cUnc = 0;
  for (const p of STATE.comp.prompts) {{
    const sp = splitReasoning(p.tokens);
    if (sp.think.length) {{ pThink++; if (!sp.closed) bUnc++; }}
    if (p.cand_output.includes("<think>") && !p.cand_output.includes("</think>")) cUnc++;
    for (const x of sp.think) {{ tKls.push(x.kl); if (x.top1_flip) tFlips++; }}
    for (const x of sp.answer) {{ aKls.push(x.kl); if (x.top1_flip) aFlips++; }}
  }}
  if (!pThink) {{
    box.innerHTML = `<div style="color:var(--muted)">No <code>&lt;think&gt;...&lt;/think&gt;</code> reasoning tokens detected in this trace pair. Drop a reasoning model trace (e.g. Qwen3-1.7B) to inspect Think vs Final Answer asymmetry.</div>`;
    return;
  }}
  const tMean = tKls.length ? tKls.reduce((a,b)=>a+b,0)/tKls.length : 0;
  const aMean = aKls.length ? aKls.reduce((a,b)=>a+b,0)/aKls.length : 0;
  const ratio = aMean > 1e-9 ? `${{(tMean/aMean).toFixed(2)}}×` : "—";
  box.innerHTML = `<h3 style="margin:0 0 10px;font-size:15px">&lt;think&gt; vs Final Answer Asymmetry</h3>
    <div style="margin-bottom:10px;font-size:13px">Prompts w/ &lt;think&gt;: <strong>${{pThink}}/${{STATE.comp.prompts.length}}</strong> · KL Ratio (Think/Answer): <strong>${{ratio}}</strong> · Unclosed (Base/Cand): <strong>${{bUnc}} / ${{cUnc}}</strong></div>
    <table><thead><tr><th>Segment</th><th>Tokens</th><th>Mean KL</th><th>Top-1 Flip Rate</th></tr></thead><tbody>
    <tr><td><code>&lt;think&gt;</code></td><td>${{tKls.length}}</td><td>${{tMean.toFixed(4)}}</td><td>${{tKls.length ? ((tFlips/tKls.length)*100).toFixed(2)+'%' : '0.00%'}} (${{tFlips}})</td></tr>
    <tr><td>Final Answer</td><td>${{aKls.length}}</td><td>${{aMean.toFixed(4)}}</td><td>${{aKls.length ? ((aFlips/aKls.length)*100).toFixed(2)+'%' : '0.00%'}} (${{aFlips}})</td></tr>
    </tbody></table>`;
}}

function renderLens() {{
  const box = document.getElementById("lens-box");
  const rep = STATE.lens;
  if (!rep || !rep.summary) {{
    box.innerHTML = `<div style="color:var(--muted)">No Logit-Lens JSON loaded. Drop a <code>facet lens --json-out</code> file above to plot Layer 0..L-1 KL trajectories.</div>`;
    return;
  }}
  const s = rep.summary, L = s.num_layers, W = 900, H = 250, pL = 50, pR = 16, pT = 16, pB = 30;
  const plotW = W - pL - pR, plotH = H - pT - pB;
  const maxKl = Math.max(0.5, ...s.mean_kl_by_layer) * 1.1;
  const x = l => pL + (L > 1 ? (l / (L - 1)) * plotW : plotW / 2);
  const y = v => pT + plotH - (Math.min(v, maxKl) / maxKl) * plotH;
  const pts = s.mean_kl_by_layer.map((v, l) => `${{x(l).toFixed(1)}},${{y(v).toFixed(1)}}`).join(" ");
  let grid = "";
  for (let i = 0; i <= 4; i++) {{
    const v = maxKl * (i / 4), yy = y(v);
    grid += `<line x1="${{pL}}" y1="${{yy}}" x2="${{W-pR}}" y2="${{yy}}" stroke="#e2e8f0"/><text x="${{pL-6}}" y="${{yy+4}}" text-anchor="end" font-size="11" fill="#64748b">${{v.toFixed(2)}}</text>`;
  }}
  box.innerHTML = `<h3 style="margin:0 0 6px;font-size:15px">Logit-Lens — ${{esc(rep.model)}} (${{esc(rep.precision)}}${{rep.kv_cache && rep.kv_cache!=='none' ? '+'+esc(rep.kv_cache) : ''}})</h3>
    <div style="font-size:13px;color:var(--muted);margin-bottom:10px">Mean Origin Layer: <strong>L${{s.mean_origin_layer}}/${{L-1}}</strong> (${{s.mean_origin_pct}}%) · Dominant Band: <span class="badge info">${{esc(s.dominant_band)}}</span> · Recommended <code>--keep-fp16 ${{esc(s.recommended_keep_fp16)}}</code></div>
    <svg viewBox="0 0 ${{W}} ${{H}}">${{grid}}<polyline fill="none" stroke="#1d4ed8" stroke-width="2.6" points="${{pts}}"/></svg>`;
}}

function selectPrompt(i) {{ STATE.selPrompt = i; STATE.selTok = 0; renderXray(); }}
function selectTok(i) {{ STATE.selTok = i; renderXray(); }}
function switchTab(name) {{
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + name));
}}

function parseJsonl(text) {{
  const t = text.trim();
  if (!t) return [];
  if (t.startsWith("[")) return JSON.parse(t);
  return t.split(/\\r?\\n/).filter(l => l.trim()).map(l => JSON.parse(l));
}}

function loadFile(slot, file) {{
  if (!file) return;
  const r = new FileReader();
  r.onload = () => {{
    try {{
      if (slot === "lens") {{
        STATE.lens = JSON.parse(r.result);
        document.getElementById("lbl-lens").textContent = "Loaded: " + file.name;
        renderLens();
      }} else {{
        STATE[slot] = parseJsonl(r.result);
        document.getElementById("lbl-" + slot).textContent = `Loaded: ${{file.name}} (${{STATE[slot].length}} prompts)`;
        if (STATE.base && STATE.cand) runAll();
      }}
    }} catch (err) {{
      document.getElementById("status-msg").textContent = "Parse error: " + err.message;
    }}
  }};
  r.readAsText(file, "utf-8");
}}

function populatePresets() {{
  const sel = document.getElementById("preset-select");
  if (!sel) return;
  sel.innerHTML = BUILTIN.presets.map((p, i) => `<option value="${{i}}">${{esc(p.name)}}</option>`).join("");
}}

function loadPreset(idx) {{
  const p = BUILTIN.presets[idx] || BUILTIN.presets[0];
  if (!p) return;
  const sel = document.getElementById("preset-select");
  if (sel) sel.value = String(idx);
  STATE.base = p.base;
  STATE.cand = p.cand;
  STATE.lens = p.lens || null;
  document.getElementById("lbl-base").textContent = `${{p.name}} · Base (${{STATE.base.length}} prompts)`;
  document.getElementById("lbl-cand").textContent = `${{p.name}} · Cand (${{STATE.cand.length}} prompts)`;
  document.getElementById("lbl-lens").textContent = STATE.lens
    ? `Preset Logit-Lens (${{STATE.lens.model}})`
    : "Drop `facet lens --json-out` file or click to browse";
  runAll();
}}

function loadBuiltinDemo() {{
  const sel = document.getElementById("preset-select");
  const idx = sel ? Number(sel.value) || 0 : 0;
  loadPreset(idx);
}}

function runAll() {{
  if (!STATE.base || !STATE.cand) return;
  STATE.comp = compareRuns(STATE.base, STATE.cand);
  STATE.selPrompt = 0; STATE.selTok = 0;
  renderOverview();
  renderXray();
  renderReasoning();
  evaluateGate();
  renderLens();
  document.getElementById("status-msg").textContent = `Analyzed ${{STATE.comp.summary.shared_prompts}} prompts / ${{STATE.comp.summary.total_tokens}} tokens locally.`;
}}

["base","cand","lens"].forEach(slot => {{
  const el = document.getElementById("drop-" + slot);
  el.addEventListener("dragover", e => {{ e.preventDefault(); el.classList.add("drag"); }});
  el.addEventListener("dragleave", () => el.classList.remove("drag"));
  el.addEventListener("drop", e => {{ e.preventDefault(); el.classList.remove("drag"); if (e.dataTransfer.files[0]) loadFile(slot, e.dataTransfer.files[0]); }});
}});

populatePresets();
loadPreset(0);
</script>
</body>
</html>
"""
