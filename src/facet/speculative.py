"""Speculative Decoding Compatibility & Speedup Analyzer for facet (v2.2.0).

Pure Python standard library — zero runtime dependencies.
Computes exact Leviathan et al. (2023) stochastic acceptance probabilities
`alpha = sum_v min(P(v), Q(v))`, greedy top-1 match rates, expected accepted
tokens per target step `E[#tokens] = (1 - alpha^(K+1)) / (1 - alpha)`, and
estimated wall-time speedup across candidate draft lengths `K`.
"""

from __future__ import annotations

import html
import json
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

from facet.divergence import _OTHER_KEY, _to_dist, align_distributions, kl_divergence
from facet.schemas import PromptTrace, TokenStep


def token_acceptance(target_step: TokenStep, draft_step: TokenStep, *, floor: float = 1e-7) -> dict[str, Any]:
    """Compute exact speculative acceptance probability between target (P) and draft (Q)."""
    p_raw = _to_dist(target_step)
    q_raw = _to_dist(draft_step)
    p, q = align_distributions(p_raw, q_raw, floor=floor)
    if not p:
        return {
            "pos": target_step.pos,
            "target_top1": target_step.token,
            "draft_top1": draft_step.token,
            "alpha": 0.0,
            "tv": 1.0,
            "kl": 0.0,
            "greedy_match": False,
        }

    # Exact Leviathan et al. overlap: alpha = sum min(P, Q) = 1 - TV(P, Q)
    alpha = sum(min(p[k], q[k]) for k in p)
    alpha = max(0.0, min(1.0, alpha))
    tv = 0.5 * sum(abs(p[k] - q[k]) for k in p)
    kl = kl_divergence(p_raw, q_raw, floor=floor)

    p_top = sorted([(k, v) for k, v in p_raw.items() if k != _OTHER_KEY], key=lambda x: -x[1])
    q_top = sorted([(k, v) for k, v in q_raw.items() if k != _OTHER_KEY], key=lambda x: -x[1])
    t1 = p_top[0][0] if p_top else target_step.token
    d1 = q_top[0][0] if q_top else draft_step.token

    return {
        "pos": target_step.pos,
        "target_top1": t1,
        "draft_top1": d1,
        "alpha": round(alpha, 6),
        "tv": round(tv, 6),
        "kl": round(kl, 6),
        "greedy_match": t1 == d1,
    }


def expected_tokens_per_step(alpha: float, k: int) -> float:
    """Expected accepted tokens per target forward step (Leviathan et al., Eq. 1)."""
    a = max(0.0, min(1.0, float(alpha)))
    kk = max(0, int(k))
    if a >= 1.0 - 1e-9:
        return float(kk + 1)
    return (1.0 - (a ** (kk + 1))) / (1.0 - a)


def estimated_speedup(alpha: float, k: int, cost_ratio: float) -> float:
    """Estimated wall-time speedup for draft length `k` and draft/target step cost ratio `c`."""
    kk = max(0, int(k))
    c = max(0.0, float(cost_ratio))
    denom = kk * c + 1.0
    if denom <= 0.0:
        return 1.0
    return expected_tokens_per_step(alpha, kk) / denom


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.floor(len(ordered) * q)))
    return float(ordered[idx])


def analyze_speculative(
    target_traces: Sequence[PromptTrace],
    draft_traces: Sequence[PromptTrace],
    *,
    ks: Sequence[int] = (4, 5, 8),
    cost_ratio: float = 0.15,
    top_misses: int = 10,
) -> dict[str, Any]:
    """Analyze speculative decoding compatibility between aligned target and draft traces."""
    draft_map = {t.id: t for t in draft_traces}
    shared = [tt for tt in target_traces if tt.id in draft_map]

    all_alphas: list[float] = []
    all_tvs: list[float] = []
    all_kls: list[float] = []
    matches = 0
    total_toks = 0
    cat_buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"alphas": [], "kls": [], "matches": 0, "n": 0, "prompts": 0}
    )
    misses: list[dict[str, Any]] = []

    for tt in shared:
        dt = draft_map[tt.id]
        n = min(len(tt.tokens), len(dt.tokens))
        cb = cat_buckets[tt.category]
        cb["prompts"] += 1
        for i in range(n):
            res = token_acceptance(tt.tokens[i], dt.tokens[i])
            a = float(res["alpha"])
            all_alphas.append(a)
            all_tvs.append(float(res["tv"]))
            all_kls.append(float(res["kl"]))
            cb["alphas"].append(a)
            cb["kls"].append(float(res["kl"]))
            cb["n"] += 1
            total_toks += 1
            if res["greedy_match"]:
                matches += 1
                cb["matches"] += 1
            else:
                misses.append(
                    {
                        "id": tt.id,
                        "category": tt.category,
                        "pos": i,
                        "target_top1": res["target_top1"],
                        "draft_top1": res["draft_top1"],
                        "alpha": a,
                        "kl": float(res["kl"]),
                    }
                )

    mean_alpha = sum(all_alphas) / len(all_alphas) if all_alphas else 0.0
    mean_tv = sum(all_tvs) / len(all_tvs) if all_tvs else 0.0
    mean_kl = sum(all_kls) / len(all_kls) if all_kls else 0.0
    greedy_rate = matches / total_toks if total_toks else 0.0

    k_list = sorted({max(1, int(k)) for k in ks})
    k_table = [
        {
            "k": k,
            "expected_tokens": round(expected_tokens_per_step(mean_alpha, k), 4),
            "estimated_speedup": round(estimated_speedup(mean_alpha, k, cost_ratio), 4),
        }
        for k in k_list
    ]
    best_k = max(k_table, key=lambda r: r["estimated_speedup"]) if k_table else None

    by_category = []
    for cat, cb in cat_buckets.items():
        ca = sum(cb["alphas"]) / len(cb["alphas"]) if cb["alphas"] else 0.0
        ck = sum(cb["kls"]) / len(cb["kls"]) if cb["kls"] else 0.0
        cm = cb["matches"] / cb["n"] if cb["n"] else 0.0
        by_category.append(
            {
                "category": cat,
                "prompts": cb["prompts"],
                "tokens": cb["n"],
                "mean_alpha": round(ca, 6),
                "greedy_match_rate": round(cm, 6),
                "mean_kl": round(ck, 6),
                "speedup_k5": round(estimated_speedup(ca, 5, cost_ratio), 4),
            }
        )
    by_category.sort(key=lambda x: x["mean_alpha"])

    misses.sort(key=lambda x: (x["alpha"], -x["kl"]))

    target_model = shared[0].model if shared else "unknown"
    target_prec = shared[0].precision if shared else "fp16"
    draft_model = draft_map[shared[0].id].model if shared else "unknown"
    draft_prec = draft_map[shared[0].id].precision if shared else "fp16"
    if shared and draft_map[shared[0].id].meta.get("kv_cache"):
        draft_prec = f"{draft_prec}+kv_{draft_map[shared[0].id].meta['kv_cache']}"

    return {
        "target_model": target_model,
        "target_precision": target_prec,
        "draft_model": draft_model,
        "draft_precision": draft_prec,
        "shared_prompts": len(shared),
        "total_tokens": total_toks,
        "cost_ratio": round(float(cost_ratio), 4),
        "mean_alpha": round(mean_alpha, 6),
        "p10_alpha": round(_percentile(all_alphas, 0.10), 6),
        "greedy_match_rate": round(greedy_rate, 6),
        "mean_tv": round(mean_tv, 6),
        "mean_kl": round(mean_kl, 6),
        "best_k": best_k,
        "speedup_by_k": k_table,
        "by_category": by_category,
        "worst_misses": misses[:top_misses],
    }


def render_speculative_md(report: Mapping[str, Any], *, title: str | None = None) -> str:
    """Render a concise Markdown Speculative Decoding compatibility report."""
    heading = title or (
        f"facet Speculative Check — {report['draft_model']} ({report['draft_precision']}) "
        f"→ {report['target_model']} ({report['target_precision']})"
    )
    best = report.get("best_k") or {}
    lines = [
        f"# {heading}",
        "",
        f"- **Target:** `{report['target_model']}` (`{report['target_precision']}`) · **Draft:** `{report['draft_model']}` (`{report['draft_precision']}`)",
        f"- **Shared prompts:** `{report['shared_prompts']}` · **Aligned tokens:** `{report['total_tokens']}` · **Cost ratio `c`:** `{report['cost_ratio']}`",
        f"- **Mean Acceptance (`α`):** **`{report['mean_alpha'] * 100:.2f}%`** (`p10`: `{report['p10_alpha'] * 100:.1f}%`) · **Greedy Match:** `{report['greedy_match_rate'] * 100:.2f}%`",
        f"- **Mean KL / TV:** `{report['mean_kl']:.4f}` nats / `{report['mean_tv']:.4f}`",
    ]
    if best:
        lines.append(
            f"- **Best Draft Length (`K={best['k']}`):** `{best['expected_tokens']:.2f}` tok/step → **`{best['estimated_speedup']:.2f}×`** est. speedup"
        )
    lines += [
        "",
        "## Speedup by Draft Length `K`",
        "",
        "| `K` | Expected Tokens / Step | Est. Speedup (`c=" + str(report["cost_ratio"]) + "`) |",
        "| ---: | ---: | ---: |",
    ]
    for row in report.get("speedup_by_k") or []:
        lines.append(f"| {row['k']} | {row['expected_tokens']:.3f} | **{row['estimated_speedup']:.2f}×** |")

    lines += [
        "",
        "## Acceptance by Category (Lowest First)",
        "",
        "| Category | Tokens | Mean `α` | Greedy Match | Mean KL | Est. Speedup (`K=5`) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in report.get("by_category") or []:
        lines.append(
            f"| `{c['category']}` | {c['tokens']} | {c['mean_alpha'] * 100:.2f}% | "
            f"{c['greedy_match_rate'] * 100:.2f}% | {c['mean_kl']:.4f} | {c['speedup_k5']:.2f}× |"
        )
    return "\n".join(lines) + "\n"


def render_speculative_html(report: Mapping[str, Any], *, title: str | None = None) -> str:
    """Render a standalone zero-dep HTML/SVG Speculative Decoding compatibility viewer."""
    page_title = title or f"facet Spec-Check — {report['draft_model'].split('/')[-1]} → {report['target_model'].split('/')[-1]}"
    esc_title = html.escape(page_title)
    safe_json = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    best = report.get("best_k") or {"k": 0, "estimated_speedup": 1.0}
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
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }}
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
  <div class="sub">Draft <code>{html.escape(report['draft_model'])} ({html.escape(report['draft_precision'])})</code> → Target <code>{html.escape(report['target_model'])} ({html.escape(report['target_precision'])})</code> · cost ratio <code>c={report['cost_ratio']}</code></div>
</header>
<div class="wrap">
  <div class="kpis">
    <div class="card" style="margin:0"><div class="klbl">Mean Acceptance (α)</div><div class="kval">{report['mean_alpha']*100:.2f}%</div></div>
    <div class="card" style="margin:0"><div class="klbl">Greedy Match</div><div class="kval">{report['greedy_match_rate']*100:.2f}%</div></div>
    <div class="card" style="margin:0"><div class="klbl">Best Speedup (K={best['k']})</div><div class="kval">{best['estimated_speedup']:.2f}×</div></div>
    <div class="card" style="margin:0"><div class="klbl">Mean KL / TV</div><div class="kval" style="font-size:18px">{report['mean_kl']:.3f} / {report['mean_tv']:.3f}</div></div>
  </div>
  <div class="grid">
    <div class="card"><h3 style="margin:0 0 8px;font-size:15px">Acceptance Rate (α) by Axis</h3><svg id="axis-svg" viewBox="0 0 520 240"></svg></div>
    <div class="card"><h3 style="margin:0 0 8px;font-size:15px">Est. Speedup vs Draft Length K</h3><svg id="k-svg" viewBox="0 0 520 240"></svg></div>
  </div>
  <div class="card">
    <h3 style="margin:0 0 8px;font-size:15px">Lowest-Acceptance Greedy Misses</h3>
    <table><thead><tr><th>Prompt</th><th>Axis</th><th>Pos</th><th>Target → Draft</th><th>α</th><th>KL</th></tr></thead><tbody id="miss-body"></tbody></table>
  </div>
</div>
<script>
const SPEC = {safe_json};
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}}[c]));
(function() {{
  const svg = document.getElementById("axis-svg");
  const cats = SPEC.by_category || [];
  const W = 520, H = 240, pL = 100, pR = 48, pT = 16, pB = 18;
  const bh = Math.max(16, Math.min(28, (H - pT - pB) / Math.max(1, cats.length) - 8));
  let out = "";
  cats.forEach((c, i) => {{
    const y = pT + i * (bh + 10);
    const w = (W - pL - pR) * c.mean_alpha;
    const col = c.mean_alpha >= 0.85 ? "#0f766e" : c.mean_alpha >= 0.65 ? "#d97706" : "#dc2626";
    out += `<text x="${{pL - 8}}" y="${{y + bh/2 + 4}}" text-anchor="end" font-size="12" fill="#334155">${{esc(c.category)}}</text>`;
    out += `<rect x="${{pL}}" y="${{y}}" width="${{W - pL - pR}}" height="${{bh}}" rx="4" fill="#eef2f6"/>`;
    out += `<rect x="${{pL}}" y="${{y}}" width="${{Math.max(2, w)}}" height="${{bh}}" rx="4" fill="${{col}}"/>`;
    out += `<text x="${{pL + w + 6}}" y="${{y + bh/2 + 4}}" font-size="12" fill="#0f172a">${{(c.mean_alpha*100).toFixed(1)}}%</text>`;
  }});
  svg.innerHTML = out;
}})();
(function() {{
  const svg = document.getElementById("k-svg");
  const rows = [];
  const a = SPEC.mean_alpha, c = SPEC.cost_ratio;
  for (let k = 1; k <= 10; k++) {{
    const et = a >= 0.999999 ? k + 1 : (1 - Math.pow(a, k + 1)) / (1 - a);
    rows.push({{ k, s: et / (k * c + 1) }});
  }}
  const maxS = Math.max(1.5, ...rows.map(r => r.s)) * 1.1;
  const W = 520, H = 240, pL = 44, pR = 16, pT = 18, pB = 30;
  const x = k => pL + ((k - 1) / 9) * (W - pL - pR);
  const y = v => pT + (H - pT - pB) - (v / maxS) * (H - pT - pB);
  let out = `<line x1="${{pL}}" y1="${{y(1)}}" x2="${{W-pR}}" y2="${{y(1)}}" stroke="#dc2626" stroke-dasharray="4 3"/>`;
  out += `<text x="${{pL+4}}" y="${{y(1)-4}}" font-size="11" fill="#dc2626">1.0× break-even</text>`;
  const pts = rows.map(r => `${{x(r.k).toFixed(1)}},${{y(r.s).toFixed(1)}}`).join(" ");
  out += `<polyline fill="none" stroke="#1d4ed8" stroke-width="2.5" points="${{pts}}"/>`;
  rows.forEach(r => {{
    out += `<circle cx="${{x(r.k)}}" cy="${{y(r.s)}}" r="3.5" fill="#1d4ed8"/>`;
    out += `<text x="${{x(r.k)}}" y="${{H-10}}" text-anchor="middle" font-size="11" fill="#64748b">K=${{r.k}}</text>`;
  }});
  svg.innerHTML = out;
}})();
document.getElementById("miss-body").innerHTML = (SPEC.worst_misses || []).map(m =>
  `<tr><td class="mono">${{esc(m.id)}}</td><td>${{esc(m.category)}}</td><td>${{m.pos}}</td><td class="mono">${{esc(m.target_top1)}} → ${{esc(m.draft_top1)}}</td><td>${{(m.alpha*100).toFixed(1)}}%</td><td>${{m.kl.toFixed(3)}}</td></tr>`
).join("");
</script>
</body>
</html>
"""
