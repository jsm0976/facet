"""Layer-group quantization sensitivity analysis & mixed-precision recovery (v0.5.0).

Pure-stdlib ranking, Pareto VRAM-budget recommendation, and reporting helpers
plus lazy-imported GPU runner hook so `facet` keeps zero runtime dependencies
on CPU machines.
"""

from __future__ import annotations

import gc
import itertools
import json
import re
from pathlib import Path
from typing import Any, Sequence

_FIRST_N_RE = re.compile(r"^first_(\d+)$")
_LAST_N_RE = re.compile(r"^last_(\d+)$")
_LAYER_K_RE = re.compile(r"^layer_(\d+)$")

_ATTN_PROJS = {"q_proj", "k_proj", "v_proj", "o_proj"}
_MLP_PROJS = {"gate_proj", "up_proj", "down_proj"}
_LLAMA_TENSOR_MAP = {
    "attn": "attn_",
    "mlp": "ffn_",
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "down_proj": "ffn_down",
}

SCAN_PRESETS: dict[str, tuple[str, ...]] = {
    "blocks": ("embed", "first_4", "middle", "last_4", "lm_head"),
    "projections": (
        "first_4:attn",
        "first_4:mlp",
        "first_4:down_proj",
        "first_4:o_proj",
        "middle:down_proj",
        "last_4:attn",
        "last_4:mlp",
        "last_4:down_proj",
    ),
}


def _resolve_subspec(subspec: str | None) -> str:
    if not subspec:
        return ""
    if subspec == "attn":
        return ".self_attn"
    if subspec == "mlp":
        return ".mlp"
    if subspec in _ATTN_PROJS:
        return f".self_attn.{subspec}"
    if subspec in _MLP_PROJS:
        return f".mlp.{subspec}"
    raise ValueError(f"Unsupported layer subspec: {subspec!r}")


def _layer_indices_for_base(base: str, num_layers: int) -> list[int] | None:
    if base == "all":
        return list(range(num_layers))
    if base == "middle":
        start = max(0, num_layers // 2 - 2)
        end = min(num_layers, num_layers // 2 + 2)
        return list(range(start, end))
    if (m := _FIRST_N_RE.match(base)) is not None:
        return list(range(min(int(m.group(1)), num_layers)))
    if (m := _LAST_N_RE.match(base)) is not None:
        n = min(int(m.group(1)), num_layers)
        return list(range(max(0, num_layers - n), num_layers))
    if (m := _LAYER_K_RE.match(base)) is not None:
        k = int(m.group(1))
        return [k] if 0 <= k < num_layers else []
    return None


def expand_skip_groups(
    spec: str | Sequence[str] | None,
    num_layers: int,
    *,
    preserve_lm_head: bool = True,
) -> list[str]:
    """Expand semantic layer-group / projection specs into ``llm_int8_skip_modules``.

    Supports base groups ``embed``, ``lm_head``, ``first_N``, ``last_N``,
    ``middle``, ``all``, ``layer_K``, plus optional ``:<subspec>`` suffixes
    (``attn``, ``mlp``, ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``,
    ``gate_proj``, ``up_proj``, ``down_proj``) and raw module paths. Always
    appends ``lm_head`` when non-empty and ``preserve_lm_head=True`` so
    transformers does not quantize tied ``lm_head`` into a broken ``Linear4bit``.
    """
    if not spec:
        return []
    raw_items = [s.strip() for s in spec.split(",")] if isinstance(spec, str) else [str(s).strip() for s in spec]
    items = [it for it in raw_items if it]
    if not items:
        return []

    out: list[str] = []
    for item in items:
        if item == "lm_head":
            out.append("lm_head")
            continue
        if item == "embed":
            out.append("model.embed_tokens")
            continue
        base, subspec = item.split(":", 1) if ":" in item else (item, None)
        indices = _layer_indices_for_base(base, num_layers)
        if indices is not None:
            suffix = _resolve_subspec(subspec)
            out.extend(f"model.layers.{i}{suffix}" for i in indices)
        else:
            out.append(item)

    if preserve_lm_head and "lm_head" not in out:
        out.append("lm_head")
    return list(dict.fromkeys(out))


def _group_coverage(group: str, num_layers: int | None) -> tuple[set[int], str] | None:
    """Return (layer_indices, scope) for overlap checks between candidate groups."""
    if group in ("embed", "lm_head"):
        return None
    base, subspec = group.split(":", 1) if ":" in group else (group, "block")
    if num_layers is not None:
        idxs = _layer_indices_for_base(base, num_layers)
        if idxs is not None:
            return set(idxs), subspec
    # Fallback symbolic index markers when num_layers is unknown.
    sym_map = {"first_4": {0, 1, 2, 3}, "middle": {100, 101, 102, 103}, "last_4": {200, 201, 202, 203}}
    if base in sym_map:
        return sym_map[base], subspec
    return None


def _scopes_overlap(a: str, b: str) -> bool:
    if a == b or "block" in (a, b):
        return True
    if a == "attn" and b in _ATTN_PROJS:
        return True
    if b == "attn" and a in _ATTN_PROJS:
        return True
    if a == "mlp" and b in _MLP_PROJS:
        return True
    if b == "mlp" and a in _MLP_PROJS:
        return True
    return False


def _groups_overlap(ga: str, gb: str, num_layers: int | None) -> bool:
    ca = _group_coverage(ga, num_layers)
    cb = _group_coverage(gb, num_layers)
    if ca is None or cb is None:
        return ga == gb
    ia, sa = ca
    ib, sb = cb
    if not (ia & ib):
        return False
    return _scopes_overlap(sa, sb)


def _to_llama_override_regex(groups: Sequence[str], num_layers: int | None) -> str:
    """Generate a best-effort `llama.cpp --override-tensor` regex hint."""
    parts: list[str] = []
    for g in groups:
        if g in ("embed", "lm_head"):
            parts.append("output\\.weight=F16" if g == "lm_head" else "token_embd\\.weight=F16")
            continue
        base, subspec = g.split(":", 1) if ":" in g else (g, None)
        if num_layers is not None and (idxs := _layer_indices_for_base(base, num_layers)) is not None:
            blk = "(" + "|".join(str(i) for i in idxs) + ")"
        else:
            blk = f"<{base}>"
        if not subspec:
            parts.append(f"blk\\.{blk}\\..*\\.weight=F16")
        else:
            tok = _LLAMA_TENSOR_MAP.get(subspec, subspec)
            if subspec in ("attn", "mlp"):
                parts.append(f"blk\\.{blk}\\.{tok}.*\\.weight=F16")
            else:
                parts.append(f"blk\\.{blk}\\.{tok}\\.weight=F16")
    return " , ".join(parts)


def summarize_layer_sensitivity(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank quantized layer groups by KL recovery when restored to FP16."""
    ranked = sorted(rows, key=lambda r: float(r.get("kl_drop", 0.0)), reverse=True)
    total_drop = sum(max(0.0, float(r.get("kl_drop", 0.0))) for r in ranked)
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(ranked, start=1):
        drop = float(row.get("kl_drop", 0.0))
        extra_vram = float(row.get("extra_vram_mb", 0.0))
        entry: dict[str, Any] = {
            "rank": idx,
            "group": str(row["group"]),
            "baseline_kl": round(float(row.get("baseline_kl", 0.0)), 6),
            "restored_kl": round(float(row.get("restored_kl", 0.0)), 6),
            "kl_drop": round(drop, 6),
            "recovery_share_pct": round((max(0.0, drop) / total_drop) * 100.0, 1) if total_drop > 0 else 0.0,
            "extra_vram_mb": round(extra_vram, 1),
            "kl_per_100mb": round((drop / extra_vram) * 100.0, 4) if extra_vram > 0 else 0.0,
        }
        if "base_vram_mb" in row:
            entry["base_vram_mb"] = round(float(row["base_vram_mb"]), 1)
        if "restored_vram_mb" in row:
            entry["restored_vram_mb"] = round(float(row["restored_vram_mb"]), 1)
        out.append(entry)
    return out


def recommend_mixed_precision(
    scan_rows: Sequence[dict[str, Any]],
    *,
    budget_mb: float,
    max_groups: int = 3,
    num_layers: int | None = None,
) -> dict[str, Any]:
    """Select the highest estimated KL recovery non-overlapping subset within ``budget_mb``."""
    candidates = [
        {
            "group": str(r["group"]),
            "kl_drop": float(r.get("kl_drop", 0.0)),
            "extra_vram_mb": float(r.get("extra_vram_mb", 0.0)),
            "kl_per_100mb": round((float(r.get("kl_drop", 0.0)) / float(r.get("extra_vram_mb", 1.0))) * 100.0, 4),
        }
        for r in scan_rows
        if float(r.get("kl_drop", 0.0)) > 0.0 and float(r.get("extra_vram_mb", 0.0)) > 0.0
    ]
    ranked_eff = sorted(candidates, key=lambda c: c["kl_per_100mb"], reverse=True)

    best_combo: tuple[dict[str, Any], ...] = ()
    best_drop = -1.0
    best_vram = float("inf")
    limit = min(max_groups, len(candidates))

    for k in range(1, limit + 1):
        for combo in itertools.combinations(candidates, k):
            vram = sum(c["extra_vram_mb"] for c in combo)
            if vram > budget_mb:
                continue
            overlap = False
            for i in range(len(combo)):
                for j in range(i + 1, len(combo)):
                    if _groups_overlap(combo[i]["group"], combo[j]["group"], num_layers):
                        overlap = True
                        break
                if overlap:
                    break
            if overlap:
                continue
            drop = sum(c["kl_drop"] for c in combo)
            if drop > best_drop + 1e-12 or (abs(drop - best_drop) <= 1e-12 and vram < best_vram):
                best_drop = drop
                best_vram = vram
                best_combo = combo

    selected_groups = [c["group"] for c in best_combo]
    return {
        "budget_mb": round(float(budget_mb), 1),
        "max_groups": max_groups,
        "num_layers": num_layers,
        "selected": [dict(c) for c in best_combo],
        "est_kl_drop": round(sum(c["kl_drop"] for c in best_combo), 6),
        "est_vram_mb": round(sum(c["extra_vram_mb"] for c in best_combo), 1),
        "keep_fp16_flag": ",".join(selected_groups),
        "llama_override_regex": _to_llama_override_regex(selected_groups, num_layers),
        "ranked_efficiency": ranked_eff,
    }


def render_recommend_md(
    rec: dict[str, Any],
    *,
    title: str = "facet Mixed-Precision Recommendation",
) -> str:
    """Render a Pareto budget recommendation report in Markdown."""
    lines = [
        f"# {title}",
        "",
        f"- **VRAM Budget:** `{rec['budget_mb']:.0f} MB` (max `{rec['max_groups']}` non-overlapping groups)",
    ]
    if rec["selected"]:
        lines.extend(
            [
                f"- **Recommended `--keep-fp16`:** `{rec['keep_fp16_flag']}`",
                f"- **Estimated KL Drop (additive):** **`{rec['est_kl_drop']:+.4f}`** · **Est. Extra VRAM:** `+{rec['est_vram_mb']:.0f} MB`",
                f"- **`llama.cpp` override hint:** `{rec['llama_override_regex']}`",
                "",
                "```bash",
                f"facet run-hf --model <MODEL_ID> --prompts examples/ko_diagnostic_v2.jsonl --precision nf4 --keep-fp16 {rec['keep_fp16_flag']} --out out/mixed.jsonl",
                "```",
            ]
        )
    else:
        lines.append("- **No positive-recovery group fits within this VRAM budget.**")

    lines.extend(
        [
            "",
            "## Efficiency Ranking (KL Drop per 100 MB VRAM)",
            "",
            "| Rank | Group | KL Drop | Extra VRAM | KL Drop / 100 MB | Selected |",
            "| ---: | --- | ---: | ---: | ---: | :---: |",
        ]
    )
    selected_set = {c["group"] for c in rec["selected"]}
    for idx, c in enumerate(rec["ranked_efficiency"], start=1):
        mark = "✅" if c["group"] in selected_set else ""
        lines.append(
            f"| {idx} | `{c['group']}` | **{c['kl_drop']:+.4f}** | +{c['extra_vram_mb']:.0f} MB | {c['kl_per_100mb']:.4f} | {mark} |"
        )
    lines.extend(
        [
            "",
            "> Note: Combined KL drop is an **additive estimate** from independent single-group scans; verify end-to-end with `facet run-hf --keep-fp16` + `facet recovery`.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_layer_report_md(rows: Sequence[dict[str, Any]], *, title: str = "facet Layer Sensitivity") -> str:
    ranked = summarize_layer_sensitivity(rows)
    lines = [
        f"# {title}",
        "",
        "| Rank | Layer Group (kept FP16) | Base KL | Restored KL | KL Drop | Share | Extra Weight VRAM | KL / 100 MB |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ranked:
        lines.append(
            f"| {r['rank']} | `{r['group']}` | {r['baseline_kl']:.4f} | {r['restored_kl']:.4f} | "
            f"**{r['kl_drop']:+.4f}** | {r['recovery_share_pct']:.1f}% | +{r['extra_vram_mb']:.0f} MB | {r['kl_per_100mb']:.4f} |"
        )
    lines.extend(
        [
            "",
            "> Note: `embed` and `lm_head` are kept in FP16 by default in `bitsandbytes`, so their delta is `0.0000` / `+0 MB`.",
        ]
    )
    return "\n".join(lines) + "\n"


def save_layer_report(
    rows: Sequence[dict[str, Any]],
    out_path: str | Path,
    *,
    fmt: str = "md",
    title: str = "facet Layer Sensitivity",
) -> None:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        content = json.dumps(summarize_layer_sensitivity(rows), ensure_ascii=False, indent=2) + "\n"
    else:
        content = render_layer_report_md(rows, title=title)
    dest.write_text(content, encoding="utf-8")


def render_recovery_report_md(
    rows: Sequence[dict[str, Any]],
    *,
    title: str = "facet Mixed-Precision Recovery Report",
) -> str:
    """Render a side-by-side comparison of uniform vs mixed-precision quantized runs."""
    lines = [
        f"# {title}",
        "",
        "| Model | Config | Mean KL | Δ KL vs Uniform | p95 KL | Max KL | Top-1 Flip | Δ Flip | Free-Gen Acc | Peak VRAM | Δ VRAM |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        d_kl = r.get("kl_delta_pct")
        d_kl_s = f"{d_kl:+.1f}%" if d_kl is not None else "—"
        d_fl = r.get("flip_delta_pp")
        d_fl_s = f"{d_fl:+.2f} pp" if d_fl is not None else "—"
        acc = r.get("free_gen_acc")
        acc_s = f"{acc * 100:.1f}%" if acc is not None else "—"
        d_vram = r.get("extra_vram_mb")
        d_vram_s = f"+{d_vram:.0f} MB" if d_vram is not None and d_vram > 0 else (f"{d_vram:.0f} MB" if d_vram is not None else "—")
        lines.append(
            f"| `{r['model']}` | `{r['config']}` | {r['mean_kl']:.4f} | {d_kl_s} | {r['p95_kl']:.4f} | "
            f"{r['max_kl']:.2f} | {r['flip_rate'] * 100:.2f}% ({r['flips']}) | {d_fl_s} | {acc_s} | "
            f"{r['vram_mb']:.0f} MB | {d_vram_s} |"
        )
    return "\n".join(lines) + "\n"


def run_layer_scan_hf(
    model_id: str,
    baseline_trace: str | Path,
    *,
    groups: Sequence[str] = SCAN_PRESETS["blocks"],
    precision: str = "nf4",
    max_prompts: int = 24,
    trust_remote_code: bool = False,
) -> list[dict[str, Any]]:
    """Estimate KL recovery & static weight VRAM delta when keeping one group in FP16.

    Imports torch/transformers lazily. Calls ``gc.collect()`` before every reload
    so allocator readings reflect only the active model.
    """
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("GPU dependencies required: pip install -e '.[gpu]'") from exc

    from facet._hf_utils import allocated_vram_mb, build_bnb_config, free_gpu_memory
    from facet.divergence import compare_token
    from facet.schemas import TokenStep, load_traces

    base_traces = load_traces(baseline_trace)[:max_prompts]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    num_layers = int(
        getattr(AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code), "num_hidden_layers", 28)
    )

    def _mean_kl_for_skip(skip_modules: list[str]) -> tuple[float, float]:
        free_gpu_memory()
        torch.cuda.reset_peak_memory_stats()
        skips = [*skip_modules, "lm_head"] if skip_modules else None
        cfg = build_bnb_config(precision, skip_modules=skips)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=cfg, device_map="auto", trust_remote_code=trust_remote_code
        )
        model.eval()
        weight_vram_mb = allocated_vram_mb()
        device = next(model.parameters()).device
        kls: list[float] = []
        with torch.no_grad():
            for tr in base_traces:
                if not tr.tokens or any(t.token_id is None for t in tr.tokens):
                    continue
                prompt_text = tr.prompt
                if getattr(tokenizer, "chat_template", None):
                    prompt_text = tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt_text}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                enc = tokenizer(prompt_text, return_tensors="pt").to(device)
                plen = int(enc["input_ids"].shape[1])
                tids = [int(t.token_id) for t in tr.tokens]
                comb = torch.cat([enc["input_ids"], torch.tensor([tids], device=device)], dim=1)
                logits = model(input_ids=comb).logits[0, plen - 1 : plen - 1 + len(tids)]
                probs = torch.softmax(logits.float(), dim=-1)
                for pos, bt in enumerate(tr.tokens):
                    vals, idxs = torch.topk(probs[pos], k=5)
                    ct = TokenStep(
                        pos=pos,
                        token=tokenizer.decode([tids[pos]]),
                        token_id=tids[pos],
                        prob=float(probs[pos, tids[pos]].item()),
                        top_k=[
                            {"token": tokenizer.decode([int(i)]), "prob": float(v)}
                            for v, i in zip(vals.tolist(), idxs.tolist())
                        ],
                    )
                    kls.append(compare_token(bt, ct)["kl"])
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return (sum(kls) / len(kls) if kls else 0.0), weight_vram_mb

    base_kl, base_vram = _mean_kl_for_skip([])
    rows: list[dict[str, Any]] = []
    for g in groups:
        skips = expand_skip_groups(g, num_layers)
        if not skips:
            continue
        r_kl, r_vram = _mean_kl_for_skip(skips)
        rows.append(
            {
                "group": g,
                "baseline_kl": base_kl,
                "restored_kl": r_kl,
                "kl_drop": base_kl - r_kl,
                "base_vram_mb": base_vram,
                "restored_vram_mb": r_vram,
                "extra_vram_mb": max(0.0, r_vram - base_vram),
            }
        )
    return summarize_layer_sensitivity(rows)
