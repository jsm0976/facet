"""Command-line interface for facet."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from facet.audit import run_audit
from facet.diagnose import diagnose_comparison, render_diagnose_md
from facet.divergence import compare_runs
from facet.gate import evaluate_gate, render_gate_md
from facet.layer_scan import (
    SCAN_PRESETS,
    recommend_mixed_precision,
    render_layer_report_md,
    render_recommend_md,
    render_recovery_report_md,
    run_layer_scan_hf,
    save_layer_report,
)
from facet.leaderboard import load_leaderboard, render_leaderboard_html, render_leaderboard_md
from facet.logit_lens import render_lens_html, render_lens_md, run_logit_lens_hf
from facet.matrix import _load_comparison, _parse_score_md, build_matrix, render_matrix_html, render_matrix_md
from facet.moe import render_moe_html, render_moe_md, run_moe_router_scan_hf
from facet.playground import render_playground_html
from facet.reasoning import analyze_reasoning, render_reasoning_md
from facet.runner_api import run_api_trace
from facet.runner_hf import run_hf_trace
from facet.schemas import load_traces, save_traces
from facet.scoring import load_prompts, score_traces, validate_prompts
from facet.speculative import analyze_speculative, render_speculative_html, render_speculative_md
from facet.suites import list_suites, load_suite_pack, render_suites_md, resolve_suite_path
from facet.tool_eval import analyze_tool_calls, render_tool_report_md
from facet.vlm import render_vlm_html, render_vlm_md, run_vlm_ablation_hf
from facet.xray import render_xray_html


def _write_or_print(content: str, out_path: str | None) -> None:
    if out_path:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        print(f"wrote {dest}")
    else:
        sys.stdout.write(content)


def _render_compare_md(comp: dict) -> str:
    s = comp["summary"]
    lb = comp["labels"]
    lines = [
        f"# facet compare: `{lb['base']}` → `{lb['cand']}` ({lb['model']})",
        "",
    ]
    if comp.get("synthetic"):
        lines += ["> **Note:** Preview synthetic trace (`synthetic=true`). Replace with RTX GPU runs for real results.", ""]
    lines += [
        f"- **Shared prompts:** {s['shared_prompts']} · **Aligned tokens:** {s['total_tokens']}",
        f"- **Mean / p95 / Max KL:** `{s['mean_kl']:.4f}` / `{s['p95_kl']:.4f}` / `{s['max_kl']:.4f}` nats",
        f"- **Top-1 Flip Rate:** `{s['top1_flip_rate'] * 100:.2f}%` (`{s['top1_flips']}/{s['total_tokens']}`)",
        f"- **Throughput:** `{s['base_tps']}` → `{s['cand_tps']}` tok/s (`{s['speedup_x']}x`) · **VRAM:** `{s['base_vram_mb']}` → `{s['cand_vram_mb']}` MB (`-{s['vram_saved_pct']}%`)",
        "",
        "## Breakdown by Category",
        "",
        "| Category | n | Mean KL | Max KL | Top-1 Flip Rate | Base Acc | Cand Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in comp["by_category"]:
        b_acc = f"{c['base_pass_rate'] * 100:.1f}%" if c["base_pass_rate"] is not None else "-"
        c_acc = f"{c['cand_pass_rate'] * 100:.1f}%" if c["cand_pass_rate"] is not None else "-"
        lines.append(
            f"| {c['category']} | {c['count']} | {c['mean_kl']:.4f} | {c['max_kl']:.4f} | "
            f"{c['flip_rate'] * 100:.2f}% | {b_acc} | {c_acc} |"
        )
    return "\n".join(lines) + "\n"


def _render_score_md(summary: dict, path: str) -> str:
    lines = [
        f"# facet score: `{path}`",
        "",
        f"- **Scored:** {summary['passed']}/{summary['total_scored']} (`{summary['accuracy'] * 100:.1f}%`)",
        "",
        "| Category | Passed | Total | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat, stats in summary["by_category"].items():
        lines.append(
            f"| {cat} | {stats['passed']} | {stats['count']} | {stats['accuracy'] * 100:.1f}% |"
        )
    if summary["failed_ids"]:
        lines += ["", f"**Failed IDs ({len(summary['failed_ids'])}):** `{', '.join(summary['failed_ids'][:30])}`"]
    return "\n".join(lines) + "\n"


def _cmd_compare(args: argparse.Namespace) -> int:
    base = load_traces(resolve_suite_path(args.baseline))
    cand = load_traces(resolve_suite_path(args.candidate))
    if args.autoscore:
        prompts = load_prompts(resolve_suite_path(args.prompts)) if args.prompts else None
        score_traces(base, prompts)
        score_traces(cand, prompts)
    comp = compare_runs(
        base,
        cand,
        label_base=args.label_a,
        label_cand=args.label_b,
        kl_threshold=args.kl_threshold,
    )
    if args.format == "json":
        _write_or_print(json.dumps(comp, ensure_ascii=False, indent=2) + "\n", args.out)
    else:
        _write_or_print(_render_compare_md(comp), args.out)
    return 0


def _cmd_xray(args: argparse.Namespace) -> int:
    base = load_traces(resolve_suite_path(args.baseline))
    cand = load_traces(resolve_suite_path(args.candidate))
    if args.autoscore:
        prompts = load_prompts(resolve_suite_path(args.prompts)) if args.prompts else None
        score_traces(base, prompts)
        score_traces(cand, prompts)
    comp = compare_runs(
        base,
        cand,
        label_base=args.label_a,
        label_cand=args.label_b,
        kl_threshold=args.kl_threshold,
    )
    _write_or_print(render_xray_html(comp, title=args.title), args.out)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report = validate_prompts(resolve_suite_path(args.prompts))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


def _cmd_score(args: argparse.Namespace) -> int:
    traces_path = resolve_suite_path(args.traces)
    traces = load_traces(traces_path)
    prompts = load_prompts(resolve_suite_path(args.prompts)) if args.prompts else None
    summary = score_traces(traces, prompts)
    if args.write:
        save_traces(traces, args.write)
    if args.format == "json":
        _write_or_print(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", args.out)
    else:
        _write_or_print(_render_score_md(summary, str(traces_path)), args.out)
    return 0


def _cmd_suites(args: argparse.Namespace) -> int:
    if args.path:
        print(str(resolve_suite_path(args.path)))
        return 0
    rows = list_suites()
    if args.format == "json":
        sys.stdout.write(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    else:
        sys.stdout.write(render_suites_md(rows))
    return 0


def _cmd_diagnose(args: argparse.Namespace) -> int:
    if args.from_report:
        comp = _load_comparison(Path(args.from_report))
    else:
        if not args.baseline or not args.candidate:
            raise ValueError("Provide either `baseline candidate` JSONLs/suites or `--from-report`.")
        base = load_traces(resolve_suite_path(args.baseline))
        cand = load_traces(resolve_suite_path(args.candidate))
        if args.autoscore:
            prompts = load_prompts(resolve_suite_path(args.prompts)) if args.prompts else None
            score_traces(base, prompts)
            score_traces(cand, prompts)
        comp = compare_runs(base, cand)
    base_acc = None
    cand_acc = None
    if args.base_score:
        sc = _parse_score_md(Path(args.base_score))
        base_acc = sc["accuracy"] if sc else None
    if args.cand_score:
        sc = _parse_score_md(Path(args.cand_score))
        cand_acc = sc["accuracy"] if sc else None
    diag = diagnose_comparison(comp, base_acc=base_acc, cand_acc=cand_acc)
    if args.format == "json":
        _write_or_print(json.dumps(diag, ensure_ascii=False, indent=2) + "\n", args.out)
    else:
        _write_or_print(render_diagnose_md(diag, title=args.title), args.out)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    cand_specs: list[tuple[str, str, str | None]] = []
    for spec in args.candidate or []:
        cand_specs.append(_parse_run_spec(spec))
    axis_limits: dict[str, float] = {}
    for item in args.max_axis_kl or []:
        if "=" not in item:
            raise ValueError(f"Invalid --max-axis-kl {item!r}; expected AXIS=FLOAT")
        ax, val = item.split("=", 1)
        axis_limits[ax.strip()] = float(val)
    layer_scans: list[dict] = []
    for spec in args.layer_scan or []:
        if "=" in spec:
            lbl, path = spec.split("=", 1)
        else:
            lbl, path = Path(spec).stem, spec
        layer_scans.append({"label": lbl, "rows": json.loads(Path(path).read_text(encoding="utf-8-sig"))})
    precs = [p.strip() for p in args.precisions.split(",") if p.strip()] if args.precisions else None
    pack = load_suite_pack(args.suite_pack) if args.suite_pack else None
    pack_gate = (pack or {}).get("gate") or {}
    prompt_target = args.prompts or (pack["prompts_path"] if pack else args.suite)
    axis_merged = dict(pack_gate.get("max_axis_kl") or {})
    axis_merged.update(axis_limits)
    res = run_audit(
        args.out_dir,
        baseline=args.baseline,
        candidates=cand_specs or None,
        model=args.model,
        prompts=prompt_target,
        baseline_precision=args.baseline_precision,
        precisions=precs,
        kv_cache=args.kv_cache,
        keep_fp16=args.keep_fp16,
        max_new_tokens=args.max_new_tokens,
        trust_remote_code=args.trust_remote_code,
        label_base=args.label_base,
        kl_threshold=args.kl_threshold,
        max_mean_kl=args.max_mean_kl if args.max_mean_kl is not None else pack_gate.get("max_mean_kl"),
        max_p95_kl=args.max_p95_kl if args.max_p95_kl is not None else pack_gate.get("max_p95_kl"),
        max_kl=args.max_kl if args.max_kl is not None else pack_gate.get("max_kl"),
        max_flip_rate=args.max_flip_rate if args.max_flip_rate is not None else pack_gate.get("max_flip_rate"),
        max_axis_kl=axis_merged or None,
        max_acc_drop_pp=args.max_acc_drop_pp if args.max_acc_drop_pp is not None else pack_gate.get("max_acc_drop_pp"),
        require_significant=bool(args.require_significant or pack_gate.get("require_significant", False)),
        alpha=args.alpha if args.alpha is not None else float(pack_gate.get("alpha", 0.05)),
        layer_scans=layer_scans or None,
        title=args.title,
    )
    print(f"wrote {Path(args.out_dir) / 'audit_summary.md'}")
    return 0 if res["passed"] else 1


def _cmd_reasoning(args: argparse.Namespace) -> int:
    if args.from_report:
        comp = _load_comparison(Path(args.from_report))
    else:
        if not args.baseline or not args.candidate:
            raise ValueError("Provide either `baseline candidate` JSONLs/suites or `--from-report`.")
        base = load_traces(resolve_suite_path(args.baseline))
        cand = load_traces(resolve_suite_path(args.candidate))
        comp = compare_runs(base, cand)
    rep = analyze_reasoning(comp, open_tag=args.open_tag, close_tag=args.close_tag)
    if args.format == "json":
        _write_or_print(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", args.out)
    else:
        _write_or_print(render_reasoning_md(rep, title=args.title), args.out)
    return 0


def _cmd_matrix(args: argparse.Namespace) -> int:
    matrix = build_matrix(args.inputs, score_dir=args.score_dir, pattern=args.pattern)
    if args.format == "json":
        _write_or_print(json.dumps(matrix, ensure_ascii=False, indent=2) + "\n", args.out)
    elif args.format == "html":
        links = json.loads(Path(args.links_json).read_text(encoding="utf-8-sig")) if args.links_json else None
        layer_scans: list[dict] = []
        for spec in args.layer_scan or []:
            if "=" in spec:
                lbl, path = spec.split("=", 1)
            else:
                lbl, path = Path(path_str := spec).stem, path_str
            rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            layer_scans.append({"label": lbl, "rows": rows})
        _write_or_print(
            render_matrix_html(matrix, title=args.title, xray_links=links, layer_scans=layer_scans),
            args.out,
        )
    else:
        _write_or_print(render_matrix_md(matrix), args.out)
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    pack = load_suite_pack(args.suite_pack) if args.suite_pack else None
    pack_gate = (pack or {}).get("gate") or {}
    if args.from_report:
        comp = _load_comparison(Path(args.from_report))
    else:
        if not args.baseline or not args.candidate:
            raise ValueError("Provide either `baseline candidate` JSONLs or `--from-report`.")
        base = load_traces(resolve_suite_path(args.baseline))
        cand = load_traces(resolve_suite_path(args.candidate))
        if args.autoscore:
            p_src = args.prompts or (pack["prompts_path"] if pack else None)
            prompts = load_prompts(resolve_suite_path(p_src)) if p_src else None
            score_traces(base, prompts)
            score_traces(cand, prompts)
        comp = compare_runs(base, cand)

    axis_limits: dict[str, float] = dict(pack_gate.get("max_axis_kl") or {})
    for item in args.max_axis_kl or []:
        if "=" not in item:
            raise ValueError(f"Invalid --max-axis-kl {item!r}; expected AXIS=FLOAT")
        ax, val = item.split("=", 1)
        axis_limits[ax.strip()] = float(val)

    base_acc = None
    cand_acc = None
    if args.base_score:
        sc = _parse_score_md(Path(args.base_score))
        base_acc = sc["accuracy"] if sc else None
    if args.cand_score:
        sc = _parse_score_md(Path(args.cand_score))
        cand_acc = sc["accuracy"] if sc else None

    result = evaluate_gate(
        comp,
        max_mean_kl=args.max_mean_kl if args.max_mean_kl is not None else pack_gate.get("max_mean_kl"),
        max_p95_kl=args.max_p95_kl if args.max_p95_kl is not None else pack_gate.get("max_p95_kl"),
        max_kl=args.max_kl if args.max_kl is not None else pack_gate.get("max_kl"),
        max_flip_rate=args.max_flip_rate if args.max_flip_rate is not None else pack_gate.get("max_flip_rate"),
        max_axis_kl=axis_limits or None,
        max_acc_drop_pp=args.max_acc_drop_pp if args.max_acc_drop_pp is not None else pack_gate.get("max_acc_drop_pp"),
        base_acc=base_acc,
        cand_acc=cand_acc,
        require_significant=bool(args.require_significant or pack_gate.get("require_significant", False)),
        alpha=args.alpha if args.alpha is not None else float(pack_gate.get("alpha", 0.05)),
    )
    if args.format == "json":
        _write_or_print(json.dumps(result, ensure_ascii=False, indent=2) + "\n", args.out)
    else:
        _write_or_print(render_gate_md(result, title=args.title), args.out)
    return 0 if result["passed"] else 1


def _cmd_layer_scan(args: argparse.Namespace) -> int:
    if args.preset and args.groups == "embed,first_4,middle,last_4,lm_head":
        groups = SCAN_PRESETS[args.preset]
    else:
        groups = tuple(g.strip() for g in args.groups.split(",") if g.strip())
    rows = run_layer_scan_hf(
        args.model,
        args.baseline,
        groups=groups,
        precision=args.precision,
        max_prompts=args.max_prompts,
        trust_remote_code=args.trust_remote_code,
    )
    title = f"facet Layer Sensitivity — {args.model} ({args.precision.upper()})"
    if args.json_out:
        save_layer_report(rows, args.json_out, fmt="json", title=title)
        print(f"wrote {args.json_out}")
    if args.out:
        save_layer_report(rows, args.out, fmt=args.format, title=title)
        print(f"wrote {args.out}")
    elif not args.json_out:
        if args.format == "json":
            sys.stdout.write(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
        else:
            sys.stdout.write(render_layer_report_md(rows, title=title))
    return 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    rows = json.loads(Path(args.scan_json).read_text(encoding="utf-8-sig"))
    rec = recommend_mixed_precision(
        rows,
        budget_mb=args.budget_mb,
        max_groups=args.max_groups,
        num_layers=args.num_layers,
    )
    if args.format == "json":
        _write_or_print(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", args.out)
    else:
        _write_or_print(render_recommend_md(rec, title=args.title), args.out)
    return 0


def _parse_run_spec(spec: str) -> tuple[str, str, str | None]:
    """Parse `label=tf[,free]` or `label:tf[:free]` safely for both POSIX and Windows paths."""
    err = f"Invalid --run spec {spec!r}; expected label=tf.jsonl[,free.jsonl] or label:tf.jsonl[:free.jsonl]"
    if "=" in spec:
        label, rest = spec.split("=", 1)
        fparts = rest.split(",", 1)
        tf_path = fparts[0]
        free_path = fparts[1] if len(fparts) == 2 and fparts[1] else None
        if not label or not tf_path:
            raise ValueError(err)
        return label, tf_path, free_path
    if ":" not in spec:
        raise ValueError(err)
    label, rest = spec.split(":", 1)
    split_idx = -1
    for i, ch in enumerate(rest):
        if ch == ":":
            is_drive = i == 1 and rest[0].isalpha() and i + 1 < len(rest) and rest[i + 1] in ("\\", "/")
            if not is_drive:
                split_idx = i
                break
    if split_idx != -1:
        tf_path = rest[:split_idx]
        free_path = rest[split_idx + 1 :] or None
    else:
        tf_path = rest
        free_path = None
    if not label or not tf_path:
        raise ValueError(err)
    return label, tf_path, free_path


def _cmd_recovery(args: argparse.Namespace) -> int:
    base = load_traces(resolve_suite_path(args.baseline))
    prompts = load_prompts(resolve_suite_path(args.prompts)) if args.prompts else None
    if prompts:
        score_traces(base, prompts)
    rows: list[dict] = []
    uniform_kl: float | None = None
    uniform_flip: float | None = None
    uniform_vram: float | None = None
    for spec in args.run:
        label, tf_path, free_path = _parse_run_spec(spec)
        cand_tf = load_traces(resolve_suite_path(tf_path))
        comp = compare_runs(base, cand_tf, label_base="base", label_cand=label)
        s = comp["summary"]
        free_acc = None
        if free_path:
            free_tr = load_traces(resolve_suite_path(free_path))
            sc = score_traces(free_tr, prompts) if prompts else score_traces(free_tr)
            free_acc = sc["accuracy"]
        if uniform_kl is None:
            uniform_kl = float(s["mean_kl"])
            uniform_flip = float(s["top1_flip_rate"])
            uniform_vram = float(s["cand_vram_mb"])
            kl_delta_pct = None
            flip_delta_pp = None
            extra_vram_mb = None
        else:
            kl_delta_pct = ((float(s["mean_kl"]) - uniform_kl) / uniform_kl * 100.0) if uniform_kl > 0 else 0.0
            flip_delta_pp = (float(s["top1_flip_rate"]) - uniform_flip) * 100.0
            extra_vram_mb = float(s["cand_vram_mb"]) - uniform_vram
        rows.append(
            {
                "model": comp["labels"]["model"].split("/")[-1],
                "config": label,
                "mean_kl": round(float(s["mean_kl"]), 6),
                "kl_delta_pct": round(kl_delta_pct, 1) if kl_delta_pct is not None else None,
                "p95_kl": round(float(s["p95_kl"]), 6),
                "max_kl": round(float(s["max_kl"]), 4),
                "flip_rate": round(float(s["top1_flip_rate"]), 6),
                "flips": int(s["top1_flips"]),
                "flip_delta_pp": round(flip_delta_pp, 2) if flip_delta_pp is not None else None,
                "free_gen_acc": round(free_acc, 4) if free_acc is not None else None,
                "vram_mb": round(float(s["cand_vram_mb"]), 1),
                "extra_vram_mb": round(extra_vram_mb, 1) if extra_vram_mb is not None else None,
            }
        )
    if args.format == "json":
        _write_or_print(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", args.out)
    else:
        _write_or_print(render_recovery_report_md(rows, title=args.title), args.out)
    return 0


def _cmd_lens(args: argparse.Namespace) -> int:
    if args.from_json:
        report = json.loads(Path(args.from_json).read_text(encoding="utf-8-sig"))
    else:
        if not args.model or not args.baseline or not args.candidate:
            raise SystemExit("facet lens requires either --from-json or (--model, --baseline, --candidate).")
        pids = [x.strip() for x in args.prompt_ids.split(",") if x.strip()] if args.prompt_ids else None
        report = run_logit_lens_hf(
            args.model,
            resolve_suite_path(args.baseline),
            resolve_suite_path(args.candidate),
            precision=args.precision,
            kv_cache=args.kv_cache,
            top_flips=args.top_flips,
            prompt_ids=pids,
            use_chat_template=not args.no_chat_template,
            trust_remote_code=args.trust_remote_code,
            kl_jump_threshold=args.kl_jump_threshold,
        )
    wrote_any = False
    if args.json_out:
        _write_or_print(json.dumps(report, ensure_ascii=False, indent=2) + "\n", args.json_out)
        wrote_any = True
    if args.md_out:
        _write_or_print(render_lens_md(report, title=args.title), args.md_out)
        wrote_any = True
    if args.html_out:
        _write_or_print(render_lens_html(report, title=args.title), args.html_out)
        wrote_any = True
    if not wrote_any:
        _write_or_print(render_lens_md(report, title=args.title), None)
    return 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    loaded = load_leaderboard(args.entries_dir)
    if args.validate and not loaded["valid"]:
        for err in loaded["errors"]:
            sys.stderr.write(f"ERROR: {err}\n")
        return 1
    entries = loaded["entries"]
    wrote = False
    if args.json_out:
        _write_or_print(json.dumps(loaded, ensure_ascii=False, indent=2) + "\n", args.json_out)
        wrote = True
    if args.md_out:
        _write_or_print(render_leaderboard_md(entries, title=args.title), args.md_out)
        wrote = True
    if args.html_out:
        _write_or_print(render_leaderboard_html(entries, title=args.title), args.html_out)
        wrote = True
    if not wrote:
        _write_or_print(render_leaderboard_md(entries, title=args.title), None)
    return 0 if (not args.validate or loaded["valid"]) else 1


def _cmd_vlm_audit(args: argparse.Namespace) -> int:
    if args.from_json:
        report = json.loads(Path(args.from_json).read_text(encoding="utf-8-sig"))
    else:
        if not args.model or not args.manifest:
            raise SystemExit("facet vlm-audit requires either --from-json or (--model and --manifest).")
        report = run_vlm_ablation_hf(
            args.model,
            args.manifest,
            max_new_tokens=args.max_new_tokens,
            trust_remote_code=args.trust_remote_code,
        )
    wrote = False
    if args.json_out:
        _write_or_print(json.dumps(report, ensure_ascii=False, indent=2) + "\n", args.json_out)
        wrote = True
    if args.md_out:
        _write_or_print(render_vlm_md(report, title=args.title), args.md_out)
        wrote = True
    if args.html_out:
        _write_or_print(render_vlm_html(report, title=args.title), args.html_out)
        wrote = True
    if not wrote:
        _write_or_print(render_vlm_md(report, title=args.title), None)
    return 0


def _cmd_moe_scan(args: argparse.Namespace) -> int:
    if args.from_json:
        report = json.loads(Path(args.from_json).read_text(encoding="utf-8-sig"))
    else:
        if not args.model or not args.prompts:
            raise SystemExit("facet moe-scan requires either --from-json or (--model and --prompts).")
        report = run_moe_router_scan_hf(
            args.model,
            resolve_suite_path(args.prompts),
            precision=args.precision,
            protect_routers=args.protect_routers,
            router_quant=args.router_quant,
            experts_quant=args.experts_quant,
            max_prompts=args.max_prompts,
            max_new_tokens=args.max_new_tokens,
            use_chat_template=not args.no_chat_template,
            trust_remote_code=args.trust_remote_code,
        )
    wrote = False
    if args.json_out:
        _write_or_print(json.dumps(report, ensure_ascii=False, indent=2) + "\n", args.json_out)
        wrote = True
    if args.md_out:
        _write_or_print(render_moe_md(report, title=args.title), args.md_out)
        wrote = True
    if args.html_out:
        _write_or_print(render_moe_html(report, title=args.title), args.html_out)
        wrote = True
    if not wrote:
        _write_or_print(render_moe_md(report, title=args.title), None)
    return 0


def _cmd_spec_check(args: argparse.Namespace) -> int:
    tgt = load_traces(resolve_suite_path(args.target))
    dft = load_traces(resolve_suite_path(args.draft))
    ks = [int(x.strip()) for x in str(args.ks).split(",") if x.strip()]
    report = analyze_speculative(tgt, dft, ks=ks, cost_ratio=args.cost_ratio)
    wrote = False
    if args.json_out:
        _write_or_print(json.dumps(report, ensure_ascii=False, indent=2) + "\n", args.json_out)
        wrote = True
    if args.md_out:
        _write_or_print(render_speculative_md(report, title=args.title), args.md_out)
        wrote = True
    if args.html_out:
        _write_or_print(render_speculative_html(report, title=args.title), args.html_out)
        wrote = True
    if not wrote:
        _write_or_print(render_speculative_md(report, title=args.title), None)
    return 0


def _cmd_tool_audit(args: argparse.Namespace) -> int:
    base_tr = load_traces(resolve_suite_path(args.baseline))
    cand_tr = load_traces(resolve_suite_path(args.candidate))
    prompts = load_prompts(resolve_suite_path(args.prompts)) if args.prompts else None
    cand_tf = load_traces(resolve_suite_path(args.cand_tf)) if args.cand_tf else None
    report = analyze_tool_calls(base_tr, cand_tr, prompts, cand_tf_traces=cand_tf)
    if args.format == "json":
        _write_or_print(json.dumps(report, ensure_ascii=False, indent=2) + "\n", args.out)
    else:
        _write_or_print(render_tool_report_md(report, title=args.title), args.out)
    return 0


def _cmd_playground(args: argparse.Namespace) -> int:
    preset_items: list[dict] = []
    if args.preset:
        for spec in args.preset:
            if "=" not in spec:
                raise SystemExit(f"Invalid --preset spec {spec!r}; expected LABEL=BASE_JSONL,CAND_JSONL[,LENS_JSON]")
            label, rest = spec.split("=", 1)
            parts = [p.strip() for p in rest.split(",") if p.strip()]
            if len(parts) < 2 or len(parts) > 3:
                raise SystemExit(f"Invalid --preset spec {spec!r}; expected LABEL=BASE_JSONL,CAND_JSONL[,LENS_JSON]")
            b_tr = load_traces(resolve_suite_path(parts[0]))
            c_tr = load_traces(resolve_suite_path(parts[1]))
            l_rep = json.loads(Path(parts[2]).read_text(encoding="utf-8-sig")) if len(parts) == 3 else None
            preset_items.append({"name": label.strip(), "base": b_tr, "cand": c_tr, "lens": l_rep})
    base_traces = load_traces(resolve_suite_path(args.demo_base)) if args.demo_base else None
    cand_traces = load_traces(resolve_suite_path(args.demo_cand)) if args.demo_cand else None
    lens_rep = json.loads(Path(args.demo_lens).read_text(encoding="utf-8-sig")) if args.demo_lens else None
    html_out = render_playground_html(
        demo_base_traces=base_traces,
        demo_cand_traces=cand_traces,
        demo_lens_report=lens_rep,
        presets=preset_items or None,
        title=args.title,
    )
    _write_or_print(html_out, args.out)
    return 0


def _cmd_run_api(args: argparse.Namespace) -> int:
    traces = run_api_trace(
        args.base_url,
        args.model,
        resolve_suite_path(args.prompts),
        args.out,
        precision=args.precision,
        backend=args.backend,
        max_new_tokens=args.max_new_tokens,
        top_k=args.top_k,
        teacher_forcing_from=resolve_suite_path(args.teacher_forcing_from) if args.teacher_forcing_from else None,
        use_chat_template=not args.no_chat_template,
        api_key=args.api_key,
        vram_mb=args.vram_mb,
        timeout=args.timeout,
    )
    print(f"saved {len(traces)} traces to {args.out}")
    return 0


def _cmd_run_hf(args: argparse.Namespace) -> int:
    traces = run_hf_trace(
        args.model,
        resolve_suite_path(args.prompts),
        args.out,
        precision=args.precision,
        max_new_tokens=args.max_new_tokens,
        top_k=args.top_k,
        teacher_forcing_from=resolve_suite_path(args.teacher_forcing_from) if args.teacher_forcing_from else None,
        use_chat_template=not args.no_chat_template,
        trust_remote_code=args.trust_remote_code,
        keep_fp16=args.keep_fp16,
        kv_cache=args.kv_cache,
    )
    print(f"saved {len(traces)} traces to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="facet",
        description="Korean LLM quantization collapse analyzer & interactive token-probability X-ray.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a diagnostic prompt JSONL suite (path or built-in alias).")
    p_val.add_argument("prompts")
    p_val.set_defaults(func=_cmd_validate)

    p_su = sub.add_parser("suites", help="List or resolve built-in suites bundled inside facet.")
    p_su.add_argument("--format", choices=["md", "json"], default="md")
    p_su.add_argument("--path", help="Print resolved filesystem path for a specific built-in suite alias.")
    p_su.set_defaults(func=_cmd_suites)

    p_dg = sub.add_parser("diagnose", help="Auto-diagnose quantization collapse & recommend concrete fixes.")
    p_dg.add_argument("baseline", nargs="?")
    p_dg.add_argument("candidate", nargs="?")
    p_dg.add_argument("--from-report", help="Existing compare JSON or X-ray HTML report.")
    p_dg.add_argument("--autoscore", action="store_true")
    p_dg.add_argument("--prompts")
    p_dg.add_argument("--base-score")
    p_dg.add_argument("--cand-score")
    p_dg.add_argument("--title", default="facet Automated Diagnosis")
    p_dg.add_argument("--format", choices=["md", "json"], default="md")
    p_dg.add_argument("--out")
    p_dg.set_defaults(func=_cmd_diagnose)

    p_au = sub.add_parser("audit", help="One-command end-to-end audit (compare + X-ray + diagnose + gate + matrix).")
    p_au.add_argument("--out-dir", required=True, help="Directory to write audit reports and dashboards.")
    p_au.add_argument("--baseline", help="Offline mode: baseline trace JSONL path or built-in alias.")
    p_au.add_argument("--candidate", action="append", help="Offline mode: repeatable label=tf.jsonl[,free.jsonl].")
    p_au.add_argument("--model", help="Live GPU mode: HuggingFace model ID.")
    p_au.add_argument("--suite", default="ko_v2", help="Live GPU mode: built-in suite alias (default: ko_v2).")
    p_au.add_argument("--prompts", help="Prompt suite path or built-in alias (overrides --suite).")
    p_au.add_argument("--baseline-precision", choices=["fp16", "bf16"], default="fp16")
    p_au.add_argument("--precisions", default="int8,nf4", help="Comma-separated candidate precisions for live GPU mode.")
    p_au.add_argument("--kv-cache", choices=["none", "int8", "int4", "int4_sink", "int4_kivi", "int4_kivi_sink"], default="none")
    p_au.add_argument("--keep-fp16")
    p_au.add_argument("--max-new-tokens", type=int, default=64)
    p_au.add_argument("--trust-remote-code", action="store_true")
    p_au.add_argument("--label-base")
    p_au.add_argument("--kl-threshold", type=float, default=0.25)
    p_au.add_argument("--max-mean-kl", type=float)
    p_au.add_argument("--max-p95-kl", type=float)
    p_au.add_argument("--max-kl", type=float)
    p_au.add_argument("--max-flip-rate", type=float)
    p_au.add_argument("--max-axis-kl", action="append")
    p_au.add_argument("--max-acc-drop-pp", type=float)
    p_au.add_argument("--require-significant", action="store_true", help="Only fail acc_drop_pp when McNemar p < --alpha.")
    p_au.add_argument("--alpha", type=float, help="Significance level for --require-significant (default: 0.05).")
    p_au.add_argument("--suite-pack", help="Custom JSON suite pack manifest carrying prompts and default gate limits.")
    p_au.add_argument("--layer-scan", action="append", help="Repeatable label=scan.json for matrix heatmap.")
    p_au.add_argument("--title", default="facet Audit Report")
    p_au.set_defaults(func=_cmd_audit)

    p_sc = sub.add_parser("score", help="Score model trace JSONL outputs per Korean diagnostic axis.")
    p_sc.add_argument("traces")
    p_sc.add_argument("--prompts", help="Optional prompt JSONL carrying accepted variants and metadata.")
    p_sc.add_argument("--write", help="Optional output path to persist updated traces with `passed`.")
    p_sc.add_argument("--format", choices=["md", "json"], default="md")
    p_sc.add_argument("--out")
    p_sc.set_defaults(func=_cmd_score)

    p_cmp = sub.add_parser("compare", help="Compare baseline and quantized trace JSONL files.")
    p_cmp.add_argument("baseline")
    p_cmp.add_argument("candidate")
    p_cmp.add_argument("--label-a")
    p_cmp.add_argument("--label-b")
    p_cmp.add_argument("--kl-threshold", type=float, default=0.25)
    p_cmp.add_argument("--autoscore", action="store_true", help="Compute axis accuracy before comparing.")
    p_cmp.add_argument("--prompts", help="Optional prompt JSONL used with --autoscore.")
    p_cmp.add_argument("--format", choices=["md", "json"], default="md")
    p_cmp.add_argument("--out")
    p_cmp.set_defaults(func=_cmd_compare)

    p_xr = sub.add_parser("xray", help="Render standalone interactive HTML token-probability X-ray.")
    p_xr.add_argument("baseline")
    p_xr.add_argument("candidate")
    p_xr.add_argument("--label-a")
    p_xr.add_argument("--label-b")
    p_xr.add_argument("--kl-threshold", type=float, default=0.25)
    p_xr.add_argument("--autoscore", action="store_true", help="Compute axis accuracy before rendering.")
    p_xr.add_argument("--prompts", help="Optional prompt JSONL used with --autoscore.")
    p_xr.add_argument("--title")
    p_xr.add_argument("--out", required=True)
    p_xr.set_defaults(func=_cmd_xray)

    p_rs = sub.add_parser("reasoning", help="Analyze <think> reasoning vs final-answer KL divergence & flips.")
    p_rs.add_argument("baseline", nargs="?")
    p_rs.add_argument("candidate", nargs="?")
    p_rs.add_argument("--from-report", help="Existing compare JSON or X-ray HTML report.")
    p_rs.add_argument("--open-tag", default="<think>")
    p_rs.add_argument("--close-tag", default="</think>")
    p_rs.add_argument("--title", default="facet Reasoning <think> Analysis")
    p_rs.add_argument("--format", choices=["md", "json"], default="md")
    p_rs.add_argument("--out")
    p_rs.set_defaults(func=_cmd_reasoning)

    p_ln = sub.add_parser("lens", help="Token-level Logit-Lens layer attribution for quantization flips.")
    p_ln.add_argument("--from-json", help="Offline mode: render MD/HTML from an existing lens JSON report.")
    p_ln.add_argument("--model", help="HuggingFace model ID for GPU Logit-Lens.")
    p_ln.add_argument("--baseline", help="Baseline FP16 trace JSONL with token_id values.")
    p_ln.add_argument("--candidate", help="Candidate teacher-forced trace JSONL to select top flips.")
    p_ln.add_argument("--precision", choices=["fp16", "bf16", "int8", "nf4"], default="nf4")
    p_ln.add_argument(
        "--kv-cache",
        choices=["none", "int8", "int4", "int4_sink", "int4_kivi", "int4_kivi_sink"],
        default="none",
    )
    p_ln.add_argument("--top-flips", type=int, default=6)
    p_ln.add_argument("--prompt-ids", help="Optional comma-separated prompt ID filter.")
    p_ln.add_argument("--kl-jump-threshold", type=float, default=0.25)
    p_ln.add_argument("--no-chat-template", action="store_true")
    p_ln.add_argument("--trust-remote-code", action="store_true")
    p_ln.add_argument("--title")
    p_ln.add_argument("--json-out")
    p_ln.add_argument("--md-out")
    p_ln.add_argument("--html-out")
    p_ln.set_defaults(func=_cmd_lens)

    p_pg = sub.add_parser("playground", help="Emit zero-install client-side HTML quantization playground.")
    p_pg.add_argument("--out", required=True, help="Output standalone HTML path.")
    p_pg.add_argument("--demo-base", help="Optional baseline trace JSONL to embed as built-in demo.")
    p_pg.add_argument("--demo-cand", help="Optional candidate trace JSONL to embed as built-in demo.")
    p_pg.add_argument("--demo-lens", help="Optional `facet lens --json-out` JSON to embed in Logit-Lens tab.")
    p_pg.add_argument(
        "--preset",
        action="append",
        help="Repeatable preset: LABEL=BASE_JSONL,CAND_JSONL[,LENS_JSON].",
    )
    p_pg.add_argument("--title", default="facet Playground — Zero-Install LLM Quantization X-Ray")
    p_pg.set_defaults(func=_cmd_playground)

    p_ta = sub.add_parser("tool-audit", help="Audit Agent Tool-Calling schema regressions & failure taxonomy.")
    p_ta.add_argument("baseline", help="Baseline free-gen trace JSONL.")
    p_ta.add_argument("candidate", help="Candidate free-gen trace JSONL.")
    p_ta.add_argument("--prompts", default="tool_v1", help="Prompt suite alias or JSONL path (default: tool_v1).")
    p_ta.add_argument("--cand-tf", help="Optional candidate teacher-forced JSONL for tool-name vs args KL split.")
    p_ta.add_argument("--title", help="Optional custom report title.")
    p_ta.add_argument("--format", choices=["md", "json"], default="md")
    p_ta.add_argument("--out")
    p_ta.set_defaults(func=_cmd_tool_audit)

    p_lb = sub.add_parser("leaderboard", help="Validate and render the Community Quantization Safety Leaderboard.")
    p_lb.add_argument("entries_dir", help="Directory containing *.json leaderboard entry files.")
    p_lb.add_argument("--validate", action="store_true", help="Exit 1 if any entry fails schema validation.")
    p_lb.add_argument("--title", help="Optional custom title.")
    p_lb.add_argument("--md-out")
    p_lb.add_argument("--html-out")
    p_lb.add_argument("--json-out")
    p_lb.set_defaults(func=_cmd_leaderboard)

    p_vlm = sub.add_parser("vlm-audit", help="Run 4-way Vision-vs-LLM quantization ablation on a multimodal VLM.")
    p_vlm.add_argument("--from-json", help="Offline mode: render MD/HTML from an existing vlm-audit JSON report.")
    p_vlm.add_argument("--model", help="HuggingFace VLM ID (e.g. Qwen/Qwen2.5-VL-3B-Instruct).")
    p_vlm.add_argument("--manifest", help="JSONL manifest with image/prompt/expected/task entries.")
    p_vlm.add_argument("--max-new-tokens", type=int, default=48)
    p_vlm.add_argument("--trust-remote-code", action="store_true")
    p_vlm.add_argument("--title", help="Optional custom title.")
    p_vlm.add_argument("--json-out")
    p_vlm.add_argument("--md-out")
    p_vlm.add_argument("--html-out")
    p_vlm.set_defaults(func=_cmd_vlm_audit)

    p_moe = sub.add_parser("moe-scan", help="Scan MoE router collapse, expert flip rates & Top-k Jaccard stability.")
    p_moe.add_argument("--from-json", help="Offline mode: render MD/HTML from an existing moe-scan JSON report.")
    p_moe.add_argument("--model", help="HuggingFace MoE model ID (e.g. ibm-granite/granite-3.1-1b-a400m-instruct).")
    p_moe.add_argument("--prompts", help="Prompt suite alias or JSONL path (e.g. en_v2).")
    p_moe.add_argument(
        "--precision",
        choices=["fp16", "bf16", "int8", "nf4", "torchao_int4", "torchao_int8", "hqq_int4"],
        default="nf4",
    )
    p_moe.add_argument("--protect-routers", action="store_true", help="Keep router weights in FP16.")
    p_moe.add_argument("--router-quant", choices=["none", "int8", "int4"], default="none", help="Fake-quantize TopKRouter weights (group-128).")
    p_moe.add_argument("--experts-quant", choices=["none", "int8", "int4"], default="none", help="Fake-quantize fused 3D expert tensors (group-128).")
    p_moe.add_argument("--max-prompts", type=int, default=18)
    p_moe.add_argument("--max-new-tokens", type=int, default=32)
    p_moe.add_argument("--no-chat-template", action="store_true")
    p_moe.add_argument("--trust-remote-code", action="store_true")
    p_moe.add_argument("--title", help="Optional custom title.")
    p_moe.add_argument("--json-out")
    p_moe.add_argument("--md-out")
    p_moe.add_argument("--html-out")
    p_moe.set_defaults(func=_cmd_moe_scan)

    p_sp = sub.add_parser("spec-check", help="Analyze Speculative Decoding acceptance & speedup compatibility.")
    p_sp.add_argument("target", help="Target model trace JSONL.")
    p_sp.add_argument("draft", help="Draft model teacher-forced trace JSONL aligned to target.")
    p_sp.add_argument("--ks", default="4,5,8", help="Comma-separated draft lengths K (default: 4,5,8).")
    p_sp.add_argument("--cost-ratio", type=float, default=0.15, help="Draft/target step cost ratio c (default: 0.15).")
    p_sp.add_argument("--title", help="Optional custom title.")
    p_sp.add_argument("--md-out")
    p_sp.add_argument("--html-out")
    p_sp.add_argument("--json-out")
    p_sp.set_defaults(func=_cmd_spec_check)

    p_mat = sub.add_parser("matrix", help="Aggregate multiple comparison HTML/JSON files into a matrix dashboard.")
    p_mat.add_argument("inputs", nargs="+", help="Report files or directories containing *_fp16_vs_*.html.")
    p_mat.add_argument("--pattern", default="*_v1_fp16_vs_*.html", help="Glob used when scanning a directory.")
    p_mat.add_argument("--score-dir", help="Optional directory containing *_score.md files.")
    p_mat.add_argument("--format", choices=["md", "json", "html"], default="md")
    p_mat.add_argument("--title", default="facet Matrix — Korean LLM Quantization Comparison")
    p_mat.add_argument("--links-json", help="Optional JSON mapping source_file -> live X-ray URL.")
    p_mat.add_argument("--layer-scan", action="append", help="Repeatable `label=scan.json` to embed Layer Sensitivity Heatmap.")
    p_mat.add_argument("--out")
    p_mat.set_defaults(func=_cmd_matrix)

    p_gate = sub.add_parser("gate", help="CI regression gate: exits 0 on pass, 1 on threshold violation.")
    p_gate.add_argument("baseline", nargs="?")
    p_gate.add_argument("candidate", nargs="?")
    p_gate.add_argument("--from-report", help="Existing compare JSON or X-ray HTML report.")
    p_gate.add_argument("--autoscore", action="store_true")
    p_gate.add_argument("--prompts")
    p_gate.add_argument("--max-mean-kl", type=float)
    p_gate.add_argument("--max-p95-kl", type=float)
    p_gate.add_argument("--max-kl", type=float)
    p_gate.add_argument("--max-flip-rate", type=float, help="Maximum allowed top-1 flip rate fraction (e.g. 0.05 = 5%%).")
    p_gate.add_argument("--max-axis-kl", action="append", help="Repeatable AXIS=FLOAT limit (e.g. citation=0.20).")
    p_gate.add_argument("--base-score", help="Optional baseline *_score.md for --max-acc-drop-pp.")
    p_gate.add_argument("--cand-score", help="Optional candidate *_score.md for --max-acc-drop-pp.")
    p_gate.add_argument("--max-acc-drop-pp", type=float)
    p_gate.add_argument("--require-significant", action="store_true", help="Only fail acc_drop_pp when McNemar p < --alpha.")
    p_gate.add_argument("--alpha", type=float, help="Significance level for --require-significant (default: 0.05).")
    p_gate.add_argument("--suite-pack", help="Custom JSON suite pack manifest carrying prompts and default gate limits.")
    p_gate.add_argument("--title", default="facet CI Regression Gate")
    p_gate.add_argument("--format", choices=["md", "json"], default="md")
    p_gate.add_argument("--out")
    p_gate.set_defaults(func=_cmd_gate)

    p_ls = sub.add_parser("layer-scan", help="Measure KL recovery when keeping one layer group in FP16 (GPU).")
    p_ls.add_argument("--model", required=True)
    p_ls.add_argument("--baseline", required=True, help="Baseline FP16 trace JSONL with token_id values.")
    p_ls.add_argument("--groups", default="embed,first_4,middle,last_4,lm_head")
    p_ls.add_argument("--preset", choices=sorted(SCAN_PRESETS.keys()), help="Named scan preset (blocks or projections).")
    p_ls.add_argument("--precision", choices=["int8", "nf4"], default="nf4")
    p_ls.add_argument("--max-prompts", type=int, default=24)
    p_ls.add_argument("--trust-remote-code", action="store_true")
    p_ls.add_argument("--format", choices=["md", "json"], default="md")
    p_ls.add_argument("--json-out", help="Optional path to also write JSON scan output alongside --out.")
    p_ls.add_argument("--out")
    p_ls.set_defaults(func=_cmd_layer_scan)

    p_rec_opt = sub.add_parser("recommend", help="Recommend Pareto-optimal --keep-fp16 recipe within a VRAM budget.")
    p_rec_opt.add_argument("scan_json", help="JSON report produced by `facet layer-scan --json-out`.")
    p_rec_opt.add_argument("--budget-mb", type=float, required=True, help="Maximum extra FP16 weight VRAM budget in MB.")
    p_rec_opt.add_argument("--max-groups", type=int, default=3)
    p_rec_opt.add_argument("--num-layers", type=int, help="Optional transformer layer count for exact overlap & llama.cpp regex.")
    p_rec_opt.add_argument("--title", default="facet Mixed-Precision Recommendation")
    p_rec_opt.add_argument("--format", choices=["md", "json"], default="md")
    p_rec_opt.add_argument("--out")
    p_rec_opt.set_defaults(func=_cmd_recommend)

    p_rec = sub.add_parser("recovery", help="Compare uniform vs mixed-precision quantized runs.")
    p_rec.add_argument("--baseline", required=True, help="Full-precision baseline trace JSONL.")
    p_rec.add_argument(
        "--run",
        action="append",
        required=True,
        help="Repeatable spec: label=tf.jsonl[,free.jsonl] or label:tf.jsonl[:free.jsonl] (first --run is uniform reference).",
    )
    p_rec.add_argument("--prompts", help="Optional prompt JSONL used to score free-gen runs.")
    p_rec.add_argument("--title", default="facet Mixed-Precision Recovery Report")
    p_rec.add_argument("--format", choices=["md", "json"], default="md")
    p_rec.add_argument("--out")
    p_rec.set_defaults(func=_cmd_recovery)

    p_api = sub.add_parser("run-api", help="Run GGUF/llama-server or OpenAI-compatible logprobs API (zero deps).")
    p_api.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8080")
    p_api.add_argument("--model", required=True, help="Model label stored in traces.")
    p_api.add_argument("--precision", default="api", help="e.g. bf16, q8_0, q5_k_m, q4_k_m, iq4_xs_ko")
    p_api.add_argument("--backend", choices=["llama-cpp", "openai", "vllm", "ollama"], default="llama-cpp")
    p_api.add_argument("--prompts", required=True, help="Path to diagnostic prompt JSONL.")
    p_api.add_argument("--teacher-forcing-from", help="Align token positions to a baseline trace JSONL (llama-cpp or vllm backend).")
    p_api.add_argument("--no-chat-template", action="store_true")
    p_api.add_argument("--api-key")
    p_api.add_argument("--vram-mb", type=float, default=0.0, help="Optional measured server VRAM in MB.")
    p_api.add_argument("--max-new-tokens", type=int, default=64)
    p_api.add_argument("--top-k", type=int, default=5)
    p_api.add_argument("--timeout", type=float, default=180.0)
    p_api.add_argument("--out", required=True)
    p_api.set_defaults(func=_cmd_run_api)

    p_run = sub.add_parser("run-hf", help="Run HuggingFace model locally (requires `pip install -e .[gpu]`).")
    p_run.add_argument("--model", required=True, help="e.g. Qwen/Qwen2.5-3B-Instruct or LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct")
    p_run.add_argument("--prompts", required=True, help="Path to diagnostic prompt JSONL.")
    p_run.add_argument("--precision", choices=["fp16", "bf16", "int8", "nf4"], default="fp16")
    p_run.add_argument("--keep-fp16", help="Comma-separated layer groups/prefixes kept in FP16 (e.g. first_4 or first_4,last_4).")
    p_run.add_argument(
        "--kv-cache",
        choices=["none", "int8", "int4", "int4_sink", "int4_kivi", "int4_kivi_sink"],
        default="none",
        help="Simulate KV-cache quantization (int8, int4, int4_sink, int4_kivi, int4_kivi_sink).",
    )
    p_run.add_argument("--teacher-forcing-from", help="Align token positions to a baseline FP16 trace JSONL.")
    p_run.add_argument("--no-chat-template", action="store_true", help="Send raw prompt text without chat template.")
    p_run.add_argument("--trust-remote-code", action="store_true", help="Allow HuggingFace custom model code (needed for older transformers with EXAONE).")
    p_run.add_argument("--max-new-tokens", type=int, default=96)
    p_run.add_argument("--top-k", type=int, default=5)
    p_run.add_argument("--out", required=True)
    p_run.set_defaults(func=_cmd_run_hf)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
