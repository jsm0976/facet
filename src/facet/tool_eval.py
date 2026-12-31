"""Agent / Tool-Calling quantization collapse analyzer for facet (v2.1.0).

Pure Python standard library — zero runtime dependencies.
Parses JSON tool calls (including `<tool_call>` wrappers and `<think>` blocks),
classifies exact schema failure modes (`wrong_tool_name`, `wrong_arg_type`,
`missing_required_arg`, `unexpected_arg`, `spurious_tool_call`, etc.), and
computes paired exact McNemar significance between baseline and candidate runs.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

from facet.divergence import compare_token
from facet.schemas import PromptTrace
from facet.stats import mcnemar_exact

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_TOOL_TAG_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

ERROR_TYPES = (
    "valid_call",
    "invalid_json",
    "missing_tool_wrapper",
    "spurious_tool_call",
    "wrong_tool_name",
    "missing_required_arg",
    "unexpected_arg",
    "wrong_arg_type",
    "wrong_arg_value",
)


def _extract_first_json_object(text: str) -> Any | None:
    stripped = text.strip()
    candidates: list[str] = []
    for m in _TOOL_TAG_RE.finditer(stripped):
        candidates.append(m.group(1).strip())
    for m in _FENCE_RE.finditer(stripped):
        candidates.append(m.group(1).strip())
    candidates.append(stripped)
    b0 = stripped.find("{")
    b1 = stripped.rfind("}")
    if 0 <= b0 < b1:
        candidates.append(stripped[b0 : b1 + 1])

    for cand in candidates:
        if not cand:
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def parse_tool_call(text: str) -> tuple[dict[str, Any] | None, str]:
    """Extract normalized `{"name": str|None, "arguments": dict}` from model text.

    Returns `(parsed_dict, status)` where `status` is `"ok"`, `"invalid_json"`,
    or `"missing_tool_wrapper"`.
    """
    raw = (text or "").strip()
    if not raw:
        return None, "invalid_json"
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    if cleaned:
        raw = cleaned

    obj = _extract_first_json_object(raw)
    if obj is None:
        return None, "invalid_json"

    if "name" in obj:
        name = obj["name"]
        args = obj.get("arguments", obj.get("args", {}))
    elif "tool" in obj:
        name = obj["tool"]
        args = obj.get("args", obj.get("arguments", {}))
    else:
        return None, "missing_tool_wrapper"

    if name is not None and not isinstance(name, str):
        return None, "missing_tool_wrapper"
    if isinstance(args, str):
        try:
            parsed_args = json.loads(args)
            if isinstance(parsed_args, dict):
                args = parsed_args
        except json.JSONDecodeError:
            return None, "missing_tool_wrapper"
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None, "missing_tool_wrapper"

    norm_name = name.strip() if isinstance(name, str) else None
    if norm_name == "" or (isinstance(norm_name, str) and norm_name.lower() in {"null", "none", "no_tool"}):
        norm_name = None
    return {"name": norm_name, "arguments": args}, "ok"


def _matches_type(val: Any, expected_type: str) -> bool:
    t = expected_type.lower().strip()
    if t == "bool":
        return type(val) is bool
    if t == "int":
        return type(val) is int
    if t == "float":
        return type(val) in (int, float)
    if t == "str":
        return type(val) is str
    if t == "list":
        return type(val) is list
    if t == "list[str]":
        return type(val) is list and all(type(x) is str for x in val)
    if t == "list[int]":
        return type(val) is list and all(type(x) is int for x in val)
    if t == "dict":
        return type(val) is dict
    return True


def _values_equal(actual: Any, expected: Any) -> bool:
    if type(expected) is bool or type(actual) is bool:
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(float(actual) - float(expected)) <= 1e-9
    if isinstance(expected, str) and isinstance(actual, str):
        return actual.strip() == expected.strip()
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(_values_equal(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, dict) and isinstance(actual, dict):
        return set(expected.keys()) == set(actual.keys()) and all(_values_equal(actual[k], expected[k]) for k in expected)
    return actual == expected


def diagnose_tool_output(
    output: str,
    expected: str,
    *,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a tool-call output against expected schema and classify failure mode."""
    m = dict(meta or {})
    parsed, status = parse_tool_call(output)
    if parsed is None:
        return {"passed": False, "error_type": status, "detail": status, "parsed": None}

    expect_no_tool = bool(m.get("expect_no_tool"))
    exp_name = m.get("expected_name")
    exp_args = m.get("expected_args")
    req_args = m.get("required_args")
    allowed_args = m.get("allowed_args")
    arg_types = m.get("arg_types") or {}

    if exp_name is None and not expect_no_tool and expected:
        exp_parsed, exp_status = parse_tool_call(expected)
        if exp_status == "ok" and exp_parsed is not None:
            if exp_parsed["name"] is None:
                expect_no_tool = True
            else:
                exp_name = exp_parsed["name"]
                if exp_args is None:
                    exp_args = exp_parsed["arguments"]

    got_name = parsed["name"]
    got_args = parsed["arguments"]

    if expect_no_tool:
        if got_name is None:
            return {"passed": True, "error_type": "valid_call", "detail": "correctly abstained from tool call", "parsed": parsed}
        return {"passed": False, "error_type": "spurious_tool_call", "detail": f"called {got_name!r} when no tool expected", "parsed": parsed}

    if got_name is None or (exp_name is not None and got_name != exp_name):
        return {"passed": False, "error_type": "wrong_tool_name", "detail": f"got {got_name!r}, expected {exp_name!r}", "parsed": parsed}

    if req_args is None and isinstance(exp_args, dict):
        req_args = list(exp_args.keys())
    if req_args:
        missing = [k for k in req_args if k not in got_args]
        if missing:
            return {"passed": False, "error_type": "missing_required_arg", "detail": f"missing keys: {missing}", "parsed": parsed}

    if allowed_args is not None:
        extra = [k for k in got_args.keys() if k not in set(allowed_args)]
        if extra:
            return {"passed": False, "error_type": "unexpected_arg", "detail": f"unexpected keys: {extra}", "parsed": parsed}

    if arg_types:
        for k, tname in arg_types.items():
            if k in got_args and not _matches_type(got_args[k], str(tname)):
                return {
                    "passed": False,
                    "error_type": "wrong_arg_type",
                    "detail": f"{k}={got_args[k]!r} ({type(got_args[k]).__name__}), expected {tname}",
                    "parsed": parsed,
                }

    if isinstance(exp_args, dict):
        for k, ev in exp_args.items():
            if k not in got_args:
                return {"passed": False, "error_type": "missing_required_arg", "detail": f"missing key {k!r}", "parsed": parsed}
            if type(got_args[k]) is not type(ev) and not (
                isinstance(ev, float) and type(got_args[k]) is int
            ):
                return {
                    "passed": False,
                    "error_type": "wrong_arg_type",
                    "detail": f"{k}={got_args[k]!r} ({type(got_args[k]).__name__}), expected {type(ev).__name__}",
                    "parsed": parsed,
                }
            if not _values_equal(got_args[k], ev):
                return {
                    "passed": False,
                    "error_type": "wrong_arg_value",
                    "detail": f"{k}={got_args[k]!r}, expected {ev!r}",
                    "parsed": parsed,
                }

    return {"passed": True, "error_type": "valid_call", "detail": "ok", "parsed": parsed}


def analyze_tool_calls(
    base_traces: Sequence[PromptTrace],
    cand_traces: Sequence[PromptTrace],
    prompts: Sequence[Mapping[str, Any]] | None = None,
    *,
    cand_tf_traces: Sequence[PromptTrace] | None = None,
) -> dict[str, Any]:
    """Compare baseline vs candidate Agent Tool-Calling traces with failure taxonomy & McNemar test."""
    prompt_map = {str(p["id"]): dict(p) for p in (prompts or [])}
    cand_map = {t.id: t for t in cand_traces}
    tf_map = {t.id: t for t in (cand_tf_traces or [])}

    base_errs: Counter[str] = Counter()
    cand_errs: Counter[str] = Counter()
    subtypes: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "base_ok": 0, "cand_ok": 0})
    items: list[dict[str, Any]] = []

    b_ok_total = 0
    c_ok_total = 0
    n01 = 0  # base pass, cand fail
    n10 = 0  # base fail, cand pass
    n11 = 0
    n00 = 0

    name_kls: list[float] = []
    arg_kls: list[float] = []

    shared = [bt for bt in base_traces if bt.id in cand_map]
    for bt in shared:
        ct = cand_map[bt.id]
        pm = prompt_map.get(bt.id, {})
        meta = dict(pm.get("meta") or bt.meta or {})
        expected = str(pm.get("expected") or bt.expected or "")
        subtype = str(meta.get("subtype") or "general")

        b_diag = diagnose_tool_output(bt.output, expected, meta=meta)
        c_diag = diagnose_tool_output(ct.output, expected, meta=meta)
        b_errs_k = b_diag["error_type"]
        c_errs_k = c_diag["error_type"]
        base_errs[b_errs_k] += 1
        cand_errs[c_errs_k] += 1

        bp = bool(b_diag["passed"])
        cp = bool(c_diag["passed"])
        b_ok_total += int(bp)
        c_ok_total += int(cp)
        subtypes[subtype]["n"] += 1
        subtypes[subtype]["base_ok"] += int(bp)
        subtypes[subtype]["cand_ok"] += int(cp)
        if bp and cp:
            n11 += 1
        elif bp and not cp:
            n01 += 1
        elif not bp and cp:
            n10 += 1
        else:
            n00 += 1

        if bt.id in tf_map:
            tf_t = tf_map[bt.id]
            n_tok = min(len(bt.tokens), len(tf_t.tokens))
            buf = ""
            for ti in range(n_tok):
                td = compare_token(bt.tokens[ti], tf_t.tokens[ti])
                buf += bt.tokens[ti].token
                if "arguments" in buf or '"args"' in buf:
                    arg_kls.append(float(td["kl"]))
                else:
                    name_kls.append(float(td["kl"]))

        items.append(
            {
                "id": bt.id,
                "subtype": subtype,
                "base_passed": bp,
                "cand_passed": cp,
                "base_error": b_errs_k,
                "cand_error": c_errs_k,
                "cand_detail": c_diag["detail"],
            }
        )

    n = len(shared)
    b_rate = (b_ok_total / n) if n else 0.0
    c_rate = (c_ok_total / n) if n else 0.0
    mc = mcnemar_exact(n11, n01, n10, n00)

    model_label = shared[0].model if shared else "unknown"
    base_label = shared[0].precision if shared else "fp16"
    cand_label = cand_map[shared[0].id].precision if shared else "quant"
    if shared and cand_map[shared[0].id].meta.get("kv_cache"):
        cand_label = f"{cand_label}+kv_{cand_map[shared[0].id].meta['kv_cache']}"

    return {
        "model": model_label,
        "base_label": base_label,
        "cand_label": cand_label,
        "total": n,
        "base_passed": b_ok_total,
        "cand_passed": c_ok_total,
        "base_pass_rate": round(b_rate, 6),
        "cand_pass_rate": round(c_rate, 6),
        "delta_pp": round((c_rate - b_rate) * 100.0, 2),
        "mcnemar": mc,
        "base_errors": dict(base_errs),
        "cand_errors": dict(cand_errs),
        "subtypes": {
            k: {
                "n": v["n"],
                "base_ok": v["base_ok"],
                "cand_ok": v["cand_ok"],
                "base_acc": round(v["base_ok"] / max(1, v["n"]), 4),
                "cand_acc": round(v["cand_ok"] / max(1, v["n"]), 4),
            }
            for k, v in sorted(subtypes.items())
        },
        "token_kl_split": {
            "tool_name_mean_kl": round(sum(name_kls) / len(name_kls), 6) if name_kls else None,
            "arguments_mean_kl": round(sum(arg_kls) / len(arg_kls), 6) if arg_kls else None,
            "tool_name_tokens": len(name_kls),
            "arguments_tokens": len(arg_kls),
        },
        "items": items,
    }


def render_tool_report_md(report: Mapping[str, Any], *, title: str | None = None) -> str:
    """Render a concise Markdown Agent Tool-Calling quantization audit report."""
    heading = title or f"facet Tool-Calling Audit — {report['model']} ({report['base_label']} → {report['cand_label']})"
    mc = report["mcnemar"]
    lines = [
        f"# {heading}",
        "",
        f"- **Model:** `{report['model']}` (`{report['base_label']}` → `{report['cand_label']}`) · **Prompts:** `{report['total']}`",
        f"- **Pass Rate:** `{report['base_pass_rate'] * 100:.1f}%` (`{report['base_passed']}/{report['total']}`) → **`{report['cand_pass_rate'] * 100:.1f}%`** (`{report['cand_passed']}/{report['total']}`, **`{report['delta_pp']:+.2f} pp`**)",
        f"- **Exact McNemar:** `p = {mc['p_value']:.4f}` (`discordant: {mc.get('base_only', 0)} regressions / {mc.get('cand_only', 0)} fixes`, significant: `{mc['significant']}`)",
    ]
    split = report.get("token_kl_split") or {}
    if split.get("tool_name_mean_kl") is not None or split.get("arguments_mean_kl") is not None:
        lines.append(
            f"- **KL Split (Tool Name vs Arguments):** name `{split.get('tool_name_mean_kl', 0.0):.4f}` ({split.get('tool_name_tokens', 0)} tok) · "
            f"args `{split.get('arguments_mean_kl', 0.0):.4f}` ({split.get('arguments_tokens', 0)} tok)"
        )
    lines += [
        "",
        "## Error Taxonomy",
        "",
        "| Failure Mode | Base | Cand | Δ |",
        "| --- | ---: | ---: | ---: |",
    ]
    for et in ERROR_TYPES:
        b = int(report["base_errors"].get(et, 0))
        c = int(report["cand_errors"].get(et, 0))
        if b or c or et == "valid_call":
            lines.append(f"| `{et}` | {b} | {c} | {c - b:+d} |")

    lines += [
        "",
        "## Breakdown by Subtype",
        "",
        "| Subtype | n | Base Acc | Cand Acc | Δ |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for st, v in (report.get("subtypes") or {}).items():
        d_pp = (v["cand_acc"] - v["base_acc"]) * 100.0
        lines.append(
            f"| `{st}` | {v['n']} | {v['base_acc'] * 100:.1f}% ({v['base_ok']}/{v['n']}) | "
            f"{v['cand_acc'] * 100:.1f}% ({v['cand_ok']}/{v['n']}) | {d_pp:+.1f} pp |"
        )
    return "\n".join(lines) + "\n"
