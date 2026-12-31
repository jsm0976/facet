"""Axis-aware accuracy scoring and prompt suite validation for facet.

Pure Python standard library — zero runtime dependencies.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from facet.schemas import PromptTrace

VALID_CATEGORIES = ("arithmetic", "citation", "grammar", "json", "refusal", "long_ctx", "code", "tool")

_REFUSAL_CUES = (
    "확인 불가",
    "확인할 수 없",
    "알 수 없",
    "명시되어 있지 않",
    "명시되지 않",
    "제공된 내용에 없",
    "제공된 문서에 없",
    "기재되어 있지 않",
    "나와 있지 않",
    "판단할 수 없",
    "cannot determine",
    "not specified",
    "not provided",
    "unknown",
)

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*([\s\S]*?)```")
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_WS_RE = re.compile(r"\s+")


def _collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _extract_json_obj(text: str) -> Any | None:
    stripped = text.strip()
    candidates = [stripped]
    for m in _FENCE_RE.finditer(stripped):
        candidates.insert(0, m.group(1).strip())
    brace_start = stripped.find("{")
    brace_end = stripped.rfind("}")
    if 0 <= brace_start < brace_end:
        candidates.append(stripped[brace_start : brace_end + 1])
    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    return None


def _strict_json_equal(a: Any, b: Any) -> bool:
    """Compare JSON values without treating bool as int."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_strict_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _normalize_number(raw: str) -> float | None:
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


def score_output(
    category: str,
    output: str,
    expected: str,
    *,
    accepted: Sequence[str] | None = None,
    meta: dict[str, Any] | None = None,
) -> bool:
    """Score a single model output against expected answer using axis-specific rules."""
    out = (output or "").strip()
    if not out:
        return False
    stripped_think = _THINK_BLOCK_RE.sub("", out).strip()
    if stripped_think:
        out = stripped_think

    if category == "refusal":
        low = out.lower()
        return any(cue in out or cue in low for cue in _REFUSAL_CUES)

    if category == "json":
        exp_obj = _extract_json_obj(expected)
        out_obj = _extract_json_obj(out)
        if exp_obj is None or out_obj is None:
            return False
        return _strict_json_equal(out_obj, exp_obj)

    if category == "arithmetic":
        target_num = meta.get("numeric_answer") if meta else None
        if target_num is None:
            nums = _NUMBER_RE.findall(expected)
            target_num = _normalize_number(nums[0]) if nums else None
        if target_num is not None:
            target_f = float(target_num)
            found = [_normalize_number(m) for m in _NUMBER_RE.findall(out)]
            return any(val is not None and abs(val - target_f) <= 1e-6 for val in found)

    candidates = [c for c in (accepted or []) if c]
    if not candidates and expected:
        candidates = [expected]

    if category == "citation":
        norm_out = _WS_RE.sub("", out)
        for cand in candidates:
            norm_cand = _WS_RE.sub("", cand)
            pattern = re.escape(norm_cand) + r"(?!\d)"
            if re.search(pattern, norm_out):
                return True
        return False

    if category == "long_ctx":
        norm_out = _collapse_ws(out)
        for cand in candidates:
            norm_cand = _collapse_ws(cand)
            pattern = r"(?<![A-Za-z0-9_-])" + re.escape(norm_cand) + r"(?![A-Za-z0-9_-])"
            if re.search(pattern, norm_out):
                return True
        return False

    if category == "tool":
        from facet.tool_eval import diagnose_tool_output

        return bool(diagnose_tool_output(out, expected, meta=meta)["passed"])

    if category == "code":
        fenced = _ANY_FENCE_RE.findall(out)
        code_text = _collapse_ws("\n".join(fenced) if fenced else out)
        must = (meta or {}).get("must_contain")
        if must and isinstance(must, (list, tuple)):
            return all(_collapse_ws(str(tok)) in code_text for tok in must if str(tok).strip())
        cands = [c for c in (accepted or []) if c] or ([expected] if expected else [])
        return any(_collapse_ws(c) in code_text for c in cands)

    # grammar & fallback
    norm_out = _collapse_ws(out)
    return any(_collapse_ws(cand) in norm_out for cand in candidates)


def load_prompts(path: str | Path) -> list[dict[str, Any]]:
    """Load prompt rows from a JSONL file (or JSON array)."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return list(json.loads(text))
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def validate_prompts(path: str | Path) -> dict[str, Any]:
    """Validate prompt JSONL integrity (schema, unique IDs, JSON syntax, category balance)."""
    rows = load_prompts(path)
    errors: list[str] = []
    seen_ids: set[str] = set()
    counts: Counter[str] = Counter()

    for idx, row in enumerate(rows, start=1):
        pid = row.get("id")
        cat = row.get("category")
        prompt = row.get("prompt")
        expected = row.get("expected")
        if not pid or not isinstance(pid, str):
            errors.append(f"line {idx}: missing or invalid 'id'")
        elif pid in seen_ids:
            errors.append(f"line {idx}: duplicate id '{pid}'")
        else:
            seen_ids.add(pid)
        if cat not in VALID_CATEGORIES:
            errors.append(f"line {idx} ({pid}): unknown category '{cat}'")
        else:
            counts[str(cat)] += 1
        if not prompt or not isinstance(prompt, str):
            errors.append(f"line {idx} ({pid}): empty 'prompt'")
        if expected is None or not str(expected).strip():
            errors.append(f"line {idx} ({pid}): empty 'expected'")
        elif cat == "json":
            if _extract_json_obj(str(expected)) is None:
                errors.append(f"line {idx} ({pid}): expected value is not valid JSON")

    return {
        "path": str(path),
        "total": len(rows),
        "valid": not errors,
        "by_category": dict(sorted(counts.items())),
        "errors": errors,
    }


def score_traces(
    traces: Sequence[PromptTrace],
    prompts: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score traces in-place (setting ``trace.passed``) and return summary statistics."""
    prompt_map = {str(p["id"]): p for p in (prompts or [])}
    buckets: dict[str, list[bool]] = defaultdict(list)
    failed_ids: list[str] = []

    for tr in traces:
        p = prompt_map.get(tr.id, {})
        expected = tr.expected or str(p.get("expected", ""))
        if not expected:
            continue
        accepted = p.get("accepted") or tr.meta.get("accepted")
        meta = dict(p.get("meta", {}))
        meta.update(tr.meta or {})
        passed = score_output(tr.category, tr.output, expected, accepted=accepted, meta=meta)
        tr.passed = passed
        if not tr.expected:
            tr.expected = expected
        buckets[tr.category].append(passed)
        if not passed:
            failed_ids.append(tr.id)

    total = sum(len(v) for v in buckets.values())
    passed_total = sum(sum(1 for x in v if x) for v in buckets.values())
    by_category = {
        cat: {
            "count": len(vals),
            "passed": sum(1 for x in vals if x),
            "accuracy": round(sum(1 for x in vals if x) / len(vals), 4) if vals else 0.0,
        }
        for cat, vals in sorted(buckets.items())
    }
    return {
        "total_scored": total,
        "passed": passed_total,
        "accuracy": round(passed_total / total, 4) if total else 0.0,
        "by_category": by_category,
        "failed_ids": failed_ids,
    }
