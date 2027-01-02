"""Shared zero-dependency HTML/JS/CSS helpers for standalone facet reports."""

from __future__ import annotations

import json
from typing import Any

JS_ESC = r'const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[c]));'

BASE_REPORT_CSS = """\
:root { --bg:#f6f8fb; --card:#fff; --line:#dce3ec; --ink:#16202e; --muted:#5b6778; --blue:#1d4ed8; --safe:#0f766e; --caution:#d97706; --fragile:#ea580c; --collapsed:#dc2626; }
* { box-sizing: border-box; }
body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--ink); }
header { background: #fff; border-bottom: 1px solid var(--line); padding: 16px 24px; }
header h1 { margin: 0 0 4px; font-size: 20px; }
.sub { font-size: 13px; color: var(--muted); }
.wrap { max-width: 1120px; margin: 0 auto; padding: 20px 24px 48px; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }
.klbl { font-size: 11px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }
.kval { font-size: 22px; font-weight: 700; margin-top: 3px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; }
svg { width: 100%; height: auto; display: block; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th, td { border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
.mono { font-family: ui-monospace, SFMono-Regular, monospace; }"""


def safe_json_for_html(obj: Any) -> str:
    """Serialize JSON safely for inline `<script>` embedding."""
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")
