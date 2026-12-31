"""facet — Quantization collapse analyzer & interactive token-probability X-ray."""

from facet.audit import render_audit_summary_md, run_audit
from facet.diagnose import diagnose_comparison, render_diagnose_md
from facet.divergence import compare_runs, compare_token, entropy, js_divergence, kl_divergence
from facet.gate import evaluate_gate, render_gate_md
from facet.layer_scan import (
    SCAN_PRESETS,
    expand_skip_groups,
    recommend_mixed_precision,
    render_layer_report_md,
    render_recommend_md,
    render_recovery_report_md,
    summarize_layer_sensitivity,
)
from facet.leaderboard import (
    VALID_CATEGORIES,
    VALID_VERDICTS,
    load_leaderboard,
    render_leaderboard_html,
    render_leaderboard_md,
    validate_leaderboard_entry,
)
from facet.logit_lens import render_lens_html, render_lens_md, select_lens_targets, summarize_lens_origins
from facet.matrix import build_matrix, classify_flip, render_matrix_html, render_matrix_md
from facet.moe import compare_router_probs, render_moe_html, render_moe_md, summarize_moe_routing
from facet.playground import render_playground_html
from facet.reasoning import analyze_reasoning, render_reasoning_md, split_reasoning_tokens
from facet.runner_api import run_api_trace
from facet.schemas import PromptTrace, TokenStep, load_traces, save_traces
from facet.scoring import load_prompts, score_output, score_traces, validate_prompts
from facet.stats import bootstrap_ci, mcnemar_exact, paired_accuracy_test, paired_bootstrap_test
from facet.speculative import (
    analyze_speculative,
    estimated_speedup,
    expected_tokens_per_step,
    render_speculative_html,
    render_speculative_md,
    token_acceptance,
)
from facet.suites import BUILTIN_SUITES, list_suites, load_suite_pack, render_suites_md, resolve_suite_path
from facet.tool_eval import analyze_tool_calls, diagnose_tool_output, parse_tool_call, render_tool_report_md
from facet.vlm import render_vlm_html, render_vlm_md, summarize_vlm_ablation
from facet.xray import render_xray_html

__version__ = "3.0.0"

__all__ = [
    "BUILTIN_SUITES",
    "PromptTrace",
    "SCAN_PRESETS",
    "TokenStep",
    "VALID_CATEGORIES",
    "VALID_VERDICTS",
    "__version__",
    "analyze_reasoning",
    "analyze_speculative",
    "analyze_tool_calls",
    "build_matrix",
    "classify_flip",
    "compare_router_probs",
    "compare_runs",
    "compare_token",
    "diagnose_comparison",
    "diagnose_tool_output",
    "entropy",
    "estimated_speedup",
    "evaluate_gate",
    "expand_skip_groups",
    "expected_tokens_per_step",
    "js_divergence",
    "kl_divergence",
    "list_suites",
    "load_prompts",
    "load_leaderboard",
    "load_suite_pack",
    "load_traces",
    "mcnemar_exact",
    "paired_accuracy_test",
    "paired_bootstrap_test",
    "parse_tool_call",
    "bootstrap_ci",
    "recommend_mixed_precision",
    "render_audit_summary_md",
    "render_diagnose_md",
    "render_gate_md",
    "render_layer_report_md",
    "render_leaderboard_html",
    "render_leaderboard_md",
    "render_lens_html",
    "render_lens_md",
    "render_matrix_html",
    "render_matrix_md",
    "render_moe_html",
    "render_moe_md",
    "render_playground_html",
    "render_recommend_md",
    "render_recovery_report_md",
    "render_reasoning_md",
    "render_speculative_html",
    "render_speculative_md",
    "render_suites_md",
    "render_tool_report_md",
    "render_vlm_html",
    "render_vlm_md",
    "render_xray_html",
    "resolve_suite_path",
    "run_api_trace",
    "run_audit",
    "save_traces",
    "score_output",
    "score_traces",
    "select_lens_targets",
    "split_reasoning_tokens",
    "summarize_layer_sensitivity",
    "summarize_lens_origins",
    "summarize_moe_routing",
    "summarize_vlm_ablation",
    "token_acceptance",
    "validate_leaderboard_entry",
    "validate_prompts",
]
