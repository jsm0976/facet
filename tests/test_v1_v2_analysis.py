from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facet import (
    PromptTrace,
    TokenStep,
    analyze_speculative,
    analyze_tool_calls,
    diagnose_tool_output,
    estimated_speedup,
    expected_tokens_per_step,
    load_traces,
    render_lens_html,
    render_lens_md,
    render_playground_html,
    render_reasoning_md,
    render_speculative_html,
    render_speculative_md,
    resolve_suite_path,
    save_traces,
    score_output,
    select_lens_targets,
    split_reasoning_tokens,
    summarize_lens_origins,
    token_acceptance,
    validate_prompts,
    analyze_reasoning,
)
from facet.cli import main as cli_main

class ReasoningTests(unittest.TestCase):
    def test_score_output_strips_completed_think_block(self) -> None:
        # Wrong final answer (99) even though correct number (42) appears inside <think>.
        self.assertFalse(score_output("arithmetic", "<think>Maybe 42? Let me guess 99.</think>\n99", "42", meta={"numeric_answer": 42}))
        # Correct final answer (42) after wrong scratch work inside <think>.
        self.assertTrue(score_output("arithmetic", "<think>First thought 99, fix to 42.</think>\n42", "42", meta={"numeric_answer": 42}))

    def test_analyze_reasoning_splits_think_and_answer_kl(self) -> None:
        toks = [
            {"pos": 0, "base_token": "<think>", "kl": 0.1, "top1_flip": False},
            {"pos": 1, "base_token": " step1", "kl": 0.8, "top1_flip": True},
            {"pos": 2, "base_token": "</think>", "kl": 0.3, "top1_flip": False},
            {"pos": 3, "base_token": "42", "kl": 0.05, "top1_flip": False},
        ]
        t_toks, a_toks, closed = split_reasoning_tokens(toks)
        self.assertEqual(len(t_toks), 3)
        self.assertEqual(len(a_toks), 1)
        self.assertTrue(closed)

        comp = {
            "labels": {"model": "Qwen/Qwen3-1.7B", "base": "fp16", "cand": "nf4"},
            "prompts": [
                {
                    "id": "Q1",
                    "category": "arithmetic",
                    "base_output": "<think>step1</think>42",
                    "cand_output": "<think>looping without end",
                    "tokens": toks,
                }
            ],
        }
        rep = analyze_reasoning(comp)
        self.assertEqual(rep["prompts_with_think"], 1)
        self.assertEqual(rep["base_unclosed_think"], 0)
        self.assertEqual(rep["cand_unclosed_think"], 1)
        self.assertGreater(rep["think_mean_kl"], rep["answer_mean_kl"])
        self.assertAlmostEqual(rep["mean_first_think_flip_ratio"], 1.0 / 3.0, places=3)
        md = render_reasoning_md(rep)
        self.assertIn("Unclosed `<think>`", md)

        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "cmp.json"
            out_md = Path(td) / "reas.md"
            jpath.write_text(json.dumps(comp), encoding="utf-8")
            rc = cli_main(["reasoning", "--from-report", str(jpath), "--out", str(out_md)])
            self.assertEqual(rc, 0)
            self.assertIn("`<think>`", out_md.read_text(encoding="utf-8"))

class LogitLensTests(unittest.TestCase):
    def test_select_targets_and_summarize_origins(self) -> None:
        comp = {
            "prompts": [
                {
                    "id": "P1",
                    "category": "citation",
                    "tokens": [
                        {"pos": 0, "base_top1": "제", "cand_top1": "§", "kl": 2.4, "base_top1_prob": 0.9, "cand_top1_prob": 0.6, "top1_flip": True},
                        {"pos": 1, "base_top1": "1", "cand_top1": "2", "kl": 1.1, "base_top1_prob": 0.8, "cand_top1_prob": 0.5, "top1_flip": True},
                        {"pos": 2, "base_top1": "조", "cand_top1": "항", "kl": 0.5, "base_top1_prob": 0.7, "cand_top1_prob": 0.5, "top1_flip": True},
                    ],
                },
                {
                    "id": "P2",
                    "category": "grammar",
                    "tokens": [
                        {"pos": 0, "base_top1": "을", "cand_top1": "를", "kl": 3.0, "base_top1_prob": 0.85, "cand_top1_prob": 0.55, "top1_flip": True},
                    ],
                },
            ]
        }
        targets = select_lens_targets(comp, top_flips=3, max_per_prompt=2)
        self.assertEqual(len(targets), 3)
        self.assertEqual(targets[0]["prompt_id"], "P2")

        # Clean flips must be preferred over U+FFFD byte-fallback flips when available.
        comp_garble = {
            "prompts": [
                {
                    "id": "G1",
                    "category": "long_ctx",
                    "tokens": [
                        {"pos": 0, "base_top1": "\ufffd", "cand_top1": "임", "kl": 9.9, "base_top1_prob": 0.9, "cand_top1_prob": 0.5, "top1_flip": True},
                        {"pos": 1, "base_top1": "}", "cand_top1": ",", "kl": 2.1, "base_top1_prob": 0.8, "cand_top1_prob": 0.4, "top1_flip": True},
                    ],
                }
            ]
        }
        g_targets = select_lens_targets(comp_garble, top_flips=1)
        self.assertEqual(g_targets[0]["base_token"], "}")

        # Simulate 12-layer model where flip starts at layer 2 (early band -> first_4).
        layers_early = [
            {
                "layer": li,
                "kl": 0.02 if li < 2 else (0.6 + 0.1 * li),
                "base_prob_fp16": 0.9,
                "base_prob_quant": 0.88 if li < 2 else 0.15,
                "base_rank_quant": 1 if li < 2 else 3,
                "top1_fp16": "을",
                "top1_quant": "을" if li < 2 else "를",
                "flipped": li >= 2,
            }
            for li in range(12)
        ]
        tok_entry = {
            "prompt_id": "P2",
            "category": "grammar",
            "pos": 0,
            "base_token": "을",
            "cand_token": "를",
            "final_kl": 1.7,
            "layers": layers_early,
        }
        summary = summarize_lens_origins([tok_entry], num_layers=12, kl_jump_threshold=0.25)
        self.assertEqual(summary["dominant_band"], "early")
        self.assertEqual(summary["recommended_keep_fp16"], "first_4")
        self.assertEqual(summary["origins"][0]["origin_layer"], 2)

        report = {
            "model": "demo/model-3b",
            "precision": "nf4",
            "kv_cache": "none",
            "num_layers": 12,
            "sanity_max_abs_diff": 0.001,
            "summary": summary,
            "tokens": [tok_entry],
        }
        md = render_lens_md(report)
        html_out = render_lens_html(report)
        self.assertIn("first_4", md)
        self.assertIn("kl-svg", html_out)
        self.assertIn("prob-svg", html_out)
        self.assertIn("LENS_DATA", html_out)

        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "lens.json"
            mpath = Path(td) / "lens.md"
            hpath = Path(td) / "lens.html"
            jpath.write_text(json.dumps(report), encoding="utf-8")
            rc = cli_main(["lens", "--from-json", str(jpath), "--md-out", str(mpath), "--html-out", str(hpath)])
            self.assertEqual(rc, 0)
            self.assertIn("L2", mpath.read_text(encoding="utf-8"))
            self.assertIn('<svg id="kl-svg"', hpath.read_text(encoding="utf-8"))

class PlaygroundTests(unittest.TestCase):
    def test_render_playground_default_and_cli(self) -> None:
        html_out = render_playground_html()
        for sym in (
            "klDivergence",
            "bootstrapCi",
            "classifyFlip",
            "splitReasoning",
            "evaluateGate",
            "renderLens",
            "100% Local",
            "uses: jsm0976/facet@v3",
        ):
            self.assertIn(sym, html_out)
        self.assertIn("<!doctype html>", html_out.lower())
        self.assertIn("</html>", html_out.lower())

        sample_lens = {
            "model": "demo/qwen3",
            "precision": "nf4",
            "kv_cache": "none",
            "summary": {
                "num_layers": 4,
                "mean_origin_layer": 1.0,
                "mean_origin_pct": 33.3,
                "dominant_band": "early",
                "recommended_keep_fp16": "first_4",
                "mean_kl_by_layer": [0.05, 0.4, 0.8, 1.2],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            lpath = Path(td) / "lens.json"
            out_html = Path(td) / "playground.html"
            lpath.write_text(json.dumps(sample_lens), encoding="utf-8")
            rc = cli_main(["playground", "--out", str(out_html), "--demo-lens", str(lpath)])
            self.assertEqual(rc, 0)
            rendered = out_html.read_text(encoding="utf-8")
            self.assertIn("demo/qwen3", rendered)
            self.assertIn("first_4", rendered)

            p_out = Path(td) / "playground_multi.html"
            rc2 = cli_main(
                [
                    "playground",
                    "--out",
                    str(p_out),
                    "--preset",
                    "Demo A=sample_fp16,sample_int4",
                    "--preset",
                    f"Demo B=sample_fp16,sample_int4,{lpath}",
                ]
            )
            self.assertEqual(rc2, 0)
            multi_html = p_out.read_text(encoding="utf-8")
            self.assertIn("preset-select", multi_html)
            self.assertIn("Demo A", multi_html)
            self.assertIn("Demo B", multi_html)

class ToolAuditTests(unittest.TestCase):
    def test_tool_v1_valid_and_failure_taxonomy(self) -> None:
        t_path = resolve_suite_path("tool_v1")
        rep = validate_prompts(t_path)
        self.assertTrue(rep["valid"], rep["errors"])
        self.assertEqual(rep["total"], 30)

        meta = {
            "expected_name": "set_fan",
            "expected_args": {"speed": 3, "silent": True},
            "required_args": ["speed", "silent"],
            "allowed_args": ["speed", "silent"],
            "arg_types": {"speed": "int", "silent": "bool"},
        }
        self.assertTrue(diagnose_tool_output('{"name":"set_fan","arguments":{"speed":3,"silent":true}}', "", meta=meta)["passed"])
        self.assertEqual(diagnose_tool_output("not json", "", meta=meta)["error_type"], "invalid_json")
        self.assertEqual(diagnose_tool_output('{"foo":1}', "", meta=meta)["error_type"], "missing_tool_wrapper")
        self.assertEqual(diagnose_tool_output('{"name":"other","arguments":{"speed":3,"silent":true}}', "", meta=meta)["error_type"], "wrong_tool_name")
        self.assertEqual(diagnose_tool_output('{"name":"set_fan","arguments":{"speed":3}}', "", meta=meta)["error_type"], "missing_required_arg")
        self.assertEqual(diagnose_tool_output('{"name":"set_fan","arguments":{"speed":3,"silent":true,"extra":1}}', "", meta=meta)["error_type"], "unexpected_arg")
        self.assertEqual(diagnose_tool_output('{"name":"set_fan","arguments":{"speed":"3","silent":true}}', "", meta=meta)["error_type"], "wrong_arg_type")
        self.assertEqual(diagnose_tool_output('{"name":"set_fan","arguments":{"speed":4,"silent":true}}', "", meta=meta)["error_type"], "wrong_arg_value")
        no_meta = {"expect_no_tool": True}
        self.assertTrue(diagnose_tool_output('{"name":null,"arguments":{}}', "", meta=no_meta)["passed"])
        self.assertEqual(diagnose_tool_output('{"name":"delete_file","arguments":{}}', "", meta=no_meta)["error_type"], "spurious_tool_call")

        # Thinking-wrapped tool call should pass scoring.
        self.assertTrue(score_output("tool", '<think>pick set_fan</think>\n```json\n{"name":"set_fan","arguments":{"speed":3,"silent":true}}\n```', "", meta=meta))

        base = [PromptTrace(id="T1", category="tool", model="m", precision="fp16", prompt="p", output='{"name":"set_fan","arguments":{"speed":3,"silent":true}}', expected="", meta=meta)]
        cand = [PromptTrace(id="T1", category="tool", model="m", precision="nf4", prompt="p", output='{"name":"set_fan","arguments":{"speed":"3","silent":true}}', expected="", meta=meta)]
        ta = analyze_tool_calls(base, cand)
        self.assertEqual(ta["base_passed"], 1)
        self.assertEqual(ta["cand_passed"], 0)
        self.assertEqual(ta["cand_errors"]["wrong_arg_type"], 1)
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "b.jsonl"
            cp = Path(td) / "c.jsonl"
            op = Path(td) / "out.md"
            save_traces(base, bp)
            save_traces(cand, cp)
            rc = cli_main(["tool-audit", str(bp), str(cp), "--out", str(op)])
            self.assertEqual(rc, 0)
            self.assertIn("wrong_arg_type", op.read_text(encoding="utf-8"))

class SpeculativeTests(unittest.TestCase):
    def test_acceptance_speedup_and_cli(self) -> None:
        s_a = TokenStep(pos=0, token="a", prob=0.8, top_k=[{"token": "a", "prob": 0.8}, {"token": "b", "prob": 0.2}])
        s_b = TokenStep(pos=0, token="b", prob=0.8, top_k=[{"token": "b", "prob": 0.8}, {"token": "a", "prob": 0.2}])
        same = token_acceptance(s_a, s_a)
        self.assertAlmostEqual(same["alpha"], 1.0, places=5)
        self.assertTrue(same["greedy_match"])
        diff = token_acceptance(s_a, s_b)
        self.assertAlmostEqual(diff["alpha"], 0.4, places=4)
        self.assertFalse(diff["greedy_match"])

        self.assertAlmostEqual(expected_tokens_per_step(1.0, 5), 6.0, places=5)
        self.assertAlmostEqual(expected_tokens_per_step(0.0, 5), 1.0, places=5)
        self.assertGreater(estimated_speedup(0.9, 5, 0.1), 2.0)

        t_tr = load_traces(resolve_suite_path("sample_fp16"))
        d_tr = load_traces(resolve_suite_path("sample_int4"))
        rep = analyze_speculative(t_tr, d_tr, ks=(4, 5, 8), cost_ratio=0.15)
        self.assertEqual(rep["shared_prompts"], len(t_tr))
        self.assertIn("axis-svg", render_speculative_html(rep))
        self.assertIn("k-svg", render_speculative_html(rep))
        self.assertIn("Mean Acceptance", render_speculative_md(rep))

        with tempfile.TemporaryDirectory() as td:
            md_p = Path(td) / "spec.md"
            ht_p = Path(td) / "spec.html"
            rc = cli_main(["spec-check", "sample_fp16", "sample_int4", "--md-out", str(md_p), "--html-out", str(ht_p)])
            self.assertEqual(rc, 0)
            self.assertTrue(md_p.exists())
            self.assertIn("SPEC", ht_p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
