from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facet import (
    compare_router_probs,
    load_leaderboard,
    render_leaderboard_html,
    render_leaderboard_md,
    render_moe_html,
    render_moe_md,
    render_vlm_html,
    render_vlm_md,
    summarize_moe_routing,
    summarize_vlm_ablation,
    validate_leaderboard_entry,
)
from facet.cli import main as cli_main

class MoeRouterTests(unittest.TestCase):
    def test_compare_summarize_render_and_cli(self) -> None:
        same = compare_router_probs([0.7, 0.2, 0.08, 0.02], [0.7, 0.2, 0.08, 0.02], top_k=2)
        self.assertFalse(same["top1_flip"])
        self.assertAlmostEqual(same["topk_jaccard"], 1.0, places=5)
        self.assertAlmostEqual(same["router_kl"], 0.0, places=5)

        flipped = compare_router_probs([0.7, 0.2, 0.08, 0.02], [0.1, 0.6, 0.25, 0.05], top_k=2)
        self.assertTrue(flipped["top1_flip"])
        self.assertEqual(flipped["base_top1"], 0)
        self.assertEqual(flipped["cand_top1"], 1)
        self.assertGreater(flipped["router_kl"], 0.2)
        self.assertAlmostEqual(flipped["topk_jaccard"], 1.0 / 3.0, places=4)

        recs = [
            {**same, "layer": 0},
            {**flipped, "layer": 1},
            {**flipped, "layer": 1},
        ]
        summary = summarize_moe_routing(recs, num_experts=4, top_k=2)
        self.assertTrue(summary["router_fragile"])
        self.assertEqual(summary["worst_layer"]["layer"], 1)
        self.assertEqual(summary["num_layers_scanned"], 2)

        report = {
            "model": "demo/moe-1b",
            "architecture": "GraniteMoeForCausalLM",
            "precision": "nf4",
            "config_label": "nf4+experts_int4+router_int4",
            "prompts_scanned": 2,
            "summary": summary,
            "output_metrics": {"total_tokens": 16, "mean_kl": 0.1234, "top1_flips": 2, "top1_flip_rate": 0.125},
            "inventory": {
                "base_vram_mb": 2600.0,
                "cand_vram_mb": 2100.0,
                "quantized_linear_count": 96,
                "router_module_count": 2,
                "router_param_count": 4096,
                "router_modules_protected": 0,
                "protect_routers": False,
                "router_quant": "int4",
                "expert_tensor_count": 4,
                "expert_param_count": 1000000,
                "experts_quant": "int4",
            },
        }
        md = render_moe_md(report)
        html_out = render_moe_html(report)
        self.assertIn("FRAGILE", md)
        self.assertIn("L1", md)
        self.assertIn("flip-svg", html_out)
        self.assertIn("kl-svg", html_out)

        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "moe.json"
            mpath = Path(td) / "moe.md"
            hpath = Path(td) / "moe.html"
            jpath.write_text(json.dumps(report), encoding="utf-8")
            rc = cli_main(["moe-scan", "--from-json", str(jpath), "--md-out", str(mpath), "--html-out", str(hpath)])
            self.assertEqual(rc, 0)
            self.assertIn("FRAGILE", mpath.read_text(encoding="utf-8"))
            self.assertIn("MOE", hpath.read_text(encoding="utf-8"))

class VlmAuditTests(unittest.TestCase):
    def test_summarize_render_and_cli(self) -> None:
        runs = {
            "fp16_all": {
                "mean_kl": 0.0,
                "top1_flip_rate": 0.0,
                "accuracy": 1.0,
                "passed": 12,
                "total": 12,
                "vram_mb": 7200.0,
                "vision_quantized_layers": 0,
                "vision_fp16_layers": 130,
                "llm_quantized_layers": 0,
                "llm_fp16_layers": 252,
                "by_task": {"ocr_receipt": {"count": 3, "passed": 3, "accuracy": 1.0}},
            },
            "nf4_vision_only": {
                "mean_kl": 0.09,
                "top1_flip_rate": 0.08,
                "accuracy": 0.8333,
                "passed": 10,
                "total": 12,
                "vram_mb": 6600.0,
                "vision_quantized_layers": 130,
                "vision_fp16_layers": 0,
                "llm_quantized_layers": 0,
                "llm_fp16_layers": 252,
                "by_task": {"ocr_receipt": {"count": 3, "passed": 2, "accuracy": 2.0 / 3.0}},
            },
            "nf4_llm_only": {
                "mean_kl": 0.03,
                "top1_flip_rate": 0.02,
                "accuracy": 0.9167,
                "passed": 11,
                "total": 12,
                "vram_mb": 3400.0,
                "vision_quantized_layers": 0,
                "vision_fp16_layers": 130,
                "llm_quantized_layers": 252,
                "llm_fp16_layers": 0,
                "by_task": {"ocr_receipt": {"count": 3, "passed": 3, "accuracy": 1.0}},
            },
            "nf4_all": {
                "mean_kl": 0.14,
                "top1_flip_rate": 0.11,
                "accuracy": 0.75,
                "passed": 9,
                "total": 12,
                "vram_mb": 2900.0,
                "vision_quantized_layers": 130,
                "vision_fp16_layers": 0,
                "llm_quantized_layers": 252,
                "llm_fp16_layers": 0,
                "by_task": {"ocr_receipt": {"count": 3, "passed": 2, "accuracy": 2.0 / 3.0}},
            },
        }
        summary = summarize_vlm_ablation(runs)
        self.assertEqual(summary["dominant_component"], "vision")
        self.assertAlmostEqual(summary["vision_kl_share_pct"], 75.0, places=1)
        self.assertAlmostEqual(summary["llm_kl_share_pct"], 25.0, places=1)
        self.assertAlmostEqual(summary["interaction_kl"], 0.02, places=5)

        report = {"model": "demo/vlm-3b", "architecture": "Qwen2_5_VLForConditionalGeneration", "items_count": 12, "runs": runs, "summary": summary}
        md = render_vlm_md(report)
        html_out = render_vlm_html(report)
        self.assertIn("VISION", md)
        self.assertIn("kl-svg", html_out)
        self.assertIn("vram-svg", html_out)

        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "vlm.json"
            mpath = Path(td) / "vlm.md"
            hpath = Path(td) / "vlm.html"
            jpath.write_text(json.dumps(report), encoding="utf-8")
            rc = cli_main(["vlm-audit", "--from-json", str(jpath), "--md-out", str(mpath), "--html-out", str(hpath)])
            self.assertEqual(rc, 0)
            self.assertIn("VISION", mpath.read_text(encoding="utf-8"))
            self.assertIn("VLM", hpath.read_text(encoding="utf-8"))

class LeaderboardTests(unittest.TestCase):
    def test_schema_validation_and_real_entries(self) -> None:
        good = {
            "id": "demo-nf4",
            "model": "org/demo",
            "family": "Demo",
            "params_b": 3.0,
            "suite": "ko_v2",
            "category": "text",
            "quant_config": "nf4",
            "mean_kl": 0.04,
            "top1_flip_rate": 0.02,
            "vram_mb": 2200,
            "hardware": "RTX 4070 SUPER",
            "facet_version": "3.0.0",
            "verdict": "SAFE",
            "submitted_by": "jsm0976",
        }
        self.assertTrue(validate_leaderboard_entry(good)["valid"])
        bad = dict(good, category="unknown_cat", mean_kl=-1.0, top1_flip_rate=1.5)
        res = validate_leaderboard_entry(bad)
        self.assertFalse(res["valid"])
        self.assertGreaterEqual(len(res["errors"]), 3)

        lb_dir = ROOT / "leaderboard" / "entries"
        self.assertTrue(lb_dir.exists())
        loaded = load_leaderboard(lb_dir)
        self.assertTrue(loaded["valid"], loaded["errors"])
        self.assertGreaterEqual(loaded["valid_count"], 12)
        md = render_leaderboard_md(loaded["entries"])
        html_out = render_leaderboard_html(loaded["entries"])
        self.assertIn("VRAM", md)
        self.assertIn("scatter-svg", html_out)
        self.assertIn("ENTRIES", html_out)

        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "lb.md"
            hpath = Path(td) / "lb.html"
            rc = cli_main(["leaderboard", str(lb_dir), "--validate", "--md-out", str(mpath), "--html-out", str(hpath)])
            self.assertEqual(rc, 0)
            self.assertTrue(mpath.exists())
            self.assertIn("scatter-svg", hpath.read_text(encoding="utf-8"))

            bad_dir = Path(td) / "bad_lb"
            bad_dir.mkdir()
            (bad_dir / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
            self.assertEqual(cli_main(["leaderboard", str(bad_dir), "--validate"]), 1)


class SharedUtilsTests(unittest.TestCase):
    def test_html_and_hf_utils_helpers(self) -> None:
        from facet._hf_utils import build_hf_load_kwargs, format_chat_prompt
        from facet._html import BASE_REPORT_CSS, JS_ESC, safe_json_for_html

        safe = safe_json_for_html({"tag": "</script><ok>"})
        self.assertNotIn("</script>", safe)
        self.assertIn(r"<\/script>", safe)
        self.assertIn("const esc", JS_ESC)
        self.assertIn("--bg:", BASE_REPORT_CSS)

        class _FakeTok:
            chat_template = "dummy"

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return f"CHAT:{msgs[0]['content']}"

        self.assertEqual(format_chat_prompt(_FakeTok(), "hello", True), "CHAT:hello")
        self.assertEqual(format_chat_prompt(_FakeTok(), "hello", False), "hello")
        with self.assertRaises(ValueError):
            build_hf_load_kwargs("unsupported_quant_xyz")


if __name__ == "__main__":
    unittest.main()
