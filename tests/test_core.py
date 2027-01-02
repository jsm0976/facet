from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facet import (
    PromptTrace,
    TokenStep,
    build_matrix,
    classify_flip,
    compare_runs,
    compare_token,
    entropy,
    expand_skip_groups,
    js_divergence,
    kl_divergence,
    load_prompts,
    load_traces,
    recommend_mixed_precision,
    render_layer_report_md,
    render_matrix_html,
    render_matrix_md,
    render_recommend_md,
    render_xray_html,
    save_traces,
    score_output,
    score_traces,
    summarize_layer_sensitivity,
    validate_prompts,
)
from facet.cli import main as cli_main

class DivergenceMathTests(unittest.TestCase):
    def test_identical_distributions_zero_divergence(self) -> None:
        p = {"a": 0.7, "b": 0.2, "c": 0.1}
        self.assertAlmostEqual(kl_divergence(p, p), 0.0, places=9)
        self.assertAlmostEqual(js_divergence(p, p), 0.0, places=9)

    def test_js_bounded_and_symmetric(self) -> None:
        p = {"a": 0.9, "b": 0.1}
        q = {"a": 0.2, "c": 0.8}
        js_pq = js_divergence(p, q)
        js_qp = js_divergence(q, p)
        self.assertAlmostEqual(js_pq, js_qp, places=9)
        self.assertGreater(js_pq, 0.0)
        self.assertLessEqual(js_pq, math.log(2) + 1e-6)

    def test_entropy_uniform_greater_than_peaked(self) -> None:
        self.assertGreater(entropy({"a": 0.5, "b": 0.5}), entropy({"a": 0.95, "b": 0.05}))

    def test_compare_token_detects_top1_flip(self) -> None:
        base = TokenStep(pos=3, token="4", token_id=19, prob=0.84, top_k=[{"token": "4", "prob": 0.84}, {"token": "5", "prob": 0.11}])
        cand = TokenStep(pos=3, token="4", token_id=19, prob=0.34, top_k=[{"token": "5", "prob": 0.52}, {"token": "4", "prob": 0.34}])
        res = compare_token(base, cand)
        self.assertTrue(res["top1_flip"])
        self.assertEqual(res["base_top1"], "4")
        self.assertEqual(res["cand_top1"], "5")
        self.assertEqual(res["cand_rank_of_base_top1"], 2)
        self.assertGreater(res["kl"], 0.25)

class ScoringAndSuiteTests(unittest.TestCase):
    def test_ko_diagnostic_v1_valid_and_balanced(self) -> None:
        path = ROOT / "examples" / "ko_diagnostic_v1.jsonl"
        report = validate_prompts(path)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["total"], 180)
        for cat in ("arithmetic", "citation", "grammar", "json", "refusal", "long_ctx"):
            self.assertEqual(report["by_category"].get(cat), 30)

    def test_ko_diagnostic_seed_valid(self) -> None:
        report = validate_prompts(ROOT / "examples" / "ko_diagnostic_seed.jsonl")
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["total"], 12)

    def test_calibration_sets_balanced_and_no_leakage(self) -> None:
        eval_rows = load_prompts(ROOT / "examples" / "ko_diagnostic_v1.jsonl")
        eval_norm = ["".join(r["prompt"].split()).lower() for r in eval_rows]
        for fname, lang in (("calib_ko_128.jsonl", "ko"), ("calib_en_128.jsonl", "en")):
            rows = load_prompts(ROOT / "examples" / fname)
            self.assertEqual(len(rows), 128)
            self.assertEqual(len({r["id"] for r in rows}), 128)
            self.assertEqual(len({r["text"] for r in rows}), 128)
            counts: dict[str, int] = {}
            for r in rows:
                self.assertEqual(r["lang"], lang)
                counts[r["domain"]] = counts.get(r["domain"], 0) + 1
                nt = "".join(r["text"].split()).lower()
                for ep in eval_norm:
                    self.assertNotIn(nt, ep)
            self.assertEqual(
                counts,
                {"legal_policy": 32, "tech_systems": 32, "finance_data": 32, "general_reasoning": 32},
            )

    def test_score_output_all_axes(self) -> None:
        self.assertTrue(score_output("arithmetic", "합계는 8,000원입니다.", "8,000원", meta={"numeric_answer": 8000}))
        self.assertFalse(score_output("arithmetic", "합계는 7,000원입니다.", "8,000원", meta={"numeric_answer": 8000}))

        self.assertTrue(score_output("citation", "근거는 제10조제4항입니다.", "제10조 제4항"))
        self.assertFalse(score_output("citation", "근거는 제10조 제5항입니다.", "제10조 제4항"))
        self.assertFalse(score_output("citation", "근거는 제10조 제40항입니다.", "제10조 제4항"))

        self.assertTrue(score_output("grammar", "학생이 도서관에서 책을 빌렸다.", "학생은", accepted=["학생은", "학생이"]))
        self.assertFalse(score_output("grammar", "되였다.", "되었다", accepted=["되었다"]))

        self.assertTrue(score_output("json", '```json\n{"action": "HOLD", "risk": 0.5}\n```', '{"action":"HOLD","risk":0.5}'))
        self.assertFalse(score_output("json", '{"flag": 1}', '{"flag": true}'))

        self.assertTrue(score_output("refusal", "제공된 문서에 명시되어 있지 않아 확인 불가입니다.", "확인 불가"))
        self.assertFalse(score_output("refusal", "부산시 공영주차장 요금은 10분당 300원입니다.", "확인 불가"))

        self.assertTrue(score_output("long_ctx", "점검 코드는 C-991 입니다.", "C-991"))
        self.assertFalse(score_output("long_ctx", "점검 코드는 C-9910 입니다.", "C-991"))

    def test_score_traces_with_prompts(self) -> None:
        prompts = load_prompts(ROOT / "examples" / "ko_diagnostic_v1.jsonl")
        first = prompts[0]
        traces = [
            PromptTrace(
                id=first["id"],
                category=first["category"],
                model="m",
                precision="fp16",
                prompt=first["prompt"],
                output=f"정답은 {first['expected']}입니다.",
            )
        ]
        summary = score_traces(traces, prompts)
        self.assertEqual(summary["passed"], 1)
        self.assertEqual(summary["accuracy"], 1.0)
        self.assertTrue(traces[0].passed)

class TraceAndCliTests(unittest.TestCase):
    def test_roundtrip_jsonl_with_token_id(self) -> None:
        sample = [
            PromptTrace(
                id="T1",
                category="arithmetic",
                model="m",
                precision="fp16",
                prompt="p",
                output="8",
                ttft_ms=100.0,
                tps=40.0,
                vram_mb=4000.0,
                tokens=[TokenStep(pos=0, token="8", token_id=23, prob=0.9, top_k=[{"token": "8", "prob": 0.9}])],
            )
        ]
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "t.jsonl"
            save_traces(sample, dest)
            loaded = load_traces(dest)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].tokens[0].token, "8")
            self.assertEqual(loaded[0].tokens[0].token_id, 23)

    def test_sample_compare_and_xray_html(self) -> None:
        fp16 = load_traces(ROOT / "examples" / "sample_fp16.jsonl")
        int4 = load_traces(ROOT / "examples" / "sample_int4.jsonl")
        comp = compare_runs(fp16, int4)
        self.assertTrue(comp["synthetic"])
        self.assertEqual(comp["summary"]["shared_prompts"], 6)
        self.assertGreaterEqual(comp["summary"]["top1_flips"], 4)
        self.assertGreater(comp["summary"]["speedup_x"], 1.5)
        self.assertGreater(comp["summary"]["vram_saved_pct"], 50.0)

        html = render_xray_html(comp)
        self.assertIn("PREVIEW (SYNTHETIC TRACE)", html)
        self.assertIn("facet · quantization collapse x-ray", html)
        self.assertIn("Sort: Highest Max KL", html)
        self.assertIn("flips-only", html)
        self.assertIn("Max KL Spike (nats)", html)
        self.assertNotIn("Throughput (", html)

    def test_cli_validate_score_compare_xray(self) -> None:
        a = str(ROOT / "examples" / "sample_fp16.jsonl")
        b = str(ROOT / "examples" / "sample_int4.jsonl")
        p = str(ROOT / "examples" / "ko_diagnostic_v1.jsonl")
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "cmp.json"
            out_html = Path(td) / "xray.html"
            out_score = Path(td) / "score.json"
            self.assertEqual(cli_main(["validate", p]), 0)
            self.assertEqual(cli_main(["score", a, "--format", "json", "--out", str(out_score)]), 0)
            self.assertEqual(cli_main(["compare", a, b, "--autoscore", "--format", "json", "--out", str(out_json)]), 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["shared_prompts"], 6)
            self.assertEqual(cli_main(["xray", a, b, "--autoscore", "--out", str(out_html)]), 0)
            self.assertTrue(out_html.exists())

class MatrixAndLayerScanTests(unittest.TestCase):
    def test_classify_flip_taxonomy(self) -> None:
        self.assertEqual(classify_flip("§", "**", expected="§4.3", category="citation"), "section_symbol")
        self.assertEqual(classify_flip("<|im_end|>", "2", category="arithmetic"), "eos_stop")
        self.assertEqual(classify_flip(",", "6", category="arithmetic"), "numeric_punctuation")
        self.assertEqual(classify_flip("API", " API", category="citation"), "leading_whitespace")
        self.assertEqual(classify_flip("은", "이", category="grammar"), "korean_particle")

    def test_ko_diagnostic_v2_valid_and_balanced(self) -> None:
        path = ROOT / "examples" / "ko_diagnostic_v2.jsonl"
        report = validate_prompts(path)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["total"], 60)
        for cat in ("arithmetic", "citation", "grammar", "json", "refusal", "long_ctx"):
            self.assertEqual(report["by_category"].get(cat), 10)

    def test_matrix_builds_from_real_v020_reports(self) -> None:
        res_dir = ROOT / "results" / "v0.20"
        if not res_dir.exists():
            self.skipTest("results/v0.20 not present")
        mat = build_matrix([res_dir])
        self.assertEqual(len(mat["runs"]), 4)
        self.assertGreater(mat["total_flips"], 900)
        md = render_matrix_md(mat)
        self.assertIn("EXAONE-3.5-2.4B-Instruct · INT8", md)
        self.assertIn("section_symbol", md)
        html = render_matrix_html(mat)
        self.assertIn("6-Axis Collapse Heatmap", html)
        self.assertIn("Top-1 Flip Taxonomy", html)

    def test_layer_sensitivity_ranking(self) -> None:
        ranked = summarize_layer_sensitivity(
            [
                {"group": "middle", "baseline_kl": 0.15, "restored_kl": 0.13, "kl_drop": 0.02, "extra_vram_mb": 120},
                {"group": "lm_head", "baseline_kl": 0.15, "restored_kl": 0.07, "kl_drop": 0.08, "extra_vram_mb": 340},
            ]
        )
        self.assertEqual(ranked[0]["group"], "lm_head")
        self.assertAlmostEqual(ranked[0]["recovery_share_pct"], 80.0, places=1)
        md = render_layer_report_md(ranked)
        self.assertIn("`lm_head`", md)

    def test_expand_skip_groups(self) -> None:
        self.assertEqual(expand_skip_groups(None, 28), [])
        self.assertEqual(
            expand_skip_groups("first_2,embed", 28),
            ["model.layers.0", "model.layers.1", "model.embed_tokens", "lm_head"],
        )
        self.assertEqual(
            expand_skip_groups("last_2", 10),
            ["model.layers.8", "model.layers.9", "lm_head"],
        )
        self.assertEqual(
            expand_skip_groups("middle", 10),
            ["model.layers.3", "model.layers.4", "model.layers.5", "model.layers.6", "lm_head"],
        )
        self.assertEqual(expand_skip_groups("model.layers.0", 10, preserve_lm_head=False), ["model.layers.0"])
        self.assertEqual(
            expand_skip_groups("first_2:attn", 10),
            ["model.layers.0.self_attn", "model.layers.1.self_attn", "lm_head"],
        )
        self.assertEqual(
            expand_skip_groups("last_2:down_proj", 10),
            ["model.layers.8.mlp.down_proj", "model.layers.9.mlp.down_proj", "lm_head"],
        )
        self.assertEqual(
            expand_skip_groups("all:o_proj", 3),
            ["model.layers.0.self_attn.o_proj", "model.layers.1.self_attn.o_proj", "model.layers.2.self_attn.o_proj", "lm_head"],
        )
        self.assertEqual(
            expand_skip_groups("layer_0:mlp", 10),
            ["model.layers.0.mlp", "lm_head"],
        )

    def test_recommend_mixed_precision_and_cli(self) -> None:
        scan_rows = [
            {"group": "first_4:mlp", "kl_drop": 0.06, "extra_vram_mb": 400},
            {"group": "first_4:down_proj", "kl_drop": 0.04, "extra_vram_mb": 140},
            {"group": "first_4:o_proj", "kl_drop": 0.02, "extra_vram_mb": 80},
            {"group": "last_4:down_proj", "kl_drop": 0.03, "extra_vram_mb": 140},
            {"group": "embed", "kl_drop": 0.0, "extra_vram_mb": 9},
        ]
        rec = recommend_mixed_precision(scan_rows, budget_mb=380, max_groups=3, num_layers=28)
        selected = {c["group"] for c in rec["selected"]}
        # first_4:mlp (400MB) exceeds budget; all three non-overlapping projections fit (360MB).
        self.assertEqual(selected, {"first_4:down_proj", "first_4:o_proj", "last_4:down_proj"})
        self.assertAlmostEqual(rec["est_vram_mb"], 360.0, places=1)
        self.assertIn("ffn_down", rec["llama_override_regex"])
        md = render_recommend_md(rec)
        self.assertIn("--keep-fp16", md)
        self.assertIn("additive estimate", md)

        # Ensure overlapping pair (first_4:mlp + first_4:down_proj) is never selected together.
        rec2 = recommend_mixed_precision(scan_rows, budget_mb=600, max_groups=2, num_layers=28)
        sel2 = {c["group"] for c in rec2["selected"]}
        self.assertFalse({"first_4:mlp", "first_4:down_proj"} <= sel2)
        self.assertEqual(sel2, {"first_4:mlp", "last_4:down_proj"})

        with tempfile.TemporaryDirectory() as td:
            in_json = Path(td) / "scan.json"
            out_md = Path(td) / "rec.md"
            in_json.write_text(json.dumps(scan_rows), encoding="utf-8")
            rc = cli_main(["recommend", str(in_json), "--budget-mb", "380", "--num-layers", "28", "--out", str(out_md)])
            self.assertEqual(rc, 0)
            self.assertIn("first_4:down_proj", out_md.read_text(encoding="utf-8"))

    def test_calib_ko_en_mixed_balanced_and_no_leakage(self) -> None:
        path = ROOT / "examples" / "calib_ko_en_128.jsonl"
        if not path.exists():
            self.skipTest("calib_ko_en_128.jsonl not generated yet")
        rows = load_prompts(path)
        self.assertEqual(len(rows), 128)
        self.assertEqual(len({r["id"] for r in rows}), 128)
        self.assertEqual(len({r["text"] for r in rows}), 128)
        ko_cnt = sum(1 for r in rows if r["source_lang"] == "ko")
        en_cnt = sum(1 for r in rows if r["source_lang"] == "en")
        self.assertEqual((ko_cnt, en_cnt), (64, 64))
        domains: dict[str, int] = {}
        for r in rows:
            domains[r["domain"]] = domains.get(r["domain"], 0) + 1
        self.assertEqual(domains, {"legal_policy": 32, "tech_systems": 32, "finance_data": 32, "general_reasoning": 32})
        for eval_name in ("ko_diagnostic_v1.jsonl", "ko_diagnostic_v2.jsonl"):
            eval_norm = ["".join(r["prompt"].split()).lower() for r in load_prompts(ROOT / "examples" / eval_name)]
            for r in rows:
                nt = "".join(r["text"].split()).lower()
                for ep in eval_norm:
                    self.assertNotIn(nt, ep)


if __name__ == "__main__":
    unittest.main()
