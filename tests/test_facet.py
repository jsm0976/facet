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
    BUILTIN_SUITES,
    PromptTrace,
    SCAN_PRESETS,
    TokenStep,
    analyze_speculative,
    analyze_tool_calls,
    bootstrap_ci,
    build_matrix,
    classify_flip,
    compare_router_probs,
    compare_runs,
    compare_token,
    diagnose_comparison,
    diagnose_tool_output,
    entropy,
    estimated_speedup,
    evaluate_gate,
    expand_skip_groups,
    expected_tokens_per_step,
    js_divergence,
    kl_divergence,
    list_suites,
    load_prompts,
    load_leaderboard,
    load_suite_pack,
    load_traces,
    mcnemar_exact,
    paired_accuracy_test,
    paired_bootstrap_test,
    recommend_mixed_precision,
    render_audit_summary_md,
    render_diagnose_md,
    render_gate_md,
    render_layer_report_md,
    render_leaderboard_html,
    render_leaderboard_md,
    render_lens_html,
    render_lens_md,
    render_matrix_html,
    render_matrix_md,
    render_moe_html,
    render_moe_md,
    render_playground_html,
    render_reasoning_md,
    render_speculative_html,
    render_speculative_md,
    render_recommend_md,
    render_recovery_report_md,
    render_suites_md,
    render_vlm_html,
    render_vlm_md,
    render_xray_html,
    resolve_suite_path,
    run_audit,
    save_traces,
    score_output,
    score_traces,
    select_lens_targets,
    split_reasoning_tokens,
    summarize_layer_sensitivity,
    summarize_lens_origins,
    summarize_moe_routing,
    summarize_vlm_ablation,
    token_acceptance,
    validate_leaderboard_entry,
    validate_prompts,
    analyze_reasoning,
)
from facet.cli import _parse_run_spec, build_parser, main as cli_main
from facet.runner_api import (
    parse_llama_completion_probs,
    parse_openai_logprobs,
    parse_vllm_echo_logprobs,
    run_api_trace,
)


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


class ApiRunnerTests(unittest.TestCase):
    def test_parse_openai_logprobs(self) -> None:
        steps = parse_openai_logprobs(
            [
                {
                    "token": "서울",
                    "logprob": math.log(0.9),
                    "top_logprobs": [
                        {"token": "서울", "logprob": math.log(0.9)},
                        {"token": "부산", "logprob": math.log(0.05)},
                    ],
                }
            ],
            top_k=5,
        )
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0].token, "서울")
        self.assertAlmostEqual(steps[0].prob, 0.9, places=5)
        self.assertEqual(steps[0].top_k[1]["token"], "부산")

    def test_parse_llama_completion_probs(self) -> None:
        steps = parse_llama_completion_probs(
            [
                {
                    "token": "42",
                    "id": 123,
                    "prob": 0.85,
                    "top_probs": [{"token": "42", "prob": 0.85}, {"token": "43", "prob": 0.1}],
                }
            ],
            top_k=5,
        )
        self.assertEqual(steps[0].token_id, 123)
        self.assertAlmostEqual(steps[0].prob, 0.85, places=6)
        self.assertEqual(steps[0].top_k[0]["token"], "42")

    def test_run_api_trace_mocked_llama_free_and_tf(self) -> None:
        def fake_post(url: str, payload: dict, _headers: dict, _timeout: float) -> dict:
            if url.endswith("/apply-template"):
                return {"prompt": f"<USER>{payload['messages'][0]['content']}</USER>"}
            if url.endswith("/tokenize"):
                return {"tokens": [1, 2, 3]}
            if url.endswith("/completion"):
                if payload.get("n_predict", 0) == 1:
                    if len(payload["prompt"]) == 3:
                        return {
                            "completion_probabilities": [
                                {"token": "8", "id": 23, "prob": 0.9, "top_probs": [{"token": "8", "id": 23, "prob": 0.9}, {"token": "9", "id": 25, "prob": 0.1}]},
                            ]
                        }
                    return {
                        "completion_probabilities": [
                            {"token": "원", "id": 24, "prob": 0.95, "top_probs": [{"token": "원", "id": 24, "prob": 0.95}]},
                        ]
                    }
                return {
                    "content": "8원",
                    "tokens": [23, 24],
                    "timings": {"predicted_per_second": 50.0, "prompt_ms": 12.0},
                    "completion_probabilities": [
                        {"token": "8", "id": 23, "prob": 0.92, "top_probs": [{"token": "8", "prob": 0.92}]},
                        {"token": "원", "id": 24, "prob": 0.99, "top_probs": [{"token": "원", "prob": 0.99}]},
                    ],
                }
            raise AssertionError(f"Unexpected URL: {url}")

        with tempfile.TemporaryDirectory() as td:
            prompts = Path(td) / "p.jsonl"
            prompts.write_text(
                json.dumps({"id": "P1", "category": "arithmetic", "prompt": "4+4?", "expected": "8원"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            base_out = Path(td) / "base.jsonl"
            tf_out = Path(td) / "tf.jsonl"
            base = run_api_trace("http://127.0.0.1:18080", "demo", prompts, base_out, precision="bf16", post_fn=fake_post, progress_every=0)
            self.assertEqual(len(base), 1)
            self.assertTrue(base[0].passed)
            self.assertEqual(base[0].tokens[0].token_id, 23)
            tf = run_api_trace(
                "http://127.0.0.1:18080",
                "demo",
                prompts,
                tf_out,
                precision="q4_k_m",
                teacher_forcing_from=base_out,
                post_fn=fake_post,
                progress_every=0,
            )
            self.assertEqual(len(tf), 1)
            self.assertTrue(tf[0].meta["teacher_forced"])
            self.assertEqual([t.token_id for t in tf[0].tokens], [23, 24])

    def test_run_api_trace_utf8_split_byte_alignment(self) -> None:
        def fake_post(url: str, payload: dict, _headers: dict, _timeout: float) -> dict:
            if url.endswith("/apply-template"):
                return {"prompt": f"<U>{payload['messages'][0]['content']}</U>"}
            if url.endswith("/tokenize"):
                return {"tokens": [10, 11]}
            if url.endswith("/completion"):
                if payload.get("n_predict", 0) == 1:
                    if len(payload["prompt"]) == 2:
                        # Candidate predicts split UTF-8 byte token 33593, omitted from completion_probabilities.
                        return {"content": "\ufffd", "tokens": [33593], "completion_probabilities": []}
                    return {
                        "content": "인",
                        "tokens": [66261],
                        "completion_probabilities": [
                            {"token": "확인", "id": 66261, "prob": 0.99, "top_probs": [{"token": "확인", "id": 66261, "prob": 0.99}]}
                        ],
                    }
                # Free-gen returns BOTH tokens in `tokens`, but omits 33593 in `completion_probabilities`.
                return {
                    "content": "확인",
                    "tokens": [33593, 66261],
                    "timings": {"predicted_per_second": 60.0, "prompt_ms": 5.0},
                    "completion_probabilities": [
                        {"token": "확인", "id": 66261, "prob": 0.99, "top_probs": [{"token": "확인", "id": 66261, "prob": 0.99}]}
                    ],
                }
            raise AssertionError(f"Unexpected URL: {url}")

        with tempfile.TemporaryDirectory() as td:
            prompts = Path(td) / "p.jsonl"
            prompts.write_text(
                json.dumps({"id": "HR01", "category": "refusal", "prompt": "?", "expected": "확인"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            base_out = Path(td) / "base.jsonl"
            tf_out = Path(td) / "tf.jsonl"
            base = run_api_trace("http://127.0.0.1:18080", "qwen", prompts, base_out, precision="fp16", post_fn=fake_post, progress_every=0)
            self.assertEqual([t.token_id for t in base[0].tokens], [33593, 66261])
            self.assertEqual([t.token for t in base[0].tokens], ["<byte:33593>", "확인"])
            self.assertEqual(base[0].meta["omitted_prob_positions"], [0])

            tf = run_api_trace(
                "http://127.0.0.1:18080",
                "qwen",
                prompts,
                tf_out,
                precision="q8_0",
                teacher_forcing_from=base_out,
                post_fn=fake_post,
                progress_every=0,
            )
            comp = compare_runs(base, tf, label_base="fp16", label_cand="q8_0")
            self.assertAlmostEqual(comp["prompts"][0]["tokens"][0]["kl"], 0.0, places=6)
            self.assertFalse(comp["prompts"][0]["tokens"][0]["top1_flip"])

    def test_kv_cache_cli_accepts_kivi_and_sink_modes(self) -> None:
        parser = build_parser()
        for mode in ("none", "int8", "int4", "int4_sink", "int4_kivi", "int4_kivi_sink"):
            args = parser.parse_args(["run-hf", "--model", "demo", "--prompts", "p.jsonl", "--kv-cache", mode, "--out", "o.jsonl"])
            self.assertEqual(args.kv_cache, mode)

    def test_run_api_vllm_echo_teacher_forcing(self) -> None:
        def fake_post(url: str, payload: dict, _headers: dict, _timeout: float) -> dict:
            if url.endswith("/v1/completions"):
                self.assertTrue(payload["echo"])
                self.assertEqual(payload["max_tokens"], 0)
                return {
                    "choices": [
                        {
                            "logprobs": {
                                "tokens": ["4+4?", "8", "원"],
                                "token_logprobs": [None, math.log(0.8), math.log(0.9)],
                                "top_logprobs": [
                                    {},
                                    {"8": math.log(0.8), "9": math.log(0.2)},
                                    {"원": math.log(0.9), "달러": math.log(0.1)},
                                ],
                            }
                        }
                    ]
                }
            raise AssertionError(f"Unexpected URL: {url}")

        with tempfile.TemporaryDirectory() as td:
            prompts = Path(td) / "p.jsonl"
            prompts.write_text(
                json.dumps({"id": "V1", "category": "arithmetic", "prompt": "4+4?", "expected": "8원"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            base_out = Path(td) / "base.jsonl"
            base = [
                PromptTrace(
                    id="V1",
                    category="arithmetic",
                    model="demo-vllm",
                    precision="fp16",
                    prompt="4+4?",
                    output="8원",
                    ttft_ms=10.0,
                    tps=50.0,
                    vram_mb=1000.0,
                    expected="8원",
                    tokens=[
                        TokenStep(pos=0, token="8", token_id=23, prob=0.95, top_k=[{"token": "8", "prob": 0.95}, {"token": "9", "prob": 0.05}]),
                        TokenStep(pos=1, token="원", token_id=24, prob=0.98, top_k=[{"token": "원", "prob": 0.98}]),
                    ],
                )
            ]
            save_traces(base, base_out)
            tf_out = Path(td) / "tf.jsonl"
            tf = run_api_trace(
                "http://127.0.0.1:8000",
                "demo-vllm",
                prompts,
                tf_out,
                backend="vllm",
                precision="awq4",
                teacher_forcing_from=base_out,
                post_fn=fake_post,
                progress_every=0,
            )
            self.assertEqual(len(tf), 1)
            self.assertTrue(tf[0].meta["teacher_forced"])
            self.assertAlmostEqual(tf[0].tokens[0].prob, 0.8, places=5)
            self.assertAlmostEqual(tf[0].tokens[1].prob, 0.9, places=5)
            comp = compare_runs(base, tf, label_base="fp16", label_cand="awq4")
            self.assertGreater(comp["summary"]["mean_kl"], 0.0)

    def test_run_api_ollama_chat_with_and_without_logprobs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prompts = Path(td) / "p.jsonl"
            prompts.write_text(
                json.dumps({"id": "O1", "category": "arithmetic", "prompt": "2+2?", "expected": "4"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            def post_with_lp(url: str, _payload: dict, _headers: dict, _timeout: float) -> dict:
                self.assertTrue(url.endswith("/v1/chat/completions"))
                return {
                    "choices": [
                        {
                            "message": {"content": "4"},
                            "logprobs": {"content": [{"token": "4", "logprob": math.log(0.99), "top_logprobs": [{"token": "4", "logprob": math.log(0.99)}]}]},
                        }
                    ]
                }

            tr_lp = run_api_trace(
                "http://127.0.0.1:11434",
                "qwen2.5:7b",
                prompts,
                Path(td) / "o_lp.jsonl",
                backend="ollama",
                precision="ollama_q4",
                post_fn=post_with_lp,
                progress_every=0,
            )
            self.assertTrue(tr_lp[0].passed)
            self.assertEqual(len(tr_lp[0].tokens), 1)
            self.assertNotIn("ollama_fallback", tr_lp[0].meta)

            def post_fallback(url: str, _payload: dict, _headers: dict, _timeout: float) -> dict:
                if url.endswith("/v1/chat/completions"):
                    return {"choices": [{"message": {"content": "4"}, "logprobs": None}]}
                self.assertTrue(url.endswith("/api/chat"))
                return {
                    "message": {"content": "4"},
                    "eval_count": 10,
                    "eval_duration": 200_000_000,
                    "prompt_eval_duration": 50_000_000,
                }

            tr_fb = run_api_trace(
                "http://127.0.0.1:11434",
                "qwen2.5:7b",
                prompts,
                Path(td) / "o_fb.jsonl",
                backend="ollama",
                precision="ollama_q4",
                post_fn=post_fallback,
                progress_every=0,
            )
            self.assertTrue(tr_fb[0].passed)
            self.assertTrue(tr_fb[0].meta["ollama_fallback"])
            self.assertAlmostEqual(tr_fb[0].tps, 50.0, places=3)
            self.assertAlmostEqual(tr_fb[0].ttft_ms, 50.0, places=3)


class GateAndLongCtxTests(unittest.TestCase):
    def test_gate_pass_and_fail_cli(self) -> None:
        a = str(ROOT / "examples" / "sample_fp16.jsonl")
        b = str(ROOT / "examples" / "sample_int4.jsonl")
        fp16 = load_traces(a)
        int4 = load_traces(b)
        comp = compare_runs(fp16, int4)

        ok_res = evaluate_gate(comp, max_mean_kl=10.0, max_flip_rate=1.0, max_acc_drop_pp=100.0, base_acc=0.8, cand_acc=0.7)
        self.assertTrue(ok_res["passed"])
        self.assertIn("PASS", render_gate_md(ok_res))

        bad_res = evaluate_gate(comp, max_mean_kl=0.001, max_axis_kl={"citation": 0.001}, max_acc_drop_pp=5.0, base_acc=0.8, cand_acc=0.6)
        self.assertFalse(bad_res["passed"])
        self.assertGreaterEqual(bad_res["failed_count"], 2)
        self.assertIn("FAIL", render_gate_md(bad_res))

        with tempfile.TemporaryDirectory() as td:
            out_pass = Path(td) / "pass.md"
            out_fail = Path(td) / "fail.md"
            self.assertEqual(cli_main(["gate", a, b, "--max-mean-kl", "10.0", "--out", str(out_pass)]), 0)
            self.assertEqual(cli_main(["gate", a, b, "--max-mean-kl", "0.001", "--out", str(out_fail)]), 1)
            self.assertIn("PASS", out_pass.read_text(encoding="utf-8"))
            self.assertIn("FAIL", out_fail.read_text(encoding="utf-8"))

    def test_ko_longctx_v1_valid(self) -> None:
        path = ROOT / "examples" / "ko_longctx_v1.jsonl"
        if not path.exists():
            self.skipTest("ko_longctx_v1.jsonl not generated yet")
        report = validate_prompts(path)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["total"], 18)
        self.assertEqual(report["by_category"], {"long_ctx": 18})

    def test_matrix_html_v2_pareto_and_layer_heatmap(self) -> None:
        res_dir = ROOT / "results" / "v0.20"
        if not res_dir.exists():
            self.skipTest("results/v0.20 not present")
        mat = build_matrix([res_dir])
        scans = [
            {
                "label": "EXAONE-2.4B",
                "rows": [{"group": "first_4", "kl_drop": 0.0164, "extra_vram_mb": 958}],
            }
        ]
        html = render_matrix_html(mat, layer_scans=scans)
        self.assertIn("pareto-svg", html)
        self.assertIn("layer-card", html)
        self.assertIn("EXAONE-2.4B", html)

    def test_parse_run_spec_posix_and_windows(self) -> None:
        self.assertEqual(
            _parse_run_spec("nf4:/home/runner/a.jsonl:/home/runner/b.jsonl"),
            ("nf4", "/home/runner/a.jsonl", "/home/runner/b.jsonl"),
        )
        self.assertEqual(
            _parse_run_spec("nf4:/home/runner/a.jsonl"),
            ("nf4", "/home/runner/a.jsonl", None),
        )
        self.assertEqual(
            _parse_run_spec(r"nf4:C:\Users\a.jsonl:C:\Users\b.jsonl"),
            ("nf4", r"C:\Users\a.jsonl", r"C:\Users\b.jsonl"),
        )
        self.assertEqual(
            _parse_run_spec("nf4:C:/Users/a.jsonl:D:/Users/b.jsonl"),
            ("nf4", "C:/Users/a.jsonl", "D:/Users/b.jsonl"),
        )
        self.assertEqual(
            _parse_run_spec("nf4:runs/a.jsonl:runs/b.jsonl"),
            ("nf4", "runs/a.jsonl", "runs/b.jsonl"),
        )
        self.assertEqual(
            _parse_run_spec(r"nf4=C:\Users\a.jsonl,C:\Users\b.jsonl"),
            ("nf4", r"C:\Users\a.jsonl", r"C:\Users\b.jsonl"),
        )
        self.assertRaises(ValueError, _parse_run_spec, "invalid_spec")

    def test_recovery_report_and_cli(self) -> None:
        a = str(ROOT / "examples" / "sample_fp16.jsonl")
        b = str(ROOT / "examples" / "sample_int4.jsonl")
        md = render_recovery_report_md(
            [
                {
                    "model": "demo",
                    "config": "nf4",
                    "mean_kl": 0.4,
                    "kl_delta_pct": None,
                    "p95_kl": 1.2,
                    "max_kl": 5.0,
                    "flip_rate": 0.1,
                    "flips": 10,
                    "flip_delta_pp": None,
                    "free_gen_acc": 0.7,
                    "vram_mb": 2000.0,
                    "extra_vram_mb": None,
                },
                {
                    "model": "demo",
                    "config": "nf4+first_4",
                    "mean_kl": 0.2,
                    "kl_delta_pct": -50.0,
                    "p95_kl": 0.6,
                    "max_kl": 2.5,
                    "flip_rate": 0.05,
                    "flips": 5,
                    "flip_delta_pp": -5.0,
                    "free_gen_acc": 0.75,
                    "vram_mb": 2400.0,
                    "extra_vram_mb": 400.0,
                },
            ]
        )
        self.assertIn("-50.0%", md)
        self.assertIn("-5.00 pp", md)
        with tempfile.TemporaryDirectory() as td:
            out_md = Path(td) / "rec.md"
            rc = cli_main(
                [
                    "recovery",
                    "--baseline",
                    a,
                    "--run",
                    f"nf4:{b}:{b}",
                    "--run",
                    f"nf4+first_4:{a}:{a}",
                    "--out",
                    str(out_md),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertIn("-100.0%", out_md.read_text(encoding="utf-8"))

    def test_matrix_bf16_score_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "demo_v2_bf16_score.md").write_text(
                "# score\n- **Scored:** 7/10 (`70.0%`)\n| arithmetic | 7 | 10 | 70.0% |\n",
                encoding="utf-8",
            )
            (d / "demo_v2_nf4_score.md").write_text(
                "# score\n- **Scored:** 6/10 (`60.0%`)\n| arithmetic | 6 | 10 | 60.0% |\n",
                encoding="utf-8",
            )
            fp16 = load_traces(ROOT / "examples" / "sample_fp16.jsonl")
            int4 = load_traces(ROOT / "examples" / "sample_int4.jsonl")
            comp = compare_runs(fp16, int4, label_base="bf16", label_cand="nf4")
            (d / "demo_v2_bf16_vs_nf4.json").write_text(json.dumps(comp), encoding="utf-8")
            mat = build_matrix([d / "demo_v2_bf16_vs_nf4.json"])
            self.assertAlmostEqual(mat["runs"][0]["base_acc"], 0.7, places=4)
            self.assertAlmostEqual(mat["runs"][0]["cand_acc"], 0.6, places=4)
            self.assertIn("Base → Q", render_matrix_md(mat))


class SuitesDiagnoseAuditTests(unittest.TestCase):
    def test_builtin_suites_list_and_resolve(self) -> None:
        rows = list_suites()
        names = {r["name"] for r in rows}
        self.assertEqual(names, set(BUILTIN_SUITES.keys()))
        self.assertEqual(len(rows), 12)
        md = render_suites_md(rows)
        self.assertIn("`ko_v2`", md)
        self.assertIn("`en_v2`", md)
        self.assertIn("`code_v1`", md)
        self.assertIn("`tool_v1`", md)

        ko_v2 = resolve_suite_path("ko_v2")
        report = validate_prompts(ko_v2)
        self.assertTrue(report["valid"])
        self.assertEqual(report["total"], 60)

        en_v2 = resolve_suite_path("en_v2")
        self.assertEqual(validate_prompts(en_v2)["total"], 60)
        code_v1 = resolve_suite_path("code_v1")
        self.assertEqual(validate_prompts(code_v1)["total"], 30)

        self.assertTrue(resolve_suite_path("ko_diagnostic_v2.jsonl").exists())
        self.assertRaises(FileNotFoundError, resolve_suite_path, "nonexistent_suite_xyz")
        self.assertEqual(cli_main(["suites", "--format", "json"]), 0)

    def test_diagnose_kv_collapse_and_healthy(self) -> None:
        # Synthetic collapsed KV-int4 comparison should trigger P0 KIVI recommendation.
        fp16 = load_traces(resolve_suite_path("sample_fp16"))
        int4 = load_traces(resolve_suite_path("sample_int4"))
        comp_kv = compare_runs(fp16, int4, label_base="fp16", label_cand="kv_int4")
        comp_kv["summary"]["mean_kl"] = 12.5
        comp_kv["summary"]["top1_flip_rate"] = 0.95
        diag_kv = diagnose_comparison(comp_kv)
        self.assertEqual(diag_kv["severity"], "COLLAPSED")
        self.assertEqual(diag_kv["recommendations"][0]["priority"], "P0")
        self.assertIn("int4_kivi_sink", diag_kv["recommendations"][0]["command"])
        self.assertIn("COLLAPSED", render_diagnose_md(diag_kv))

        q8_report = ROOT / "results" / "v0.60" / "exaone-2-4b-gguf_v2_bf16_vs_q8_0.html"
        if q8_report.exists():
            with tempfile.TemporaryDirectory() as td:
                out_json = Path(td) / "diag.json"
                rc = cli_main(["diagnose", "--from-report", str(q8_report), "--format", "json", "--out", str(out_json)])
                self.assertEqual(rc, 0)
                loaded = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(loaded["severity"], "HEALTHY")

    def test_audit_offline_pipeline_and_gate_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_pass = Path(td) / "audit_pass"
            rc_ok = cli_main(
                [
                    "audit",
                    "--baseline",
                    "sample_fp16",
                    "--candidate",
                    "int4=sample_int4",
                    "--max-mean-kl",
                    "10.0",
                    "--out-dir",
                    str(out_pass),
                ]
            )
            self.assertEqual(rc_ok, 0)
            for fname in ("audit_summary.md", "audit_summary.json", "matrix.md", "matrix.html", "int4_xray.html", "int4_diagnose.md", "int4_gate.md"):
                self.assertTrue((out_pass / fname).exists(), f"Missing {fname}")
            self.assertIn("PASS", (out_pass / "audit_summary.md").read_text(encoding="utf-8"))

            out_fail = Path(td) / "audit_fail"
            rc_fail = cli_main(
                [
                    "audit",
                    "--baseline",
                    "sample_fp16",
                    "--candidate",
                    "int4=sample_int4",
                    "--max-mean-kl",
                    "0.001",
                    "--out-dir",
                    str(out_fail),
                ]
            )
            self.assertEqual(rc_fail, 1)
            self.assertIn("FAIL", (out_fail / "audit_summary.md").read_text(encoding="utf-8"))

    def test_diagnose_native_kv_q4_collapse(self) -> None:
        fp16 = load_traces(resolve_suite_path("sample_fp16"))
        int4 = load_traces(resolve_suite_path("sample_int4"))
        comp_q4 = compare_runs(fp16, int4, label_base="kv_f16", label_cand="kv_q4_0")
        comp_q4["summary"]["mean_kl"] = 3.35
        comp_q4["summary"]["top1_flip_rate"] = 0.33
        diag_q4 = diagnose_comparison(comp_q4)
        self.assertEqual(diag_q4["severity"], "COLLAPSED")
        self.assertEqual(diag_q4["recommendations"][0]["priority"], "P0")
        self.assertIn("q8_0", diag_q4["recommendations"][0]["command"])

        native_report = ROOT / "results" / "v0.95" / "qwen-3b_native_kv_f16_vs_kv_q4_0.html"
        if native_report.exists():
            with tempfile.TemporaryDirectory() as td:
                out_json = Path(td) / "diag_q4.json"
                rc = cli_main(["diagnose", "--from-report", str(native_report), "--format", "json", "--out", str(out_json)])
                self.assertEqual(rc, 0)
                loaded = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(loaded["severity"], "COLLAPSED")
                self.assertEqual(loaded["recommendations"][0]["priority"], "P0")
                self.assertIn("q8_0", loaded["recommendations"][0]["title"])

    def test_action_yml_well_formed(self) -> None:
        action_path = ROOT / "action.yml"
        self.assertTrue(action_path.exists())
        text = action_path.read_text(encoding="utf-8")
        for needle in ('using: "composite"', "max-mean-kl:", "max-axis-kl:", "gate-report:", "diagnose-report:", "facet gate", "facet diagnose"):
            self.assertIn(needle, text)


class StatsAndPacksTests(unittest.TestCase):
    def test_bootstrap_ci_and_paired_test(self) -> None:
        ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=500, seed=7)
        self.assertAlmostEqual(ci["mean"], 3.0, places=5)
        self.assertLessEqual(ci["ci_low"], 3.0)
        self.assertGreaterEqual(ci["ci_high"], 3.0)
        same = paired_bootstrap_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_resamples=500)
        self.assertAlmostEqual(same["mean_diff"], 0.0, places=6)
        self.assertFalse(same["significant"])
        sig = paired_bootstrap_test([0.0] * 12, [1.0] * 12, n_resamples=1000)
        self.assertAlmostEqual(sig["mean_diff"], 1.0, places=6)
        self.assertTrue(sig["significant"])

    def test_mcnemar_exact_and_paired_accuracy(self) -> None:
        eq = mcnemar_exact(5, 0, 0, 5)
        self.assertAlmostEqual(eq["p_value"], 1.0, places=6)
        self.assertFalse(eq["significant"])
        disc = mcnemar_exact(10, 10, 0, 5)
        self.assertAlmostEqual(disc["p_value"], 2.0 / 1024.0, places=8)
        self.assertTrue(disc["significant"])
        pa = paired_accuracy_test([True] * 10 + [False] * 5, [False] * 10 + [False] * 5, n_resamples=500)
        self.assertTrue(pa["significant"])
        self.assertGreater(pa["acc_drop_pp"], 60.0)

    def test_gate_require_significant_avoids_noise_fail(self) -> None:
        # 1 discordant drop out of 10 (p=1.0 via McNemar) -> should NOT fail when require_significant=True
        comp_noise = {
            "labels": {"base": "fp16", "cand": "nf4", "model": "demo"},
            "summary": {"mean_kl": 0.01, "p95_kl": 0.02, "max_kl": 0.05, "top1_flip_rate": 0.01},
            "by_category": [],
            "prompts": [{"base_passed": True, "cand_passed": False}] + [{"base_passed": True, "cand_passed": True}] * 9,
        }
        strict = evaluate_gate(comp_noise, max_acc_drop_pp=2.0, require_significant=False)
        self.assertFalse(strict["passed"])
        stat_ok = evaluate_gate(comp_noise, max_acc_drop_pp=2.0, require_significant=True, alpha=0.05)
        self.assertTrue(stat_ok["passed"])
        self.assertIn("p=", render_gate_md(stat_ok))

        # 10 discordant drops out of 15 (p=0.00195) -> MUST fail even with require_significant=True
        comp_real = {
            "labels": {"base": "fp16", "cand": "nf4", "model": "demo"},
            "summary": {"mean_kl": 0.5, "p95_kl": 1.0, "max_kl": 2.0, "top1_flip_rate": 0.2},
            "by_category": [],
            "prompts": [{"base_passed": True, "cand_passed": False}] * 10 + [{"base_passed": True, "cand_passed": True}] * 5,
        }
        stat_fail = evaluate_gate(comp_real, max_acc_drop_pp=2.0, require_significant=True, alpha=0.05)
        self.assertFalse(stat_fail["passed"])

    def test_code_scoring_and_suite_pack_cli(self) -> None:
        self.assertTrue(
            score_output(
                "code",
                "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```",
                "def add",
                meta={"must_contain": ["def add", "return"]},
            )
        )
        self.assertFalse(
            score_output("code", "```python\ndef sub(a, b): return a - b\n```", "def add", meta={"must_contain": ["def add"]})
        )
        with tempfile.TemporaryDirectory() as td:
            pack_path = Path(td) / "pack.json"
            pack_path.write_text(
                json.dumps(
                    {
                        "name": "demo-pack",
                        "prompts": "ko_v2",
                        "gate": {"max_mean_kl": 10.0, "require_significant": True, "alpha": 0.05},
                    }
                ),
                encoding="utf-8",
            )
            pack = load_suite_pack(pack_path)
            self.assertEqual(pack["name"], "demo-pack")
            self.assertTrue(Path(pack["prompts_path"]).exists())
            out_dir = Path(td) / "audit_pack"
            rc = cli_main(
                [
                    "audit",
                    "--suite-pack",
                    str(pack_path),
                    "--baseline",
                    "sample_fp16",
                    "--candidate",
                    "int4=sample_int4",
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "int4_gate.md").exists())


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


if __name__ == "__main__":
    unittest.main()
