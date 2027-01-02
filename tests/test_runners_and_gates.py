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
    TokenStep,
    bootstrap_ci,
    build_matrix,
    compare_runs,
    diagnose_comparison,
    evaluate_gate,
    list_suites,
    load_suite_pack,
    load_traces,
    mcnemar_exact,
    paired_accuracy_test,
    paired_bootstrap_test,
    render_diagnose_md,
    render_gate_md,
    render_matrix_html,
    render_matrix_md,
    render_recovery_report_md,
    render_suites_md,
    resolve_suite_path,
    save_traces,
    score_output,
    validate_prompts,
)
from facet.cli import _parse_run_spec, build_parser, main as cli_main
from facet.runner_api import (
    parse_llama_completion_probs,
    parse_openai_logprobs,
    run_api_trace,
)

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


if __name__ == "__main__":
    unittest.main()
