"""Optional GPU runner for HuggingFace models (designed for RTX 4070 SUPER 12GB / Colab T4).

All heavy dependencies (`torch`, `transformers`, `bitsandbytes`) are imported lazily
so core `facet` analysis, comparison, scoring, and HTML X-ray commands remain zero-dependency.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from facet._hf_utils import format_chat_prompt, build_hf_load_kwargs
from facet.layer_scan import expand_skip_groups
from facet.schemas import PromptTrace, TokenStep, load_traces, save_traces
from facet.scoring import load_prompts, score_output

PrecisionMode = Literal["fp16", "bf16", "int8", "nf4"]
KvCacheMode = Literal["none", "int8", "int4", "int4_sink", "int4_kivi", "int4_kivi_sink"]


def build_kv_cache(kv_cache: KvCacheMode):
    """Build a fake-quantized DynamicCache (lazy-imports torch & transformers)."""
    if kv_cache == "none":
        return None
    import torch
    from transformers.cache_utils import DynamicCache

    def _fq_per_token(t: torch.Tensor, qmax: float) -> torch.Tensor:
        f = t.float()
        tmin = f.amin(dim=-1, keepdim=True)
        tmax = f.amax(dim=-1, keepdim=True)
        scale = (tmax - tmin).clamp(min=1e-8) / qmax
        q = torch.round((f - tmin) / scale).clamp(0.0, qmax)
        return (q * scale + tmin).to(t.dtype)

    def _fq_per_token_with_sink(t: torch.Tensor, qmax: float, start_pos: int, sink: int) -> torch.Tensor:
        if sink <= 0 or start_pos >= sink:
            return _fq_per_token(t, qmax)
        seq_len = int(t.shape[-2])
        keep = max(0, min(seq_len, sink - start_pos))
        if keep >= seq_len:
            return t
        if keep == 0:
            return _fq_per_token(t, qmax)
        return torch.cat([t[:, :, :keep, :], _fq_per_token(t[:, :, keep:, :], qmax)], dim=-2)

    def _fq_per_channel_group(t: torch.Tensor, qmax: float, group_size: int) -> torch.Tensor:
        bsz, heads, seq_len, dim = t.shape
        n_groups = seq_len // group_size
        blk = t.float().view(bsz, heads, n_groups, group_size, dim)
        tmin = blk.amin(dim=3, keepdim=True)
        tmax = blk.amax(dim=3, keepdim=True)
        scale = (tmax - tmin).clamp(min=1e-8) / qmax
        q = torch.round((blk - tmin) / scale).clamp(0.0, qmax)
        return (q * scale + tmin).view(bsz, heads, seq_len, dim).to(t.dtype)

    if kv_cache in ("int8", "int4"):
        qmax = 255.0 if kv_cache == "int8" else 15.0

        class _FakeQuantDynamicCache(DynamicCache):
            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                return super().update(
                    _fq_per_token(key_states, qmax),
                    _fq_per_token(value_states, qmax),
                    layer_idx,
                    *args,
                    **kwargs,
                )

        return _FakeQuantDynamicCache()

    if kv_cache == "int4_sink":
        sink_tokens = 4

        class _SinkDynamicCache(DynamicCache):
            def __init__(self):
                super().__init__()
                self._seen: dict[int, int] = {}

            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                start = self._seen.get(layer_idx, 0)
                seq = int(key_states.shape[-2])
                self._seen[layer_idx] = start + seq
                k_q = _fq_per_token_with_sink(key_states, 15.0, start, sink_tokens)
                v_q = _fq_per_token_with_sink(value_states, 15.0, start, sink_tokens)
                return super().update(k_q, v_q, layer_idx, *args, **kwargs)

        return _SinkDynamicCache()

    if kv_cache in ("int4_kivi", "int4_kivi_sink"):
        sink_tokens = 4 if kv_cache == "int4_kivi_sink" else 0
        group_size = 32

        class _KiviDynamicCache(DynamicCache):
            def __init__(self):
                super().__init__()
                self._seen: dict[int, int] = {}
                self._k_q_end: dict[int, int] = {}

            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                start = self._seen.get(layer_idx, 0)
                seq = int(key_states.shape[-2])
                self._seen[layer_idx] = start + seq
                v_q = _fq_per_token_with_sink(value_states, 15.0, start, sink_tokens)
                keys, values = super().update(key_states, v_q, layer_idx, *args, **kwargs)
                total_seq = int(keys.shape[-2])
                # Causal per-channel quantization: never peek at future target tokens in parallel TF chunk.
                limit = total_seq if (start == 0 or seq == 1) else start
                q_end = self._k_q_end.get(layer_idx, sink_tokens)
                n_groups = max(0, (limit - q_end) // group_size)
                if n_groups > 0:
                    next_end = q_end + n_groups * group_size
                    deq = _fq_per_channel_group(keys[:, :, q_end:next_end, :], 15.0, group_size)
                    keys[:, :, q_end:next_end, :] = deq
                    if hasattr(self, "layers") and layer_idx < len(self.layers):
                        layer_obj = self.layers[layer_idx]
                        if hasattr(layer_obj, "keys") and layer_obj.keys.data_ptr() != keys.data_ptr():
                            layer_obj.keys[:, :, q_end:next_end, :] = deq
                    self._k_q_end[layer_idx] = next_end
                return keys, values

        return _KiviDynamicCache()

    raise ValueError(f"Unsupported kv_cache mode: {kv_cache}")


def _format_prompt(tokenizer, prompt_text: str, use_chat_template: bool) -> str:
    return format_chat_prompt(tokenizer, prompt_text, use_chat_template)


def run_hf_trace(
    model_id: str,
    prompts_path: str | Path,
    out_path: str | Path,
    *,
    precision: PrecisionMode = "fp16",
    max_new_tokens: int = 96,
    top_k: int = 5,
    teacher_forcing_from: str | Path | None = None,
    use_chat_template: bool = True,
    trust_remote_code: bool = False,
    keep_fp16: str | Sequence[str] | None = None,
    kv_cache: KvCacheMode = "none",
    progress_every: int = 20,
) -> list[PromptTrace]:
    """Run greedy decoding (or teacher-forced scoring) and dump token-level top-k probs.

    When ``teacher_forcing_from`` points to a baseline FP16 trace JSONL, the quantized model
    evaluates exact probability distributions at every baseline token position using saved
    ``token_id`` values — guaranteeing 1:1 aligned token-by-token KL/JS divergence without
    sequence drift or BPE byte-fallback re-tokenization bugs.
    """
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "GPU dependencies are not installed. Install with: pip install -e '.[gpu]'"
        ) from exc

    prompts = load_prompts(prompts_path)
    teacher_map: dict[str, list[TokenStep]] = {}
    if teacher_forcing_from:
        for tr in load_traces(teacher_forcing_from):
            teacher_map[tr.id] = list(tr.tokens)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    resolved_skips: list[str] = []
    if keep_fp16 and precision in ("int8", "nf4"):
        num_layers = int(
            getattr(AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code), "num_hidden_layers", 28)
        )
        resolved_skips = expand_skip_groups(keep_fp16, num_layers)

    kwargs = build_hf_load_kwargs(
        precision,
        trust_remote_code=trust_remote_code,
        skip_modules=resolved_skips or None,
    )

    def _make_kv_cache():
        return build_kv_cache(kv_cache)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    device = next(model.parameters()).device

    traces: list[PromptTrace] = []
    run_start = time.perf_counter()
    total = len(prompts)

    for idx, item in enumerate(prompts, start=1):
        pid = str(item["id"])
        category = str(item.get("category", "uncategorized"))
        raw_prompt = str(item["prompt"])
        expected = str(item.get("expected", ""))
        formatted = _format_prompt(tokenizer, raw_prompt, use_chat_template)
        enc = tokenizer(formatted, return_tensors="pt").to(device)
        prompt_len = int(enc["input_ids"].shape[1])

        steps: list[TokenStep] = []
        ttft_ms = 0.0
        gen_tokens: list[int] = []
        teacher_mode = False

        t_start = time.perf_counter()
        with torch.no_grad():
            if pid in teacher_map and teacher_map[pid]:
                teacher_mode = True
                base_steps = teacher_map[pid]
                if all(s.token_id is not None for s in base_steps):
                    target_ids = [int(s.token_id) for s in base_steps]
                else:
                    raw_toks = [s.token for s in base_steps]
                    target_ids = tokenizer.convert_tokens_to_ids(raw_toks)
                    if any(tid is None or tid == tokenizer.unk_token_id for tid in target_ids):
                        target_ids = tokenizer("".join(raw_toks), add_special_tokens=False)["input_ids"]
                target_tensor = torch.tensor([target_ids], device=device, dtype=torch.long)
                if kv_cache != "none":
                    cache = _make_kv_cache()
                    if prompt_len > 1:
                        model(input_ids=enc["input_ids"][:, :-1], past_key_values=cache, use_cache=True)
                    step_in = torch.cat([enc["input_ids"][:, -1:], target_tensor], dim=1)
                    out = model(input_ids=step_in, past_key_values=cache, use_cache=True)
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    logits = out.logits[0, : len(target_ids)]
                else:
                    combined = torch.cat([enc["input_ids"], target_tensor], dim=1)
                    out = model(input_ids=combined)
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    logits = out.logits[0, prompt_len - 1 : prompt_len - 1 + len(target_ids)]
                probs_all = torch.softmax(logits.float(), dim=-1)
                for pos, tid in enumerate(target_ids):
                    probs = probs_all[pos]
                    top_vals, top_idxs = torch.topk(probs, k=min(top_k, probs.shape[-1]))
                    steps.append(
                        TokenStep(
                            pos=pos,
                            token=tokenizer.decode([int(tid)]),
                            token_id=int(tid),
                            prob=float(probs[int(tid)].item()),
                            top_k=[
                                {"token": tokenizer.decode([int(ix)]), "prob": float(val)}
                                for val, ix in zip(top_vals.tolist(), top_idxs.tolist())
                            ],
                        )
                    )
                gen_tokens = target_ids
            else:
                past = _make_kv_cache() if kv_cache != "none" else None
                next_input = enc["input_ids"]
                for pos in range(max_new_tokens):
                    out = model(input_ids=next_input, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
                    if pos == 0:
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    top_vals, top_idxs = torch.topk(probs, k=min(top_k, probs.shape[-1]))
                    chosen = int(top_idxs[0].item())
                    gen_tokens.append(chosen)
                    steps.append(
                        TokenStep(
                            pos=pos,
                            token=tokenizer.decode([chosen]),
                            token_id=chosen,
                            prob=float(top_vals[0].item()),
                            top_k=[
                                {"token": tokenizer.decode([int(ix)]), "prob": float(val)}
                                for val, ix in zip(top_vals.tolist(), top_idxs.tolist())
                            ],
                        )
                    )
                    if tokenizer.eos_token_id is not None and chosen == tokenizer.eos_token_id:
                        break
                    next_input = torch.tensor([[chosen]], device=device, dtype=torch.long)

        if (kv_cache != "none" or prompt_len > 512) and torch.cuda.is_available():
            past = None
            out = None
            torch.cuda.empty_cache()
        elapsed = max(1e-6, time.perf_counter() - t_start)
        tps = len(gen_tokens) / elapsed
        vram_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0
        output_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        passed = (
            score_output(
                category,
                output_text,
                expected,
                accepted=item.get("accepted"),
                meta=item.get("meta"),
            )
            if expected and not teacher_mode
            else None
        )

        traces.append(
            PromptTrace(
                id=pid,
                category=category,
                model=model_id,
                precision=precision,
                prompt=raw_prompt,
                output=output_text,
                ttft_ms=round(ttft_ms, 2),
                tps=round(tps, 2),
                vram_mb=round(vram_mb, 1),
                synthetic=False,
                passed=passed,
                expected=expected,
                tokens=steps,
                meta={
                    "teacher_forced": teacher_mode,
                    "chat_template": bool(use_chat_template and getattr(tokenizer, "chat_template", None)),
                    **({"keep_fp16": resolved_skips} if resolved_skips else {}),
                    **({"kv_cache": kv_cache} if kv_cache != "none" else {}),
                    **dict(item.get("meta", {})),
                },
            )
        )

        if progress_every and (idx % progress_every == 0 or idx == total):
            wall = time.perf_counter() - run_start
            eta = (wall / idx) * (total - idx)
            print(f"[{idx}/{total}] {model_id} ({precision}) elapsed={wall:.1f}s eta={eta:.1f}s", flush=True)

    save_traces(traces, out_path)
    return traces
