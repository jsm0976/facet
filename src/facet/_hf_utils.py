"""Shared lazy-imported HuggingFace / GPU utilities for facet.

Zero heavy imports at module import time so core `facet` remains pure stdlib.
All `torch`, `transformers`, `bitsandbytes`, `torchao`, and `hqq` imports happen
strictly inside the helper functions below.
"""

from __future__ import annotations

import gc
from typing import Any, Sequence

SUPPORTED_HF_PRECISIONS = (
    "fp16",
    "bf16",
    "int8",
    "nf4",
    "torchao_int4",
    "torchao_int8",
    "hqq_int4",
)


def hf_dtype_kwarg() -> str:
    """Return `dtype` on transformers >= 4.56, else legacy `torch_dtype`."""
    import transformers

    parts = [int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit()]
    major_minor = tuple(parts) if len(parts) == 2 else (0, 0)
    return "dtype" if major_minor >= (4, 56) else "torch_dtype"


def format_chat_prompt(tokenizer: Any, prompt_text: str, use_chat_template: bool = True) -> str:
    """Wrap raw text with the tokenizer chat template when enabled and available."""
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt_text}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt_text


def free_gpu_memory() -> None:
    """Run Python GC and release cached CUDA allocator blocks."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def allocated_vram_mb() -> float:
    """Return currently allocated CUDA memory in MB (0.0 if CUDA unavailable)."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.memory_allocated() / (1024 * 1024))
    except ImportError:
        pass
    return 0.0


def build_bnb_config(
    precision: str,
    *,
    skip_modules: Sequence[str] | None = None,
    compute_dtype: Any = None,
) -> Any:
    """Construct a BitsAndBytesConfig for `int8` or `nf4`."""
    import torch
    from transformers import BitsAndBytesConfig

    skips = list(dict.fromkeys(skip_modules)) if skip_modules else None
    extra = {"llm_int8_skip_modules": skips} if skips else {}
    if precision == "int8":
        return BitsAndBytesConfig(load_in_8bit=True, **extra)
    if precision == "nf4":
        cd = compute_dtype
        if cd is None:
            cd = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=cd,
            **extra,
        )
    raise ValueError(f"Unsupported BitsAndBytes precision: {precision!r}")


def build_hf_load_kwargs(
    precision: str,
    *,
    trust_remote_code: bool = False,
    skip_modules: Sequence[str] | None = None,
    compute_dtype: Any = None,
    device_map: str = "auto",
) -> dict[str, Any]:
    """Build `from_pretrained` kwargs for FP16/BF16/BnB/TorchAO/HQQ modes."""
    if precision not in SUPPORTED_HF_PRECISIONS:
        raise ValueError(
            f"Unsupported precision mode: {precision!r}. Expected one of {SUPPORTED_HF_PRECISIONS}."
        )
    import torch

    kwargs: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    if precision in ("fp16", "bf16"):
        kwargs[hf_dtype_kwarg()] = torch.float16 if precision == "fp16" else torch.bfloat16
        return kwargs

    if precision in ("int8", "nf4"):
        kwargs["quantization_config"] = build_bnb_config(
            precision,
            skip_modules=skip_modules,
            compute_dtype=compute_dtype,
        )
        return kwargs

    if precision in ("torchao_int4", "torchao_int8"):
        from transformers import TorchAoConfig
        from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig

        qcfg = Int4WeightOnlyConfig(group_size=128) if precision == "torchao_int4" else Int8WeightOnlyConfig()
        kwargs[hf_dtype_kwarg()] = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        kwargs["quantization_config"] = TorchAoConfig(quant_type=qcfg)
        return kwargs

    # hqq_int4
    from transformers import HqqConfig

    kwargs[hf_dtype_kwarg()] = torch.float16
    kwargs["quantization_config"] = HqqConfig(nbits=4, group_size=64)
    return kwargs
