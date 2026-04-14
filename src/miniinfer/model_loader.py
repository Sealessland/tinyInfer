from __future__ import annotations

from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

from miniinfer.config import EngineConfig


def _resolve_dtype(config: EngineConfig) -> torch.dtype | str:
    if config.dtype == "auto":
        return "auto"
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[config.dtype]


def load_tokenizer(model_path: Path, trust_remote_code: bool):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(config: EngineConfig):
    common = {
        "pretrained_model_name_or_path": str(config.model_path),
        "trust_remote_code": config.trust_remote_code,
        "torch_dtype": _resolve_dtype(config),
        "device_map": None,
    }

    try:
        model = AutoModelForCausalLM.from_pretrained(**common)
    except Exception:
        model = AutoModelForImageTextToText.from_pretrained(**common)

    model.eval()
    if config.device == "cuda" and torch.cuda.is_available():
        model.to("cuda")
    else:
        model.to("cpu")
    if config.compile_model:
        model = torch.compile(model, mode="max-autotune-no-cudagraphs")
    return model
