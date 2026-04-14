from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class SamplingConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    max_new_tokens: int = 64
    do_sample: bool = False


@dataclass(slots=True)
class EngineConfig:
    model_path: Path
    device: str = "cuda"
    dtype: str = "auto"
    compile_model: bool = False
    max_batch_size: int = 8
    max_active_requests: int = 4
    max_prefill_batch_tokens: int = 4096
    trust_remote_code: bool = True
