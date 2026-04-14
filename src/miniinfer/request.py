from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from time import perf_counter
from typing import Any

from miniinfer.config import SamplingConfig


class RequestState(Enum):
    WAITING = auto()
    PREFILL = auto()
    DECODE = auto()
    FINISHED = auto()


@dataclass(slots=True)
class RequestMetrics:
    created_at: float = field(default_factory=perf_counter)
    first_token_at: float | None = None
    finished_at: float | None = None
    prompt_tokens: int = 0
    generated_tokens: int = 0

    @property
    def ttft_seconds(self) -> float | None:
        if self.first_token_at is None:
            return None
        return self.first_token_at - self.created_at

    @property
    def total_latency_seconds(self) -> float | None:
        if self.finished_at is None:
            return None
        return self.finished_at - self.created_at


@dataclass(slots=True)
class Request:
    request_id: str
    prompt: str
    prompt_token_ids: list[int]
    sampling: SamplingConfig
    state: RequestState = RequestState.WAITING
    generated_token_ids: list[int] = field(default_factory=list)
    past_key_values: Any | None = None
    is_finished: bool = False
    finish_reason: str | None = None
    metrics: RequestMetrics = field(default_factory=RequestMetrics)

    def __post_init__(self) -> None:
        self.metrics.prompt_tokens = len(self.prompt_token_ids)

    @property
    def next_input_token_id(self) -> int | None:
        if not self.generated_token_ids:
            return None
        return self.generated_token_ids[-1]

    def mark_first_token(self) -> None:
        if self.metrics.first_token_at is None:
            self.metrics.first_token_at = perf_counter()

    def append_token(self, token_id: int) -> None:
        self.generated_token_ids.append(token_id)
        self.metrics.generated_tokens += 1
        self.mark_first_token()

    def mark_finished(self, reason: str) -> None:
        if self.is_finished:
            return
        self.is_finished = True
        self.finish_reason = reason
        self.state = RequestState.FINISHED
        self.metrics.finished_at = perf_counter()
