from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(slots=True)
class BenchResult:
    name: str
    backend: str
    shape: str
    dtype: str
    median_ms: float
    p95_ms: float
    iters: int


def bench_cuda_fn(fn: Callable[[], None], warmup: int = 20, iters: int = 100) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for idx in range(iters):
        starts[idx].record()
        fn()
        ends[idx].record()

    torch.cuda.synchronize()
    times = [starts[idx].elapsed_time(ends[idx]) for idx in range(iters)]
    median_ms = statistics.median(times)
    p95_ms = statistics.quantiles(times, n=20)[-1] if len(times) > 1 else times[0]
    return median_ms, p95_ms
