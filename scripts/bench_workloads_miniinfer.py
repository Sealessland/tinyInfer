from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from miniinfer.config import EngineConfig, SamplingConfig
from miniinfer.engine import MiniInferEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scenario benchmark for MiniInfer.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--scenario", choices=["long_seq", "high_concurrency", "memory_stress"], required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def make_prompts(count: int, repeat: int, ask: str) -> list[str]:
    base = (
        "你是一个推理框架研究助手。请结合大模型在线推理系统回答问题，重点关注 "
        "prefill/decode 分离、KV cache、continuous batching、chunked prefill、"
        "block KV cache、吞吐、TTFT 和显存占用。"
    )
    long_context = " ".join(
        [
            "长 prompt 会显著抬高 prefill 成本，decode 阶段更接近 memory-bound。",
            "请求调度需要在公平性、首 token 延迟和整体吞吐之间做权衡。",
            "显存优化通常依赖 KV cache 管理、prefix reuse 和更稳定的批处理策略。",
        ]
        * repeat
    )
    return [f"{base}\n{long_context}\n请求{i+1}: {ask}" for i in range(count)]


def build_scenario(name: str) -> tuple[list[str], SamplingConfig, int, int]:
    if name == "long_seq":
        prompts = make_prompts(6, 28, "请总结长序列输入对推理性能的影响，并给出 3 条优化建议。")
        return prompts, SamplingConfig(max_new_tokens=48), 4, 8192
    if name == "high_concurrency":
        prompts = make_prompts(24, 5, "请用两句话解释 continuous batching 的作用。")
        return prompts, SamplingConfig(max_new_tokens=24), 16, 4096
    prompts = make_prompts(12, 18, "请分析在较高并发下 KV cache 管理对显存和延迟的影响。")
    return prompts, SamplingConfig(max_new_tokens=64), 8, 8192


def main() -> None:
    args = build_parser().parse_args()
    prompts, sampling, max_batch_size, max_prefill_batch_tokens = build_scenario(args.scenario)
    engine = MiniInferEngine(
        EngineConfig(
            model_path=args.model_path,
            device=args.device,
            dtype=args.dtype,
            compile_model=args.compile_model,
            max_batch_size=max_batch_size,
            max_prefill_batch_tokens=max_prefill_batch_tokens,
        )
    )

    engine.generate(prompts=["warmup"], sampling=SamplingConfig(max_new_tokens=1))
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    outputs = engine.generate(prompts=prompts, sampling=sampling)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    ttfts = [out.ttft_seconds for out in outputs if out.ttft_seconds is not None]
    latencies = [out.total_latency_seconds for out in outputs if out.total_latency_seconds is not None]
    total_generated = sum(out.generated_tokens for out in outputs)
    result = {
        "engine": "miniinfer",
        "scenario": args.scenario,
        "requests": len(outputs),
        "elapsed_s": round(elapsed, 3),
        "generated_tokens": total_generated,
        "throughput_tok_s": round(total_generated / elapsed, 2) if elapsed > 0 else 0.0,
        "ttft_avg_s": round(statistics.mean(ttfts), 3) if ttfts else None,
        "ttft_p95_s": round(statistics.quantiles(ttfts, n=20)[-1], 3) if len(ttfts) > 1 else (round(ttfts[0], 3) if ttfts else None),
        "latency_avg_s": round(statistics.mean(latencies), 3) if latencies else None,
        "latency_p95_s": round(statistics.quantiles(latencies, n=20)[-1], 3) if len(latencies) > 1 else (round(latencies[0], 3) if latencies else None),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1) if args.device == "cuda" and torch.cuda.is_available() else None,
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024 / 1024, 1) if args.device == "cuda" and torch.cuda.is_available() else None,
        "max_batch_size": max_batch_size,
        "max_prefill_batch_tokens": max_prefill_batch_tokens,
        "max_new_tokens": sampling.max_new_tokens,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return
    for key, value in result.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
