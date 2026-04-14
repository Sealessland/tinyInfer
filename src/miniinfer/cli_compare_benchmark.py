from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from miniinfer.config import EngineConfig, SamplingConfig
from miniinfer.engine import MiniInferEngine
from miniinfer.naive_engine import NaiveInferEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare continuous batching against naive sequential execution.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--scenario", choices=["mixed", "ttft_stress", "long_prompt"], default="mixed")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--max-active-requests", type=int, default=4)
    parser.add_argument("--max-prefill-batch-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--prompt-count", type=int)
    parser.add_argument("--context-repeat-scale", type=float, default=1.0)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def _make_prompt(repeat: int, ask: str) -> str:
    base = (
        "你是一个推理系统研究助手。请围绕单卡 LLM inference engine 回答问题，重点讨论 "
        "prefill/decode、KV cache、continuous batching、调度公平性、TTFT 和吞吐。"
    )
    context = " ".join(
        [
            "长 prompt 会放大 prefill 开销。",
            "decode 往往更接近 memory-bound。",
            "在线调度需要同时考虑首 token 延迟和整体吞吐。",
        ]
        * repeat
    )
    return f"{base}\n{context}\n{ask}"


def _rescale_repeat(repeat: int, scale: float) -> int:
    return max(1, int(round(repeat * scale)))


def _resize_prompts(prompts: list[str], prompt_count: int | None) -> list[str]:
    if prompt_count is None or prompt_count == len(prompts):
        return prompts
    if prompt_count < len(prompts):
        return prompts[:prompt_count]
    return [prompts[idx % len(prompts)] for idx in range(prompt_count)]


def build_scenario(name: str, *, context_repeat_scale: float = 1.0, prompt_count: int | None = None) -> tuple[list[str], SamplingConfig]:
    if name == "ttft_stress":
        prompts = [
            _make_prompt(_rescale_repeat(24, context_repeat_scale), "请总结长 prompt 对在线服务 TTFT 的影响。"),
            _make_prompt(_rescale_repeat(2, context_repeat_scale), "用两句话解释 continuous batching 的价值。"),
            _make_prompt(_rescale_repeat(3, context_repeat_scale), "KV cache 为什么能减少重复计算？"),
            _make_prompt(_rescale_repeat(20, context_repeat_scale), "请解释 prefill 和 decode 的区别。"),
            _make_prompt(_rescale_repeat(2, context_repeat_scale), "什么是调度公平性？"),
            _make_prompt(_rescale_repeat(18, context_repeat_scale), "请分析 chunked prefill 对交互延迟的帮助。"),
            _make_prompt(_rescale_repeat(1, context_repeat_scale), "为什么 decode 更容易受到显存带宽限制？"),
            _make_prompt(_rescale_repeat(14, context_repeat_scale), "请比较吞吐优化和 TTFT 优化的目标差异。"),
        ]
        return _resize_prompts(prompts, prompt_count), SamplingConfig(max_new_tokens=24)
    if name == "long_prompt":
        prompts = [
            _make_prompt(_rescale_repeat(28, context_repeat_scale), "请给出 3 条长上下文推理优化建议。"),
            _make_prompt(_rescale_repeat(30, context_repeat_scale), "请总结长序列输入对推理时延的主要影响。"),
            _make_prompt(_rescale_repeat(26, context_repeat_scale), "请解释 block KV cache 对显存利用率的价值。"),
            _make_prompt(_rescale_repeat(32, context_repeat_scale), "请讨论更激进的 batch 调度为什么可能伤害短请求。"),
            _make_prompt(_rescale_repeat(29, context_repeat_scale), "请说明 prefix reuse 在什么场景最有效。"),
            _make_prompt(_rescale_repeat(27, context_repeat_scale), "请分析不同 prompt 长度混部时的调度难点。"),
        ]
        return _resize_prompts(prompts, prompt_count), SamplingConfig(max_new_tokens=32)

    prompts = [
        _make_prompt(_rescale_repeat(4, context_repeat_scale), "用两句话解释 continuous batching。"),
        _make_prompt(_rescale_repeat(18, context_repeat_scale), "请解释长 prompt 对 TTFT 的影响。"),
        _make_prompt(_rescale_repeat(3, context_repeat_scale), "prefill 和 decode 有什么区别？"),
        _make_prompt(_rescale_repeat(12, context_repeat_scale), "为什么 KV cache 对 decode 很重要？"),
        _make_prompt(_rescale_repeat(2, context_repeat_scale), "请定义请求级状态机。"),
        _make_prompt(_rescale_repeat(16, context_repeat_scale), "请分析调度器如何在吞吐和公平性之间折中。"),
        _make_prompt(_rescale_repeat(1, context_repeat_scale), "为什么短请求更关心 TTFT？"),
        _make_prompt(_rescale_repeat(10, context_repeat_scale), "请解释 chunked prefill 的基本思路。"),
    ]
    return _resize_prompts(prompts, prompt_count), SamplingConfig(max_new_tokens=24)


def _summarize(outputs: list[Any], elapsed: float, *, engine: str, scenario: str, config: EngineConfig) -> dict[str, Any]:
    ttfts = [out.ttft_seconds for out in outputs if out.ttft_seconds is not None]
    latencies = [out.total_latency_seconds for out in outputs if out.total_latency_seconds is not None]
    total_generated = sum(out.generated_tokens for out in outputs)
    result = {
        "engine": engine,
        "scenario": scenario,
        "requests": len(outputs),
        "elapsed_s": round(elapsed, 3),
        "generated_tokens": total_generated,
        "throughput_tok_s": round(total_generated / elapsed, 2) if elapsed > 0 else 0.0,
        "ttft_avg_s": round(statistics.mean(ttfts), 3) if ttfts else None,
        "ttft_p95_s": round(statistics.quantiles(ttfts, n=20)[-1], 3) if len(ttfts) > 1 else (round(ttfts[0], 3) if ttfts else None),
        "latency_avg_s": round(statistics.mean(latencies), 3) if latencies else None,
        "latency_p95_s": round(statistics.quantiles(latencies, n=20)[-1], 3) if len(latencies) > 1 else (round(latencies[0], 3) if latencies else None),
        "max_batch_size": config.max_batch_size,
        "max_prefill_batch_tokens": config.max_prefill_batch_tokens,
    }
    if config.device == "cuda" and torch.cuda.is_available():
        result["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
        result["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 1024 / 1024, 1)
    else:
        result["peak_allocated_mb"] = None
        result["peak_reserved_mb"] = None
    return result


def _run_engine(
    engine_name: str,
    config: EngineConfig,
    prompts: list[str],
    sampling: SamplingConfig,
    warmup: bool,
    scenario: str,
) -> dict[str, Any]:
    engine = MiniInferEngine(config) if engine_name == "scheduled" else NaiveInferEngine(config)

    if warmup:
        engine.generate(prompts=["warmup"], sampling=SamplingConfig(max_new_tokens=1))

    if config.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    outputs = engine.generate(prompts=prompts, sampling=sampling)
    if config.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    return _summarize(outputs, elapsed, engine=engine_name, scenario=scenario, config=config)


def _build_delta(scheduled: dict[str, Any], naive: dict[str, Any]) -> dict[str, Any]:
    def pct(metric: str) -> float | None:
        base = naive.get(metric)
        cur = scheduled.get(metric)
        if base in (None, 0) or cur is None:
            return None
        return round((cur - base) / base * 100.0, 2)

    return {
        "throughput_tok_s_pct_vs_naive": pct("throughput_tok_s"),
        "elapsed_s_pct_vs_naive": pct("elapsed_s"),
        "ttft_avg_s_pct_vs_naive": pct("ttft_avg_s"),
        "ttft_p95_s_pct_vs_naive": pct("ttft_p95_s"),
        "latency_avg_s_pct_vs_naive": pct("latency_avg_s"),
        "latency_p95_s_pct_vs_naive": pct("latency_p95_s"),
    }


def main() -> None:
    args = build_parser().parse_args()
    prompts, sampling = build_scenario(
        args.scenario,
        context_repeat_scale=args.context_repeat_scale,
        prompt_count=args.prompt_count,
    )
    if args.max_new_tokens is not None:
        sampling = SamplingConfig(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            max_new_tokens=args.max_new_tokens,
            do_sample=sampling.do_sample,
        )
    config = EngineConfig(
        model_path=args.model_path,
        device=args.device,
        dtype=args.dtype,
        compile_model=args.compile_model,
        max_batch_size=args.max_batch_size,
        max_active_requests=args.max_active_requests,
        max_prefill_batch_tokens=args.max_prefill_batch_tokens,
    )

    scheduled = _run_engine("scheduled", config, prompts, sampling, args.warmup, args.scenario)
    naive = _run_engine("naive", config, prompts, sampling, args.warmup, args.scenario)
    result = {
        "scenario": args.scenario,
        "model_path": str(args.model_path),
        "device": args.device,
        "sampling": {
            "max_new_tokens": sampling.max_new_tokens,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "do_sample": sampling.do_sample,
        },
        "prompt_count": len(prompts),
        "scheduled": scheduled,
        "naive": naive,
        "delta": _build_delta(scheduled, naive),
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return

    for section, payload in result.items():
        if isinstance(payload, dict):
            print(f"[{section}]")
            for key, value in payload.items():
                print(f"{key}={value}")
        else:
            print(f"{section}={payload}")


if __name__ == "__main__":
    main()
