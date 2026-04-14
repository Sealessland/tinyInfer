from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from miniinfer.config import EngineConfig, SamplingConfig
from miniinfer.engine import MiniInferEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="End-to-end MiniInfer benchmark.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--max-prefill-batch-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    return parser


def _build_realistic_prompts() -> list[str]:
    shared_context = (
        "你是一个推理框架研究助手。请基于以下背景回答："
        "我们正在实现一个单卡 LLM inference engine，关注 prefill/decode、KV cache、continuous batching、"
        "调度公平性，以及后续的 chunked prefill 和 kernel 优化。"
    )
    long_context = " ".join(
        [
            "在在线推理场景里，长 prompt 会拉高 prefill 成本，短请求更关注 TTFT。",
            "decode 阶段通常是 memory-bound，而 prefill 更接近高吞吐矩阵计算。",
            "工业框架会结合 block KV cache、prefix caching、chunked prefill 和更激进的执行优化。",
        ]
        * 20
    )
    return [
        f"{shared_context}\n请用三句话解释什么是 KV cache。",
        f"{shared_context}\nExplain continuous batching and why it matters for online serving.",
        f"{shared_context}\n给出一个 FCFS 调度器的优缺点，各写两点。",
        f"{shared_context}\nExplain the difference between prefill and decode in one paragraph.",
        f"{shared_context}\n{long_context}\n请总结长 prompt 对推理延迟的影响。",
        f"{shared_context}\n{long_context}\nExplain how chunked prefill can improve interactive latency.",
    ]


def main() -> None:
    args = build_parser().parse_args()
    prompts = _build_realistic_prompts()
    engine = MiniInferEngine(
        EngineConfig(
            model_path=args.model_path,
            device=args.device,
            dtype=args.dtype,
            compile_model=args.compile_model,
            max_batch_size=args.max_batch_size,
            max_prefill_batch_tokens=args.max_prefill_batch_tokens,
        )
    )
    sampling = SamplingConfig(max_new_tokens=args.max_new_tokens)

    start = time.perf_counter()
    outputs = engine.generate(prompts=prompts, sampling=sampling)
    elapsed = time.perf_counter() - start

    ttfts = [out.ttft_seconds for out in outputs if out.ttft_seconds is not None]
    latencies = [out.total_latency_seconds for out in outputs if out.total_latency_seconds is not None]
    total_generated = sum(out.generated_tokens for out in outputs)
    throughput = total_generated / elapsed if elapsed > 0 else 0.0

    print(f"label={args.label}")
    print(f"requests={len(outputs)}")
    print(f"elapsed={elapsed:.3f}s")
    print(f"generated_tokens={total_generated}")
    print(f"throughput={throughput:.2f} tok/s")
    if ttfts:
        print(f"ttft_avg={statistics.mean(ttfts):.3f}s")
        print(f"ttft_p95={statistics.quantiles(ttfts, n=20)[-1]:.3f}s" if len(ttfts) > 1 else f"ttft_p95={ttfts[0]:.3f}s")
    if latencies:
        print(f"latency_avg={statistics.mean(latencies):.3f}s")
        print(
            f"latency_p95={statistics.quantiles(latencies, n=20)[-1]:.3f}s"
            if len(latencies) > 1
            else f"latency_p95={latencies[0]:.3f}s"
        )


if __name__ == "__main__":
    main()
