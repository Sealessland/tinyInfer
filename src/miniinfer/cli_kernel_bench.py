from __future__ import annotations

import argparse
from dataclasses import asdict

import torch

from miniinfer.kernel_bench.bench_utils import BenchResult, bench_cuda_fn
from miniinfer.kernel_bench.torch_ops import attention as torch_attention
from miniinfer.kernel_bench.torch_ops import gemm as torch_gemm
from miniinfer.kernel_bench.torch_ops import silu_mul as torch_silu_mul


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark torch eager / torch.compile / TileLang kernels.")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--include-tilelang", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for kernel benchmarks.")

    dtype = getattr(torch, args.dtype)
    device = "cuda"
    compiled_silu_mul = torch.compile(torch_silu_mul, mode="max-autotune-no-cudagraphs")
    compiled_gemm = torch.compile(torch_gemm, mode="max-autotune-no-cudagraphs")
    compiled_attention = torch.compile(torch_attention, mode="max-autotune-no-cudagraphs")

    cases: list[BenchResult] = []

    silu_cases = [
        ("silu_mul_decode", (1, 3584)),
        ("silu_mul_prefill", (256, 3584)),
    ]
    silu_tensors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for case_name, silu_shape in silu_cases:
        x = torch.randn(silu_shape, device=device, dtype=dtype)
        gate = torch.randn(silu_shape, device=device, dtype=dtype)
        silu_tensors[case_name] = (x, gate)
        cases.extend(
            [
                _bench_case(
                    name=case_name,
                    backend="torch",
                    shape=f"{silu_shape}",
                    dtype=args.dtype,
                    iters=args.iters,
                    warmup=args.warmup,
                    fn=lambda x=x, gate=gate: torch_silu_mul(x, gate),
                ),
                _bench_case(
                    name=case_name,
                    backend="torch_compile",
                    shape=f"{silu_shape}",
                    dtype=args.dtype,
                    iters=args.iters,
                    warmup=args.warmup,
                    fn=lambda x=x, gate=gate: compiled_silu_mul(x, gate),
                ),
            ]
        )

    gemm_cases = [
        ("gemm_decode_proj", (1, 1024, 3584)),
        ("gemm_prefill_proj", (256, 1024, 3584)),
        ("gemm_qkv_prefill", (256, 1024, 1024)),
    ]
    gemm_tensors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for case_name, gemm_shape in gemm_cases:
        a = torch.randn((gemm_shape[0], gemm_shape[1]), device=device, dtype=dtype)
        b = torch.randn((gemm_shape[1], gemm_shape[2]), device=device, dtype=dtype)
        gemm_tensors[case_name] = (a, b)
        cases.extend(
            [
                _bench_case(
                    name=case_name,
                    backend="torch",
                    shape=f"{gemm_shape}",
                    dtype=args.dtype,
                    iters=args.iters,
                    warmup=args.warmup,
                    fn=lambda a=a, b=b: torch_gemm(a, b),
                ),
                _bench_case(
                    name=case_name,
                    backend="torch_compile",
                    shape=f"{gemm_shape}",
                    dtype=args.dtype,
                    iters=args.iters,
                    warmup=args.warmup,
                    fn=lambda a=a, b=b: compiled_gemm(a, b),
                ),
            ]
        )

    prefill_attn_shape = (1, 8, 256, 128)
    q_prefill = torch.randn(prefill_attn_shape, device=device, dtype=dtype)
    k_prefill = torch.randn(prefill_attn_shape, device=device, dtype=dtype)
    v_prefill = torch.randn(prefill_attn_shape, device=device, dtype=dtype)
    cases.extend(
        [
            _bench_case(
                name="attention_prefill",
                backend="torch",
                shape=f"{prefill_attn_shape}",
                dtype=args.dtype,
                iters=args.iters,
                warmup=args.warmup,
                fn=lambda: torch_attention(q_prefill, k_prefill, v_prefill),
            ),
            _bench_case(
                name="attention_prefill",
                backend="torch_compile",
                shape=f"{prefill_attn_shape}",
                dtype=args.dtype,
                iters=args.iters,
                warmup=args.warmup,
                fn=lambda: compiled_attention(q_prefill, k_prefill, v_prefill),
            ),
        ]
    )

    decode_q_shape = (1, 8, 1, 128)
    decode_kv_shape = (1, 8, 512, 128)
    q_decode = torch.randn(decode_q_shape, device=device, dtype=dtype)
    k_decode = torch.randn(decode_kv_shape, device=device, dtype=dtype)
    v_decode = torch.randn(decode_kv_shape, device=device, dtype=dtype)
    cases.extend(
        [
            _bench_case(
                name="attention_decode",
                backend="torch",
                shape=f"q={decode_q_shape},kv={decode_kv_shape}",
                dtype=args.dtype,
                iters=args.iters,
                warmup=args.warmup,
                fn=lambda: torch_attention(q_decode, k_decode, v_decode),
            ),
            _bench_case(
                name="attention_decode",
                backend="torch_compile",
                shape=f"q={decode_q_shape},kv={decode_kv_shape}",
                dtype=args.dtype,
                iters=args.iters,
                warmup=args.warmup,
                fn=lambda: compiled_attention(q_decode, k_decode, v_decode),
            ),
        ]
    )

    if args.include_tilelang:
        from miniinfer.kernel_bench.tilelang_ops import run_gemm, run_silu_mul

        for case_name, silu_shape in silu_cases:
            x, gate = silu_tensors[case_name]
            ref = torch_silu_mul(x, gate)
            out = run_silu_mul(x, gate)
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
            cases.append(
                _bench_case(
                    name=case_name,
                    backend="tilelang",
                    shape=f"{silu_shape}",
                    dtype=args.dtype,
                    iters=args.iters,
                    warmup=args.warmup,
                    fn=lambda x=x, gate=gate: run_silu_mul(x, gate),
                )
            )

        for case_name, gemm_shape in gemm_cases:
            a, b = gemm_tensors[case_name]
            ref = torch_gemm(a, b)
            out = run_gemm(a, b)
            torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)
            cases.append(
                _bench_case(
                    name=case_name,
                    backend="tilelang",
                    shape=f"{gemm_shape}",
                    dtype=args.dtype,
                    iters=args.iters,
                    warmup=args.warmup,
                    fn=lambda a=a, b=b: run_gemm(a, b),
                )
            )

        print("note,tilelang attention kernel not implemented in this minimal benchmark")

    _print_results(cases)


def _bench_case(
    name: str,
    backend: str,
    shape: str,
    dtype: str,
    iters: int,
    warmup: int,
    fn,
) -> BenchResult:
    median_ms, p95_ms = bench_cuda_fn(fn=fn, warmup=warmup, iters=iters)
    return BenchResult(
        name=name,
        backend=backend,
        shape=shape,
        dtype=dtype,
        median_ms=median_ms,
        p95_ms=p95_ms,
        iters=iters,
    )


def _print_results(results: list[BenchResult]) -> None:
    print("name,backend,shape,dtype,median_ms,p95_ms,iters")
    for result in results:
        record = asdict(result)
        print(
            f"{record['name']},{record['backend']},{record['shape']},"
            f"{record['dtype']},{record['median_ms']:.4f},{record['p95_ms']:.4f},{record['iters']}"
        )


if __name__ == "__main__":
    main()
