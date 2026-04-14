from __future__ import annotations

import argparse
from pathlib import Path

from miniinfer.config import EngineConfig, SamplingConfig
from miniinfer.engine import MiniInferEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MiniInfer generation.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--prompt", action="append", required=True, help="Repeat for multi-request generation.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--max-prefill-batch-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--do-sample", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    engine = MiniInferEngine(
        EngineConfig(
            model_path=args.model_path,
            device=args.device,
            dtype=args.dtype,
            max_batch_size=args.max_batch_size,
            max_prefill_batch_tokens=args.max_prefill_batch_tokens,
        )
    )
    outputs = engine.generate(
        prompts=args.prompt,
        sampling=SamplingConfig(
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
        ),
    )
    for output in outputs:
        print(f"[{output.request_id}] prompt={output.prompt!r}")
        print(f"[{output.request_id}] text={output.text!r}")
        print(
            f"[{output.request_id}] prompt_tokens={output.prompt_tokens} "
            f"generated_tokens={output.generated_tokens} "
            f"ttft={output.ttft_seconds:.3f}s "
            f"latency={output.total_latency_seconds:.3f}s "
            f"finish={output.finish_reason}"
        )


if __name__ == "__main__":
    main()
