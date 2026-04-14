# MiniInfer V2

MiniInfer V2 is a teaching-oriented LLM inference framework focused on the engine
itself rather than the serving layer. The implementation in this repository
targets local single-GPU execution for `Qwen3.5-0.8B` and demonstrates:

- explicit prefill and decode stages
- per-request KV cache reuse
- continuous batching with an active decode window
- streaming-style request progression
- end-to-end comparison against a naive sequential baseline

## Project Structure

```text
inference/
  README.md                  # 项目说明与快速开始
  pyproject.toml             # Python 包配置与 CLI 入口
  main.py                    # 兼容性入口，转发到 miniinfer.cli_generate
  docs/
    OPTIMIZATION_RETROSPECTIVE.md  # 调优复盘
    CHANGE_SUMMARY.md              # 代码更改总结
    INTERVIEW_BAGUWEN.md           # 面试八股
    PROJECT_REVIEW.md        # 项目复习 / 面试讲解材料
    PROJECT_STRUCTURE.md     # 仓库结构说明与约定
  scripts/
    tilelang_add_smoke.py    # TileLang 相关实验脚本
  src/miniinfer/
    config.py                # 推理配置
    request.py               # Request 状态与指标
    sampling.py              # 采样逻辑
    scheduler.py             # FCFS continuous batching 调度
    model_loader.py          # 模型与 tokenizer 加载
    executor.py              # Prefill / Decode 执行层
    naive_engine.py          # naive 顺序执行基线
    engine.py                # 推理引擎主循环
    cli_generate.py          # 文本生成 CLI
    cli_benchmark.py         # benchmark CLI
    cli_compare_benchmark.py # scheduled vs naive 对比 benchmark
    cli_kernel_bench.py      # kernel benchmark CLI
    kernel_bench/            # Torch / TileLang 算子对比
```

仓库根目录建议只保留 4 类内容：

- 源码：`src/`
- 脚本：`scripts/`
- 文档：`docs/`
- 最小启动文件：`README.md`、`pyproject.toml`、`main.py`

模型权重、虚拟环境、缓存目录都属于本地运行产物，不建议作为项目结构的一部分进入版本管理。

## Runtime

Use a Python 3.12 environment with PyTorch and a recent Transformers build that
supports Qwen3.5.

Example:

```bash
./nvllm-venv/bin/python -m miniinfer.cli_generate \
  --model-path /home/sealessland/inference/models/Qwen/Qwen3___5-0___8B \
  --prompt "用三句话介绍连续 batching" \
  --max-new-tokens 64
```

## Notes

This V2 engine keeps the framework boundaries clear while now supporting:

- batched prefill grouped by prompt length
- batched decode grouped by cache length
- active-window scheduling for better TTFT/latency tradeoffs
- aligned benchmark comparison against a naive sequential baseline

## Review Notes

For fast project review and interview-style preparation, see
[`docs/PROJECT_REVIEW.md`](docs/PROJECT_REVIEW.md).

For repository layout and folder conventions, see
[`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md).

For the latest optimization write-up and interview notes, see:

- [`docs/OPTIMIZATION_RETROSPECTIVE.md`](docs/OPTIMIZATION_RETROSPECTIVE.md)
- [`docs/CHANGE_SUMMARY.md`](docs/CHANGE_SUMMARY.md)
- [`docs/INTERVIEW_BAGUWEN.md`](docs/INTERVIEW_BAGUWEN.md)
