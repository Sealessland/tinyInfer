# MiniInfer 项目结构说明

这份文档只解决一件事：这个仓库应该怎么看，哪些目录是项目的一部分，哪些只是本地运行现场。

## 1. 根目录应该保留什么

推荐把仓库根目录控制在下面几类内容内：

- `README.md`
  项目说明、安装方式、运行示例。
- `pyproject.toml`
  包配置、依赖和 CLI 入口。
- `main.py`
  轻量入口文件，适合快速本地运行。
- `src/`
  真正的业务代码。
- `scripts/`
  一次性脚本、实验脚本、辅助工具。
- `docs/`
  设计说明、项目复盘、结构文档。

根目录不应该长期堆放：

- 虚拟环境目录
- 模型权重目录
- pip / modelscope 缓存
- 临时 benchmark 输出
- `__pycache__` 之类的运行产物

## 2. 当前代码结构

```text
src/miniinfer/
  __init__.py
  config.py
  request.py
  sampling.py
  scheduler.py
  model_loader.py
  executor.py
  naive_engine.py
  engine.py
  cli_generate.py
  cli_benchmark.py
  cli_compare_benchmark.py
  cli_kernel_bench.py
  kernel_bench/
    __init__.py
    bench_utils.py
    torch_ops.py
    tilelang_ops.py
```

这个分层本身是清楚的，基本符合“核心引擎 + CLI + kernel 实验”的结构。

## 3. 各目录职责

### `src/miniinfer/`

核心包目录，应该只放可复用的项目代码。

- `engine.py`
  负责请求生命周期与主执行循环。
- `scheduler.py`
  负责 active window 约束下的 continuous batching 调度。
- `executor.py`
  负责 batched prefill / batched decode 执行推进。
- `naive_engine.py`
  负责顺序执行基线，供 benchmark 对比。
- `request.py`
  负责请求对象、状态流转和指标记录。
- `model_loader.py`
  负责模型和 tokenizer 初始化。
- `sampling.py`
  负责 logits 到 token 的采样。
- `config.py`
  负责配置项定义和默认值。

### `src/miniinfer/kernel_bench/`

单独放 kernel benchmark 相关逻辑，不和主推理链路混在一起。

### `scripts/`

放实验脚本和辅助脚本。这里的脚本可以依赖项目代码，但不应该反过来让核心包依赖 `scripts/`。

### `docs/`

放面向人的材料，而不是面向运行时的文件。目前适合放：

- 项目讲解
- 架构图
- benchmark 记录
- 结构约定

## 4. 建议遵守的约定

- 新的核心模块统一放进 `src/miniinfer/`
- 新的命令行入口优先做成 `src/miniinfer/cli_*.py`
- 新的实验脚本放进 `scripts/`
- 新的说明文档放进 `docs/`
- benchmark 结果如果需要保留，建议新建 `docs/benchmarks/` 或 `artifacts/`

## 5. 当前仓库里容易让结构变乱的内容

下面这些目录更像本地运行环境，而不是仓库结构：

- `.venv/`
- `bench-venv/`
- `nvllm-venv/`
- `tilelang311/`
- `.tmp/`
- `.pip-cache/`
- `.modelscope/`
- `models/`
- `nano-vllm/`
- `resume-*.json`
- `baseline-real.txt`

这些内容已经加入 `.gitignore`，后续建议继续保持不入库。
