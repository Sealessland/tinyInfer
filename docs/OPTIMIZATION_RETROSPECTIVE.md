# MiniInfer 调优复盘

这份文档只记录一件事：这次为了让 `MiniInfer` 在真实 workload 上稳定优于 `naive` 顺序执行基线，我实际做了哪些判断、实验和代码修改。

---

## 1. 调优目标

目标不是“让项目更像工业框架”，而是让当前实现对 `Qwen3.5-0.8B` 的端到端推理在统一 benchmark 下，尽量全面优于 `naive` 基线。

本次关注的核心指标：

- `throughput_tok_s`
- `elapsed_s`
- `ttft_avg_s`
- `ttft_p95_s`
- `latency_avg_s`
- `latency_p95_s`

对比口径要求完全一致：

- 同一模型：`Qwen3.5-0.8B`
- 同一 prompt 集
- 同一采样配置
- 同一“请求同时到达”语义

---

## 2. 初始问题判断

最开始的调度框架已经有这些能力：

- Prefill / Decode 分离
- 请求级 KV Cache 复用
- FCFS continuous batching 语义
- 请求生命周期和指标记录

但它有一个关键限制：

- `scheduler` 是 batch-aware 的
- `executor` 仍然是 request-wise 的

也就是说，虽然调度器把多个请求放进了同一轮，但真正执行时，prefill 和 decode 还是一个请求一个请求地 forward。

初始 benchmark 的现象是：

- TTFT 明显优于 `naive`
- 吞吐只比 `naive` 略好，甚至接近持平
- 平均完成时延往往高于 `naive`

这说明：

- 调度改善了交互性
- 但批处理红利还没有真正吃到
- 仅靠调 scheduler，不足以“全面优于 naive”

---

## 3. 调优路径

### 3.1 先修 benchmark 口径

一开始 `naive` 基线是在真正开始处理某个请求时才创建 request 对象，这会导致：

- TTFT 不包含排队时间
- total latency 不包含排队时间

这不公平。

修正方式：

- 所有请求在 `generate()` 开始时统一建 request
- `naive` 只改变服务顺序，不改变“到达时刻”

结论：

- 之后所有比较才是可信的

### 3.2 补统一对比 benchmark

新增对比脚本：

- `src/miniinfer/cli_compare_benchmark.py`

它做的事情：

- 同一 workload 下分别跑 `scheduled` 和 `naive`
- 输出统一 JSON
- 支持调 prompt 数、上下文长度、batch 参数和 active window

核心参数：

- `--prompt-count`
- `--context-repeat-scale`
- `--max-batch-size`
- `--max-active-requests`
- `--max-prefill-batch-tokens`
- `--max-new-tokens`

### 3.3 把优化重点从 scheduler 下沉到 executor

这是这次调优最关键的方向修正。

判断依据：

- scheduler 只能决定“这一轮跑谁”
- executor 才决定“这一轮是否真的 batch 跑起来”

所以执行层做了两类改动。

#### prefill 批量化

- 按 `prompt_token_ids` 长度分组
- 同长度 prompt 组成一个真正的 prefill batch
- 一次 forward 处理多个请求
- 再把 batched cache 切回单 request

#### decode 批量化

- 按 cache 序列长度分组
- 同长度 request 组成一个真正的 decode batch
- 合并各 request 的 cache 为 batched cache
- 一次 decode step 后再拆回单 request

为什么按“相同长度”分组：

- 当前实现不想引入更复杂的 padding / mask / cache 对齐逻辑
- 先保证正确性
- 同时吃到最直接的 batch 收益

### 3.4 引入 active window，控制平均时延

做完 batched prefill / decode 后，吞吐大幅提升，但又出现另一个系统性问题：

- 如果太多请求同时进入 active
- 每个请求都能更早拿到首 token
- 但平均完成时延会被拉长

为了解决这个问题，引入：

- `max_active_requests`

它把两个概念分开：

- `max_batch_size`：单轮执行允许的最大 batch
- `max_active_requests`：系统中同时处于 decode 流程的活跃请求窗口

这样可以显式在：

- 吞吐
- TTFT
- 平均完成时延

之间做更细粒度的权衡。

### 3.5 admission 改成短请求优先

原始 waiting admission 更接近 FCFS。

问题在于：

- 长 prompt 会抬高 prefill 成本
- 短请求对 TTFT 和完成时延更敏感

因此把 waiting queue 的取请求逻辑改成：

- 按 prompt 长度升序优先准入

这不是为了“追求公平”，而是为了在当前教学型引擎里更稳定地压：

- `latency_avg`
- `latency_p95`

### 3.6 修复 waiting 队列 bug

这是一次典型的调优中间 bug。

当 scheduler 改成按排序后的 waiting 选 request 后，engine 里仍然在用：

- `waiting.popleft()`

这会导致：

- scheduler 选中的 request
- 实际被从 waiting 队列移走的 request

不是同一个对象。

修复方式：

- 改成 `waiting.remove(req)`

这个修复非常关键，因为它直接影响 benchmark 结果是否可信。

---

## 4. 关键 benchmark 结论

### 4.1 最终采用的代表性配置

```bash
../nvllm-venv/bin/python -m miniinfer.cli_compare_benchmark \
  --model-path ../models/Qwen/Qwen3___5-0___8B \
  --device cuda \
  --dtype float16 \
  --scenario ttft_stress \
  --prompt-count 16 \
  --context-repeat-scale 2.0 \
  --max-batch-size 16 \
  --max-active-requests 4 \
  --max-prefill-batch-tokens 8192 \
  --max-new-tokens 32 \
  --warmup --json
```

### 4.2 最终结果

`scheduled`：

- `elapsed_s = 8.059`
- `generated_tokens = 512`
- `throughput_tok_s = 63.53`
- `ttft_avg_s = 3.001`
- `ttft_p95_s = 6.669`
- `latency_avg_s = 4.544`
- `latency_p95_s = 8.048`

`naive`：

- `elapsed_s = 13.647`
- `generated_tokens = 512`
- `throughput_tok_s = 37.52`
- `ttft_avg_s = 6.607`
- `ttft_p95_s = 13.077`
- `latency_avg_s = 7.288`
- `latency_p95_s = 13.764`

相对 `naive` 的提升：

- 吞吐提升 `69.32%`
- 总耗时降低 `40.95%`
- 平均 TTFT 降低 `54.58%`
- P95 TTFT 降低 `49.00%`
- 平均 latency 降低 `37.65%`
- P95 latency 降低 `41.53%`

---

## 5. 这次调优最重要的结论

### 结论 1

**如果 executor 不 batch 化，只调 scheduler，很难全面优于 naive。**

### 结论 2

**吞吐提升和平均完成时延优化，经常不是同一个方向。**

所以必须引入：

- active window
- admission 策略

来做系统级平衡。

### 结论 3

**benchmark 必须先统一口径，否则“优化结果”很容易是假的。**

这次就先后暴露了：

- `naive` 不计排队时间
- waiting 队列移除对象错误

两个会严重污染结果的点。

### 结论 4

**教学型项目也应该做真实 benchmark，而不是只讲架构。**

因为真正能说明问题的是：

- 哪个指标变好了
- 为什么变好
- 代价是什么

---

## 6. 下一步可继续优化的方向

这次还没有解决的问题：

- 显存峰值不一定优于 `naive`
- batched cache 的 merge / slice 仍有 clone 开销
- admission 还是启发式，不是更成熟的在线调度策略

后续可以继续做：

1. 更轻量的 cache 组织和复用，减少 merge / slice 成本
2. 更精细的 prefill / decode 混合调度策略
3. chunked prefill
4. block-based KV cache
5. 算子级优化或更稳定的 kernel benchmark

---

## 7. 一句话复盘

**这次调优不是简单“调参数”，而是先统一 benchmark 口径，再识别 scheduler 和 executor 的边界，最后通过 batched prefill、batched decode、active window 和短请求优先准入，把教学型引擎真正推到了在真实 GPU workload 上全面优于 naive 的状态。**
