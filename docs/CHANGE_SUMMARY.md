# MiniInfer 代码更改总结

这份文档按“改了什么、为什么改、影响是什么”来总结本轮 MiniInfer 调优。

---

## 1. Benchmark 层

### 新增 `naive` 基线

文件：

- `src/miniinfer/naive_engine.py`

目的：

- 提供严格串行的顺序执行基线
- 保证所有请求在同一时刻到达，只改变服务顺序

意义：

- benchmark 可以真实反映排队时间
- TTFT / latency 对比口径一致

### 新增统一对比 CLI

文件：

- `src/miniinfer/cli_compare_benchmark.py`

新增能力：

- 同时跑 `scheduled` 和 `naive`
- 输出统一 JSON
- 支持多种场景
- 支持自定义 prompt 数、上下文倍率、batch 参数和 active window

意义：

- 让调优从“拍脑袋改代码”变成“基于稳定 workload 做对比”

---

## 2. Executor 层

### prefill 从 request-wise 改成 batched prefill

文件：

- `src/miniinfer/executor.py`

改动：

- 按 prompt 长度分组
- 同长度请求组成真正 batch
- 一次 prefill forward 后再把 batched cache 切回单 request

影响：

- prefill 阶段真正开始吃 batch 红利
- 在多请求、重复或相似长度 workload 下显著提升吞吐

### decode 从 request-wise 改成 batched decode

文件：

- `src/miniinfer/executor.py`

改动：

- 按 cache 序列长度分组
- 合并多个 request 的 cache
- 一次 decode step 处理多个 request
- 再把 batched cache 切回各自 request

影响：

- decode 阶段不再完全串行
- 整体吞吐和总耗时显著改善

### 新增 cache merge / slice 辅助逻辑

文件：

- `src/miniinfer/executor.py`

改动：

- `_merge_caches()`
- `_slice_cache()`
- `_cache_seq_len()`

意义：

- 让当前基于 `transformers` cache 的实现支持教学型 batched decode
- 为以后更高效的 cache 管理留出清晰演进点

---

## 3. Scheduler 层

### 新增 active window

文件：

- `src/miniinfer/config.py`
- `src/miniinfer/scheduler.py`
- `src/miniinfer/engine.py`

新增配置：

- `max_active_requests`

改动：

- 把“单轮最大 batch”与“同时活跃请求数”拆开
- decode 只从 active window 内选择请求
- prefill admission 也受 active window 约束

影响：

- 能更细粒度控制吞吐、TTFT 和平均完成时延的权衡

### admission 改成短请求优先

文件：

- `src/miniinfer/scheduler.py`

改动：

- waiting queue 的准入顺序改成按 prompt 长度升序

影响：

- 更容易压短请求的 TTFT 和完成时延
- 对混合长度 workload 更友好

---

## 4. Engine 层

### 修复 waiting 队列移除 bug

文件：

- `src/miniinfer/engine.py`

问题：

- scheduler 选中的是排序后的 waiting 中的某个 request
- engine 原先却固定 `popleft()`

修复：

- 改成 `waiting.remove(req)`

影响：

- scheduler 的决策和 engine 的消费对象一致
- benchmark 结果恢复可信

---

## 5. 当前实现的真实收益

在 `Qwen3.5-0.8B`、GPU、重载 `ttft_stress` workload 下，相比 `naive`：

- 吞吐提升 `69.32%`
- 总耗时降低 `40.95%`
- 平均 TTFT 降低 `54.58%`
- P95 TTFT 降低 `49.00%`
- 平均 latency 降低 `37.65%`
- P95 latency 降低 `41.53%`

---

## 6. 当前实现的边界

这轮修改还不是工业级推理框架，主要边界在：

- cache merge / slice 仍有 clone 成本
- 没有 block-based KV cache
- 没有 chunked prefill
- 调度策略仍然是教学型启发式

但对于当前项目阶段，这些改动已经把“概念完整”推进到了“真实 benchmark 可证明有效”。
