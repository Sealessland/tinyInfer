# MiniInfer 项目复习文档

这份文档按“国内面试八股文”的方式整理，目标不是讲得很全，而是帮你快速进入状态，能把项目讲顺，并顺带建立对 vLLM / SGLang / TensorRT-LLM 这类推理框架高级特性的理解。

---

## 1. 这个项目到底是什么

一句话版本：

**MiniInfer 是一个面向单卡 `Qwen3.5-0.8B` 的教学型推理框架，重点实现了请求状态机、Prefill/Decode 分离、请求级 KV Cache 复用、FCFS continuous batching 和基础 benchmark。**

更短一点的讲法：

**它不是一个模型调用脚本，而是一个 mini inference engine。**

你要避免把它讲成：

- “我封装了 HuggingFace generate”
- “我写了一个模型推理 demo”

你应该把它讲成：

- “我把 LLM 推理拆成了 engine、scheduler、executor、request 这些核心抽象”
- “我实现了推理框架里最核心的执行闭环”
- “我保留了可继续演进到 chunked prefill、block KV cache、TileLang kernel 的接口”

---

## 2. 为什么这个项目代码量不大

这是优点，不是缺点。

你可以这样讲：

**我刻意把第一版做小，因为目标不是复刻一个工业系统，而是把推理框架最本质的执行路径和抽象讲清楚。**

小代码量的价值：

- 容易讲清楚每个模块职责
- 容易定位性能瓶颈
- 容易做定向优化和实验
- 更适合作为后续高级特性的底座

换句话说：

**这个项目追求的是“结构完整但实现克制”。**

---

## 3. 这个项目体现了哪些推理框架理解

最核心是下面 4 点。

### 3.1 Prefill 和 Decode 是两种不同阶段

这是你必须能讲明白的第一点。

- `prefill`：输入完整 prompt，建立 KV cache
- `decode`：每次只输入最后一个 token，复用已有 KV cache

为什么必须拆：

- 两者计算形态不同
- prefill 更像“大矩阵计算”
- decode 更像“小步迭代”
- 调度策略通常也是围绕这两种阶段展开

一句面试回答：

**LLM 推理框架最重要的基础抽象之一，就是把请求分成 prefill 和 decode 两个阶段，因为这决定了 cache、batching 和调度设计。**

### 3.2 Request 不是字符串，而是状态机

在推理框架里，一个请求不能只看成 prompt 文本，它是一个会演化的对象。

本项目里请求状态：

- `WAITING`
- `PREFILL`
- `DECODE`
- `FINISHED`

请求里保存的信息：

- prompt token ids
- 已生成 token ids
- sampling 参数
- past key values
- TTFT / latency / token 数等指标

一句面试回答：

**推理框架本质上是在调度很多正在演化的请求对象，而不是一次性处理一段文本。**

### 3.3 KV Cache 是推理框架核心抽象

如果没有 KV cache，decode 每一步都要重复计算历史 token，复杂度和延迟都会很差。

本项目里先做的是：

- 请求级 cache 保存
- 每个 request 自己持有 `past_key_values`
- decode 时把新的 token 接到已有 cache 后面

这还不是工业级方案，但已经体现了核心思想。

一句面试回答：

**KV Cache 的作用，是把“重复处理历史上下文”变成“只增量处理新 token”，这是 LLM 推理优化的基本盘。**

### 3.4 Scheduler 决定吞吐和交互体验

本项目里调度器是 FCFS continuous batching。

它做了什么：

- waiting queue 里放未进入执行的请求
- active queue 里放已经开始 decode 的请求
- 每个 step 先取 decode 请求
- 再按 batch 预算取新的 prefill 请求

这说明你已经不再是“顺序跑请求”，而是在做真正的 engine loop。

一句面试回答：

**推理框架不是只有模型 forward，真正决定系统行为的是 scheduler，它要在吞吐、TTFT 和公平性之间做权衡。**

---

## 4. 项目结构怎么讲

你最好按“控制流”讲，不要按文件名背诵。

推荐讲法：

### 4.1 `MiniInferEngine`

这是总控模块。

职责：

- 接收 prompts
- 构造 request
- 调用 scheduler 选出本轮 batch
- 调用 executor 执行 prefill / decode
- 收集 finished 请求
- 输出结果和指标

一句话：

**Engine 负责把请求生命周期跑起来。**

### 4.2 `Request`

这是推理框架里的核心数据对象。

职责：

- 保存 prompt token ids
- 保存生成中的 token ids
- 保存 `past_key_values`
- 维护状态和指标

一句话：

**Request 是推理过程中的最小业务实体。**

### 4.3 `FCFSScheduler`

职责：

- 从 waiting 里取 prefill 请求
- 从 active 里取 decode 请求
- 限制 batch size 和 prefill token budget

一句话：

**Scheduler 决定这一轮 GPU 跑谁。**

### 4.4 `ModelExecutor`

职责：

- 执行 prompt prefill
- 执行单步 decode
- 更新 request 上的 cache 和 token

一句话：

**Executor 是模型执行层，负责把调度后的请求真正推进一步。**

### 4.5 CLI 和 Benchmark

职责：

- 用命令行快速跑生成
- 输出 TTFT 和吞吐
- 为后续优化提供对比基线

一句话：

**没有 benchmark，就很难证明你做的是推理框架，而不是推理 demo。**

---

## 5. 这个项目的执行链路

你最好把这个流程背熟。

### 5.1 用户输入 prompt

engine 先把 prompt tokenize，构造成 request。

### 5.2 请求进入 waiting queue

此时请求还没有建立 cache，也没有开始生成。

### 5.3 scheduler 选择本轮要 prefill 和 decode 的请求

这一步体现 batching 和调度。

### 5.4 executor 对 prefill 请求做一次完整前向

得到：

- 第一轮输出 logits
- 对应 request 的 KV cache

然后采样出第一个 token。

### 5.5 executor 对 decode 请求做一步迭代

输入只有最后一个 token，但会附带 `past_key_values`。

### 5.6 request 更新状态

- 追加新 token
- 更新指标
- 满足条件则结束

### 5.7 所有请求完成后输出结果

同时拿到：

- 生成文本
- prompt tokens
- generated tokens
- TTFT
- total latency

一句总结合适背：

**整个推理框架可以理解成：请求入队 -> 调度 -> 执行 -> 更新状态 -> 循环直到完成。**

---

## 6. 这版 V2 的边界在哪里

你必须主动说清楚边界，这反而显得你清醒。

V2 目前做到了：

- 单卡本地运行
- Qwen3.5-0.8B 跑通
- 请求状态机
- prefill / decode 分离
- 请求级 KV cache
- FCFS continuous batching
- benchmark

V2 还没做：

- block-based KV cache
- paged attention
- chunked prefill
- batched decode cache 拼接优化
- prefix cache 共享
- speculative decoding
- tensor parallel
- CUDA graph
- OpenAI 兼容 serving

一句面试回答：

**V2 解决的是推理框架最小闭环问题，不是工业级吞吐极限问题。**

---

## 7. 为什么现在是“请求级 cache”，不是“工业级 batched cache”

这是一个高频会被问到的问题。

回答方式：

**因为第一阶段目标是把框架抽象和执行闭环做对，而不是一开始就把复杂 cache 组织和 kernel 优化写满。**

更具体一点：

- 请求级 cache 更直观
- 更容易验证 Prefill/Decode 语义
- 代码量小，便于讲清楚
- 后续可自然演进到 block manager

你还可以补一句：

**Qwen3.5 当前 `transformers` 的 cache 结构也说明，工业推理框架之所以需要自己管理 cache，是因为通用框架输出的 cache 结构不一定适合高效批处理。**

这个回答很加分。

---

## 8. 什么是 continuous batching

标准回答：

**continuous batching 指的是：不是等整批请求都结束后再接下一批，而是在每个 step 动态接收新请求，并把新请求和正在 decode 的旧请求一起调度。**

优点：

- GPU 更容易保持忙碌
- 吞吐更高
- 适合在线推理

难点：

- 请求长度不同
- prefill 和 decode 计算模式不同
- cache 生命周期复杂
- 调度更难

本项目里的体现：

- waiting 和 active 两类队列
- 每轮 step 都重新 build batch

---

## 9. 高级特性应该怎么理解

这一节是你从 MiniInfer 往工业框架走的桥。

### 9.1 Block-based KV Cache

本项目是请求级 cache。

工业版会做：

- 把 KV cache 切成 block / page
- request 不再直接持有一大段连续 cache
- 而是持有 block table

好处：

- 显存管理更灵活
- 更容易回收和复用
- 为 prefix sharing 和 eviction 打基础

一句话：

**请求级 cache 是直观版本，block cache 是工程化版本。**

### 9.2 Paged Attention

核心思想：

- attention 访问的 KV 不必连续存储
- 只要通过 block table 找到对应 page 即可

意义：

- 避免大段连续显存分配
- 提高显存利用率
- 支持更高并发

### 9.3 Prefix Caching

适合多个请求共享相同前缀的场景。

例如：

- 系统 prompt 相同
- 长 instruction 相同
- RAG 前缀相同

做法：

- 不重复 prefill 共享前缀
- 直接复用对应前缀的 cache

价值：

- 降低 prefill 成本
- 显著改善 TTFT

### 9.4 Chunked Prefill

这个是很适合你后续做的。

问题：

- 一个超长 prompt 的 prefill 会阻塞很多短请求

做法：

- 把长 prompt 切成多个 chunk
- 每轮只推进部分 prefill token

价值：

- 降低长请求对短请求的影响
- 改善混合负载下的 TTFT

### 9.5 Decode-First Scheduling

理念：

- 优先服务已经进入 decode 的请求
- 因为 decode 直接影响流式体验

这类调度通常更偏交互式场景。

### 9.6 Speculative Decoding

思路：

- 用一个小模型先猜几个 token
- 再用大模型验证

目标：

- 减少大模型逐 token 解码的步数

难点：

- draft model 选择
- acceptance rate
- cache 对齐和回滚

### 9.7 CUDA Graph

作用：

- 减少 Python 和 CUDA launch overhead

适用条件：

- 输入形状相对稳定
- 批处理模式可控

### 9.8 Tensor Parallel

作用：

- 把模型权重分到多张卡

代价：

- 通信复杂
- 对小模型不一定划算

---

## 10. TileLang 在这个项目里应该扮演什么角色

你前面提到用 TileLang 写 kernel，这个方向是对的。

但你要注意定位：

**TileLang 不应该替代整个推理框架，它应该替代框架里的热点算子。**

正确打开方式：

第一阶段先用本项目做 baseline：

- 跑通功能
- 记录 tok/s
- 记录 TTFT
- 记录延迟

第二阶段再把某些热点替换成 TileLang kernel：

- RMSNorm
- fused activation
- attention 的某个子路径
- linear attention / decode kernel

然后比较：

- baseline torch 实现
- TileLang 实现

你可以把这个包装成：

**“框架层负责调度和生命周期，算子层负责热点加速。”**

这个表述很专业。

---

## 11. 面试时怎么介绍这个项目

推荐用 1 分钟版本。

### 1 分钟版本

我做了一个教学型的 LLM 推理框架 MiniInfer，目标不是做完整服务系统，而是把推理引擎的核心抽象做清楚。这个项目基于单卡 Qwen3.5-0.8B，实现了 request 状态机、Prefill/Decode 分离、请求级 KV Cache 复用、FCFS continuous batching 和基础 benchmark。这样我能比较系统地理解推理框架里 scheduler、executor、cache manager 这些组件是怎么协同工作的。这个版本代码量不大，但结构完整，后面可以继续演进到 chunked prefill、block-based KV cache，或者把热点算子替换成 TileLang kernel 做性能对比。

### 3 分钟版本

可以扩展三点：

1. 为什么要做这个项目
2. 你怎么拆模块
3. 你下一步准备优化什么

推荐讲法：

- 我想理解推理框架的内部执行链路，而不是停留在 HuggingFace generate 的使用层
- 所以我把项目拆成 engine、request、scheduler、executor 这些核心模块
- 在执行上区分 prefill 和 decode，并通过 KV cache 复用减少重复计算
- 调度上实现了 FCFS continuous batching，用 benchmark 输出 TTFT 和吞吐
- 这个版本刻意保持代码量小，后续会沿两个方向扩展：一个是 chunked prefill 这种调度优化，一个是 TileLang kernel 这种算子优化

---

## 12. 常见问题八股

### 12.1 为什么推理框架要区分 prefill 和 decode

因为它们的输入模式、cache 使用方式和调度目标都不同。prefill 处理完整上下文并建立 cache，decode 只处理新 token 并复用 cache。

### 12.2 KV Cache 的本质作用是什么

避免在每一轮 decode 时重复计算历史 token 的 key/value，把计算集中在新 token 上。

### 12.3 continuous batching 和普通 batching 的区别

普通 batching 往往是一批请求一起开始一起结束；continuous batching 是每个 step 动态接收和混合不同生命周期的请求。

### 12.4 为什么工业框架都很重

因为它们不仅要跑模型，还要解决显存分页、cache 回收、prefix sharing、调度公平性、异构 kernel 和多卡通信等工程问题。

### 12.5 你的项目和 vLLM 的关系是什么

MiniInfer 不是复刻 vLLM，而是用更小的代码体量去实现推理框架最核心的执行闭环，并为后续学习 vLLM 的高级特性提供一个清晰底座。

### 12.6 你的项目为什么有 benchmark

因为推理框架不能只看“能不能出结果”，还要看 TTFT、吞吐和延迟，这些指标才能说明调度和执行设计是否合理。

### 12.7 为什么后面想用 TileLang

因为框架层和算子层是两个不同层次的问题。MiniInfer 先解决框架抽象和执行路径，TileLang 更适合做热点算子的替换和性能对比。

---

## 13. 你下一步最值得做什么

如果你只做一件事，建议做：

**Chunked Prefill Scheduler**

原因：

- 代码量可控
- 非常贴近推理框架本身
- 容易和 benchmark 结合
- 容易讲出优化收益

如果你做第二件事，建议做：

**TileLang kernel benchmark 接口**

原因：

- 能把“框架理解”和“算子优化”连起来
- 也更容易产出可展示的性能图表

如果你做第三件事，再考虑：

**Block-based KV cache**

这是从教学版走向工程版的关键一步。

---

## 14. 最后怎么复习这个项目

推荐顺序：

1. 先背一句话项目介绍
2. 再背执行链路
3. 再背 4 个核心理解点
4. 再看高级特性对照表
5. 最后准备 2 到 3 个你下一步的优化方向

你真正要记住的不是文件名，而是这三句话：

- **推理框架是在调度一组会演化的 request。**
- **Prefill/Decode 分离和 KV Cache 是推理框架的基础抽象。**
- **工业框架的高级特性，本质上是在优化 cache、调度和 kernel。**
