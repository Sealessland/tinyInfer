# MiniInfer 面试八股

这份文档的目标不是“讲得最全”，而是帮你在面试里把项目讲顺、讲稳、讲出技术点。

---

## 1. 一句话介绍项目

**MiniInfer 是一个面向单卡 `Qwen3.5-0.8B` 的教学型 LLM 推理引擎，参考 vLLM 的设计思路，实现了 Prefill/Decode 分离、请求级 KV Cache 复用、continuous batching 和 benchmark 驱动优化。**

更工程一点的说法：

**我把 LLM 推理拆成了 engine、scheduler、executor、request 四层核心抽象，并通过 batched prefill、batched decode 和 active window 调优，让它在真实 GPU benchmark 上全面优于 naive 顺序执行基线。**

---

## 2. 项目为什么值得讲

因为它不是一个“调用 HuggingFace generate 的脚本”，而是一个最小但完整的推理执行闭环。

它体现了你对下面这些问题的理解：

- LLM 推理为什么要分 prefill 和 decode
- KV Cache 为什么是推理框架的核心抽象
- 调度器为什么会影响吞吐、TTFT 和公平性
- 为什么 executor 是否真正 batch 化，会决定吞吐能不能起来
- benchmark 口径为什么比“感觉变快了”更重要

---

## 3. 项目结构怎么讲

### `engine`

职责：

- 构造 request
- 驱动主循环
- 调 scheduler 选 batch
- 调 executor 执行 prefill / decode
- 收集 finished 请求并回传结果

一句话：

**Engine 负责跑完整个请求生命周期。**

### `request`

职责：

- 保存 prompt token ids
- 保存生成 token ids
- 保存 `past_key_values`
- 记录 TTFT、latency、generated tokens
- 维护状态流转

请求状态：

- `WAITING`
- `PREFILL`
- `DECODE`
- `FINISHED`

一句话：

**Request 不是一段字符串，而是一个持续演化的推理对象。**

### `scheduler`

职责：

- 在 waiting 中挑选 prefill 请求
- 在 active 中挑选 decode 请求
- 受 batch size、prefill token budget、active window 约束

一句话：

**Scheduler 决定这一轮 GPU 跑谁。**

### `executor`

职责：

- 执行真正的模型 forward
- prefill 时建立 cache
- decode 时复用 cache
- 把结果写回 request

一句话：

**Executor 决定这一轮到底有没有吃到 batch 红利。**

---

## 4. 核心技术点怎么讲

### 4.1 Prefill / Decode 分离

这是最基础也最重要的推理抽象。

#### Prefill 是什么

- 输入完整 prompt
- 做完整前向
- 建立请求的 KV Cache
- 产出首个可采样 token

#### Decode 是什么

- 每步只输入最后一个 token
- 复用已有 KV Cache
- 只做增量计算

#### 为什么必须分开

- 两个阶段的计算形态不同
- prefill 更像大矩阵吞吐任务
- decode 更像小步高频迭代任务
- 调度策略和 cache 组织方式都依赖这个划分

面试回答模板：

**LLM 推理不能简单看成一次 forward，因为 prefill 和 decode 的输入规模、cache 依赖和性能瓶颈都不同，所以框架层必须把它们拆开。**

### 4.2 KV Cache

#### KV Cache 是什么

- 把历史 token 对应的 key / value 保存下来
- decode 时不再重复计算历史上下文

#### 为什么重要

- 没有 KV Cache，decode 每一步都要重新跑整段上下文
- 复杂度和时延都会显著恶化

#### 这个项目里怎么做

- 每个 request 保存自己的 `past_key_values`
- prefill 后建立 cache
- decode 时持续复用并更新 cache

面试回答模板：

**KV Cache 的核心价值是把“每步重算全部历史”变成“每步只增量处理新 token”，这是大模型推理性能的基本盘。**

### 4.3 Continuous Batching

#### 是什么

- 不是“一次把所有请求打满 batch 然后一起结束”
- 而是请求会持续进入和退出系统
- 每一轮根据当前 waiting 和 active 动态形成执行 batch

#### 为什么重要

- 在线推理场景下，请求是流式到达的
- 不能只用静态 batch 思维
- 它直接影响吞吐、TTFT 和公平性

#### 这个项目里怎么做

- waiting queue：还没进入执行的请求
- active list：已经进入 decode 过程的请求
- 每轮优先推进 decode，再让新的 prefill 请求入场

面试回答模板：

**continuous batching 的本质是让系统在请求不断到达和完成的情况下持续形成有效 batch，而不是等一组请求凑齐再整体执行。**

### 4.4 active window

#### 为什么需要

如果所有请求都尽早进入 active：

- 好处是 TTFT 可能更好
- 坏处是每个请求完成得更慢

所以需要一个窗口：

- 限制同时处于 decode 流程的请求数

#### 它解决的问题

- 吞吐与平均完成时延的矛盾
- 让系统不至于因为“人人都在轮转”而把 completion 拉长

面试回答模板：

**active window 是一个工程化折中，它不是为了最大吞吐，而是为了同时控制交互性和完成时延。**

### 4.5 batched prefill / batched decode

#### 原始问题

一开始 scheduler 虽然有 batch 语义，但 executor 仍然逐 request forward。

这会导致：

- 调度看起来像 batch
- 执行实际上还是串行

#### 后来怎么改

- prefill：按相同 prompt 长度分组 batch
- decode：按相同 cache 长度分组 batch

#### 为什么按相同长度分组

- 当前实现不想先引入复杂 padding / mask / cache 对齐
- 教学型版本先保证正确性和直接收益

面试回答模板：

**如果 executor 不真正 batch 化，scheduler 再聪明也很难把吞吐拉起来，所以这次优化的关键不是只调调度，而是把 prefill 和 decode 都变成了真实批量执行。**

---

## 5. 这次调优过程怎么讲

推荐顺序：

### 第一步：先统一 benchmark 口径

- 增加 `naive` 基线
- 保证所有请求同时到达
- 保证 TTFT / latency 都包含排队时间

### 第二步：跑真实 benchmark 看问题

初始现象：

- TTFT 变好了
- 吞吐提升有限
- 平均完成时延偏高

说明：

- scheduler 有效果
- executor 没真正 batch 化

### 第三步：把优化重点下沉到 executor

- 实现 batched prefill
- 实现 batched decode
- 增加 cache merge / slice

### 第四步：再用 scheduler 做系统平衡

- 增加 active window
- admission 改成短请求优先

### 第五步：修 correctness bug

- 修复 waiting.remove / popleft 逻辑不一致问题

最后结果：

- 吞吐提升 `69.32%`
- 总耗时降低 `40.95%`
- 平均 TTFT 降低 `54.58%`
- 平均 latency 降低 `37.65%`

面试回答模板：

**这次优化不是直接改一堆参数，而是先统一 benchmark 口径，再识别 scheduler 和 executor 的边界，最后通过 batched prefill、batched decode、active window 和 admission 策略，把系统从“调度语义正确”推进到“端到端性能真实领先”。**

---

## 6. 可能会被问到的问题

### Q1：为什么说这个项目参考了 vLLM？

因为它借鉴的是推理引擎的核心设计思路，而不是复刻全部工业实现。

主要体现在：

- Prefill / Decode 分离
- request lifecycle 管理
- continuous batching
- 围绕 KV Cache 做调度和执行

不要说：

- “我实现了 vLLM”

应该说：

- “我参考 vLLM 的设计思路，做了教学型最小实现”

### Q2：为什么不直接用 HuggingFace generate？

因为 `generate()` 更像高层 API，不能很好暴露：

- request 状态流转
- scheduler 行为
- cache 管理策略
- benchmark 驱动调优空间

这个项目的重点不是“能生成文本”，而是“把推理框架核心执行路径做清楚”。

### Q3：为什么一开始 TTFT 变好但 latency 变差？

因为 continuous batching 会让更多请求更早拿到首 token，但如果所有请求都一起进入 active，它们会互相轮转，导致平均完成时延上升。

### Q4：为什么 active window 能改善 latency？

因为它减少了同时参与 decode 轮转的请求数，让已经进入执行流的请求更快完成，而不是无限制共享每一轮执行机会。

### Q5：为什么要先改 executor，而不是继续调 scheduler？

因为调度器只能决定“这一轮挑谁”，不能决定“这一轮是否真的是 batch forward”。吞吐上不去，本质问题在 executor。

### Q6：这个项目和工业框架的差距在哪里？

差距主要在：

- 没有 block-based KV cache
- 没有 chunked prefill
- 没有 paged attention
- cache merge / slice 仍有额外开销
- 调度策略还比较教学型

但它已经把最核心的执行闭环和优化方向做清楚了。

---

## 7. 面试时的高频关键词

这些词你最好都能自然解释：

- LLM inference engine
- Prefill
- Decode
- KV Cache
- Continuous batching
- TTFT
- Throughput
- Active window
- Request lifecycle
- Scheduler
- Executor
- Benchmark baseline
- GPU memory-bound decode
- Long prompt / mixed workload

---

## 8. 1 分钟项目介绍模板

**我做了一个面向单卡 Qwen3.5-0.8B 的教学型 LLM 推理引擎，参考 vLLM 的设计思路，把系统拆成 engine、scheduler、executor 和 request 四层。这个项目里我实现了 Prefill/Decode 分离、请求级 KV Cache 复用、continuous batching 和请求生命周期管理。后面我又补了统一 benchmark，对比 naive 顺序执行基线，先定位到“调度改善 TTFT，但吞吐提升有限、平均完成时延偏高”的问题，然后把优化重点从 scheduler 下沉到 executor，做了 batched prefill、batched decode、active window 和短请求优先准入。最终在 Qwen3.5-0.8B 的 GPU benchmark 上，相比 naive 实现了吞吐提升 69%+、总耗时降低 40%+、平均延迟降低 37%+。**

---

## 9. 你必须记住的三句话

### 第一句

**这个项目不是推理 demo，而是一个最小但完整的 inference engine。**

### 第二句

**LLM 推理最核心的抽象是 Prefill/Decode 分离、KV Cache 和 request lifecycle。**

### 第三句

**这次性能提升的关键不是只调 scheduler，而是把 executor 变成了真正的 batched prefill / batched decode。**
