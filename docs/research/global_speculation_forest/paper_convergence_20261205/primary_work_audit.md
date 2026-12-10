# 相关工作边界核查

核查日期：2026-12-05。论文、公开代码、历史 ChatGPT 的说法分别记录。
本页只陈述已定位的公开机制，不根据未找到某段代码就断言所有实现都不可能支持某功能。

## 1. MFH 是必须正面对比的强相关工作

这里的 MFH 指 [Meet the Future Halfway, arXiv:2611.40037v1](https://arxiv.org/html/2611.40037v1)，
作者实现也称 LoopAhead；不要与需要训练 LAD 的 2610.21594 混为一项工作。
公开仓库固定到 `whucs21Mzy/loopahead@d0b01f7386d3b1856845f5ab41798783db2c27cf`。
[最小源码快照](primary/mfh/manifest.json)保留原文件、SHA256、Git blob 和许可证。

### 已核实的执行边界

- [公开服务 scheduler](primary/mfh/loopahead/server/scheduler.py)第1–5、431–451行明确逐个运行外部请求；
  batched input 被拆开循环调用 `_run_request`。这不是 GPU 上的跨请求共同 batch。
- [executor 摘录](primary/mfh/executor_excerpts.txt)原第188行将实例定义为一个外部请求的执行器；
  其内部多条 ordinary/tree lane 的联合执行不能直接等同于多外部请求共享预算。
- 论文附录 B.7 明确：AR 使用 native continuous batching；LoopAhead 用 MPS 独立副本。
  因此其并发结果不能直接作为“单实例共享调度”证据，也不能把端口移植后的新结果直接称为作者原结果。
- 这个判断限定于已固定的公开入口和论文协议；没有证明作者所有未公开实验路径都没有共享调度。

### 已核实的重叠，不能再声称首次提出

| 功能 | 公开证据 | 对我们论文的影响 |
| --- | --- | --- |
| 按最终有用状态收益决定 tree admission | [final_tree_admission.py](primary/mfh/loopahead/engine/final_tree_admission.py) | yield-based admission 已有；当前代码是滚动窗口均值，不应一概叫 EMA |
| 跳过低收益树但保留 root、周期性 probe | 同文件 `should_launch`、`settled` | root保护、probe、忽略 censored 负标签已有 |
| 区分 joined 与 standalone 执行 | [dispatch_tree_admission.py](primary/mfh/loopahead/engine/dispatch_tree_admission.py) | 感知“加入已有 core 更便宜”也不是空白 |
| 测量 cost、扣除 root、本体与树的增量成本 | [tree_cost_admission.py](primary/mfh/loopahead/engine/tree_cost_admission.py) | 泛泛的 value/cost 分数不是新贡献 |
| 状态复用、块推进、ordered FINAL | 论文4.3及G.2/G.3，公开executor | 不能把“已有计算继续用”作为独立新颖性 |

`tree_cost_admission.py` 要求 profile 身份与 recurrence schedule 匹配，记录 useful/wasted，
对缺失成本或不支持的宽度有明确 fallback；成本收益仍被代码注释称为 scheduling proxy。
它不是“仅按置信度阈值剪枝”的弱对手。我们的共同底座对照至少要保留同类 admission。

### 参数不能只抄一句默认值

论文 B.8 的默认 draft-structure 对照写 N8/D6。
当前公开 [profiles.json](primary/mfh/loopahead/profiles.json) 中：

| 公开 profile | 模型ID | recurrence / step / second | N / D |
| --- | --- | --- | --- |
| huginn | tomg-group-umd/huginn-0125 | 32 / 4 / 12 | 8 / 6 |
| raven-llama | smcleish/Recurrent-Llama-3.2-train-recurrence-32 | 32 / 4 / 8 | 16 / 12 |
| tinyllama | smcleish/Recurrent-TinyLlama-3T-train-recurrence-32 | 32 / 4 / 8 | 16 / 12 |
| olmo | smcleish/Recurrent-OLMo-2-0425-train-recurrence-32 | 32 / 4 / 8 | 16 / 12 |

另外 [benchmarks/paper_overrides.json](primary/mfh/benchmarks/paper_overrides.json) 改了部分实验参数，
包括 Huginn N12/D8、Ouro-2.6B 链式 N8/D8。它的存在不证明某一论文表格一定用了当前版本；
需要重现实验时绑定完整调用、profile、环境变量和 override。
本次只完成参数审计，没有声称已经复现 MFH 的吞吐。
公开 Huginn 的 step4/second12 也与本项目当前 Forest 的 R8/R16/R24 不同，
不能把“同为32循环模型”当作相同草稿/反馈档位。

## 2. LoopFill 已经提供共享执行和连续组批

来源：[LoopFill arXiv:2611.19649v1](https://arxiv.org/html/2611.19649v1)，方法部分与附录实现说明。
其候选来自浅层读出和 suffix 检索，按路径分数维护请求内树与预算，
以完整深度决定提交并复用相符分支的进度；附录明确 shared recurrent block、
continuous batching 和 128-token chunked prefill。

因此不能用“我们首次把请求放在同一 GPU batch”与它拉开距离。
global suffix 存储跨请求历史候选信息，与跨请求竞争执行工作预算是不同维度；
但仅把 per-request TopN 换成 global TopN 也不构成充分论文贡献。

代码闭源部分仍按论文复刻，现有实现的偏差和推断需要继续列出；
不能为了方便全局调度而改变其 target、pruning、promotion 或候选来源后仍叫原算法。

## 3. PackLoop 已经研究物理成本与等待风险

来源：[PackLoop arXiv:2611.30205v1](https://arxiv.org/html/2611.30205v1)，算法1、4.1–4.3及附录C。
它在既有行内加入 proposal，深层 backlog 组块，以 EOQ admission 权衡行成本与等待带来的浪费，
并在线更新统计。这已经覆盖“随负载改变投机程度”和“等待验证有风险”等一般动机。

需要特别保留其 row 与 cell 的区别：一个 request × loop 的上下文读取组是 row，
一个 token × loop 的计算单元是 cell。当前项目 `loop_rows` 主要计后者，
不能把该计数直接称作 PackLoop 意义下的 KV row 数或真实显存带宽。
拟做的调度要同时报告布局组、token-loop 工作、串行次数和实际时间。

当前 PackLoop 引用了历史跨 GPU 的成本资料，属于近似配置。继续明确披露；
“同卡测运行时间”不自动使成本参数变成同卡校准值。用户不要求新校准，所以当前不追加校准任务。

## 4. Raven 的采用范围与尚未核实部分

MFH 论文 C.1 给出 Raven-Llama/OLMo 的4层prelude、6层core、4层coda，
TinyLlama 为4/8/4，均32次 recurrence。公开模型ID见上表；
其代码仓库还包含 [Llama fixture](primary/mfh/tests/fixtures/llama.json)
与 [OLMo fixture](primary/mfh/tests/fixtures/olmo.json)。
这些支持选择待适配对象，但第三方 fixture 不能代替实际下载 checkpoint 的配置/权重身份核验。

首次尝试读取Hugging Face原始raw文件未成功。后续通过作者blob页面核实了Raven-Llama的
4/6/4、32循环、GQA8等config字段和作者声明的apache-2.0，
仓库revision及来源见[Raven资格记录](primary/raven-llama/README.md)。
集群经配置代理读取公开API/config仍超时；权重身份、实际可下载性和当前SGLang兼容性尚未验证。
没有开始下载模型权重，没有把Raven移植标记为完成。第一模型选择Raven-Llama，OLMo在首模型通过后补充。

## 5. 仍可争取、但必须用实验成立的差异

候选机制是：在单个共享模型执行器内，多个外部请求按**依赖闭包与有序提交价值**
竞争投机工作预算，并在真实物理批成本、KV驻留和请求公平性约束下决定推进与等待。

这比当前已知 MFH 的公开单请求执行边界更窄地补上跨请求竞争，
同时比 LoopFill 的共享执行多一个需要证明有效的分配决策层。
它也必须解释为什么 PackLoop 的布局/admission 与 MFH 的 yield/cost admission 不能取得同样收益。
这只是研究机会的判断，不是“首次”或“已有算法不具备”的普遍定理。

## 6. 通用 speculative serving 的第一轮反向核查

进一步核查发现，“按请求质量与系统负载联合调整投机预算”在通用SD中也已存在，
不能仅靠加上recurrent模型名称作为创新：

| 工作与原始来源 | 已核实的重叠 | 本项目需要增加的验证 |
| --- | --- | --- |
| [SmartSpec, 2406.14066v2](https://arxiv.org/html/2406.14066v2)，4节、5节与算法1/2 | 将历史接受率、batch时间模型和KV容量纳入请求/提议长度选择，包含tree-style情形 | 增加相同候选、同预算的stage-blind goodput控制，检验部分循环进度是否不可或缺 |
| [Sequoia, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ea1f5f0878d43ff4fb8bf64ef4a2326c-Abstract-Conference.html) | 优化tree结构与硬件效率 | 不声称首次硬件感知tree budget；固定生成器后比较调度 |
| [SpecInfer, 2305.09781v4](https://arxiv.org/abs/2305.09781v4) | tree-based inference/verification与serving系统 | 不将“树+服务系统”作为新贡献 |
| [LAPS-SD, IJCAI 2025/951](https://ijcai.org/proceedings/2025/951) | 根据不确定服务时间/已获服务量调度SD请求 | 在线公平与进度排序不能只对照FCFS弱基线 |

SmartSpec的goodput定义为真实生成token数/执行时间，包含被接受的draft与bonus；
本方案在线部分另外定义**满足SLO的完成请求数/秒**，两种指标名字相近但不等同，必须分列。
对上述通用工作的核查目前到论文机制定位，不是代码复现或全面系统性综述。

因此进一步收窄可争取的机制为：**跨请求的、可暂停/恢复的部分循环状态，
如何按依赖闭包推进以形成近期有序提交**。
必须用stage/progress-blind控制证明，这一层状态与物理批耦合有独立贡献；
若通用load/acceptance/cost控制已经解释所有收益，则新主线仍然No-Go。
全部相关工作的检索仍未穷尽，不能据本页保证论文新颖性。
