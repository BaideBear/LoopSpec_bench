# Looped Transformer 投机解码论文与开源实现

检索与核验日期：2026-11-24。

本文服务于不同 Looped Transformer 投机解码方法的公平对比 benchmark。主要关注目标模型本身具有共享权重、循环深度的工作，优先收录可以访问到实现目录、安装说明和推理或评测入口的作者仓库。资料以论文、作者项目页和作者代码仓库为依据。

“已公开实现”表示本次确认仓库提供了代码与运行入口，不表示已经在本项目安装、执行或复现。论文的无损性声明也需要结合具体实现与解码模式验证。公开代码与明确开源许可分别记录。

## 1. 已确认公开实现的直接候选

| 方法 | 论文时间 | 核心机制 | 额外训练 | 公开代码状态 | 建议用途 |
| --- | --- | --- | --- | --- | --- |
| LoopSpec | 2026-09 | 浅循环 draft、流水线验证、可选第二提议 | 无需 | 有 SGLang 实现、服务与评测入口 | 核心基线 |
| WaveFront Decoding（WFD） | 2026-09 | 将不同 token、不同循环深度的状态合批为 wavefront | 无需 | 有源码、环境检查与实验脚本 | 核心基线 |
| CopyLoop | 2026-10 | 上下文复制多 token、浅循环筛选、连续流水线调度 | 无需；存在校准配置 | 有解码器、AR 对照与主实验脚本 | 多 token 候选 |
| LoopCache | 2026-11 | 动态更新 draft、循环 KV 调度、选择性独立浅层 KV | 无需 | 有推理包、CLI、测试与示例 | 长上下文候选 |

上表依据各论文与仓库整理，具体证据及限制见下文 [1–8]。

### 1.1 LoopSpec

**论文：** LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers。SangLyul Cho、Langqing Cui、Sehoon Kim、Dongsu Han、Insu Han。[1]

- 论文：https://arxiv.org/abs/2609.17184
- 作者项目页：https://langq1225.github.io/loopspec/
- 代码：https://github.com/kaist-flexml-lab/loopspec
- 方法：利用早期循环状态预测未来 token，在后续循环验证已有候选的同时继续 drafting；可从更深循环选择性生成第二个提议，无需单独草稿模型。[1]
- 模型：仓库列出 Ouro-1.4B/2.6B、对应 Thinking 版本，以及 Raven-Llama、Raven-OLMo、Raven-TinyLlama。不要把其他方法支持的 Huginn 自动视为该仓库已支持。[2]
- 解码模式：仓库明确提供 greedy 和 sampling，声明保持目标模型行为。[2]
- 实现入口：`sglang_recurrent/`、`benchmark.py`、`experiments/`、`evaluations/`；依赖由 `pyproject.toml` 和 `uv.lock` 管理。[2]
- 对照配置：AR 不启用 LoopSpec 参数；Ouro 单提议为 `--loopspec --first 1`，双提议为 `--loopspec --first 1 --second 2`。仓库要求第一提议深度整除总循环深度，第二提议深度为第一深度的整数倍。[2]
- 论文摘要报告最高 6.83× 加速，仅作原论文结果索引，不作为本 benchmark 的预期性能。[1]
- 许可：本次查看的仓库首页未显示明确许可证，代码复用前需进一步核实。

**对比建议：** 将单提议、双提议分别列为配置；使用相同后端下的 AR 计时，并记录 proposal depth、门控和采样参数。不要将更多候选的成本隐藏在同一个方法名下。

### 1.2 WaveFront Decoding（WFD）

**论文：** WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models。Hyeongju Ha、Jae-Joon Kim。[3]

- 论文：https://arxiv.org/abs/2609.23033
- 代码：https://github.com/summerbro-hhj/wavefront-decoding
- 方法：把不同位置、不同循环深度的 token 状态放入同一个共享模块调用，使浅层 drafting 与全深度 verification 同时推进；拒绝的 draft 由全深度预测纠正。[3]
- 模型：论文报告 Ouro-2.6B 和 Huginn-3.5B 的实验。[3]
- 无损性：仓库将其描述为无需训练、无损的自投机解码；具体采样模式覆盖范围仍需审查实现，不直接沿用 LoopSpec 的 sampling 支持结论。[4]
- 实现入口：`src/`、`env/verify_env.py`，以及 `experiments/exp2_spec_bench/run.sh`、`experiments/exp3_accuracy/run.sh`、`experiments/exp4_emu/run.sh`、`experiments/exp5_graph/run.sh`。[4]
- 环境：README 使用 Python 3.11，要求初始化 submodule，并提供 `env/requirements.txt`。[4]
- 论文报告相对 AR 在 Ouro-2.6B 上 2.42×、Huginn-3.5B 上 3.54× 加速；引入跨循环 KV 共享后 Huginn 可到 4.81×。这些数字对应不同配置，不能混为一个结果。[3]
- 许可：本次查看的仓库首页未显示明确许可证，代码复用前需进一步核实。

**对比建议：** 分开报告原始 WFD 与跨循环 KV 共享配置，确认共享方式是否改变目标模型的计算定义；CUDA Graph 开关也应统一。

### 1.3 CopyLoop

**论文：** CopyLoop: Fast Looped Transformer Decoding via Context Copying and Shallow Screening。Wenyu Du、Stephen Chung。arXiv 首次提交于 2026-10-28。[5]

- 论文：https://arxiv.org/abs/2610.38822
- 代码：https://github.com/dualverse-ai/copyloop
- 方法：从重复上下文复制多 token 后缀，在较浅循环筛选候选，并让新候选与尚未完成全深度验证的旧候选持续并行推进。[5]
- 模型：公开预设覆盖 Ouro-1.4B/2.6B、对应 Thinking 版本、Raven-TinyLlama 和 Huginn-3.5B。[6]
- 解码模式：先作为 greedy 候选接入；sampling 支持与无损性需要进一步核实，不能仅凭全深度验证这一描述推断。[5,6]
- 实现入口：`src/copyloop/`，CLI 提供 `copyloop presets`、`prepare`、`generate --method ar`、`generate --method copyloop`、`evaluate`、`summarize`。[6]
- 发布范围：仓库明确包含单 checkpoint 解码器和主 benchmark 脚本，未发布校准扫描、自适应控制器、消融和多 GPU campaign scheduler。[6]
- 论文报告 Base 模型 2.98–10.70×、Thinking 模型 2.74–3.52× 加速；不同模型与任务上的区间不代表平均值。[5]
- 许可：仓库显示 Apache-2.0，同时提供第三方来源与许可说明。[6]

**对比建议：** 固定复制上限、筛选深度和可检索上下文范围，将 CPU 查找、筛选、回滚和调度成本计入。若本项目补做校准，应使用独立调参集并记录成本。

### 1.4 LoopCache

**论文：** LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers。Zizhuo Fu 等。论文日期为 2026-11-18。[7]

- 论文：https://arxiv.org/abs/2611.24301
- 代码：https://github.com/zZzZ9zZ9/LoopCache
- 方法：在中间循环基于置信度更新 draft；循环轮换前缀 KV 的访问深度，将验证安排在匹配的循环；部分敏感浅层保留独立 KV 访问。[7,8]
- 模型：仓库注册 Ouro-1.4B/2.6B、Thinking 版本、Huginn-3.5B 和多种 Raven checkpoint。[8]
- 解码模式：当前 README 明确生成使用 greedy；不能将论文中的 lossless 描述直接扩展为已提供 sampling 实现。[8]
- 实现入口：`loopcache/`、`tests/`、`examples/`，安装后使用 `loopcache` CLI。[8]
- 配置：`--method 1` 动态更新 draft，`--method 2` 增加循环 KV 调度及独立验证分支，`--method 3` 再增加浅层独立 KV 访问；`auto` 随 prompt 长度选择调度。[8]
- 环境：README 指出使用 Triton、BF16、CUDA Graphs。[8]
- 计时：支持 `--fixed-tokens`；`batch_decode_seconds` 不含 prefill 和 graph capture，同一个 `batch_index` 的多条记录共享一次 batch 计时，汇总时不能重复累加。[8]
- 论文摘要报告相对 WFD 和 LoopSpec 的平均 10.25×、14.56× 加速；分母是这两种方法，不能误记为相对 AR 的加速。[7]
- 许可：MIT。[8]

**对比建议：** 单独设置长上下文实验，固定 method，记录实际 batch 和 GPU 数；仓库存在按容量拆 batch 或使用多 GPU 的行为，应避免其自动资源调整影响公平性。[8]

## 2. 相关论文，但本次未确认公开实现

这些工作保留为跟踪项，不计入“有开源代码、可立即接入”的候选。未找到代码不等于作者一定没有公开代码。

| 工作 | 论文 | 相关性与代码核验结果 |
| --- | --- | --- |
| LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models | https://arxiv.org/abs/2610.21594 | 利用早期循环状态训练 lookahead drafter，多步预测并由深层反馈控制分支。本次未确认作者实现；LoopSkim 论文也明确说明其比较时 LoopAhead 无公开代码。[9,11] |
| LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers | https://arxiv.org/abs/2611.19649 | 将 suffix lookup 和浅循环预测组合成共享候选树；2026-11-14 首次提交。本次未确认可访问的作者代码仓库。[10] |
| LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models | https://arxiv.org/abs/2611.19896 | 上下文复制、多循环深度检查，并通过固定位置随机数支持理论无损采样；2026-11-15 论文。本次未确认作者代码仓库；可选训练 draft head 应与无训练版本区分。[11] |
| Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers（DAS / DAS-Wave） | https://arxiv.org/abs/2609.34538 | 解耦 draft 计算深度与已验证前缀表示深度，复用成熟前缀表示并并行精化；2026-09-28 首次提交。本次未确认作者代码仓库。[12] |

## 3. 有代码入口的相邻方向

### Efficient Parallel Samplers for Recurrent-Depth Models and Their Connection to Diffusion Language Models

- 作者：Jonas Geiping、Xinyu Yang、Guinan Su。
- 论文：https://arxiv.org/abs/2510.14961
- 正式发表页：https://proceedings.mlr.press/v306/geiping26a.html
- 发表页的 Software 链接指向：https://github.com/seal-rg/recurrent-pretraining
- 首次预印本为 2025 年，正式发表为 ICML 2026。[13]
- 方法采用 diffusion-forcing 式并行采样：每次前向增加新 token，同时继续精化已有 token 的潜状态。[13]
- 仓库有模型、训练及推理代码，Apache-2.0 许可；但本次未进一步定位该论文特定 sampler 的可运行入口，不能把模型仓库存在等同于 sampler 已核验可复现。[14]

**对比建议：** 作为相邻的并行生成方向跟踪。未建立相对固定深度 AR 的分布等价性前，放入质量—速度实验，不纳入无损方法的同一排名。

### 容易混淆：DLoop: Looped Speculative Decoding

- 论文：https://arxiv.org/abs/2610.07659
- 论文给出的计划代码地址：https://github.com/naver-ai/DLoop
- 此处的 loop 指在一次验证前重复执行多个 drafting stage，涉及草稿模型的 loop-aware training，并非要求目标模型是共享层的 Looped Transformer。[15]
- 本次仅确认论文中有“Code will be available”声明，未核验该仓库的实际发布状态，不计入已公开实现列表。

## 4. 本 benchmark 的接入建议

以下是本项目的建议方案，尚未作为既定实验协议执行：

1. **先接 AR、LoopSpec、WFD。** 优先从三者的共同模型 Ouro-2.6B 开始；若从更小模型起步，需要先确认 WFD 当前实现的支持情况。[2,3]
2. **再加入 CopyLoop。** 在相同 checkpoint 和 prompt 上比较单 token 浅循环 drafting 与多 token 上下文复制方案。
3. **为 LoopCache 增设上下文长度分组。** 短上下文和长上下文分别报告，避免只用某一种长度概括方法性能。
4. **明确正确性分组。** greedy 逐 token 对照与 sampling 分布保持分别验证；改变 KV 语义或生成分布的版本需单独列出。
5. **同时报告两类结果。** 作者原始实现用于评估可用系统；在统一后端重实现的版本用于比较算法，明确标注移植版本。
6. **统一计算条件。** checkpoint revision、tokenizer、模板、目标循环数、精度、attention backend、CUDA Graph、batch、上下文长度、输出预算、EOS/stop 和采样参数均需记录。
7. **统一计时与指标。** 同时报 decode tokens/s、端到端延迟、实际输出 token 数、峰值显存、每输出 token 的循环调用数；prefill、预热、编译和 graph capture 是否计入需明确。查找、回滚及调度不能从方法耗时中删去。
8. **固定实验版本和调参预算。** 接入时记录代码 commit、依赖版本与模型 revision；用独立验证集选择参数，测试集仅用于最终报告。原论文加速比作为索引，不跨论文直接排名。

所有候选当前状态均为“资料核验完成，实际运行与复现待做”。

## 5. 一手来源索引

- [1] LoopSpec 论文：https://arxiv.org/abs/2609.17184
- [2] LoopSpec 作者仓库与 README：https://github.com/kaist-flexml-lab/loopspec
- [3] WaveFront Decoding 论文：https://arxiv.org/abs/2609.23033
- [4] WaveFront Decoding 作者仓库与 README：https://github.com/summerbro-hhj/wavefront-decoding
- [5] CopyLoop 论文：https://arxiv.org/abs/2610.38822
- [6] CopyLoop 作者仓库与 README：https://github.com/dualverse-ai/copyloop
- [7] LoopCache 论文：https://arxiv.org/abs/2611.24301
- [8] LoopCache 作者仓库与 README：https://github.com/zZzZ9zZ9/LoopCache
- [9] LoopAhead 论文：https://arxiv.org/abs/2610.21594
- [10] LoopFill 论文：https://arxiv.org/abs/2611.19649
- [11] LoopSkim 论文：https://arxiv.org/abs/2611.19896
- [12] DAS / DAS-Wave 论文：https://arxiv.org/abs/2609.34538
- [13] Efficient Parallel Samplers 正式发表页与 Software 链接：https://proceedings.mlr.press/v306/geiping26a.html
- [14] recurrent-pretraining 作者仓库：https://github.com/seal-rg/recurrent-pretraining
- [15] DLoop 论文：https://arxiv.org/abs/2610.07659
