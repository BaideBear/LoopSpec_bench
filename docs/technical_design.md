# LoopSpec Benchmark 技术方案

状态：**历史设计草案；用户已授权构建并运行 benchmark**。版本：v0.6；日期：2026-11-25。

下文的“待审核”“拟实现”“首期”描述保留设计阶段的历史状态。当前执行协议以 [运行说明](running.md)、`configs/native_matrix.json`（A800 主比较）、`configs/matrix.json`（SDPA 对照）和实际结果目录为准：已扩展至 Ouro-1.4B/2.6B、深度 1/2、batch 1/2/4、四种原生方法的 greedy 比较。部分设计建议（例如随机交替顺序、服务端显存峰值）尚未实现，不作为已完成能力宣称。A800 的固定样本 bootstrap 区间已实现，T4 历史报告未提供该区间。

本文定义拟实现的实验协议、系统边界与验收标准。目录、接口、配置和实验数量均为设计草案，不表示已经实现或执行。当前仅有论文调研和固定版本的第三方源码。

## 1. 目标与本阶段边界

目标是在相同目标模型和输入上，衡量 Looped Transformer 投机解码方法的正确性、实际推理速度、显存开销与适用条件。

本阶段交付技术文档，允许只读检查代码、模型配置、依赖元数据和设备信息。用户审核通过前，不编写 benchmark 程序、适配器、可执行实验配置或测试代码，不安装依赖、不下载数据或模型、不运行推理实验。批准文档只授权批准范围内的后续实现；未明确批准的扩展留待后续确认。

用户已确定使用各论文自己的推理框架，不建设统一推理引擎。四个作者仓库保留各自执行路径，本项目建设外层评测适配与实验协议；具体边界见第 7 节。

首期建议：**Ouro-1.4B、固定四次循环、单 GPU、用户 batch=1、greedy**。先核查原框架兼容性和原生 AR，再接入各框架的投机入口；当前未验证上游原始内核在本地设备可用。

首期不包括多 GPU 模型并行、连续批处理服务压测、Thinking 模型、模型训练、量化或长上下文外推。sampling、静态多请求 batch 和更多模型作为后续阶段。

## 2. 已有材料与源码核查

第三方版本以 [.gitmodules](../.gitmodules)、[third_party/README.md](../third_party/README.md) 和主仓库 gitlink 为准。以下是当前 checkout 的静态检查结论，均未经运行验证。

| 实现 | 已确认的源码事实 | 对接含义 |
| --- | --- | --- |
| LoopSpec | `pyproject.toml` 要求 Python `>=3.11,<3.12`，固定 Torch 2.11.0、Transformers 5.8.1、SGLang 0.5.14、FlashInfer 0.6.12；提供同服务实现下的 AR 模式 | 不能直接假定现有环境兼容；需要审查服务调度、精度和 attention kernel |
| WFD | 运行脚本支持 `ouro-1.4b`、四次循环、greedy/temperature；attention 层区分 `torch`、`fa4`、`sdpa` | 可将同 block primitives 的 AR 作为成对基线；不能将 `torch` 名称解释为所有设备都会使用相同融合内核 |
| CopyLoop | 提供 `ar` / `copyloop` 模式；Ouro-1.4B preset 固定四次循环、筛选深度 1、复制上限 6；GPU 依赖文件固定 CUDA 13 相关组件 | 先核对 preset 与本地 checkpoint；模型循环数可继承，任务模板、停止词和计时不得直接继承为统一协议 |
| LoopCache | 模型构造默认 BF16 和 flash attention；CLI 以 greedy 生成；`runtime.generate` 单独记录 prefill、graph setup、decode，且 `decode_tokens=len(token_ids)-1` | 不能用全部输出 token 数除以其 decode 时间；自动调度、自动资源调整与 KV 语义需要显式审查 |

核查依据：

- [LoopSpec 依赖](../third_party/loopspec/pyproject.toml)、[FlashInfer 集成](../third_party/loopspec/sglang_recurrent/integrations/flashinfer.py)、[服务实现](../third_party/loopspec/sglang_recurrent/server/)。
- [WFD 启动参数](../third_party/wavefront-decoding/experiments/exp2_spec_bench/run.sh)、[attention 路由](../third_party/wavefront-decoding/src/decoding/fa4_attention.py)、[AR 实现](../third_party/wavefront-decoding/src/decoding/ar_baseline.py)、[原始汇总](../third_party/wavefront-decoding/src/decoding/benchmark.py)。
- [CopyLoop GPU 依赖](../third_party/copyloop/requirements-gpu.txt)、[模型 preset](../third_party/copyloop/src/copyloop/presets/models.json)、[CLI](../third_party/copyloop/src/copyloop/cli.py)。
- [LoopCache 依赖](../third_party/loopcache/pyproject.toml)、[模型与 attention](../third_party/loopcache/loopcache/model.py)、[运行计时](../third_party/loopcache/loopcache/runtime.py)、[CLI](../third_party/loopcache/loopcache/cli.py)。

这里修正资料调研阶段的一个待确认项：WFD 当前源码明确列出 Ouro-1.4B，可从此模型开始检查；是否可运行仍须验证。

## 3. 环境、模型和设备约束

### 3.1 环境策略

每篇论文在当前项目根目录下建立独立、适合其代码的环境。根据各仓库固定版本的依赖声明和设备兼容性选择 Python、Torch、CUDA runtime 与其他依赖；不再默认使用已有 `vllm-env`，也不修改项目外的共享环境。

uv 环境放在项目根目录的 `.venvs/<方法名>/`；需要 Conda 时使用显式 prefix `.conda/envs/<方法名>/`。不在各 submodule 内创建环境，也不使用项目外的默认环境目录。

| 方法 | uv 环境目录 | Conda 环境目录（替代选项） |
| --- | --- | --- |
| LoopSpec | `.venvs/loopspec/` | `.conda/envs/loopspec/` |
| WFD | `.venvs/wfd/` | `.conda/envs/wfd/` |
| CopyLoop | `.venvs/copyloop/` | `.conda/envs/copyloop/` |
| LoopCache | `.venvs/loopcache/` | `.conda/envs/loopcache/` |

同一方法选择一种环境方式即可。环境本体由现有 `.gitignore` 排除；用于复现的依赖清单、锁文件和创建说明保留在版本控制中。记录实际 Python、Torch、CUDA runtime、驱动、Transformers、attention 库与编译选项，各环境对应独立 `runtime_id`，启动时显式指定解释器或环境 prefix。

上游依赖并不统一：LoopSpec / CopyLoop 使用 Transformers 5.8.1，而 LoopCache 固定 4.55.0。即使部分依赖相同，各方法仍使用自己的环境，通过独立进程隔离。具体依赖组合在审核后的兼容性阶段验证并固定；本次仅修改环境策略，不创建环境或安装依赖。

### 3.2 模型身份

复用本地已下载的 Ouro-1.4B。模型目录、代理和服务器清单仅记录在被忽略的本地 `agent.md` 与后续本地配置中，不写入公开默认配置。

确认同一个 checkpoint 不能只比较模型名称。每次运行记录：

- 来源标识与可核实的 revision；无法核实 revision 时填 `unknown`，以文件哈希 manifest 标识实际内容。
- 全部权重分片、模型配置、tokenizer 文件和自定义 modeling/configuration 代码的 SHA-256。
- 权重加载映射、缺失或额外参数、运行时 dtype、tokenizer 特殊 token、RoPE 和上下文设置。
- 生效的目标循环数、early-exit 行为和相关配置；禁止把较少目标循环产生的速度收益计为投机加速。

拟以配置中的 `total_ut_steps=4` 建立固定四次循环的目标。须检查原始模型与各实现如何解释退出门控，而不是仅凭字段名或默认值判定等价。禁用改变目标计算的自适应退出；保留相同 full-depth 目标下的候选筛选。

### 3.3 兼容性是运行门槛

用户审核后，首个实现任务是逐方法检查：设备架构、原生精度能力、已安装 wheel 支持、CUDA runtime/驱动、attention 路径、Triton 编译与最小形状执行。安装成功不代表内核支持设备。

FP16 为当前设备兼容方案的候选，须通过数值检查后确定；不预先认定所有上游的 BF16 默认值可直接运行，也不将 FP32 fallback 与 FP16 混入同一速度排名。WFD 对 FA4 有显式架构检查，但其 `torch` 路由仍需独立验证。

每个方法记录 `upstream_native`、`upstream_patched` 或 `unavailable`，并记录来源 commit 与必要补丁。无法运行时记录原因，不静默换模型、精度或硬件，不因此删除该方法。

## 4. 公平比较协议

### 4.1 两种结果分别回答不同问题

**原生框架的绝对性能比较是主线。** 在相同模型、输入、精度、资源和生成条件下运行四个作者框架，比较绝对延迟、吞吐和显存；结果反映各方法完整系统的表现，包含 kernel、KV 和调度差异，不宣称纯算法排名。

**同框架 AR 加速比用于成对评价。** 每种方法与其作者框架内、同优化等级的 AR 比较，同时报告 AR 的绝对速度。没有合格原生 AR 时加速比为缺失；不借用另一框架的 AR，也不把不同分母的加速比作为唯一排名依据。

保留作者原生优化，明确记录 attention kernel、KV 读取、graph 和融合配置。共同支持的优化等级另做控制实验；只支持 graph 的框架不要求重写 eager 路径。支持能力或优化等级不一致的结果显式标注，不将专属内核收益完全归为投机策略收益。

### 4.2 正确性参考与性能基线分离

建立独立的正确性参考 AR：按核实后的原始模型定义、四次循环和统一 tokenizer 生成，检查各作者框架的目标计算。参考 AR 不作为跨框架性能分母；速度加速比使用各自合格原生 AR。

验证顺序：

1. 用相同输入前缀比较参考 AR 与各框架原生 AR 的形状、位置编码、KV 行为和 logits，确认目标语义一致；未暴露 logits 等指标时记录核验缺口。
2. 检查 greedy token 序列，包括长度、EOS 位置和首个不一致位置；不使用只比较公共前缀的 match rate 作为通过条件。
3. 检查每个投机方法与其原生 AR 的完整输出序列，同时与参考 AR 核对；缺少原生 AR 时明确该限制。
4. 对随机前缀、拒绝与回滚、连续请求重置、短输出和长度边界重复验证。

浮点容差在正式测试前固定，报告绝对/相对误差和 top-1 margin；不能看到 mismatch 后随意放宽阈值。数值扰动导致 token 不同也必须记录，不能直接宣称无损。

分组标签建议为 `exact_reference`、`exact_own_ar_only`、`approximate`、`failed`。只有通过参考与自身 AR 两级检查的结果进入严格正确性组；有限样本通过是经验证据，不是数学证明。

LoopCache 的 KV 调度、WFD 可选 KV 共享，以及任何上下文外推分别审查。先判断是否保持原目标语义，再决定分组，不能仅凭方法名推断有损或无损。近似配置放入质量—速度结果，禁止合并为无损排名。

### 4.3 必须保持一致的输入与执行条件

| 类别 | 固定项 |
| --- | --- |
| 目标 | 权重与 tokenizer 哈希、循环数、退出规则、RoPE、上下文上限 |
| 输入 | 样本 ID、规范化文本、模板、token IDs、BOS/EOS 插入、截断方式 |
| 生成 | greedy、输出预算、停止规则、词表约束、logits processor |
| 资源 | 同一张 GPU、单进程独占可用资源、batch=1、相同 CPU 线程与亲和性策略 |
| 数值 | 同一运行 dtype；量化首期关闭；实际 attention dispatch 必须记录 |
| 优化 | eager 和 graph 分组；不能把 graph 方法与 eager AR 配成不加说明的同级加速比 |

同一张卡上成对运行 AR 与方法；跨卡结果保留卡身份，分别汇总。多卡可运行独立实验，但不会因此增加某次测量可用的 GPU 数。出现共享占用或明显系统干扰的轮次标记为受干扰，保留原记录并单独重跑。

## 5. 工作负载与参数选择

### 5.1 数据集选择约束与核验

用户已确定统一测试集为 **GSM8K 和 MATH-500，仅取少量固定样本，不进行全量测试**。这两个数据集是本 benchmark 的共同输入；根据四篇论文已披露的实验设置，不能称为原四篇论文都使用过的数据集。

| 论文 | 披露的相关数据集或评测套件 | 依据 |
| --- | --- | --- |
| LoopSpec | GSM8K、MATH-500、BBH、HumanEval+、MBPP+、AIME 2024/2025 | 论文 §6、附录 D |
| WFD | Spec-Bench；准确率评测使用 GSM8K、MATH-500 | 论文 §4、附录 C |
| CopyLoop | GSM8K、MATH-500、HumanEval+、MBPP+、AIME 2024/2025、BeyondAIME | 论文 §3、附录 B |
| LoopCache | LongBench v1/v2、RULER、LongReason | 论文 §5.1 |

一手来源：

- LoopSpec：https://arxiv.org/abs/2609.17184
- WFD：https://arxiv.org/abs/2609.23033
- CopyLoop：https://arxiv.org/abs/2610.38822
- LoopCache：https://arxiv.org/abs/2611.24301

GSM8K 和 MATH-500 是前三篇共同使用的具体数据集，但未在 LoopCache 披露的实验设置中出现。Spec-Bench、LongBench 等套件中可能包含相关任务或数据来源，也不能未经版本、子集和样本核实就认定为同一数据集。

**固定子集规则：每个数据集取 5 条，共 10 条 test 样本。** 在固定数据 revision 和 test split 后，按原始发布顺序选取索引 `0–4`，不打乱、不按方法速度或接受率挑题，也不因某方法失败而换题。保存原始 ID（若提供）、行索引、题目哈希和最终 token IDs 的 manifest；所有方法、AR 基线及重复测量使用同一份子集。当前只确定选取规则，尚未下载数据或生成样本 manifest。

### 5.2 样本预算与诊断

以下为小规模首期预算，不是已下载数据或已执行实验。固定几条样本用于检查正确性与初步性能，不代表全数据集任务能力或整体排名。

| 阶段 | 工作负载 | 目的 |
| --- | --- | --- |
| 最小正确性 | 复用这 10 条 test 输入，加少量确定性构造的回滚、EOS、长度与状态重置边界样本 | 在测速前排除目标与状态错误；构造样本不计入任务结果 |
| 参数选择 | 首期使用预先固定的作者推荐配置，不做 dev 扫描 | 不根据这 10 条 test 的结果选择参数 |
| 核心性能 | GSM8K test 索引 `0–4`、MATH-500 test 索引 `0–4`，各 5 条；每条建议重复测量 5 次 | 所有方法使用相同的 10 条题目；重复运行不增加独立样本数 |
| 长度诊断 | 首期不执行独立长度网格 | 保持小规模运行；需要时另行扩展 |
| 任务质量 | 仅记录这 10 条的逐题输出与答案核对 | 不外推全量准确率，不另行加入其他测试集 |

文本长度由统一 tokenizer 计算，保留原始样本到 token IDs 的映射和截断原因。OOM 或其他失败作为结果记录，不自动缩短某个方法的输入或替换样本。如果固定索引的数据缺失或无法解析，记录问题并核实数据版本，不静默改用其他题目。

真实性能采用原始文本的统一模板；合成重复上下文单独报告，防止仅选重复文本偏向 CopyLoop。基准不使用包含隐藏答案的 prompt，不从 test 的速度或接受率反向选择配置。

候选配置：WFD draft depth 1/2；LoopSpec 单提议与双提议分开；CopyLoop 筛选深度和复制上限显式记录；LoopCache method 1/2/3 分开，关闭 `auto`。所有组合均须满足上游参数约束，不能将候选列表当作已验证可执行配置。

首期不进行参数搜索，上述候选仅表示可显式记录的配置维度，不自动执行全部组合。每个报告配置在运行前固定并应用于全部 10 条题目；多个配置单列报告，不根据 test 结果挑选赢家。模型身份不一致时不能直接继承作者 preset。

## 6. 计时与 token 口径

### 6.1 事件边界

区分下列时间，不直接拼接作者提供的 `tokens/s`：

- `load_seconds`：进程内模型加载与设备就绪。
- `warmup_seconds`：编译、内核预热和可复用图捕获。
- `prefill_seconds`：从设备输入就绪，到完整 prompt 的目标计算完成且首个输出 token 已选定。
- `request_setup_seconds`：请求专属的 cache 或 graph 准备，按实际发生阶段记录，不因名称为 setup 就从端到端时间中删除。
- `decode_seconds`：prefill 后，生成其余输出 token 的完整循环；包含候选复制或查找、草稿、验证、回滚、CPU 调度和必要传输。
- `engine_request_seconds`：设备输入就绪到全部结果 token 在主机可读，包含本请求 prefill、专属 setup、decode 与末尾传输；排除模型加载和可复用预热。
- `client_request_seconds`：若采用服务入口，从本机客户端提交已准备请求到收到最终响应，包含序列化、服务排队和传输。与进程内 engine 时间分栏。

上述字段由事件时间戳定义，不能假定作者字段恰好匹配，也不能强制将存在重叠的阶段相加。无法获得可靠边界时该字段为 `null`，保留原始字段并写明原因。

标准 wall-clock 测量在开始前与结束后同步参与计算的 CUDA 设备，用单调时钟计时；不在每个 token 插入同步。CUDA Events 只作为 GPU 时间诊断，不能代替包含主机调度的 wall-clock 主指标。

warmup 至少覆盖实际测量的形状与路径，建议 3 次。首次请求与冷启动另报。请求专属 graph capture 不属于一次性 warmup；若图可复用，记录复用范围和摊销请求数。

### 6.2 首 token、EOS 和计数

令 `N` 为实际提交的输出 token 数，包含已生成的终止 EOS，排除 prompt、padding、被拒绝候选和最终丢弃的过量候选。各实现都按此协议统一；无法控制时不进入同一结果组。

若首 token 由 prefill 产生，定义 `N_decode=max(N-1, 0)`，稳态吞吐为 `N_decode/decode_seconds`。`N_decode=0` 时该吞吐为缺失值，不报无穷大或人为置零。LoopCache 当前代码正是将首 token 排除在 decode token 计数之外。

若某实现实际将首 token 放在 decode 阶段，须调整事件边界以遵循相同定义；不能可靠拆分时，只报告一致边界的完整请求时间。

两种输出协议分开：

1. **固定预算诊断**：建议强制 256 个输出 token，统一忽略 EOS 和 stop，适合吞吐与实现诊断。该设置会改变自然生成行为，不作为真实任务完成时间。
2. **自然停止**：统一 EOS、任务停止规则和最大预算，报告真实提交 token 数、停止原因与完整请求延迟。greedy 严格组应产生相同长度和序列。

若在客户端统一裁剪停止词，实际多算的 token 和时间仍计入成本，并单列 `computed_extra_tokens`，不能仅裁剪分子后把各后端称为同样的执行负载。

### 6.3 指标与统计

- 主指标：完整请求延迟、decode tokens/s、相同 runtime 下的 AR 成对加速比、正确性分组、峰值显存。
- 辅助指标：prefill、请求 setup、首 token 可观测延迟、候选接受率、拒绝/回滚次数、循环调用数、实际循环 token 工作量。
- 峰值显存同时记录框架 allocated/reserved 与可获得的进程设备占用；按生命周期峰值与 decode 峰值分开，避免把模型、cache、graph 或预分配内存排除。静态显存池也计入资源成本。
- 候选接受率优先按唯一候选中最终提交的草稿 token 计数，另保留作者定义；无法统一时填缺失，不能把临时通过检查等同于最终接受。循环调用数与调用中处理的 token 数分别计量，避免合批掩盖工作量。
- 计数 tracing 和 profiler 使用独立诊断运行；主计时路径仅保留低开销必要字段，不混用带详细 instrumentation 的时间。

建议每个 test 样本测量 5 次，各轮保持相同样本与配置，在 AR/方法间交替或随机排序并记录顺序。不得挑选最快一次。先取每样本耗时中位数，再按样本汇总：吞吐使用总 token / 总耗时，加速比报告配对延迟比的几何均值，并提供任务类别与输入长度分组。

95% 置信区间按原始样本 ID 做配对 bootstrap，建议 1000 次；同一样本的多次测量不是独立数据点。长任务的 p95/p99 若样本数不足只作为描述，不宣称稳定尾延迟。

## 7. 拟实现的系统结构

### 7.1 使用各论文自己的推理框架

按用户最新决定，LoopSpec、WFD、CopyLoop、LoopCache 均使用各自固定版本的作者实现。不从其中选择统一引擎底座，不提取模型执行层，不将四种算法移植到公共 attention、KV 或调度框架。

统一的是实验协议与外层评测：模型身份、输入、生成条件、资源分配、计时定义和结果格式。各仓库的模型运算、attention、KV、候选生成、分支管理、回滚、CUDA Graph 和调度保留在原框架内。

### 7.2 适配范围

| 层次 | 本项目工作 | 对作者实现的处理 |
| --- | --- | --- |
| 环境与启动 | 为每方法选择兼容环境和入口，记录版本与参数 | 按原框架要求启动，不合并四套依赖 |
| 数据输入 | 统一样本、模板、token IDs、长度和停止规则 | 优先原生 token 输入；文本入口须检查实际 token 一致性 |
| 生成与状态 | 映射原生 AR 和投机模式，检查请求状态重置 | 不重写其模型执行、候选调度和 KV 管理 |
| 测量 | 核实原始时间边界，必要时添加最小观测 hook | 保留实际执行开销，不替换核心路径以统一计时 |
| 结果 | 保存原始日志，转换为公共 schema，做正确性与统计分析 | 保留原始字段和无法对齐的差异，不伪造缺失指标 |

优先通过配置与外部包装接入。必须修改上游时，在主仓库记录 patch、父 commit、修改原因和验证结果，明确区分观测改动、兼容性修复与改变执行行为的改动。不得为了获得统一后端而移植算法或替换整个执行层；较大兼容改造另行审核。

### 7.3 原生 AR 与可比较性

LoopSpec 使用原服务框架内关闭投机的 AR；WFD 使用原模型 block 对应的 AR；CopyLoop 使用其原生 `ar` 模式。LoopCache 的同框架 AR 可用性还需核查。

若某方法没有合格原生 AR，优先记录绝对性能并将配对加速比置为缺失；如需添加同框架 AR 路径，单独说明并通过正确性验证，不以另一仓库的 AR 冒充同框架基线。独立参考 AR 只用于正确性检查。

各方法仍保留不同 kernel 和调度实现，因此主结论是系统性能比较。报告每个框架 AR 的绝对性能、方法吞吐和加速比，防止只按加速比排名而掩盖分母差异。

### 7.4 拟建目录与生命周期

```text
LoopSpec_bench/
  docs/                  # 方案、协议与已知差异
  third_party/           # 固定 commit 的作者源码
  configs/               # 审核通过后编写可移植实验配置
  bench/                 # 外层编排、计时和汇总
    adapters/            # 每个作者框架的启动与结果适配
    reference/           # 独立正确性参考 AR
  patches/               # 必要的观测或兼容改动及说明
  tests/                 # 后续验证协议和关键正确性
  data/                  # 本地数据与 token manifest，默认忽略
  results/               # 原始运行数据，默认忽略
  reports/               # 脱敏且可复核的公开报告
  .venvs/ 或 .conda/     # 本地隔离环境，已忽略
```

`configs/`、`bench/`、`patches/`、`tests/`、`data/`、`results/`、`reports/` 均为规划，当前不创建。公开配置用模型别名和相对路径，本地配置解析实际模型与环境路径。

外层适配器按以下逻辑阶段组织，不要求作者框架重写成同一套内部 API：

1. `probe`：检查原框架支持情况、环境和不可用原因。
2. `load`：通过原生入口加载，报告实际模型、dtype、设备和后端。
3. `prepare`：传入统一输入与生成参数，检查上个请求状态已清理。
4. `warmup`：按原生路径执行并记录预热及图准备。
5. `generate`：调用作者框架，采集 token、时间边界和停止原因。
6. `close`：结束独立 worker 或服务并释放资源；超时由外部编排器处理。

不同依赖环境用独立 worker 隔离，服务式框架可驻留运行。进程内引擎时间与客户端请求时间分栏记录；无法获得同一测量层级时，不将数值混入同一排名。原生框架缺少某个优化模式时记录能力差异，不为凑齐实验格子重写执行引擎。

## 8. 结果与可复现记录

拟将记录拆成三层，并给每条记录关联 `run_id`：

| 层级 | 必需内容 |
| --- | --- |
| Run manifest | schema version、主仓库与全部 submodule commit、补丁哈希、model/tokenizer manifest、runtime、设备指纹、完整有效配置、数据 revision 与抽样 ID、计时协议版本 |
| Request record | sample ID、repeat ID、输入/输出长度、token IDs 或内容哈希及本地原文索引、正确性状态、原始时间戳和规范化耗时、停止原因、峰值显存、可选内部计数 |
| Summary | 全部请求状态计数、覆盖率、配对样本集合、汇总公式、置信区间、分组与限制 |

数值字段缺失用 `null`，并附原因，不用 0 填补。失败状态区分 `unsupported`、`oom`、`timeout`、`numerical_error`、`correctness_failed`、`interference`、`ok`。

失败记录不进入速度均值，但必须进入覆盖率；方法间排名限定同一合格样本集合，同时显示原始成功数与缺失原因，避免仅在容易样本上跑通的方法占优。阶段级失败保留失败前的日志，不能将一次成功补跑覆盖原记录。

原始记录本地保留，公开报告附足以复核的配置、数据 ID 和汇总输入。代理、token、凭据、绝对本地路径、机器地址与服务器清单不得写入提交内容；公开硬件描述是否披露由用户决定，不自动上传本地 manifest。

## 9. 审核后的阶段与验收条件

| 阶段 | 工作 | 进入下一阶段的条件 |
| --- | --- | --- |
| P0：原框架兼容性 | 核查各框架环境、模型身份、设备内核和原生入口 | 确定共同 dtype、目标定义及各方法可用状态；记录必要补丁 |
| P1：参考与原生 AR | 接入独立正确性参考和各框架可用 AR，核实计时边界 | 完整序列、请求状态和输入一致性检查通过；基线缺失明确标注 |
| P2：投机入口 | 接入四个作者框架的原生投机路径，映射参数、输出与原始计时 | 输出正确性、优化配置和计时口径可审计；不改写核心算法 |
| P3：固定小子集 | 固定两个数据集各 5 条、预设参数和停止规则；不做 test 调参 | 生成不可变 manifest，所有方法读相同 token IDs |
| P4：性能与报告 | 执行固定方案、重复测量、汇总覆盖率与区间 | 同条件成对结果、失败明细、复现说明和公开报告可核对 |

每阶段先完成一个最小可审核结果；正确性失败先修复，不继续收集正式速度排名。保留作者框架的优化路径，同框架 AR 与方法的优化差异必须披露。超出文档范围的模型扩展、核心内核替换或较大兼容改造另行审核。

## 10. 本次审核需要确定的事项

建议批准以下首期范围；用户可逐项修改：

1. 以 Ouro-1.4B、固定四次循环、单 GPU、batch=1、greedy 为首期；先完成 P0，再决定实际接入顺序。
2. 已按用户要求使用四篇论文自己的推理框架；统一外层输入、实验协议、计时和结果格式，不建设或移植到统一推理引擎。各自原生 AR 用于同框架加速比。
3. 先验证共同精度与目标语义；不兼容实现如实列出，较大内核移植另行审核。
4. 已确定使用 GSM8K、MATH-500 的固定小子集，默认每个 test split 按发布顺序取前 5 条，共 10 条；每条建议重复测量 5 次。首期不做全量测试、dev 参数扫描或长度网格，仅报告这些样本的表现。
5. 严格正确性组与近似配置分开；sampling、静态多请求 batch、多模型与长上下文外推后续再评审。
6. 本地环境信息继续保留本地；公开代码只包含可移植配置和脱敏报告。

**在收到用户对方案的明确审核结论前，工作停留在文档修订阶段。**
