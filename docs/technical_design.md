# LoopSpec Benchmark 技术方案

状态：**待用户审核，禁止据此开始构建 benchmark**。版本：v0.1；日期：2026-11-25。

本文定义拟实现的实验协议、系统边界与验收标准。目录、接口、配置和实验数量均为设计草案，不表示已经实现或执行。当前仅有论文调研和固定版本的第三方源码。

## 1. 目标与本阶段边界

目标是在相同目标模型和输入上，衡量 Looped Transformer 投机解码方法的正确性、实际推理速度、显存开销与适用条件。

本阶段交付技术文档，允许只读检查代码、模型配置、依赖元数据和设备信息。用户审核通过前，不编写 benchmark 程序、适配器、可执行实验配置或测试代码，不安装依赖、不下载数据或模型、不运行推理实验。批准文档只授权批准范围内的后续实现；未明确批准的扩展留待后续确认。

首期建议：**Ouro-1.4B、固定四次循环、单 GPU、batch=1、greedy**，先接入 WFD 与对应 AR，再逐步接入 LoopSpec、CopyLoop、LoopCache。该顺序取决于兼容性检查结果，不表示 WFD 已经能够在当前设备运行。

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

默认使用已有 `vllm-env`，先检查是否满足某个方法的依赖和设备要求。未经确认，不为适配单个仓库直接升级或降级共享环境。

需要隔离时，仅在项目根目录的 `.venvs/<实现名>/` 或 `.conda/envs/<实现名>/` 创建环境，由现有 `.gitignore` 排除。准确记录 Python、Torch、CUDA runtime、驱动、Transformers、attention 库与编译选项；不同环境对应不同 `runtime_id`。

上游依赖并不统一：LoopSpec / CopyLoop 使用 Transformers 5.8.1，而 LoopCache 固定 4.55.0。首期采用进程隔离的原始实现适配，不承诺将所有方法装进一个 Python 环境。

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

每个方法标注 `native`、`adapted` 或 `unavailable`。移植版本保留补丁及父 commit；若必须替换内核才可运行，结果标为兼容移植版本。无法运行时记录原因，不静默换模型、精度或硬件，不因此删除该方法。

## 4. 公平比较协议

### 4.1 两种结果分别回答不同问题

**原始实现比较是首期主线。** 在同一模型身份、输入 token、精度、设备资源和停止规则下，比较各作者实现的绝对延迟、吞吐与显存；结果归因于完整系统，包含后端差异。

**同实现 AR 加速比用于成对比较。** 每个方法与同一 runtime、同一模型运算路径、同一优化等级的 AR 对照，尽量只改变投机机制。需报告所有 AR 的绝对性能，防止较慢 AR 放大加速比。无法构造合格对照时记为缺失，不借用另一环境的 AR 冒充。

将算法移植到统一执行引擎属于独立扩展，首期不做。文档不会把不同 attention kernel 的原始实现比较称为纯算法比较。

### 4.2 正确性参考与性能基线分离

建立一个固定语义的参考 AR：按核实后的原始模型定义、四次循环和统一 tokenizer 生成，用于检查各实现的目标计算；它不自动成为所有方法的性能分母。

验证顺序：

1. 用相同输入前缀比较各后端 AR 的形状、位置编码、KV 行为和 logits，确认目标语义一致。
2. 检查 greedy token 序列，包括长度、EOS 位置和首个不一致位置；不使用只比较公共前缀的 match rate 作为通过条件。
3. 检查每个投机方法与其对应 AR 的完整输出序列。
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

以下数量为建议审核值，不是已下载数据或已执行实验。

| 阶段 | 工作负载 | 目的 |
| --- | --- | --- |
| 最小正确性 | 30 条固定短 prompt，加确定性构造的回滚、EOS、长度与状态重置边界样本 | 在测速前排除目标与状态错误 |
| 参数选择 | 24 条固定 dev prompt，与 test 按原始来源 ID 隔离 | 用固定预算选深度和复制长度 |
| 核心性能 | Spec-Bench 固定版本，建议按实际任务类别分层抽取 120 条 test prompt | 比较真实输入上的系统表现 |
| 长度诊断 | 输入长度 128、512、2048、4096 token，输出预算 128、256；每格建议 10 条固定 prompt | 暴露上下文、KV 和图形状开销 |
| 扩展质量 | GSM8K、MATH-500、HumanEval 等，按各数据许可和固定评测版本选择 | 仅在近似方法或后续质量评估需要时启用 |

长度网格按显存与上下文限制逐格运行，OOM 作为结果记录，不自动缩短个别方法输入。文本长度由统一 tokenizer 计算，保留原始样本到 token IDs 的映射和截断原因。样本不足时按确定性规则调整并记录，不重复同一来源填满数量。

真实性能采用原始文本的统一模板；合成重复上下文单独报告，防止仅选重复文本偏向 CopyLoop。基准不使用包含隐藏答案的 prompt，不从 test 的速度或接受率反向选择配置。

候选配置：WFD draft depth 1/2；LoopSpec 单提议与双提议分开；CopyLoop 筛选深度和复制上限显式记录；LoopCache method 1/2/3 分开，关闭 `auto`。所有组合均须满足上游参数约束，不能将候选列表当作已验证可执行配置。

每方法最多评估 8 个 dev 配置；主结果选择一个配置，所有 test 样本固定使用。超过预算的扩展扫描单列并公开成本。作者推荐配置作为独立列保留；模型身份不一致时不能直接继承作者 preset。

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

首期采用“独立运行进程 + 统一结果协议”，保留作者推理实现，适配层负责输入、选项、计时边界和结果映射。

```text
LoopSpec_bench/
  docs/                  # 方案、协议与已知差异
  third_party/           # 固定 commit 的作者源码
  configs/               # 审核通过后编写可移植实验配置
  bench/                 # 审核通过后实现编排、适配与汇总
    adapters/            # reference AR、WFD、LoopSpec、CopyLoop、LoopCache
  tests/                 # 后续验证协议和关键正确性
  data/                  # 本地数据与 token manifest，默认忽略
  results/               # 原始运行数据，默认忽略
  reports/               # 脱敏且可复核的公开报告
  .venvs/ 或 .conda/     # 本地隔离环境，已忽略
```

`configs/`、`bench/`、`tests/`、`data/`、`results/`、`reports/` 均为规划，当前不创建。公开配置用模型别名和相对路径，本地配置解析实际模型与环境路径。

适配器职责按以下逻辑阶段约定，不要求每个上游具有相同函数名：

1. `probe`：返回支持矩阵、环境版本与不可用原因。
2. `load`：按固定模型身份加载，报告实际参数、dtype、设备与后端。
3. `prepare`：接收统一 token IDs 和参数，清理上个请求状态。
4. `warmup`：执行已声明的预热和可复用图准备。
5. `generate`：执行请求，返回提交 token、事件时间与停止原因。
6. `close`：终止 worker 并释放资源；超时由外部编排器处理。

支持 token IDs 的入口优先；仅接收文本的入口须验证最终 token IDs 完全相同，否则先补适配再测速。不同依赖环境通过 worker 子进程隔离，服务式上游可独立驻留；不得把服务端内部计时与另一方法的客户端计时混为同一指标。

LoopCache 的合格 AR 性能路径尚待审查。若现有公开实现没有可用同路径 AR，先提供绝对性能并标记缺少配对加速比；新建 AR 路径必须单独通过正确性检查。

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
| P0：兼容性清单 | 核实环境与模型身份、检查设备内核、最小 forward | 每个方法有明确可运行状态或阻碍；确定共同 dtype 与目标定义 |
| P1：参考与 WFD | 建参考 AR、WFD AR 与投机路径，定义 token 和时间边界 | 固定 prompt 与边界样本通过完整序列检查；原始计时可审计 |
| P2：其余实现 | 逐一接入 LoopSpec、CopyLoop、LoopCache，记录补丁 | 每个接入方法完成目标检查与自身 AR 检查，明确语义分组 |
| P3：数据与调参 | 固定数据、dev/test、参数预算、停止规则 | 生成不可变 manifest，所有方法读相同 token IDs |
| P4：性能与报告 | 执行固定方案、重复测量、汇总覆盖率与区间 | 同条件成对结果、失败明细、复现说明和公开报告可核对 |

每阶段先完成一个最小可审核结果；正确性失败先修复，不继续收集正式速度排名。若原始实现因设备不支持需要较大移植，报告具体差异和预计工作，先由用户决定是否扩大范围。

## 10. 本次审核需要确定的事项

建议批准以下首期范围；用户可逐项修改：

1. 以 Ouro-1.4B、固定四次循环、单 GPU、batch=1、greedy 为首期；先完成 P0，再决定实际接入顺序。
2. 主线比较作者实现的系统性能，同时给出各自合格 AR 的成对加速比；首期不重写统一推理引擎。
3. 先验证共同精度与目标语义；不兼容实现如实列出，较大内核移植另行审核。
4. 以 30 条正确性样本、24 条 dev、120 条分层 test、5 次性能重复作为初始预算，附独立长度诊断。
5. 严格正确性组与近似配置分开；sampling、静态多请求 batch、多模型与长上下文外推后续再评审。
6. 本地环境信息继续保留本地；公开代码只包含可移植配置和脱敏报告。

**在收到用户对方案的明确审核结论前，工作停留在文档修订阶段。**
