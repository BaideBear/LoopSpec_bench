# 基于 LoopSpec / SGLang 的统一组批执行设计

状态：共享调度已在 Ouro 和 Huginn 上组批执行 AR、greedy WaveFront、LoopSpec、CopyLoop、LoopCache Method 1 和 LoopFill。原有索引式 Triton 参考执行器保留；LoopSpec/SGLang `ModelRunner` eager 执行器在 Ouro 上通过 A800 异长 `B=4` 检查，在 Huginn 上完成异长 `B=2/4` 实跑。Huginn `B=4` BF16 存在严格序列差异，不纳入加速比。CUDA Graph、分块 prefill、LoopCache Methods 2/3 和正式性能矩阵尚未完成。原生实现及历史数据不改动。

新增 [PackLoop 复刻规格](packloop_reproduction.md) 和 [六种算法的 A800 统一矩阵](shared_a800_matrix.md)。正式固定批以新矩阵的 `B=1/2/4/8/16/32/64` 和共享 AR 为准；E0/E1 的小规模诊断档位不变。

## 项目结构

| 位置 | 职责与边界 |
| --- | --- |
| `third_party/` | 固定的作者实现。作为原生性能和调度轨迹的对照，不写入统一框架的补丁。 |
| `bench/worker.py`、`bench/run.py`、`configs/native_matrix.json` | 保留原生 A800 复验入口和实验协议；不靠替换这里的实现来产生“历史复测”。 |
| `bench/recurrent/runtime.py` | 共享请求、组批、推进与资源释放协议。仅依赖策略和执行器接口，不 import 任一算法或 GPU 库。 |
| `bench/recurrent/{policies,wavefront,loopspec,copyloop,loopcache,suffix}.py` | 各方法的提议、验证、保留、回滚和检索；策略不直接操作 CUDA 或物理 KV 槽。AR 和 LoopFill 暂共用 `policies.py`。 |
| `bench/recurrent/{ouro,sglang_attention}.py` | checkpoint 的实际前向、物理 KV 槽和 attention；同一读出和执行路径供所有算法及共享 AR 使用。新增 Huginn、图重放时在这一层扩展，不改策略含义。 |
| `bench/recurrent/{sglang_compat,sglang_ouro}.py` | 在同一个 LoopSpec/SGLang `ModelRunner` 上用 packed `EXTEND` 做异长 prefill、用 `DECODE` 推进跨请求候选批；模型由 LoopSpec 注册，权重、融合投影、Triton attention 和物理 KV 池由 SGLang 管理。显式启用 `--executor sglang_model_runner`。 |
| `bench/recurrent/sglang_huginn.py` | 利用同一个 KV 分配器，隔离 prelude、各循环深度、各 coda 读出深度；绑定已核验的 Huginn checkpoint 和位置初始化库。提供仅诊断用的目标 logits 记录。 |
| `bench/recurrent/benchmark.py` | 新框架固定批计时入口。读取历史参考记录中的输入和独立 AR token，同卡配对测共享 AR 和各策略，对不一致样本保留诊断但不报严格加速比。 |
| `tests/test_recurrent_*.py` | 上游轨迹对照、独立数值对照和真实 checkpoint 冒烟；不把这些测试的耗时当成性能结果。 |
| `results/`、`docs/benchmarks/` | 原始结果按协议、运行标识单独放在 Git 忽略的 `results/`；只有可审计摘要进入 `docs/benchmarks/` 的新目录。旧报告和数据文件不覆盖。 |

运行依赖方向为「实验入口 → 共享调度和组装 → 策略接口／模型执行器」。原生运行与共享运行不得合并结果：前者回答同原生设置是否复现，后者回答同一底座下策略差多少。A800 的统一框架工作副本固定在 `~/gs/LoopSpec_bench`；已有仓库、模型和环境只作为来源使用。

## 1. 基座选择和源码边界

**选择仓库固定的 LoopSpec 作为模型执行基座、第一条移植策略和性能回归基线。** 从 [锁定的环境](../configs/environments/loopspec.txt) 起步。保留其 `P/R/C` 模型接口（prelude、一次共享循环、coda/读出）、SGLang 的模型权重加载和 Triton attention、`ForwardBatch`、持久化状态行与按角色捕获的图。CopyLoop 与它共享这套接口和依赖，适合借用链式映射，不需要把 CopyLoop 的调度规则变成公共规则。

原版 LoopSpec 的内部图宽是**候选 lane 数**，不是外部请求数。统一 worker 的 `max_active_requests`、`max_live_states`、`max_forward_rows`、KV 容量是四个独立约束。适配层先把不同外部请求的当前 lane 放进同一个 `ForwardBatch`：每行有独立的绝对位置、可见 KV 路径和写入槽，允许同轮的父节点先写后读，不允许兄弟或外部请求串读。图分配和物理资源由长驻 worker 持有，不能继续用原版每次请求重置所有池的入口。

接入顺序：首先用同一个 `ModelRunner` 跑异长 `B=2/4` 的 AR 和 LoopSpec、做原生 `B=1` 对照，再扩到其余策略；其次复用原版 LoopSpec 的按角色图与 pinned metadata 思路，改为 worker 级状态槽和不重置的 KV 池。验收记录实际 CUDA replay、到达批数、跨请求执行次数、fallback 比例和填充率。异长 prompt 的分块 prefill 单独接原生 EXTEND 并核对现有请求的 KV 不被破坏；Radix prefix cache、overlap 和其他 SGLang 特性在有针对性验证前不列为已支持。

| 实现与固定版本 | 读到的代码行为 | 移植边界 |
| --- | --- | --- |
| [LoopSpec 41aa710](https://github.com/kaist-flexml-lab/loopspec/tree/41aa710ed7c9ce908cffa03597be5d1df19d7b56/sglang_recurrent)，[论文 §4、附录 B/H](https://arxiv.org/html/2609.17184) | `server/loopspec_scheduler.py::_run_scheduler_loop` 用 SGLang IPC，但自己串行处理请求，收到批输入也拆成逐请求。`loopspec/pipeline.py::continue_pipelined` 按 stride 调 `executor.forward`，根据 `accepted_stage` 保留后代；`executor.py` 将状态行、循环深度和读出端点分开。`request.py::prefill` 重置共享池、按深度准备 prompt KV，图分配从 prefill 之后开始；`branching/manager.py` 有单请求的 fork 行预留和归还。`cuda_graph.py` 在图内处理元数据、状态搬运、KV 映射与执行。 | 把 pipeline 的一次迭代提取为可暂停的状态转换；保留单/双提议、门控及最终验证语义。共享池、staging 和图 runner 归 GPU worker 所有；废除每请求重置和独占 fork 行。不能只改 `--max-running-requests`，也不直接依赖标准 SGLang scheduler 的单 token 计划来表达循环树。 |
| [WFD 4345209](https://github.com/summerbro-hhj/wavefront-decoding/tree/434520932897fcc1e26898891c7e2feaa6ab099f/src/decoding)，[论文 §3、附录 A/B](https://arxiv.org/html/2609.23033) | `scheduler.py` / `scheduler_batch.py` 按波前推进不同位置和深度；`scheduler_batch.py` 支持 `emus=None` 的真实 `gold == draft` 比较及回滚。当前本仓库的 [WFD Graph 适配](../bench/wfd_cuda_graph.py) 要求单个波前里的循环槽不同；[worker](../bench/worker.py) 对原生 batch 喂的是同一 prompt 的副本。 | 移植真实波前状态与回滚，不复用其矩形 batch 输入或单请求图形状假设。默认逐循环独立 KV；共享 KV/提前退出及强制接受不混进主结果。 |
| [CopyLoop 75f802e](https://github.com/dualverse-ai/copyloop/tree/75f802ee80cdc4e94bee31538e25870233d56b98/src/copyloop/_backends/ouro14/sglang_recurrent/loopspec)，[论文 §2–3](https://arxiv.org/pdf/2610.38822) | `lookup_chain.py` 取当前上下文中长度 1–4 的最长匹配、同长度选最近出现位置，并复制单一后缀；`chain_pipeline.py` 让链中节点同时起步，flatten 将多条链打入一个执行批，超上限可串行或按配置截短。`graph_ops.py::update_chain_mapping` 用已分配的槽号构造「旧前缀映射 + 本批连续链段」，不是复制 KV 内容；不是任意树索引。 | 保留原检索、截短选择、按首次不匹配提交目标 token 的规则；`k=6` 为仓库对照配置。移植链映射快路径并以通用树路径做差分对照。现有单请求宽度控制与新的全局容量控制分开记录。 |
| [LoopCache b61003f](https://github.com/zZzZ9zZ9/LoopCache/tree/b61003fcae086f15be302a7f35a2fb95b39d3023/loopcache/batching)，[论文 §4–5](https://arxiv.org/html/2611.24301) | `dynamic.py` 是动态草稿路径；`decoder.py::CyclicDecoder.tick` 按 phase 推进两类状态，路由由 `routing.py::RoutedKV` 等实现。Method 1 动态更新；Method 2 加入循环前缀 KV 和独立验证分支；Method 3 再加选择性浅层 KV。当前 [native 矩阵](../configs/native_matrix.json) 只测 Method 1。 | 先接 1，但验收要求 2/3 也能组批。对 2/3 保留循环 phase、草稿/精确轨迹及可合并条件；执行器接受按物理层变化的 `prefix_route`，验证只能用正确循环深度的 KV。单独测长上下文前缀共享的带宽收益，不把短上下文结果外推。 |
| [LoopFill v1 §3–5、附录 A](https://arxiv.org/html/2611.19649v1) | 论文自建 PyTorch 连续组批引擎；本文按发表算法复刻，不依赖作者源码。公共点是跨深度共享循环块，不是 LoopSpec 的两提议状态机。 | 新写双来源树、后缀索引、重打分、同轮多次提交。详见 [复刻规范](loopfill_reproduction.md)。 |

四个上游子模块用 gitlink 固定，工作区已按固定版本初始化。实现前确认各文件可复用的授权；不把临时适配直接写进基线子模块。仓库的 [DenseLoopModel](../bench/deep_draft.py) 逐分支 `torch.cat` 完整前缀，用作串行数值参考，不进入性能路径。

## 2. 调度与执行契约

```text
RequestQueue -> Admission + Prefill -> Ready request cycles
                                     -> pack P / shared R / C
                                     -> batch readout -> demultiplex by request
                                     -> policy advances / commits / prunes
```

- 策略只执行宿主侧状态转换：`plan_cycle(state) -> work`，`apply_results(state, results) -> delta`。`delta` 显式列出新节点、保留和释放、提交 token、终止原因。不允许策略在内部同步 GPU 或直接执行一次单请求 `generate`。运行时按照每个策略自身的决策边界推进；例如 LoopSpec 的 stride 可拆成多次 R 与其他请求合批，但不在中间插入原来没有的读出或剪枝。
- 行描述使用整数 SoA 缓冲区，不在每层构造 Python 对象：`req_id, node_id, generation, position, role, loop_id, state_slot, kv_write_slot, prefix_route, ancestor_range, readout_kind`。`position` 决定 RoPE；`loop_id` 决定循环语义；`kv_write_slot` 和 `state_slot` 决定所有权。允许两个请求、甚至同一条链上两个节点拥有相同 `loop_id`；禁止它们写入相同物理地址。输出用 `(req_id, node_id, generation)` 路由，忽略取消或已回收代际的过期结果。
- 请求内有祖先依赖的同轮行组一起调度。执行每个物理层时，先对计算行批量投影并写入本层的新 K/V，再消费祖先索引做 attention；可见域为自己的提交前缀、同路径本层祖先、自己。已经写完的祖先可直接读取；计划发现缺失祖先要报错或等待，不借同位置的兄弟 KV。由 shared R 的同一权重执行不同逻辑深度；只有实际算子/权重不同才拆组。P、C 只打包新节点或已到读出点的行。
- KV 池和状态池常驻 GPU；按请求和逻辑槽管理提交前缀/草稿的映射与有效水位。提交的是输出 token，但这个 token 自身的 KV 可能尚未算完；只有已完成、可验证的槽才移入对应深度的可信前缀。根提升先改变页/槽归属，不复制整段 KV；测量后若长前缀需要压实，再单测有界增量拷贝。分支释放后，按 CUDA stream 顺序或完成事件回收。首版禁止近似草稿 KV 接管验证槽、跨请求 prefix 共享、旧图输出直接供下一个请求使用。
- 分块 prefill 不等同于普通单循环模型 extend：每个请求每个循环（Huginn 还包括 prelude 和需要 attention 的读出深度）都有独立的前缀有效水位。第一个实现以「一个 chunk 跑完所有必要的循环和 coda，再挂下一块」避免跨块依赖错误；chunk 内用普通因果 extend，完整 prompt 结束才允许提交首 token。做整段 vs 128-token 分块的逐深度 KV / 最终序列对照。初期在调度边界交替发 prefill 与 decode kernel；只有同后端对照证明有益，才做二者的混合 kernel。
- 固定组批允许提前结束的请求离开活跃集合；连续组批再在迭代边界补入新请求。预算分别限制真实 R 行数、活跃 KV 页、prefill token 数，给精确验证留保证进度的容量。`faithful` 模式只延期原本负担得起的请求内计算组，不改变其候选集合；装不下的组合明确标记不支持。按显存或延迟动态改草稿宽度是独立 `adaptive` 模式。循环路由按请求维护，不引入全服务强制 phase 同步；LoopCache 同一请求内保留共同 phase 和可验证状态合并条件，统计物理前缀 KV 的真实读取量。

### 执行快路径与优化顺序

1. **先保住 LoopSpec 的小批路径。** 首轮使用相同模型、精度、kernel、预热和计时边界，将原生 `B=1` P/R/C 作为迭代开销对照。原算法的一个周期只跨一次策略边界，优先复用已捕获的计算与读出；不引入每轮 RPC 或每行 `.item()`。
2. **索引，不复制状态。** 先复用固定版本的 SGLang/Triton indexed KV 能力验证异长行；链用 CopyLoop 的映射思路，一般树用「共享前缀页表 + 短祖先槽数组」。早期可用显式 mask 做正确性对照，不在正式路径逐层构建大块 `[rows, context]` mask 或复制整段 prefix map。若现成 attention 对长上下文重复读共享前缀成为瓶颈，再做 prefix/branch 分段 attention 和按 LSE 合并，先对齐 logits、再测 HBM 读取；不预设它比现成内核快。
3. **用 GPU 一次读出整组决策。** C/head 只处理端点行；greedy 根只需 argmax，LoopFill 浅层读取真正的 top-k 概率（`exp(topk_logit - logsumexp(all_logits))`，不是仅在 k 项内 softmax）。把定长 token/分数缓冲区一次读回，与 CPU 打包及预取检索重叠；自然停止的 streaming 只发已提交 token。CPU 后缀检索优先保证索引/输出已核对，再用增量更新、有界堆和读快照；计时包括检索和同步。
4. **图按执行形状复用，不按树拓扑捕获。** 统计真实宽度后才定桶，键包含 role、宽度和后端实际所需的 KV/工作区约束；位置、深度、活跃 mask、祖先列表均为数据。选宽度要同时看 replay 命中和填充率；正常稳态不捕新图，未命中记为 eager fallback。图捕获和常驻显存单列。先做相同计划的 eager/replay A/B；运行时不能因换图偷偷改变 probe 或候选宽度。

优化用两类可重复的输入定位原因。**执行器 replay** 固定同一串 `BatchPlan`，对比映射/attention、桶宽、adaptor eager vs graph，观察 launch、链映射或祖先索引、KV bytes 与 C/head 成本；校验 replay 不改变目标决策。**在线重放**固定到达轨迹和算法，测空缺、排队、剪枝及 CPU/GPU 重叠。是否保留一个优化，以匹配延迟目标下端到端吞吐或 TPOT 的实际改善为准，不以 graph 命中率或单个 kernel 的加速为准。固定预算主实验之后才评估 adaptive 模式；低并发和饱和并发分别在开发轨迹定预算，发布 TPOT、吞吐与显存的取舍曲线，不强制所有算法使用相同草稿节点数。

建议新增 `bench/recurrent/{scheduler,executor,kv}.py` 与 `bench/recurrent/policies/`，进程内入口先支持 token IDs，然后再接 SGLang IPC。复用 [bench.run](../bench/run.py) 的计划/资产身份和 [bench.report](../bench/report.py) 的数据管理，但为新运行时定义独立版本记录、能力矩阵和实验目录；原生 `unsupported` 不改成已支持。

## 3. 实验矩阵与决策门槛

| 实验 | 固定条件和变量 | 通过后才做什么 |
| --- | --- | --- |
| **E0：后端微基准 / 原生回归** | A800、单卡，Ouro-1.4B、固定精度；先用原生 FP16 匹配现有 Ouro 基线，再以 BF16 做论文口径。检查 `B=1` LoopSpec 原生、同底座移植版，及 attention-only 前缀 128/512/2K/4K、宽度 1/2/4/8/16/32/64、链/分叉、混合循环。记录 CUDA launches、R/C 耗时、HBM 读取、映射拷贝、图内存。 | 先要求输出和策略 trace 对齐；匹配设置下，移植版 steady-state `B=1` 的 TPOT 以不比原生劣化超过 5% 为工程目标，单独报告误差区间。未达标先定位元数据、额外发射、读回或 padding；不借不同后端的速度掩盖。 |
| **E1：正确性与真实组批** | CPU 玩具模型 + 串行 checkpoint 对照；Ouro-1.4B，固定输出 128，再测 EOS/长度；原有 GSM8K/MATH-500/HumanEval 小子集加重复、分叉、随机与混合长度样本。`B=1/2/4/8`，变换到达顺序、批行顺序以及相邻请求长度；覆盖取消、早停、回滚、连续请求复用与池压力。 | 每条输出按请求与 `shared_ar`、独立参考分别核对；不能只比公共前缀。分歧保留首位置、目标/草稿 logits、top-2 margin、路由和有效槽；检查串行仿真，不自动判定为舍入。GPU trace 至少有一次混合不同 `req_id` 的 R forward，并验证进度和零泄漏。 |
| **E2：固定 batch / 算法对照** | 六种算法与 `shared_ar`，按 [A800 统一矩阵](shared_a800_matrix.md) 运行历史样本和独立扩样两套面板。公共运行时同模型同精度同 lane/KV 上限，保留算法专用 KV 路由。 | 先交付每个方法的绝对值和同轮 AR 比；批大小超过预算、输出不一致和缺少参考分别标注。不要为不支持组合插值。 |
| **E3：连续组批 / LoopFill 论文对照** | 同一到达轨迹、输入顺序、token 预算、队列策略和显存上限；SpecBench 480 条，128-token chunked prefill，`B=1/2/4/8/16`。首轮 greedy；论文吞吐表用 temperature 1.0，待各策略的随机语义独立验证后只对受支持子集补齐，不混入 greedy。论文七任务的 decode 另做单请求自然停止组，保留模型、模板、数据版本及任何无法确定的设置。 | 报预填后 decode、含预填/排队的端到端吞吐及 p95 TTFT/TPOT 和带延迟门槛的吞吐。对 LoopFill 同时跑空/固定历史与真实在线历史，看 [检索控制](loopfill_reproduction.md#实验与验收)。L20X 论文数值只在对应硬件/协议可用时做绝对复验；A800 验收机制和趋势。 |
| **E4：LoopCache 长上下文与容量** | 限定模型原生上下文与单卡可用显存；4K/8K/16K/32K 按资产和预算逐级打开，`B=1/2/4/8/16/32` 按实际容量报告。分开比较 Method 1/2/3 和同底座 AR/WFD/LoopSpec，并给出其他方法支持范围。推荐固定 128 token，另跑长上下文自然停止任务子集。 | 同时控制最大显存与报告可容纳的活跃请求数。验证 Method 2/3 减的是前缀读取、不是漏读或弱化验证；多卡上下文并行属于独立复验，不用单卡超限结果补论文的 128K。 |

统一指标：请求开始/首提交/末提交时间，engine 与 client 边界分栏；decode 从首个 prefill 输出可用至末 token 提交，`N<2` 时 TPOT 不定义。记录提交 token 数、请求/秒、输出 tok/s、每请求循环前沿步数、执行 R 行数（有效、填充、丢弃分别计）、GPU R 调用次数、峰值显存、草稿时间、图命中率、拒绝/回滚和 accepted-work 复用。所有方法区分 `gamma`（每请求关键路径步数）和 GPU 全局 forward 数。显存/吞吐数据只在同硬件预算与同时间边界横比；重复、副本和同请求内 token 不当成独立样本，置信区间按题目或独立到达轨迹配对抽样。

归因至少有三张表：**共享底座的算法对照**（统一 `shared_ar` 分母）、**原生系统**（同层级的绝对值与合格的自身 AR）、**优化消融**（同策略、同计划的 eager/graph、链/树索引、候选预算）。独立 HF AR 不作性能分母。只在两类 token 核对都通过且配对有效时给出严格一致加速标记。固定预算与自然停止、参考后端与原生后端、硬件与精度不同的结果不混。

### Ouro 正确性冒烟测试

`python -m unittest discover -s tests -p 'test_recurrent*.py' -v` 在 CPU 上用独立的全前缀实现对照逐循环 hidden、KV 和生成结果，并与固定上游比较 LoopSpec、WaveFront、CopyLoop、LoopCache Method 1 的计划轨迹。设定 `RECURRENT_OURO_CHECKPOINT` 为本地 Ouro-1.4B/2.6B 权重目录后，同一命令还会运行 GPU 测试：三个异长请求、FP16、greedy、每请求固定 24 个输出 token，核对共享 AR、LoopSpec 单/双提议、WaveFront、CopyLoop、LoopCache Method 1 和 LoopFill 参考策略与原始 HF AR 的序列一致性。WaveFront、CopyLoop 和 LoopCache Method 1 均测草稿深度 1/2；Method 1 使用固定上游的 Ouro `0.125` logit margin。

在 A800 隔离工作目录 `~/gs/LoopSpec_bench` 内复用已有模型和环境，例如：

```bash
assets=/data0/bjh/LoopSpec_bench
RECURRENT_OURO_CHECKPOINT="$assets/models/Ouro-1.4B" \
RECURRENT_OURO_REFERENCE_PYTHON="$assets/.venvs/wfd/bin/python" \
RECURRENT_OURO_ATTENTION=sglang_triton HF_HUB_OFFLINE=1 \
CUDA_VISIBLE_DEVICES="$free_gpu_uuid" \
"$assets/.venvs/loopspec/bin/python" -m unittest discover -s tests -p 'test_recurrent*.py' -v
```

先检查卡是否空闲并设置 `free_gpu_uuid`。Ouro-1.4B 和 2.6B 分别在 A800 GPU 4 和 5 上通过了该入口的全部 21 项测试。参考 token 由 WFD 环境下原始 checkpoint 的 HF eager AR 独立生成；被测端使用 SGLang 0.5.14 的原地 KV 索引解码 kernel，覆盖非连续槽位、异长请求和多个 KV split。草稿 top-k、logit margin 与贪心 ID 在一个读出批内合并传回 CPU。这个入口不测性能，也不代替 E1 的完整正确性矩阵。分块 prefill、融合投影、图重放及 Huginn 尚待接入。

### 共享计时试跑

在同一张 GPU 上交替执行 AR 和待测策略，分别记录总时间、TTFT、TPOT、实际 decode token 数、显存和真实跨请求 forward 数；只有同时与共享 AR 和独立 HF AR 一致的配对才填 `strict_batch_speedup`。`--workload historical` 复用固定样本，每组复制同一 prompt；`heterogeneous` 按参考文件顺序取不重叠的完整小组，要求变长。两种负载使用不同结果文件，不混在历史报告中。

```bash
assets=/data0/bjh/LoopSpec_bench
CUDA_VISIBLE_DEVICES="$free_gpu_uuid" HF_HUB_OFFLINE=1 \
"$assets/.venvs/loopspec/bin/python" -m bench.recurrent.benchmark \
  --model ouro-1.4b --model-root "$assets/models" \
  --reference "$assets/results/a800_20261125/full/reference/reference_ouro-1.4b_d1_b1_greedy.jsonl" \
  --workload heterogeneous --batch 4 --tokens 24 --repeats 2 --cases 1 \
  --output results/shared_runtime_pilot/heterogeneous_b4_rerun.json
```

原始试跑记录位于 A800 工作副本的 `results/shared_runtime_pilot/`。Ouro-1.4B 固定 24 token：异长 `B=4`（输入长度 82/43/74/52）与同题副本 `B=2` 各 10 个配对，20 个均严格一致。这是协议和数据通路抓错用的试跑，不是历史 128-token 矩阵，不替换任何正式吞吐或加速比。

`--executor sglang_model_runner` 另在 A800 GPU 4 上核对 Ouro-1.4B FP16：异长 `B=2` 的 12-token LoopSpec 配对，以及异长 `B=4` 的 24-token 六种策略设定（五个算法、LoopSpec 单/双各一组）全部与共享 AR 和独立 HF AR 逐 token 一致。[SGLang 兼容结果与复验命令](benchmarks/shared_sglang_20261129/smoke.md)。这条路径当前只支持 eager，不作为 CUDA Graph 性能结论。

Huginn 的 BF16 冒烟、长一点的异长批及首次分歧证据另见 [Huginn 兼容与数值诊断](benchmarks/shared_sglang_20261129/huginn.md)。实验需要 `scripts/prepare_huginn_backends.py` 生成或已存在且通过清单校验的 LoopSpec Huginn backport。记录分别显示 `shared_ar_match`、`both_arms_hf_match`；两者都通过才给出严格加速比。使用 `--audit-target-logits` 时不计算加速比，即使序列恰好相同。

LoopFill 另外记录 `strict_decode_speedup`、`gamma` 和 `loop_rows_per_decoded_token`。`--loopfill-index indexed` 使用精确倒排索引，默认 `scan` 保留扫描对照。`--loopfill-history online` 每个测量重复各自从空历史开始，只有已结束的真实请求能加入；同题副本负载不允许在线模式。`frozen` 需另给 `--loopfill-frozen-reference`，输入 ID 与 token 序列都必须与测评集不重合。预热不向测量历史写入。

## 4. 实施顺序

1. 固定版本和性能基线，提取 LoopSpec 的单轮状态转换；让 `shared_ar` 与 `loopspec-single/dual` 首先完成异长组批。先证明状态机、验证结果和 `B=1` 热路径没有回退。
2. 接 WFD 和 CopyLoop；增加同轮多节点的链索引，核对 CopyLoop 上游 trace。与此同时，把 LoopFill 规范落实为 CPU 参考调度；通用树索引可用后接 Ouro GPU。
3. 接 LoopCache 1/2/3，验证循环路由和可信分支；为所有方法开放连续组批，测限额、分块 prefill 和显存占用。
4. 扩 Ouro-2.6B / Huginn。Huginn 独立核对位置初始化、注入和各读出深度的 coda KV；现有 [Huginn 诊断](huginn_correctness_diagnosis.md) 表明即使同框架也可能产生 BF16 序列分歧，所以不能从 Ouro 的通过结果外推。最后做随机采样与长上下文性能。
