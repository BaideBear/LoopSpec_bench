# 公共执行复用的实际覆盖

目标是相同 SGLang ModelRunner 下公平比较真实算法成本，不要求所有算法使用同一形状的 kernel。
执行复用开关不减少任何必要 core、coda 或 target 计算，不跨越算法观察和提交边界。

当前ModelRunner仍显式关闭CUDA Graph；metadata复用不等于已经享有全部SGLang优化。
[图执行接入核对](graph_execution_boundary.md)记录原生LoopSpec图、当前物理KV租约及状态生命周期的具体差别。

| 方法 | 复用入口 | 当前证据与边界 |
|---|---|---|
| 共有 AR、WaveFront、Forest | `quiet_horizon / step_quiet` 与 `advance_quiet` | 已有物理轨迹、同卡吞吐和七档开发对照；当前 native bulk 只接 Huginn |
| LoopSpec 单/双草稿 | `Runtime(atomic_cycles=True)` | 已有所有实际 core/coda/提交等价检查及 GPU 七档对照 |
| CopyLoop | 同上，但保留 `split_frontier` 各阶段顺序 | CPU 覆盖多链、强制拆分、stride=1、单/双草稿；[B64/B1 同卡对照已完成](experiments/20261204-copyloop-cycle/report.html)，GPU 测例未触发强制拆分；不等同于独立 CUDA 溢出回放 |
| 本地 LoopFill 论文复刻入口 | 已有策略 quiet 接口，新加 N8/N16 serial/metadata 开发别名 | CPU 已核对物理 KV、coda、提案、剪枝、emission；[B64/B1 GPU 对照](experiments/20261204-lowload-copy/report.html)保持实际工作与输出一致 |
| LoopCache M1 | 每一层都可更新 draft 的策略 | `draft_depths=range(R,T)`；成熟流水线有逐 loop 读出，当前没有静默合并策略步骤。不能套用无事件窗口的收益 |
| LoopCache M2/M3 | `sglang_loopcache` 与 indexed cyclic attention | 使用轮转和每物理层的 prefix/scratch/private 路由，尚未证明可采用统一槽位平移 |
| PackLoop | `pack=True` 的 native EXTEND 与 EOQ 控制器 | `plan/observe` 每 loop 更新 backlog、成本时间和拒绝统计；不能把多次观察压成一次。当前没有 native EXTEND 连续复用实现 |

CopyLoop 当前是普通 DECODE 多链前沿；PackLoop 才使用 `pack_causal_lanes` 和
`NativePackLoop.prepare/scope`。不把 CopyLoop 的逻辑组链误称为原生 EXTEND。
CopyLoop 新收据增加 `phases`，把阶段切换与阶段内部的额外 core 区分开；审计兼容旧收据。

LoopFill 新别名只是 `loopfill8/16_quiet_serial/metadata`。保持原 N、k=2、Q=4、c=0.7、
requery 和索引历史配置；没有切到 Forest 的 R8/R16/R24、共享 coda 或单分支策略。
原入口和默认参数不变。这是现有论文复刻实现内部的执行等价检查，不是获得了闭源源码。
CPU 使用 N8/N16、R4/R8/T32 的普通逐步、quiet host、serial、metadata 四条路径交叉核对。
仅限当前固定批开发路径；不能据此声称连续 SpecBench 已支持该优化或论文加速比已经复现。

所有尚未实测项明确保留为未完成。正式 mixed64 对手列表须记录实际启用的执行模式与布局，
不能为没有发生复用的方法添加 metadata 名称，也不能把底座优化收益写成跨请求分配收益。
