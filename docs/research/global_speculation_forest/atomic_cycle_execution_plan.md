# 将相同的执行复用扩展到原子多步周期

状态：已实现并完成[同卡 B64 十一臂对照](experiments/20261204-atomic-cycle/report.html)。单／双草稿 metadata 分别提速 32.65%／19.31%，实际模型工作量不变。

第一轮 metadata 优化由 `Runtime` 的 `quiet_span > 1` 分支调用 `advance_quiet`。
该分支只接受原始 `Lane.iterations == 1` 的前沿。AR、WFD、Forest 已有此路径。
LoopSpec 则将一个原子周期表示为 `Lane.iterations = stride`；Runtime 在其内部逐次
`replace(lane, ...)` 后调用普通 `executor.advance`，当时尚未复用连续 hidden 与 KV 路径 staging。
这是执行优化覆盖差异，并不表示原 LoopSpec 没有组批或没有使用同一个 SGLang ModelRunner。

在正式 mixed64 晋升之前，应先对可兼容的原子周期应用公共优化，并重新配对强基线。
只胜过优化后的 WFD 不能证明胜过全部基线。当前 R24 数据仍是开发证据。

先处理不带原生 pack 的 LoopSpec 单／双 draft：在周期内部，保持同一前沿，合并没有
coda、target、采样或策略事件的连续 core 段。周期最后一次带读出的执行保持原样；
即使策略省略 logits，也不能跨过需要写 coda KV 的边界。不得提前调用 policy.step 或提交。
现有暂停祖先、物理租约连续性、KV 边界与状态清理检查必须保留。

计数要区分策略原子周期本来已合并的调度次数、真实 core 次数，以及新的 staging 复用；
不能把周期内八次 core 记作一次，或套用只适用于单 loop 策略的 quiet 计数恒等式。
对照要求同一策略原路径／连续 core／metadata 三层保持所有实际物理读写、输出、
草稿顺序、回滚与工作量相同，然后在同卡一次测量比较。

读码更正：当前 `CopyLoop.plan` 没有设置 `Lane.pack`，`policy_for` 也没有替换该布局；
它通过普通 DECODE 同时处理同层多条链，而非原生 EXTEND。先前把 CopyLoop 与 PackLoop
一并称为原生打包路径不准确。CopyLoop 的连续执行候选可复用现有 core 路径，但需要
单独验证 `split_frontier` 的分阶段原子执行、暂停祖先以及每阶段工作量。
随后已补充 CopyLoop 显式开关、CPU 物理轨迹验证及[B64/B1 实测](experiments/20261204-copyloop-cycle/report.html)。metadata 各提升 32.36%/9.19%，实际模型工作保持一致。

PackLoop 的 `pack=True` 路径才通过 `core_lanes → pack_causal_lanes → _stage_extend`
和 `NativePackLoop.prepare/scope` 执行。应复用它的 EXTEND 元数据和 native split plan，
不能静默拆为普通 DECODE 再声称布局相同。保持每层实际 native kernel 调用检查，
每次 core 均移动 prefix/write 物理槽位，长度、分组、split 几何才可保持。
其 adaptive 控制器有计时/观察边界，不能未经证明跨越。
LoopCache 的轮转和提交边界也需单独验证；不为未执行优化的方法贴 metadata 标签。

实现增加 `Runtime(atomic_cycles=True)`，只接受明确声明已验证的 LoopSpec/CopyLoop 策略。
每个周期按宽度变化、策略读出、物理 coda 写入切分，内部无事件区间复用原
`advance_quiet`。普通、serial、metadata 三种执行均保留所有实际 core 调用。
原子周期的 `scheduler_steps + extra_forwards == recurrent_forwards` 单独审计，
bulk 次数、真实 core 次数和 staging 移位另外核对，不借用 quiet 调度计数。

开发别名为 `loopspec_cycle_serial/metadata`、`loopspec_dual_cycle_serial/metadata`、
`copyloop_cycle_serial/metadata`。
默认执行不变；当前仅支持 Huginn，不开启 CUDA Graph，不处理 native pack。
物理测试覆盖 stride=4/8 及混合 stride、单/双草稿、异长请求、EOS、回滚、
逐次 KV 读写和 coda 顺序、每次 policy.step 与输出、失败后的租约释放。

CopyLoop 的 `split_frontier` 原顺序保留，每阶段执行完全部 stride 后才进入下一阶段，
所有阶段结束之后才调用原 policy.step。新增 `phases` 计数；`extra_forwards`
同时包含阶段切换和阶段内额外 core，不能把多阶段当作一个 forward。
审计另约束 bulk 内省掉的 staging 次数不超过真实阶段内 core 余量。
旧 LoopSpec 收据没有 phases 时仍按原计数定义读取。
CopyLoop 物理验证覆盖单/双草稿、复制链、故意缩小 width cap 的强制拆分、
stride=1 无 bulk 的退化边界、EOS、不同长度、错误草稿、回滚与逐次提交。
开发探针为含 CopyLoop 的所有配对臂共同保留其最坏阶段行上限，避免只给候选较小 arena。
