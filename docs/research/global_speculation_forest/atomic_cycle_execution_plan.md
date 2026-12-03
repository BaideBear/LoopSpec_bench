# 将相同的执行复用扩展到原子多步周期

状态：已实现并完成[同卡 B64 十一臂对照](experiments/20261204-atomic-cycle/report.html)。单／双草稿 metadata 分别提速 32.65%／19.31%，实际模型工作量不变。

当前 metadata 优化由 `Runtime` 的 `quiet_span > 1` 分支调用 `advance_quiet`。
该分支只接受原始 `Lane.iterations == 1` 的前沿。AR、WFD、Forest 已有此路径。
LoopSpec 则将一个原子周期表示为 `Lane.iterations = stride`；Runtime 在其内部逐次
`replace(lane, ...)` 后调用普通 `executor.advance`，因此尚未复用连续 hidden 与 KV 路径 staging。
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

CopyLoop 的链打包和 PackLoop 的原生 EXTEND 布局须单独处理。不能把它们静默拆为普通
DECODE 再声称享受相同布局优化；若扩展连续执行，应复用对应 pack 元数据并保留因果布局。
LoopCache 的轮转状态和提交边界也不能直接假设适用。所有不兼容路径须明确标注，
而非给未执行该优化的方法贴上 metadata 标签。

实现增加 `Runtime(atomic_cycles=True)`，只接受明确声明已验证的 LoopSpec 策略。
每个周期按宽度变化、策略读出、物理 coda 写入切分，内部无事件区间复用原
`advance_quiet`。普通、serial、metadata 三种执行均保留所有实际 core 调用。
原子周期的 `scheduler_steps + extra_forwards == recurrent_forwards` 单独审计，
bulk 次数、真实 core 次数和 staging 移位另外核对，不借用 quiet 调度计数。

开发别名为 `loopspec_cycle_serial/metadata` 和 `loopspec_dual_cycle_serial/metadata`。
默认执行不变；当前仅支持 Huginn，不开启 CUDA Graph，不处理 native pack。
物理测试覆盖 stride=4/8 及混合 stride、单/双草稿、异长请求、EOS、回滚、
逐次 KV 读写和 coda 顺序、每次 policy.step 与输出、失败后的租约释放。
