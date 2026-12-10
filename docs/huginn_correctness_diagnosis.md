# Huginn 完整序列差异：同框架 AR / draft 诊断

日期：2026-11-26–27。主检查使用各框架自己的无 draft 全深度 AR，HF 仅保留为跨框架辅助参考。此前报告只用 HF 作为当前延迟矩阵的完整参考，因此“与 HF 不一致”不应直接解释成“投机接受/拒绝逻辑出错”。

## 对照协议与结果

同一 Huginn 固定权重、BF16、32 循环、相同输入 token ID、seed=20261125 与位置初始化库；GSM8K/MATH-500/HumanEval 各前 5 题、batch=1、128 输出 token。新增 60 条 AR 请求，与 360 条已有投机请求对照；每组投机三次重复输出完全相同，表中每题仅计一次。诊断耗时不用于 AR 加速比。

WFD 通过相同 CUDA Graph R 实现执行全深度串行 AR；LoopSpec/CopyLoop 不传 --loopspec，使用 LoopedRecurrentServingModel 完整前向。LoopCache 没有公开 batch AR 解码器，采用同一 BatchModel 的 prepare_batch、initialize_rows、advance_rows×32、finish_rows 与同一 indexed_batch_attention Triton kernel，宽度固定 1、无草稿、无提前提交。该项是明确记录的诊断适配。

| 方法 | 与自身 AR 完整一致：depth 8 | 与自身 AR 完整一致：depth 16 | 自身 AR 与 HF 完整一致 |
| --- | ---: | ---: | ---: | ---: |
| wfd | 8/15 | 10/15 | 12/15 |
| loopspec | 6/15 | 7/15 | 5/15 |
| copyloop | 7/15 | 8/15 | 5/15 |
| loopcache | 7/15 | 10/15 | 9/15 |

跨框架差异和同框架 draft 差异都存在，不能相互替代。例如 gsm8k:0 的 LoopSpec/CopyLoop 首 token 为 428，自己的 AR 首 token 同为 428，而 HF 为 269。该首 token 差异不经过投机验证，不能归因于 draft。

## 采样与首次分歧 logits

所有请求 mode=greedy。服务端实际 temperature=0、top_k=-1、top_p=1；SGLang 在 greedy 分支执行 torch.argmax，LoopSpec/CopyLoop 的 GreedyDecisionPolicy 同样为 torch.argmax；LoopCache 为 logits.argmax；WFD 的 direct/draft/verify 均以 argmax 决策。配置文件中 temperature=0.7 仅供非 greedy 模式，不是本轮生效温度。

重跑三条 WFD 样本的两个草稿深度，AR 和投机完整输出分别复现原结果，且所有实际直接/验证决策均等于各自 logits 的 argmax。首次分歧之前 AR/draft 输入前缀相同，以下 logits 来自同一 WFD graph R 实现：

| 样本 | 深度 | 首次分歧 token | 候选 token ID | AR logits | draft logits |
| --- | ---: | ---: | --- | --- | --- |
| gsm8k:4 | 8 | 19 | 48 / 57 | 14.625 / 14.6875 | 14.75 / 14.75 |
| math500:4 | 8 | 9 | 1742 / 56690 | 13.6875 / 13.6875 | 13.625 / 13.6875 |
| math500:4 | 16 | 9 | 1742 / 56690 | 13.6875 / 13.6875 | 13.625 / 13.6875 |
| humaneval:2 | 8 | 52 | 7586 / 14513 | 11.75 / 11.75 | 11.6875 / 11.75 |

math500:4 的第 9 个 token：AR 对 token 1742 与 56690 都给出 13.6875，argmax 选择较小索引 1742；draft 对 token 1742 给出 13.625，对 56690 给出 13.6875，因此选择 56690。两个分支都遵守相同 argmax 规则；差异发生在模型算出的 logits 上，不是随机抽样或不一致的并列处理。该量级为对应 BF16 区间的一档表示间隔。

## 精度辅助对照与归因边界

将相同 BF16 已舍入权重和初始状态上转 FP32，使用本框架 eager AR/draft：上述三题、两个草稿深度共 6/6 组的 128-token 完整序列一致。因 varlen Flash 不支持 FP32，FP32 控制关闭 CUDA Graph 并走参考 attention 路径；该实验同时改变精度和 kernel，只能支持数值执行路径对这些案例有影响，不能声称单独隔离了 BF16 或证明其他方法全部差异都同源。

已排除所检查案例中的随机采样选错；已观察到跨框架 prefill 差异和同框架并列/近似并列 logits 排序变化。WFD 的不同 wave 宽度、逐行 varlen attention 和多位置 coda 与串行 AR 的运算形状不同，在 BF16 中会形成数值差异。LoopSpec、CopyLoop、LoopCache 也保留同框架 AR/draft 不一致，尚未逐位置完成层级归因，不能据此排除其缓存/调度实现问题。

[逐题比较 CSV](benchmarks/huginn_native_ar_20261127/native_comparisons.csv)、[完整 logits 与对照汇总](benchmarks/huginn_native_ar_20261127/summary.json)、[来源哈希审计](benchmarks/huginn_native_ar_20261127/audit.json)。原始 AR 输出位于本机 results/huginn_native_ar_20261126；所有诊断与历史性能记录分目录保存，主表严格序列差异标记不清除。

## 后续：LoopCache M1 的 coda KV

[锁定上游 `b61003f`](../third_party/loopcache/loopcache/batching/dynamic.py) 的 Huginn M1 用目标深度预填一份 coda KV；解码时只让到达读出深度的活跃位置写入。同一层先写入当轮全部有效位置，然后按位置读因果前缀。旧版共享底座按读出深度拆开 coda KV，这会让子节点读到父节点较早循环的 coda，而不是当轮更新后的版本。

共享底座现仅对 M1 使用一份 coda timeline；循环块仍逐深度存 KV。共享 AR 和其他策略不变。以锁定上游 `DynamicDecoder` 运行的 [CPU KV 差分](../tests/test_recurrent_sglang_huginn.py) 对比两个异长 M1 请求每轮每个读出处可见的 `(token, depth)`，包含父子同轮写入、跨轮覆写、拒绝后同一槽重新使用，以及与另一个深度独立策略混批。该测试不执行真实 Huginn 权重或 CUDA 内核。A800 上仍需对比相同前缀的 coda logits 和 argmax，再检查共享 AR 与独立 HF AR；历史结果不得用来验收该修改。

## 后续：LoopCache M2/M3 的组批参考

- [组批入口](../third_party/loopcache/loopcache/batching/__init__.py#L82) 对 M2/M3 用 `CyclicDecoder`，而[单请求入口](../third_party/loopcache/loopcache/runtime.py#L92) 用 `CyclicDeviceEngine`；两者调用同一份[配置解析](../third_party/loopcache/loopcache/config.py#L87)，Huginn 默认 `readout_interval=4`。统一 A800 档位覆盖 `draft_depth` 时跟现有 native driver 一样显式覆盖，并把实际策略和读出间隔记入元数据。论文 §5.3 的 margin `0.125`、两层拆分、gap `1` 作为另一个 profile，不冒充原生 tuned 默认。
- M2 的 oracle 要对比每个 phase 的 `trusted_active`、`merged`、`spec_depth`、缓存写权限、前缀末端和临时尾部可见性。组批实现中只有 trusted 分支写周期 KV；[Huginn coda](../third_party/loopcache/loopcache/batching/decoder.py#L223) 在读出 tick 可以临时使用候选 K/V，但只有最终 phase 的 trusted 行写持久 coda，不能复用 M1 的写入语义。最终提交只来自连续的 trusted 验证前缀，按首次失配、EOS 和预算截断。
- M3 仅为选中的**物理循环块层**补充读路由，而不是拆分前几个循环。对照 [RoutedKV](../third_party/loopcache/loopcache/batching/routing.py)：检查深度差门槛、临时尾部 fallback、逐位置标签及拒绝后失效。普通 `kv_path` 无法表达分层路由，不能把 M1 重命名为 M2/M3。正式注册前，至少覆盖一组异长请求跨完整周期，发生替换、分支合并和槽位复用，并与上游逐 phase 对照，再过 `shared_ar` 和独立 HF AR。

[周期调度与路由](../bench/recurrent/loopcache_cyclic.py) 已实现上述双分支状态机。一个位置可同时有 trusted 和 spec 两行；两行独立保存进度和读出，只有最终 phase 的 trusted 结果能提交。M2 按周期选持久前缀、临时草稿尾部不写持久 KV；M3 在指定物理层按距离切换前缀，私有尾部用节点身份和循环深度区分，不能被同位置替换节点继承。组内的公共前缀只描述一次，短尾部掩码保留每行差异。

[CPU 差分](../tests/test_recurrent_loopcache_cyclic.py) 对照锁定的上游组批代码：三条异长请求、七个调度配置逐 phase 比较 active 行、深度、掩码、候选替换、连续提交和 EOS；M3 调用原 `RoutedKV` 对照私有和 fallback 尾部在失效前后的读集合。测试使用人工 logits 或 KV 值，**不是**实际 SGLang 前向。

### 共享 SGLang 诊断路径

[固定批执行器](../bench/recurrent/sglang_loopcache.py) 现已把 M2/M3 的异长请求放入同一次 core 调用。它复用 LoopSpec 的模型角色和 SGLang KV 池，针对循环分支使用[分层索引路由](../bench/recurrent/sglang_cyclic.py)：相同路由的物理层共享元数据，同层先写再读，共享前缀索引只传一次，短尾掩码在设备上扩为原生 Triton 接口需要的全掩码。Huginn 的新节点只跑一次 prelude；只有最终可信 coda 的 KV 可随 token 提交。M3 的私有槽由节点身份和循环深度区分，释放旧节点后，不读取其残留数据。

[新增测试](../tests/test_recurrent_sglang_cyclic.py) 在 CPU 上对照逐 query 稠密注意力，并通过模拟模型验证两条异长请求的输出、分层路由、槽位复用和回收。复验时，在两个独立进程分别设置 `RECURRENT_CYCLIC_OURO` 或 `RECURRENT_CYCLIC_HUGINN` 指向 checkpoint，再运行 `python -m unittest discover -s tests -p test_recurrent_sglang_cyclic.py -v`；Huginn 可用 `RECURRENT_HUGINN_BACKEND_REPO` 指定已准备的 LoopSpec 后端。

2026-11-30，A800 GPU 4（`GPU-deacbfb9-4b41-7164-082e-5cf5961071d8`）：Ouro-1.4B FP16 的 4 个循环通过与原生 decode 的 logits 对照（`rtol=0.008, atol=0.12`，argmax 一致）；Ouro 和 Huginn-3.5B BF16 的两条异长请求均通过宽度 1、M2 和 M3 的同后端 AR 逐 token 对照。

Huginn 最初把可信和草稿 query 都送入 grouped `EXTEND`，M3 一条请求第 7 个输出选了 `123`。同前缀 AR 的 `40/123` 两项都是 `13.5625`，Grouped M3 为 `13.5625/13.625`，相差一个 BF16 刻度。确定性模式现在让可信 core 与最终可信 coda 采用原生 `DECODE`，草稿 query 仍用 grouped `EXTEND`；两组共用同一次模型角色前向并先写齐各层 KV，不重复计算 query。复跑恢复了该位置的并列和 AR 的 token。保留原始记录于 `/root/gs/LoopSpec_bench_cyclic.KsycugRa/repo/results/cyclic_smoke/`：`huginn_probe_gpu4.log`、`huginn_native_partition_gpu4.log`、`ouro_partition_gpu4.log`。

这些是冒烟结果，不代表独立 HF AR 或全矩阵已通过。该诊断允许已完成请求退出后续批，与原生 LoopCache 固定形状的 CUDA Graph 不同；两者的耗时不可直接比较。GPU 仍需覆盖拒绝后的真实槽位复用、长上下文和大批。设备全掩码大小随前缀和 query 数增加，索引压缩不等于 HBM 读量下降。M2/M3 未向正式矩阵注册。
