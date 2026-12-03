# LoopFill / PackLoop 论文行为审计

首轮审计代码：`12964d8`。论文版本：[LoopFill v1](https://arxiv.org/html/2611.19649v1)（2026-11-14）、[PackLoop v1](https://arxiv.org/html/2611.30205v1)（2026-11-23）。未查到可独立核验的作者代码；PackLoop 的 Code Availability 写明待发布。本文核对的是**公开规格、现有代码和可重复证据**，不是对作者内部实现的比对。输出等于 AR、候选轨迹等价、论文性能可比是三个不同的判定。

## 新版单次配对证据（2026-12-03）

固定批按模型、草稿深度和输入面板复用同一份跨七档 batch 的 64 次冻结推理计划。每个执行组由各方法分别计时一次，共享同卡、同输入的全深度 SGLang AR。Ouro-1.4B 草稿深度 1 的[两套加速图、冻结输入及收据摘要](benchmarks/shared_a800_mixed64_20261202/README.md)均覆盖七档 batch，每档九个方法都通过逐 token 校验。当前固定批和论文负载的入口、冻结方式与验收命令见[单次配对协议](paired64_a800.md)。

两个 Ouro 模型的 56 个固定批档位均已验收，覆盖两种草稿深度、两个面板和七档 batch。Ouro-2.6B 草稿深度 1 的独立面板 B=64 共六组推理，AR 和九个方法都实际推进了 64 个并发请求，各方法输出均与 AR 逐 token 一致。端到端吞吐相对共享 AR，LoopFill 为 **1.29×**，PackLoop 为 **2.33×**。同卡补测保留了原校准的 KV 池拒绝。该档计时收据位于 `/gx/LoopSpec_bench_rank_failure_e57c9b3.4GDXK7sZ/repo/results/ouro26-b64-retry/independent-d1-b64/single-pass.json.gz`，SHA-256 为 `b0aa13fc59aee00169b2f0c909e88258ca52d9c93b312ac1518a588d6117b4a8`。

Huginn-3.5B 草稿深度 4、独立面板 B=32 的九组推理也全部通过，AR 与九个方法均达到 32 请求的实际前向并发。端到端吞吐相对共享 AR，LoopFill 为 **0.97×**，PackLoop 为 **1.02×**。该档原校准的 KV 池拒绝仍保留在审计中。计时收据位于 `/gx/LoopSpec_bench_huginn_four_e2999f8.GVvPVoo3/repo/results/huginn-depth-four-cli-recovery/independent-d4-b32/single-pass.json.gz`，SHA-256 为 `3caf9eb272e6efd95cf6eb17cb564b1d1f5befe91e4e762350460a4087d7aa61`。

Huginn-3.5B 的两个草稿深度、两个面板现均已验收到 B=32。最后封存的草稿深度 4、历史面板 B=32 有九组，全部真实推进 32 个请求，九个方法均逐 token 匹配共享 AR。此档 LoopFill 和 PackLoop 的端到端吞吐分别为 **1.10×** 和 **1.19×**。计时收据位于 `/gx/LoopSpec_bench_huginn_four_e2999f8.GVvPVoo3/repo/results/huginn-depth-four-cli-recovery/historical-d4-b32/single-pass.json.gz`，SHA-256 为 `4afa8188ef188627c8d073eb6a2565d30ac76cf404903d76c1c769d554c050d7`。

Huginn B=64 的四组独立 recurrent KV bank 通过同卡 attention 验证。历史面板 45 个点和独立面板 44 个点均得到正的测量代价，packed 与 split 的 attention 输出逐元素一致。原始验证报告位于 `/gx/LoopSpec_bench_main_d5ed915.Qo92JOSc/repo/results/huginn-b64-mixed64/`。

独立面板复用 GPU 6 已测量的 568 个 PackLoop 成本点。历史面板在停止全量校准时保留 461 个实测点，PackLoop 对其余 493 个点使用最近实测形状的成本。GPU 5 和 7 复用 GPU 6 的成本表，各档的计时仍与同一张物理卡上、同一冻结输入的全深度 SGLang AR 配对。18 个留出形状上，overflow 与 wide 的绝对相对误差中位数分别为 **3.96%** 和 **4.17%**，P90 分别为 **6.04%** 和 **5.38%**。这组误差用于衡量源 GPU 上的 attention 成本估计；端到端吞吐来自正式实跑。[留出误差及来源摘要](benchmarks/shared_a800_mixed64_20261202/huginn_b64_packloop_cost_holdout.json)

Huginn-3.5B 草稿深度 8 的 B=64 已完成两个面板。历史面板 GPU 5 的 9 组、独立面板 GPU 6 的 6 组都达到 64 请求前向并发，九个方法均逐 token 匹配共享 AR。历史面板中 LoopFill 为 **0.62×**，PackLoop 为 **1.33×**。独立面板中分别为 **0.65×** 和 **1.16×**。两档计时收据 SHA-256 分别为 `54bb6bbf8728ac347294019641956a5fb9eb802910252ece007f7f05898d9f97` 和 `9c26a053ba5265aaa576c97964e91d2c71b909ce19fa6c7dfa3e393c4b0ea145`。

Huginn-3.5B 草稿深度 4 的历史面板 GPU 7 的 9 组及独立面板 GPU 6 的 6 组也全部通过。同样按 B=64 相对共享 AR 计端到端吞吐，历史面板 LoopFill 为 **0.63×**，PackLoop 为 **0.72×**。独立面板分别为 **0.66×** 和 **0.76×**。两档计时收据 SHA-256 分别为 `ace845088ceb23d7858b6a8d5d1378f74cfe7d7cc5bdbc02b52fb6f09e7eb245` 和 `435d0d779764d5caac6020b18b12eedbba7ace2dc148a1bc7ab6a0ef529166d1`。到此，[主矩阵 84 档全部验收](benchmarks/shared_a800_mixed64_20261202/README.md#完整固定批矩阵)。

## LoopFill 固定 N 消融

三种模型、两个面板和 B=1、16、32、64 的 **24 档全部验收**。每档保留主实验冻结计划中的对应执行组，N=8、16、32、64 与共享 SGLang AR 都在同一张卡上运行，各组各计时一次。结果同时记录吞吐、γ 和每个解码 token 的计算行数。[120 个计时分支](benchmarks/shared_a800_mixed64_20261202/loopfill_node_ablation.csv) · [独立审计及原始失败信号](benchmarks/shared_a800_mixed64_20261202/loopfill_node_ablation_audit.json)

B=16 时，N 从 16 增到 64 的吞吐下降方向与论文一致，γ 则有所上升。以下降幅来自 A800 和冻结面板的固定批实测。

| 模型 | 历史面板吞吐下降 | 独立面板吞吐下降 |
| --- | ---: | ---: |
| Ouro-1.4B | 59.0% | 52.3% |
| Ouro-2.6B | 49.3% | 43.7% |
| Huginn-3.5B | 57.7% | 51.3% |

Ouro-2.6B 历史 B=64 的初次启动被 SGLang KV 池拒绝，最大 N 需要 156,416 个槽位，可用 133,608 个。GPU 4 使用主实验验证过的 0.92 显存比例后，原四个 N 档均与同卡 AR 逐 token 一致。原始拒绝类型和信号与补测结果一同归档。合并审计 SHA-256 为 `3127e2cd11efff48ccc6c202da80c4cd769876fafbb40c0345ed25b8da89b3b5`。

## 论文负载

| 论文负载 | A800 证据 |
| --- | --- |
| LoopFill 单请求解码 | Ouro-1.4B、BF16、温度 0、B=1 的 64 次冻结推理覆盖七个数据集，全部逐 token 匹配同卡全深度 SGLang AR。仅解码加速的七数据集算术平均为 **4.68×**，范围为 **3.64–5.89×**，平均 **γ = 5.25**。计时排除了预填和预热，保留了在线历史检索及调度开销。该结果来自 A800 的缩减输入集，供对照论文的 L20X 全量实验设置。原始收据位于 `/gx/LoopSpec_bench_main_965dd23.4uNJyHOX/repo/results/loopfill-decode/ouro-1.4b-t0.json.gz`，SHA-256 为 `4b735f985ca640f374f458e75e68bd73169c4394ae42d5e3e559cc5246597aac`。 |
| LoopFill 单请求解码 | Ouro-2.6B、BF16、温度 0、B=1 的 64 次冻结推理全部匹配 GPU 7 的共享全深度 SGLang AR。七个数据集的平均解码加速为 **6.09×**，范围为 **4.06–8.83×**，平均 **γ = 6.60**。原始收据位于 `/gx/LoopSpec_bench_main_965dd23.4uNJyHOX/repo/results/loopfill-decode/ouro-2.6b-t0.json.gz`，SHA-256 为 `1c5f79b7ef31031701e1f57ad981915a75ee34cc7962ef3fd266bde587820351`。 |
| LoopFill 单请求解码 | Huginn-3.5B、BF16、温度 0、B=1 的 64 次冻结推理覆盖七个数据集，全部逐 token 匹配同卡全深度 SGLang AR。按相同口径，仅解码加速的七数据集算术平均为 **5.03×**，范围为 **4.27–5.44×**，平均 **γ = 6.65**。原始收据位于 `/gx/LoopSpec_bench_main_965dd23.4uNJyHOX/repo/results/loopfill-decode/huginn-3.5b-t0.json.gz`，SHA-256 为 `3177982b1ce70e261302ed11bc2b0e80f2a4595982f485e06f3758d78584a06f`。 |
| LoopFill 温度 1 单请求解码 | Ouro-1.4B、BF16、B=1，复用相同的 64 组冻结输入。共享 AR 和 LoopFill 都按输出位置复用采样值，通过整数 CDF 选取 token。64/64 组输出一致，仅解码加速的七数据集算术平均为 **3.32×**，范围为 **2.38–3.83×**，平均 **γ = 3.71**。原始收据位于 `/gx/LoopSpec_bench_main_965dd23.4uNJyHOX/repo/results/loopfill-decode/ouro-1.4b-t1.json.gz`，SHA-256 为 `990992048296fecf4746297a7173fc497a46b4d489fa7be3df2ce06f8d92d2b0`。 |
| LoopFill 温度 1 单请求解码 | Ouro-2.6B、BF16、B=1，64/64 组按输出位置采样，全部匹配 GPU 7 的共享全深度 SGLang AR。七个数据集的平均解码加速为 **3.25×**，范围为 **2.29–4.50×**，平均 **γ = 3.46**。原始收据位于 `/gx/LoopSpec_bench_main_965dd23.4uNJyHOX/repo/results/loopfill-decode/ouro-2.6b-t1.json.gz`，SHA-256 为 `6a4baec85d79b8cd2f90d911c8d58982522095da8cf68a4b83a704ddf7ed7bd9`。 |
| LoopFill 温度 1 单请求解码 | Huginn-3.5B、BF16、B=1，使用相同的按输出位置采样协议。64/64 组输出匹配同卡共享 AR，仅解码加速的七数据集算术平均为 **2.49×**，范围为 **1.71–3.56×**，平均 **γ = 3.30**。原始收据位于 `/gx/LoopSpec_bench_main_965dd23.4uNJyHOX/repo/results/loopfill-decode/huginn-3.5b-t1.json.gz`，SHA-256 为 `94106461bab9ef617b42b0bc9020eb93319df2e155769bdbaa8beb1fd2eb8983`。 |
| LoopFill 温度 1 SpecBench | Ouro-1.4B、BF16、B=2、整数 CDF、在线历史。两臂各完整运行一次 480 个冻结对话，共 560 轮，均观察到两个请求同批推进。独立审计复核了所有轮次的输入、输出指纹和终止原因。两臂各生成 220,798 个 token，LoopFill 为 **37.21 token/s**，同卡 SGLang AR 为 **19.41 token/s**，端到端吞吐为 **1.92×**。原始收据位于 `/gx/LoopSpec_bench_main_574ae75.taAISu1e/repo/specbench-fixed-cdf.Cb84VEQB/pair.json.gz`，SHA-256 为 `1616fa2bc8f104f45481ef923c74b4c54f4d54dcab41feeb5acfa44894e0bd42`。 |
| LoopFill 温度 1 SpecBench | Ouro-2.6B、BF16、B=16、整数 CDF、在线历史。GPU 5 上的两臂都达到 16 请求实际并发，共覆盖 480 个冻结对话和 560 轮。独立审计从归档 token 重建续轮输入并核对输出，两臂各生成 230,890 个 token。LoopFill 为 **71.00 token/s**，共享 SGLang AR 为 **62.94 token/s**，端到端吞吐为 **1.13×**。原始收据位于 `/gx/LoopSpec_bench_specbench_cap_1f6f77f.tX380djt/repo/results/specbench-capacity-candidates/ouro-2.6b-b16-kv60.json.gz`，SHA-256 为 `6ec56cd3f92127efd3a464146006a09a7898f6df217418865f346663827fcc42`。 |
| LoopFill 温度 1 SpecBench | Huginn-3.5B、BF16、B=8、整数 CDF、在线历史。GPU 7 上两臂均达到 8 请求实际并发，复核了 480 个冻结对话的 560 轮输入和输出，两臂各生成 105,220 个 token。LoopFill 为 **14.90 token/s**，共享 SGLang AR 为 **23.14 token/s**，端到端吞吐为 **0.64×**。原始收据位于 `/gx/LoopSpec_bench_specbench_cap_1f6f77f.tX380djt/repo/results/specbench-capacity-candidates/huginn-3.5b-b8-kv60.json.gz`，SHA-256 为 `f1e1a53aae91fce7ba5763fccfec6dab95907f5e4cf49c06ecbf266521e4d77a`。 |
| LoopFill 温度 1 SpecBench | Huginn-3.5B、BF16、B=16、整数 CDF、在线历史。GPU 5 上两臂均达到 16 请求实际并发。独立审计从归档 token 重建了 480 个对话的 560 轮输入并核对输出，两臂各生成 105,220 个 token。LoopFill 为 **14.87 token/s**，共享 SGLang AR 为 **34.83 token/s**，端到端吞吐为 **0.43×**。原始收据位于 `/gx/LoopSpec_bench_specbench_cap_1f6f77f.tX380djt/repo/results/specbench-capacity-candidates/huginn-3.5b-b16-kv60.json.gz`，SHA-256 为 `e1e877d3911a7e2d15023828110a96834fa799076dd673c68c3568a1d8a04748`。 |
| LoopFill 旧 FP32 CDF 漂移 | 在原卡和原队列重放了 `specbench:81/1` 和 `specbench:84/0` 两处同前缀、同采样值见证。两臂的目标 logits 指纹和单行采样结果一致，实际批量采样结果不同，审计将两处标为 `same_logits_different_sampler_cdf`。结论覆盖这两处见证。重放收据位于 `/gx/LoopSpec_bench_main_a470380.hJZnpRqI/repo/specbench-b2-completion-prefix.it5yyLw6/replay.json.gz`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-1.4B、上下文 1024、并发 4、64 请求的稳态补位窗口中，PackLoop 为 **148.13 token/s**，共享 SGLang AR 为 **37.91 token/s**，最快已实现的论文对照 `wave_screened` 为 **101.25 token/s**。两种分母对应 **3.91×** 和 **1.46×**。六个计时分支的队列输出均通过同卡 AR 校验。配对收据位于 `/gx/LoopSpec_bench_packloop_capacity_runtime_3b53bd0.CEfbEQRi/repo/results/bf16-capacity-retry/ouro-1.4b-ctx1024/b4/pair.json`，SHA-256 为 `54cf17144a126547b3a4a2d06ee262a77afa2c877a45a44353decb0094c0c511`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-1.4B、上下文 4096、并发 1、64 请求时，PackLoop 为 **34.32 token/s**，对共享 AR 为 **3.53×**，对该档最快的论文对照 `wave_screened` 为 **1.35×**。原始预热因 KV 池耗尽而停止，同卡补测为所有分支使用同一个 KV 容量设置。配对收据位于 `/gx/LoopSpec_bench_packloop_tail_e94af41.ddk1siGj/repo/results/paper-wavefront-tail-retries/ouro-1.4b-ctx4096/b1/pair.json`，SHA-256 为 `2dfac83aa48741ad5b496b9bee0223c2a9f3bdcae2e8704e4242ceaff53a5f11`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-1.4B、上下文 1024、并发 2、64 请求时，PackLoop 为 **84.16 token/s**，共享 AR 为 **19.75 token/s**。相对共享 AR 和该档最快的论文对照 `wave_screened` 分别为 **4.26×** 和 **1.47×**。原计时因 KV 池耗尽而中断，同卡补测保留了原失败信号。配对收据位于 `/gx/LoopSpec_bench_packloop_timing_a98d30c.jOyUl06o/repo/results/paper-wavefront-timed-retries/ouro-1.4b-ctx1024/b2/pair.json`，SHA-256 为 `1b44bc9005200b61cafbee22110b1b781de34d39e6b2f21ea4b9f4ac0b9e470a`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-2.6B、上下文 256、64 请求。B=4 吞吐为 **85.52 token/s**，对共享 AR 为 **4.12×**，对该档最快的论文对照 `wave_screened` 为 **1.36×**。B=8 对应 **139.10 token/s**、**3.32×**、**1.24×**。两个档位的六个分支均通过输出指纹复核。收据在 `/gx/LoopSpec_bench_main_fb9ad96.IfrHKwKj/repo/results/bf16-paper-bands/ouro-2.6b-ctx256/` 的 `b4/pair.json`、`b8/pair.json`，SHA-256 分别为 `d11992d1ef908c151aada4043837272914bdb9712bd7952a33b54bf3a4d0c005` 和 `87211884ee6f310530af67bcc606dfecba7ce4f7e507e5183e3e6ad30457e08a`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-2.6B、上下文 256、B=1，64 个请求。PackLoop 为 **23.87 token/s**，共享 AR 为 **5.13 token/s**，两种对照倍率分别为共享 AR 的 **4.65×** 和 `wave_screened` 的 **1.38×**。同卡补测为所有分支每请求预留 3 个 WaveFront 尾部 KV 槽，六个分支均通过逐请求 token 复核。原预热的 KV 池耗尽信号已保存。收据位于 `/gx/LoopSpec_bench_packloop_tail_e94af41.ddk1siGj/repo/results/paper-wavefront-tail-retries/ouro-2.6b-ctx256/b1/pair.json`，SHA-256 为 `d180cee00654d6072a4c34967b55424009078fa0db377d588a851c0073734806`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-2.6B、上下文 256。B=16、64 请求时达到 **228.21 token/s**，相对共享 AR 为 **2.88×**，相对最快论文对照 `wave` 为 **1.17×**。B=32、128 请求时对应 **329.06 token/s**、**2.11×**、**0.98×**，最快论文对照仍为 `wave`。两个档位的六个分支均通过输出指纹复核。收据在同一目录的 `b16/pair.json`、`b32/pair.json`，SHA-256 分别为 `ff53548284198c5e46972459b65de85cd3cc6400f7af3bb7056cb113ae5fac1d` 和 `c4622268cee2ced7279809ac6c2c1f8ed76d4ba2a9fd61d84df6f6649c9059fa`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-2.6B、上下文 256、B=64，192 请求的稳态补位窗口达到 **575.93 token/s**。对共享 AR 和最快论文对照 `wave` 分别为 **2.02×** 和 **1.05×**。六个分支通过输出指纹复核。收据在同一目录的 `b64/pair.json`，SHA-256 为 `b85ae496a30303b1893c1ec16a963cae306c9389c776a6b77fbfe443a0c90a20`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-2.6B、上下文 1024、B=4，64 请求的稳态补位窗口达到 **74.63 token/s**。对共享 AR 和最快论文对照 `wave_screened` 分别为 **3.65×** 和 **1.26×**。原校准要求 148,352 个 KV 槽，配置池提供 133,608 个。补测复用原物理卡及冻结队列，所有分支使用相同的 `0.92` 显存预算，六个分支的逐请求 token 均通过复核。收据位于 `/gx/LoopSpec_bench_packloop_capacity_runtime_3b53bd0.CEfbEQRi/repo/results/bf16-capacity-retry/ouro-2.6b-ctx1024/b4/pair.json`，SHA-256 为 `83d1daf8db24f5de1d05363a5b24c7bccc9e27f5ef8957fa298d13aac3049e9f`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-2.6B、上下文 1024、B=32，128 请求的稳态补位窗口达到 **220.74 token/s**。对共享 AR 为 **1.73×**，对最快论文对照 `wave_screened` 为 **1.03×**。六个分支的逐请求 token 均通过复核。收据位于 `/gx/LoopSpec_bench_packloop_capacity_runtime_3b53bd0.CEfbEQRi/repo/results/bf16-capacity-retry/ouro-2.6b-ctx1024/b32/pair.json`，SHA-256 为 `ecd66878ff1c62565a135209f3711aa08af8ff5be13371421e2cd1530d48f2a6`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-2.6B、上下文 4096、B=2，64 请求的稳态补位窗口中，PackLoop 为 **31.21 token/s**，共享 AR 为 **9.42 token/s**。对共享 AR 和该档最快的论文对照 `wave_screened` 分别为 **3.31×** 和 **1.24×**。六个分支的逐请求 token 均通过复核。原校准需要 135,392 个 KV 槽，配置池提供 133,608 个。同卡补测对所有分支使用相同的 `0.92` 显存预算。收据位于 `/gx/LoopSpec_bench_packloop_capacity_runtime_3b53bd0.CEfbEQRi/repo/results/bf16-capacity-retry/ouro-2.6b-ctx4096/b2/pair.json`，SHA-256 为 `68ea7d61d77354ef80c2009490b5fd7d94297cf15ba135b9bed54bd15897c86b`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-2.6B、上下文 4096、B=4，64 请求的稳态补位窗口中，PackLoop 为 **43.44 token/s**，共享 AR 为 **16.91 token/s**。对共享 AR 和该档最快的论文对照 `wave_screened` 分别为 **2.57×** 和 **1.14×**。六个分支的逐请求 token 均通过复核。收据位于同一目录的 `b4/pair.json`，SHA-256 为 `ae1b564842cdd28bfd4f16bf647462f234b838d72cfb276dcc144424dcd5c8e7`。 |
| PackLoop BF16 GSM8K 持续并发 | Ouro-2.6B、上下文 4096、B=8，64 请求的稳态补位窗口中，PackLoop 为 **50.58 token/s**，共享 AR 为 **29.60 token/s**。对共享 AR 和该档最快的论文对照 `wave_screened` 分别为 **1.71×** 和 **0.97×**。六个分支的逐请求 token 均通过复核。收据位于同一目录的 `b8/pair.json`，SHA-256 为 `89eb4f3803ab558a6d7f697976d6e618761d707ce338ecea99d2ecb385f7aedf`。 |

PackLoop BF16 GSM8K 持续并发网格已有 **36 档通过**，另外 6 档保留为容量预检拦截。用稳定补位窗口的吞吐计算，在通过的档位上，对同卡共享 AR 的中位加速为 **2.95×**，对每档最快已实现论文对照的中位加速为 **1.21×**。论文的 **1.25×** 使用各档最强既有调度作为分母。A800 结果覆盖通过容量预检并完成计时的档位。

最后完成的 Ouro-2.6B B=2 在上下文 256 和 1024 下对共享 AR 分别为 **4.41×** 和 **4.01×**，对该档最快论文对照分别为 **1.35×** 和 **1.30×**。原始运行阶段 KV 拒绝及补测来源均保留在审计中。最终审计 SHA-256 为 `9b76243d4eec959049fc3397f54542f7fc3ae988b307405ca2dab46fe1c33da8`。[42 档结果表](benchmarks/shared_a800_mixed64_20261202/packloop_bf16_status.csv) · [最终审计](benchmarks/shared_a800_mixed64_20261202/packloop_bf16_audit.json) · [原始及补测收据来源](benchmarks/shared_a800_mixed64_20261202/packloop_bf16_sources.json)

Ouro-2.6B 的 B=16 SpecBench 收据记录到 LoopFill 的循环前向调用从 AR 的 60,326 次降到 23,078 次，实际计算行数从 921,320 增到 4,134,268，每个解码 token 分别消耗 4.00 和 17.95 行。该次 A800 配对用更宽的循环前向摊销了循环调用次数。论文在 L20X 上该档报告 **2.81×**，其引擎与 A800 共用底座的计时条件不同。[论文 §5.1](https://arxiv.org/html/2611.19649v1#S5)

Huginn-3.5B 的 SpecBench 在 A800 上录得 **0.64×（B=8）** 和 **0.43×（B=16）**。论文在 L20X 上分别报告 **2.85×** 和 **2.67×**。A800 的 B=8 循环前向从 438,129 次降到 187,732 次，实际计算行从 3,349,120 增至 19,414,508。B=16 的循环前向从 231,731 次降到 103,009 次，实际计算行从 3,349,120 增至 19,397,020。两档每个解码 token 的 LoopFill 计算行分别为 185.50 和 185.33，AR 均为 32.00，LoopFill 的 `γ` 均约为 2.38。两个倍率各用同一张卡上的配对 AR。[论文 Table 3](https://arxiv.org/html/2611.19649v1#S5)

在 GPU 5 上沿用该次正式配对的冻结队列、运行快照和显存配置，另用 Nsight Systems 从第 256 个已验证解码节点开始，各采集连续 80 次循环前向。两臂的每次前向都包含 16 个请求，平均计算行分别是 16.00 和 197.68。GPU kernel 累计时间从 664.90 ms 增至 1,296.17 ms，其中 `coda` 从 75.55 ms 增至 316.81 ms，`prelude` 从 61.96 ms 增至 254.19 ms，合计约占该窗口新增 kernel 时间的 69%。两阶段增量主要来自 `matmul_kernel_persistent`。这组开销只覆盖采样窗口。AR 和 LoopFill 的原始追踪分别位于 `/root/gs/loopfill-huginn-b16-nsys.HdOMJGrb/ar.nsys-rep` 和同目录的 `loopfill-retry.kkFYEdIR/loopfill.nsys-rep`。

## 旧版验收状态（2026-12-01）

这批历史实验在共享 SGLang `ModelRunner` 上用全深度 AR 计时，用冻结 HF 输出校验。保留以下记录以便复查当时的工作负载和执行配置。

| 范围 | 已验证 | 尚未验证 |
| --- | --- | --- |
| A800 固定批 | LoopFill 和校准后的 adaptive PackLoop 都已进入[统一矩阵](shared_a800_matrix.md)。Ouro-1.4B 历史深度 1，旧指纹 `B=1/2/4/8/16/32` 共 4,050/4,050 个配对通过。新版历史面板单列 8 档、5,400/5,400 个严格配对：Ouro-1.4B `d=1,B=64`、`d=2,B=1/2/4`，以及 Ouro-2.6B `d=1,B=1/2/4`、`d=2,B=1`。这里的配对数合计九种配置；PackLoop 的 packed 与 split 都做正确性检查，正式计时使用 packed。 | 不合并执行指纹；这些是三套历史题、同题副本、greedy，不能用来证明两篇论文的性能数字。Huginn 尚无正式验收倍率。 |
| LoopFill 连续组批 | [SpecBench 冒烟](loopfill_reproduction.md#specbench-输入准备)在同一 SGLang 底座上实测了 `B=2`、128-token 分块预填和在线历史。四段双轮对话、每轮最多 8 输出 token：greedy 两臂匹配独立 HF；温度 1 两臂相互一致，但有两个同前缀首次分歧，另有由上一轮回答引起的输入差异。完整温度 1 的 AR-only 预检已完成 480 个对话、560 轮：65 轮严格匹配 HF，423 轮在相同输入上分歧，72 轮的续轮输入已改变。 | AR-only 预检没有执行 LoopFill，不是 LoopFill 算法失败，也没有吞吐倍率。论文 §5 的 5.85×（Ouro-2.6B）和 5.13×（Huginn-3.5B）是 L20X BF16、七套任务的单请求 greedy **decode** 均值；Table 3/7 是另一个 SpecBench **端到端**吞吐负载，不能用 A800 固定批数字替代。 |
| PackLoop 持续并发 | [EOQ 与设备校准](packloop_reproduction.md#eoq-调度验收)已接入统一固定批。另做过 BF16 GSM8K 闭环 AR 预检：GPU 7、Ouro-1.4B、`B=4`、每条 128 输出，256/4096 上下文各 64 条，各自有 40/64、27/64 条与独立 HF 一致；两档均观察到真实四请求前向。 | BF16 闭环没有通过模型正确性门槛，未启动正式 PackLoop 计时。即使通过，本地有限队列端到端吞吐与论文 §5.1 的稳态吞吐也要分列。论文摘要的中位 1.25× 对的是每档最强既有调度，不是相对 AR。 |

### 新增结果的原始产物

| 证据 | 集群路径 | SHA-256 |
| --- | --- | --- |
| LoopFill greedy 冒烟 | `/gx/LoopSpec_bench_specbench_pair.JhSIZshD/repo/results/independent_hf_ouro14_b2.WJhfLK3G/paired-t0.json` | `91386c84bf76af593c516fc16dfc4feb24b639e767256f3e4a7e972781c01306` |
| LoopFill 温度 1 冒烟 | 同上目录的 `paired-t1.json` | `58f9e097bd235b6e9d32c61fdac88df78eaf16fbd00fa7dbe1f7762a8460ef56` |
| LoopFill 温度 1 全量 AR-only 预检 | `/gx/LoopSpec_bench_main_a470380.hJZnpRqI/repo/loopfill_paper_specbench_shared_b2_gpu7.vQSAjpHq/pair.json.gz` | `3f521bcbc218a41ce5ddbdc1120e18897791c384785226308e5912382ee8663e` |
| PackLoop 256 上下文 AR 预检 | `/gx/LoopSpec_bench_packloop_queue_cc644e8.fE0CNQED/repo/results/packloop_bf16_ctx256_gpu7.yHnn3d0e/preflight.json.gz` | `4fb2f69d1b02c19f71a7652e0538eb6debfdae613e7da47f0730df8fef6024d0` |
| PackLoop 4096 上下文 AR 预检 | `/gx/LoopSpec_bench_packloop_queue_cc644e8.fE0CNQED/repo/results/packloop_ar_ouro14_ctx4096_b4_set0.kJW3kzzo/preflight.json.gz` | `ac852b4730b3ca543177d37af535c5d911ea781152c5101fbe2bb5bd1e51ce60` |

### Ouro-2.6B：已验收的 A800 与论文口径

历史面板、草稿档位 1，各配置在每个批大小下有 75 个严格配对（15 道题 × 5 次）。下表每格为 **端到端 / 仅解码**加速，先对每组重复取耗时中位数，再分别汇总两臂耗时求比。不同批大小用不同张 A800，但每个分子都只对同卡、同批的共享 AR。

| 外部请求数 | LoopFill | PackLoop |
| --- | ---: | ---: |
| [1](benchmarks/shared_sglang_20261129/native_ouro26_d1_historical_b1.md) | 5.27× / 5.49× | 5.34× / 5.57× |
| [2](benchmarks/shared_sglang_20261129/native_ouro26_d1_historical_b2.md) | 5.19× / 5.40× | 5.34× / 5.56× |
| [4](benchmarks/shared_sglang_20261129/native_ouro26_d1_historical_b4.md) | 4.95× / 5.15× | 5.29× / 5.52× |

LoopFill 的 **5.49×** 与论文 **5.85×** 都是单请求 decode-only 对 AR，但精度、GPU、任务与汇总方式均不同。这两个数不能用作复刻误差。现有 A800 结果能确认的是：在固定三套历史输入、FP16、仅本地检索历史下，LoopFill 的结果与共享 AR 及冻结 HF 一致，并有上述加速。PackLoop 的 **5.57×** 也是对 AR，分母不同于论文摘要的每档最强既有调度，不能与 **1.25×** 作数值比较。

## 历史审计记录

三个指定模型均已提交复核。此前开源基线的对照仍然只覆盖选定的 greedy 轨迹：[WaveFront `4345209`](../tests/test_recurrent_wavefront.py)、[LoopSpec `41aa710`](../tests/test_recurrent_loopspec.py)、[CopyLoop `75f802e`](../tests/test_recurrent_copyloop.py)；它们不验收 CUDA 数值等价、采样行为或论文计时。以下结论按当时所审版本保留。

- **LoopFill，GPT-6.2 Astra。** §3 式 (5) 的随机数按输出位置复用，不能按请求的实际执行次数消费 RNG。prefill 对应输出位置 `0`，输入位置为 `lane.position` 的读出对应 `lane.position + 1 - len(prompt)`。同一请求位置的各分支用同一均匀样本、各自全词表 CDF；匹配浅层 top-k 不是采样条件。共享 AR 也要用同一采样规则，跨 batch 重排时不能把批内下标用作稳定标识。现有独立参考及正式门槛仍为 greedy。
- **LoopFill 归因。** §5 与附录 A.4 的 `r/T` 记录晋升前**匹配子节点**已执行的轮数，不记录已完成 `T` 轮的验证根。记录子节点的首次创建来源、浅层深度和 rank（不可被后续重打分覆盖），并区分缺失候选、可用但尚未计算的子节点、过晚提议、以及提早出现但被剪掉的候选。现有图 3 风格 CPU 例，开启 requery 后五个输出的 `r` 为 `2,3,3,2,0`；关闭为 `2,2,2,2,0`，输出相同。这是诊断轨迹，不是论文统计。
- **PackLoop，DeepSeek Flash。** `2de3ab8` 已实现 0.4 分流、批平均积压阈值、仅约束第一个深层、3/8 宽及超时/尾排空，还有 `a/κ/τ̄` 估计。当前注入的 `F_n/F_w` 不来自设备。Runtime 使用宿主机整轮时间，读出轮会因取回 logits 决策而同步，不读出轮可能只计到提交 GPU 工作；两种样本不能直接进同一 `τ̄`。正式入口前须在独立配置上做同后端 attention-only CUDA Graph 校准：按附录 C，`F_n` 是浅层宽度下全部 loop 的耗时减去首 loop 单独耗时，`F_w` 是深层按 `Q` 宽执行的耗时；另用设备时间验证 `τ̄`。正式端到端计时不插逐轮同步。固定并记录 3/8 宽和 `w_n`、校准哈希及适用设备，另做可复查的 admission trace 和真实 packed/split EOQ 差分。Huginn 附录 D 是 `Q=16` 的 trace replay，不是当前 `Q=8` CUDA 诊断。
- **LoopCache，GLM-5.3 Flash。** 核对了 M2/M3 单请求 cyclic 引擎及论文中 exact/spec 分支与浅层解耦。统一底座以公开的 **batch** 入口为对照；即使使用同一配置，也不能用单请求引擎的轨迹代替。组批路线和门槛整理在 [Huginn 正确性诊断](huginn_correctness_diagnosis.md)。

## LoopFill

以下为首轮审计及当时所记的增量诊断。

**结论：已实现 §3 的 greedy 状态机主体；当前 A800 配置是固定权重、仅本地历史的工程对照，不是论文完整方法或性能复验。**

| 对照项 | 当前实现和证据 | 判定 |
| --- | --- | --- |
| §3：双来源共享前缀树 | [策略](../bench/recurrent/policies.py) 用父节点的 token 字典去重；只有父节点及 token 都相同才复用。每个请求独立，候选按位置进同一循环批。 | 符合已披露的 greedy 结构。 |
| §3：逐长度后缀检索 | [索引与扫描](../bench/recurrent/suffix.py) 分别搜索本地和全局、最多 64 token 的各个后缀，按路径条件频率扩展至 `min(Q,p)` 个节点，选节点累计分最高的一棵。索引是末 token 倒排加精确匹配，不是作者的物理 suffix tree，也不是只取最长匹配。 | 公式和候选选择一致。无后继匹配计入频率分母、平分时优先本地/较短后缀，是本实现约定，作者未披露具体边界。 |
| §3 式 (2)–(4)：重打分、剪枝、requery | 新检索边为 `min(1,c*q)`，旧边不覆盖；浅层用全词表概率更新 top-k，把其他边归零，根到节点累乘分，保留根和最多 `N` 节点。新浅层候选被保留后触发 requery。当前每个存活节点只在首次被浅层 top-k 提名时标记 requery；同轮多个浅层事件按位置/创建顺序，逐个处理后才处理根提交。 | 核心机制一致。同分、多个浅层事件顺序，以及未来深度是否应对已提名候选再次查找，论文未明确到足以复现逐步轨迹。不要把本选择写成论文唯一行为。 |
| §3 式 (5)：只由全深度验证提交 | 根命中即提升子节点并保留进度，未命中从 loop 0 开始；已满深度的新根在同一步继续提交。EOS 和长度逐 token 检查。非 greedy 的逐输出位置反 CDF 未实现。 | greedy 一致；采样缺失。 |
| §5.2/附录 A：参数与历史 | `N=16,k=2,Q=4`；Ouro `T=4,d=1/2`，Huginn `T=32,d=4/8`。`c=0.7` 固定，属于论文的固定权重消融，不是 §5.2 的在线权重更新；正文只说明依据验证命中率更新，没有充分披露更新细节。`online` 历史模式只发布已完成输出，但正式 A800 矩阵锁定 `local-only`。`frozen` 也是控变量模式，当前 CLI 的 [哈希记录](../bench/recurrent/benchmark.py#L291) 还引用了未导入的 `hashlib`，不能把该入口算作已验收。 | 算法参数对齐；当前主协议不包含论文的全局历史和在线权重。`online` 历史与 `online` 权重是不同开关。 |
| 附录 A.1：执行器与计时 | [槽位接管](../bench/recurrent/ouro.py#L250) 取代物理 KV 拷贝；Huginn [各读出深度的 coda](../bench/recurrent/sglang_huginn.py#L136) 走独立 timeline。共同底座支持实际异长 batch，但 benchmark 是同步固定批及整段 prefill，不是论文的 128-token chunked prefill/持续补位服务过程。 | 状态路由是工程替代；只验证部分硬件轨迹，不推断逐值或性能等价。 |
| §5/附录 A.4：性能与归因 | 已记 `gamma = T * n / K`、节点循环数/输出 token、端到端与 decode 时间；录入 A800 固定 128-token 样本。未记录论文图 6/10/11 完整的候选首来源、晋升前 `r/T` 和各类丢弃原因；当前 `shallow_seen` 仅是 requery 标记，不是候选来源标签。 | 具备部分可比指标，没有复现 L20X BF16 七任务 decode-only 或 SpecBench 温度 1.0 端到端结果。 |

### LoopFill 验证结果

- [新增图 3 风格测试](../tests/test_recurrent_runtime.py)：使用**真实扫描和索引**、构造的历史 token 和人工 logits，查出匹配长度 `p=3` 的续写。两种检索路径的候选、提交、回收轨迹相同：prefill 后五个 token 用 5 个循环步，第 4 步同时提交三个；关闭 requery 可保持输出，但需要更多步。这独立于旧的 mock 检索测试；两者都不是作者原始输入或 checkpoint 复验。
- A800 历史固定 `B=4`、每请求 128 输出 token、local-only。Ouro-1.4B FP16（`82927fa`）已完成：LoopFill **50/50 配对**同时通过共享 AR 和独立 HF AR。确定性 Huginn-3.5B BF16（`9ba9648`）尚在运行：已读快照 **9/9 配对**与共享 AR 一致，**0/9 配对**通过双臂独立 HF AR 校验。配对含同一提示的并发副本及重复轮次，并非同等数量的不同样本。不外推到其他 batch、数据集或历史模式。Huginn 小样本的 [同 token 前缀首次 logits 分歧](benchmarks/shared_sglang_20261129/huginn.md) 也不等于证明所有不一致同源。

## PackLoop

以下为首轮审计及当时所记的增量诊断。

**结论：有行内打包、greedy 筛选和深层块推进，但现有入口组合了固定 cadence 和 pack/split 两个消融维度，不是论文 Table 3/4 的某一行，也不具备 §4.3 的完整 PackLoop。**

| 对照项 | 当前实现和证据 | 判定 |
| --- | --- | --- |
| 算法 1 / §4.1：请求-循环行 | [桥接](../bench/recurrent/sglang_compat.py#L23) 按 `(request, loop)` 验证单条因果链，用 ragged Triton `EXTEND` 为每条链传一份前缀索引与全部 query；同一调用可含异长请求和不同循环。`split` 调度相同，用单查询 `DECODE`。 | 行布局语义已实现；真实 CUDA 局部差分通过。HBM 流量和长上下文测量未完成。 |
| §4.2：行内上下文复制 | [固定 cadence 策略](../bench/recurrent/packloop.py) 使用 CopyLoop 的最长 `1..4` 匹配、同长度取最近。把已知起始 token 和续写放在一起；默认总宽 8，因此首 token 占一个位置，常见上限是 7 个复制 token，不是另取 8 个后再保证都执行。论文分别描述提议上限 `m=8` 和总行宽 8/3。 | 核心思想一致；不同后缀长度间的优先级沿用 CopyLoop，属于实现解释。高负载 3 宽和 `w_n` 扫描未实现。 |
| 算法 1 / §4.4：筛选、提交 | 同一 pass 使用进入该 pass 时的已就绪状态，块下一 pass 才进下层；Ouro 各深度筛选，改写后缀会丢弃依赖工作，只有合法全深度读出可提交。Huginn 深度 8 和目标读出，符合附录 D 的浅层读出选择，但前后角色仍用拆行。 | CPU 证实已有 greedy 机制。论文的固定 Gumbel、adaptive early exit 未实现。 |
| §4.3 / 附录 C：EOQ 和负载量 | 当前第一深层以**各请求自己的**固定门槛 3 判断，其他深层最多 8。论文在 `F_n/τ̄ < 0.4` 时让有积压的深层以浅层行宽逐轮推进，否则比较**批平均** backlog 和 `sqrt(2aF_w/(κτ̄))`，只对第一深层等待。当前没有这个切换与阈值、在线 `a/κ/τ̄` 或 `F_n/F_w` 的 attention 校准。会单请求尾部排空，但无批级全尾排空和最长等候规则。 | 核心算法缺失。固定参数相同或输出一致，都不能证明复现 EOQ。 |
| §4.5：引擎与缓存 | 共享 SGLang 的 ragged eager 单调用与论文等宽分组、CUDA Graph 和特定设备内核不同；arena 分配未证明论文的“无额外 KV”结论。框架 `loop_rows` 实际数 token-loop **cells**，不是分组后的 KV rows；索引减少不等于 HBM 读减少。 | 不可替代论文内核、行数或内存证据。 |
| §5：性能比较 | 正式 `packloop` 尚未注册，`packloop_fixed_*` 禁止出严格加速比，只能检查策略和原始时间。论文主网格为 BF16 Ouro、GSM8K、按 256/1024/4096 上下文和持续并发测吞吐。Huginn 是 trace replay 预测。其 §5.3/Table 7 的 LoopFill-layout 对比控制草稿，不能当成作者 LoopFill 两路检索的直接同条件结果。 | 未复现性能；固定批 A800 统一面板和两个论文性能面板分别报告。 |

### PackLoop 验证与发布门槛

- [CPU 测试](../tests/test_recurrent_packloop.py)：混批 pack/split 执行同一候选轨迹，覆盖两请求同时多位置、随机拒绝、EOS 与尾排空。新增深度敏感 oracle：深层把浅层错误 token 替掉，正确位置从首轮重算，旧节点不会继续推进，最终输出与目标一致。
- **A800 CUDA 局部差分通过**：GPU 4，Ouro-1.4B FP16，`12964d8` + LoopSpec `41aa710`。两条异长请求合计五个 query，两个循环深度分别比对 packed/split 的所有 logits，均通过 `rtol=0.008, atol=0.12`，argmax 完全相同；Triton `kv_indices` 数量为 `25 → 6`，packed `qo_indptr=[0,3,5]`，测试结束后槽位全部收回。该用例不是 BF16/FP32 的全生成严格性证明，也不测 HBM 字节或耗时。集群日志：`/root/gs/LoopSpec_bench_packloop_12964d8/results/closed_source_audit_20261129/packloop_ouro_cuda_gpu4.sIbqB8.log`。
- **A800 端到端冒烟通过**：同一版本、同一卡、固定 `B=2`、每请求 128 greedy token。两个 GSM8K 异长批（输入长度 `82/43`、`74/52`），packed 和 split 各 **2/2 配对**同时通过共享 AR 与独立 HF AR；每组实际有两请求同轮推进，两个布局逐请求循环步数相同。诊断记录按规定不生成 `strict_*_speedup`。原始结果：`/root/gs/LoopSpec_bench_packloop_12964d8/results/closed_source_audit_20261129/ouro_b2.SuYIXn/result.json`。
- **2026-11-30 A800 归约核对照**：GPU 7，Ouro-1.4B FP16，`B=32`，上下文 1024，32 greedy token，独立于正式测速的 MATH-500 开发题。只把 packed 与 singleton AR 的 attention 切换到 SGLang unified EXTEND 后，同一 Q/K/V 的 attention 输出一致，但 packed 宽度 3/8 仍分别有 2/1 条生成分歧。再启用 batch-invariant 算子后两个 packed 组通过，保留原生 DECODE 的两个 split 组仍各错一条。最后让 split 的每个查询继续使用独立 KV 索引行，但复用同一 unified 归约核，四组均推进完整 `B=32`，宽度 3/8 的 packed 与 split 均逐 token 匹配该配置的共享 AR。同一 Q/K/V 的 1,080 个查询层输出在四种重放布局中也逐元素一致。原始结果：`/gx/LoopSpec_bench_huginn_prompt_kv.QMmBtt2X/repo/results/packloop_unified_decode.K1HdTt78/result.json`，SHA-256 `1e158da1aafcd692edd3c04c6660384832b6bb4f0886f723cc406d72168f3ed1`。这只是固定宽度的候选后端；尚未纳入共享运行时、EOQ 扫参、独立 HF 正确性或正式计时。
- **2026-11-30 保留原生 DECODE 归约的打包原型**：确定性原生 MHA 的切分区间内，两条同链查询共享 K/V 载入，保留各自的 FP32 softmax 状态，并复用原生第二阶段。缩放系数作为运行时 FP32 参数传入；若将其声明为 Triton 编译期常量，编译产物会把第一次乘法降为 FP16/BF16，宽度 1 也不一致。修正后，FP16/BF16 下上下文 32/256/1024/2048 及物理 pack 宽度 1/2/4/8 的 32 个合成配置逐元素匹配原生。GPU 5 真实 Ouro-2.6B `B=8`、128-token 诊断保留确定性原生 AR，逻辑草稿宽度 3/8 的 packed 与 split 均匹配两套 AR，包括原失败点 `gsm8k:14`；两个 packed 组的 4,464 个真实查询层输出通过原生逐查询 attention 对照。GPU 4 在合成 FP16 长上下文微基准上测到第一阶段 L2 读取扇区约减少 37%，DRAM 读取约减少 0.8%；这不等同端到端加速。原型仍在隔离诊断入口，未生成可用于它的 EOQ 校准或正式整档报告。真实结果位于集群 `results/native_packed_ouro26_b8.bAVOJPyB/result.json`。
- 下一验收顺序：CUDA 拒绝后的真实槽复用与长上下文 HBM；跨请求 EOQ trace、负载切换以及独立校准；全样本同后端 AR/独立 HF 核验；最后按既定矩阵测吞吐和延迟。LoopFill 单列在线历史及温度 1.0 实验，固定 `c` 对照和在线更新不能合并统计。
