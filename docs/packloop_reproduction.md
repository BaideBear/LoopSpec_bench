# PackLoop v1 复刻边界

以 [arXiv:2611.30205](https://arxiv.org/pdf/2611.30205) §3–5、算法 1、附录 B–E 为准。论文附有待发布声明；未核实到作者实现。本文件不是已有性能结果。

已实现、未对齐与实测证据见 [两篇未发布实现的论文审计](closed_source_fidelity_audit.md#packloop)。

连续 GSM8K 队列使用[单次计时协议](paired64_a800.md)：`run_packloop_gsm8k_pair.py` 默认在同一张卡上分别运行一次共享 SGLang AR 和 PackLoop，不传 HF 参考。只有显式选择 `--legacy-repeats` 才会执行历史五重复协议。

1. **行 vs. 位置。** 以 `(request, loop)` 为单位取连续、同一因果路径的若干位置。线性层只处理实际位置；在同一 attention row 读取共享 prefix，行内保留因果遮罩。不同请求、不同深度的历史 KV 保持独立。[共享桥接层](../bench/recurrent/sglang_compat.py) 已接入 prefix-backed ragged `EXTEND`；一次 `forward` 组批多个请求，每条链传一个前缀索引，加上所有实际 query。已有策略仍使用 `DECODE`。Huginn 暂仅在 recurrent role 打包，prelude/coda decode 沿用独立 KV timeline；这不是 Huginn packed coda 的性能结论。最终需用 profiler 实测 HBM 读取，不能从索引长度推断带宽或加速比。
2. **浅层行和筛选。** 论文 Ouro 默认在第一循环生成浅草稿，利用最近上下文匹配（后缀长度 1–4）把复制的续写放到同一行，loop 1 当场筛查并仅向后传有效前缀。低负载宽度上限 8，高负载降至 3，负载分界由一次 GPU 小扫选定。每个已执行深度的读出继续筛查；更换下一位置时失效的后代必须回滚，已经提交的目标前缀不能改。只有合法的 full-depth 预测可提交。复制查找可以共享实现，调度和 attention 不能直接复用 CopyLoop 代替。
3. **深层流水与 EOQ。** 每轮按快照选定位置；一个循环产生的块下一轮才能推进下一循环。pipeline 模式每轮推进有 backlog 的深层；blocks 模式仅首个深层按每请求平均 backlog 比较 `sqrt(2*a*F/(kappa*tau))`，更后层见 backlog 即推进（`Q=8`）。`a/kappa/tau` 分别从推进量、丢弃和执行时间估计；`F` 由引擎一次校准并插值。深层 attention 占比门槛 `0.4` 决定是否累积。需覆盖启动/收尾、无输入可补的尾部、EOS、拒绝后恢复以及独立请求完成；论文未披露的实现选择单列，校准不使用最终测试样本。
4. **验证与归因。** 先验证 CPU 调度 trace 和逐位置 oracle，再用相同状态差分 packed/unpacked 读出，检查真实混批、错草稿处理和槽位回收。性能跑 `shared_ar`、PackLoop、同调度拆行、去掉 in-row proposals、固定 cadence 四类控制；记录每 token 的物理 KV rows、有效 cells、浪费 cells、全局 pass、带宽和内核耗时，不能把减少逻辑 pass 误写成减少 KV 读。采样另做，复用按请求/位置固定的 Gumbel 噪声，生成长度与 EOS 按相应协议锁定。

论文主网格是真机 Ouro BF16、GSM8K、固定 128 输出，按上下文 256/1024/4096 和持续并发测试；论文 Huginn 是轨迹 replay 的预测，不是实机端到端结论。A800 Huginn 的实现与性能是额外验证；不在验收前把缺项记为 `PackLoop` 已复现。

## 持续并发的冻结输入

[GSM8K 冻结器](../scripts/freeze_packloop_gsm8k.py) 为两个 Ouro checkpoint 生成 8 个不重叠的 64 请求队列。排除固定 A800 独立面板的前 128 行；接下来 128 行仅使用无答案的问题文本作填充，后续问题作为目标。每一档用相同题目和目标后缀，左侧填充到准确的 256/1024/4096 token；不截断目标问题，不重复填充 token 序列。产物保存 tokenizer 和 checkpoint 摘要、目标行号以及每个模型、上下文和队列的实际输入摘要。填充和队列顺序是可复核的工程约定，不声称是论文作者未公开的输入。

```bash
"$assets/.venvs/loopspec/bin/python" scripts/freeze_packloop_gsm8k.py \
  --assets "$assets" --sample-sets 8 --output results/packloop_gsm8k_grid/cohort.json.gz
```

A800 集群 CPU 已冻结并校验每模型 512 条输入；目标行 `256–767`，文件 `/gx/LoopSpec_bench_main_1ede596.HyAXw8UW/repo/results/packloop_gsm8k_grid.iPQ2Qjv5/cohort.json.gz`，SHA-256 `78858d157e9e8a7e3d924c7cde45f13f60d4e3912a53122e3403585bf3fb3f0a`。这只是输入产物；独立 BF16 AR 参照、持续并发正确性和吞吐仍须单独生成。

## 固定 cadence 诊断

`packloop_fixed_packed` 与 `packloop_fixed_split` 共用同一条候选链、浅层筛选、深层流水、回滚和尾部排空策略；差别只在 recurrent role 使用 `EXTEND` 还是 `DECODE`。固定每请求门槛 3、宽度 8。不加入默认方法或正式矩阵，也不产出 `strict_*_speedup`。CPU 对照覆盖异长双请求成块、多位置读出、随机拒绝以及 EOS，但只比较调度轨迹；实际 Ouro checkpoint 的逐位置 logits 差分和 Triton 元数据验收使用 `RECURRENT_PACKLOOP_OURO`。

## EOQ 调度验收

`PackLoopEOQ` 通过共享 `Runtime` 的批级调度接口按整批快照作决定。空计划表示单个请求在等，不会把整批拆成串行 forward。成本回调以活跃请求的已提交上下文长度和当前浅层宽度为输入，返回这一批的 `F_n/F_w`（秒）。估计量按附录 C 更新；第一个 pass 用 pipeline 建立 `τ̄`，`a` 初始取 1，`κ` 用附录给出的先验。丢弃率按因改写失效的已执行深层 cell 统计。若门槛卡住了整个批、没有别的工作可执行，则强制放行首深层，避免等待一个不可能发生的 pass。上述冷启动和全批停滞保护是实现约定。

CPU 测试注入已知成本，覆盖 0.4 切换、非整数批均值门槛、3/8 行宽变化、超时、全批尾排空和丢弃计量，并与独立 AR 比较输出。小型 Ouro 张量模型另验证实际 KV 槽回收，该测试走拆行参考执行器。

### 设备校准与验收

[校准入口](../bench/recurrent/packloop_calibrate.py) 使用独立 `ModelRunner`、合成 KV 和 query。按固定布局构建异长 EXTEND 同款 Triton metadata 后，捕获整个循环块的 attention；绕过投影且禁用写 KV。每个布局默认回放 20 次，记录全循环、浅层和宽块三个原始时间。`F_n` 为全循环减浅层，`F_w` 为 `Q` 宽的深层耗时。`d>1` 诊断将首 `d` 轮视为浅层，不宣称是论文 Ouro 的 `d=1` 校准。

```bash
CUDA_VISIBLE_DEVICES="$free_gpu_uuid" HF_HUB_OFFLINE=1 \
"$assets/.venvs/loopspec/bin/python" -m bench.recurrent.packloop_calibrate \
  --model ouro-1.4b --model-root "$assets/models" \
  --batches 1 2 4 --contexts 1 128 256 512 --widths 3 8 --block 8 \
  --output results/packloop_calibration/ouro14_fp16_smoke.json
```

[校准表](../bench/recurrent/packloop_calibration.py) 验证模型清单、物理 GPU、精度、后端与调度参数，插值严格限制在已测范围。异长请求以同 batch 的各长度估计取平均，是待在独立异长批上验证的近似。设备计时的 `τ̄` 从前向开始记录到 logits 准备好、不含主机采样回传；事件按顺序非阻塞读取，CUDA 未完成的轮次不混入宿主机耗时。历史端到端计时仍用宿主机墙钟。

本地已验证公式、插值、校准表校验和事件队列。2026-11-30，A800 GPU 4 的 `RECURRENT_PACKLOOP_CALIBRATION_OURO` 测试验证了 CUDA Graph 不写 KV，adaptive packed EOQ 两请求的输出与共享 AR 匹配。随后独立生成 `B=1/2/4`、前缀 `8/64/256/512` 的校准表；统一配对诊断中，packed/split 各通过两组异长 `B=4`、32-token 输入，每组同时匹配共享和 HF AR。试跑只触发 `pipeline`，未在真实 GPU 观察 EOQ 阻塞或超时释放。两种布局使用各自实测轮时，不是锁定准入轨迹的布局消融。正式入口仍关闭，待独立负载扫描 `w_n`、覆盖更多准入机制和完整 A800 档位。
