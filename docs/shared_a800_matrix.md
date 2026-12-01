# A800 统一性能矩阵

**状态（2026-11-30）：** `native-packloop` 同一旧版执行指纹已验收 **6/84** 档：Ouro-1.4B 历史面板、草稿档位 1 的 [B=1](benchmarks/shared_sglang_20261129/native_ouro14_historical_b1.md)、[B=2](benchmarks/shared_sglang_20261129/native_ouro14_historical_b2.md)、[B=4](benchmarks/shared_sglang_20261129/native_ouro14_historical_b4.md)、[B=8](benchmarks/shared_sglang_20261129/native_ouro14_historical_b8.md)、[B=16](benchmarks/shared_sglang_20261129/native_ouro14_historical_b16.md) 和 [B=32](benchmarks/shared_sglang_20261129/native_ouro14_historical_b32.md)。共 4050/4050 个计时配对通过双 AR 验收。[`unified-decode` 对照](benchmarks/shared_sglang_20261129/unified_decode_control.md)独立计为 1/84；不同执行指纹、旧框架、工程试跑和论文数字不计入上述覆盖。

应用 CopyLoop 分链提交等修正的新版执行源码另算一组。截至 2026-12-02，已严格验收 **13/84** 档：Ouro-1.4B 历史面板、深度 1 的 [B=1 复测](benchmarks/shared_sglang_20261129/native_ouro14_historical_b1_rerun.md) 和 [B=64](benchmarks/shared_sglang_20261129/native_ouro14_historical_b64.md)，深度 2 的 [B=1](benchmarks/shared_sglang_20261129/native_ouro14_d2_historical_b1.md)、[B=2](benchmarks/shared_sglang_20261129/native_ouro14_d2_historical_b2.md)、[B=4](benchmarks/shared_sglang_20261129/native_ouro14_d2_historical_b4.md) 和 [B=8](benchmarks/shared_sglang_20261129/native_ouro14_d2_historical_b8.md)，以及 Ouro-2.6B 历史面板、深度 1 的 [B=1](benchmarks/shared_sglang_20261129/native_ouro26_d1_historical_b1.md)、[B=2](benchmarks/shared_sglang_20261129/native_ouro26_d1_historical_b2.md)、[B=4](benchmarks/shared_sglang_20261129/native_ouro26_d1_historical_b4.md)、[B=8](benchmarks/shared_sglang_20261129/native_ouro26_d1_historical_b8.md) 和 [B=16](benchmarks/shared_sglang_20261129/native_ouro26_d1_historical_b16.md)，深度 2 的 [B=1](benchmarks/shared_sglang_20261129/native_ouro26_d2_historical_b1.md) 和 [B=2](benchmarks/shared_sglang_20261129/native_ouro26_d2_historical_b2.md)。这 13 档共 **8,775/8,775** 个计时配对通过双 AR 验收。不同源码指纹的原始结果分别保留；不能在同一模型的表内混算。

Ouro-1.4B 历史面板、草稿档位 1 的[总体加速折线图（PNG）](benchmarks/shared_sglang_20261129/native_ouro14_d1_batch_speedup_rerun.png)同时给出端到端与仅解码倍率。三数据集先各自按请求组取重复耗时中位数，再汇总两臂耗时求比，不平均各数据集倍率。实心 `B=1/64` 是本轮验收档，空心 `B=2/4/8/16/32` 为旧执行指纹，只作对照。不同执行指纹不连线。[数值与执行指纹（CSV）](benchmarks/shared_sglang_20261129/native_ouro14_d1_batch_speedup_rerun.csv) · [原图](benchmarks/shared_sglang_20261129/native_ouro14_d1_batch_speedup.png)。[草稿档位 2 的部分折线图（PNG）](benchmarks/shared_sglang_20261129/native_ouro14_d2_batch_speedup_through_b8.png)按相同统计口径展示 `B=1/2/4/8`，每档对比同一物理卡的 AR，其余档位留空。[PDF](benchmarks/shared_sglang_20261129/native_ouro14_d2_batch_speedup_through_b8.pdf) · [CSV](benchmarks/shared_sglang_20261129/native_ouro14_d2_batch_speedup_through_b8.csv)。

LoopCache M2/M3 和校准后的 PackLoop packed/split 已接入同一配对入口。2026-11-30 在 A800 GPU 4 上，两组 Ouro-1.4B `B=4` 异长输入各生成 32 token：四种诊断均真正同轮推进 4 条请求，合计 8 个配对匹配共享与独立 AR。Huginn-3.5B 的两组 `B=2`、32-token 输入，M2/M3 共 4 个配对匹配共享 AR，2 个配对通过双 AR；另两对均因共享 AR 在 `gsm8k:0` 的第 21 个 token 与 HF AR 不同而失败。原始诊断在集群 `/gx/LoopSpec_bench_pairs.fTU29LM5/repo/results/paired_diagnostics/`。诊断不发布严格倍率，不纳入正式矩阵。`setup.method_draft_depths` 记录各方法实际草稿深度；`setup.draft` 是矩阵选定的档位。

## 档位与输入

共同档位为 **外部请求数 `B = 1/2/4/8/16/32/64`**。WaveFront 附录 B 图 5 到 `64`（固定接受率对照，非真实草稿主表）；LoopFill 表 7 为 `1/2/4/8/16`；LoopCache 图 11 在 4K 上下文扫到 `32`；PackLoop §5 和图 3 主网格扫到 `64`，附录 E 的 `128–192` 是 H100 额外测试，不进 A800 主表。LoopSpec 附录 D 的 effective batch 指同次前向的内部活跃分支数，不是外部请求数；CopyLoop 的候选链宽度也不作为外部档位。两者都跑相同的 A800 档位。这些档位不改变各论文的上下文、采样和计时协议。

来源：[WaveFront](https://arxiv.org/pdf/2609.23033)、[LoopSpec](https://arxiv.org/html/2609.17184)、[CopyLoop](https://arxiv.org/pdf/2610.38822)、[LoopCache](https://arxiv.org/pdf/2611.24301)、[LoopFill](https://arxiv.org/html/2611.19649v1)、[PackLoop](https://arxiv.org/pdf/2611.30205)。

| 面板 | 同一模型每档位的样本 | 用途 |
| --- | --- | --- |
| 历史原样 | GSM8K、MATH-500、HumanEval 各 5 道历史题。同一题的 `B` 个副本具有独立请求状态；共 15 组。 | 回归历史 A800 结果；明确标注为同题副本，不以此评估自然请求多样性。 |
| 独立扩样 | 同三套数据各按历史版本与顺序取前 128 条；旧题沿用逐模型 canonical token IDs。同一组的 `B` 条输入不同，不跨数据集分组；每个档位完整覆盖 384 条，`B=64` 时每个数据集两个不相交组。 | 真正的固定 batch 横比；不替代独立的连续到达/closed-loop 测试。三模型的独立 HF AR 参考已齐备；正式计时仍要求共享 AR 与所有方法通过验收。 |

模型是 Ouro-1.4B/2.6B（4 循环，FP16，草稿深度 1、2）和 Huginn-3.5B（32 循环，BF16，同套位置初始化库和 deterministic 内核，草稿深度 8、4）。深度 4 替换了原计划的深度 16（两个面板共 14 档）；外部 batch `B=16` 保留。后续优先级为 Huginn-3.5B / 8 → Ouro-2.6B / 1 → Ouro-1.4B / 2 → Ouro-2.6B / 2 → Huginn-3.5B / 4。

在固定 128 输出、greedy、五次测量重复下比较 WaveFront、LoopSpec 单/双提议、CopyLoop、LoopCache 1/2/3、LoopFill 和 PackLoop。Huginn 的 LoopSpec 双提议在深度 4 档为 `(4,8)`，深度 8 档继续用 `(8,16)`。LoopFill 的浅深度固定为 Ouro `(1,2)`、Huginn `(4,8)`，不受矩阵的单草稿深度字段影响。固定配置出现在两个深度面板时，不作两种独立调参结果。历史面板和固定批扩样面板的 LoopFill 均从 local-only 历史配置开始；在线历史另测。

既有产物保留原矩阵摘要。审计只为未改动的档位接受前一版摘要，不放宽执行源码、数据集、独立参考或同卡配对的校验。旧深度 16 记录不计入新矩阵。

## AR 与验收

- 唯一性能分母是共享 SGLang `ModelRunner` 上同模型、同精度、同输入、同 `B`、同预算、同后端和同物理 GPU 的全深度 `ar`。每个方法在同一进程内与该实现交替计时，保留每次 AR 原始时间；不从历史报告抄一个分母，也不把独立 HF 参考的耗时作为分母。
- **逐 token 一致**：两臂互相对齐，也与独立 HF AR 的固定长度 token 对齐。若某次配对不严格一致，保留首个差异和原始计时，不填严格加速比。待发布时分数据集报告覆盖数、配对通过率、端到端与 decode-only 吞吐/倍率、TTFT、TPOT 与峰值显存；置信区间以历史原题或独立 prompt 组重抽样，不能将副本或重复视为独立样本。
- **kernel 精度漂移已归因**：算正确性通过，覆盖和倍率单列，不算逐 token 一致。在原物理卡上固定整批输入、权重、首错前缀及可见历史 K/V，只替换一个计算算子，在同一位置复现 token 翻转。当前自动汇总只接受方法匹配共享 AR、两者共同偏离 HF 的已归因情形。若方法偏离共享 AR，另用固定 logits 核对候选、接受/拒绝、提交、回滚和 KV 语义，并单独审查同前缀的算子证据，不能自动放行。性能仍用原始未干预的完整配对及同卡共享 SGLang AR 作分母；不筛掉分歧配对来算整档倍率。见 [Huginn 漂移诊断](benchmarks/shared_sglang_20261129/huginn.md)。
- **尚未归因或算法不等价**：方法与共享 AR 一致但一起偏离 HF，只说明分歧已出现在共用的模型执行路径，不能据此认定是 kernel 精度问题。证据不足标为待归因；候选、提交、回滚或 KV 语义错误标为算法不等价。两类均不计入已验收覆盖，也不发布该档倍率；可以继续采集完整计时和重放证据。
- 正式入口要求每个 arm 至少有一次包含全部 `B` 个外部请求的实际循环 forward；候选位置数不是 `B`。记录最大同轮请求数、跨请求 forward 数和候选宽度。不用串行拆批填缺失档；显存超限、数值不一致或算法不支持须单独列明。`setup.arena` 分别记录映射行数和逻辑 KV 槽数。PackLoop 的候选链不按前向行数重复预留 KV；Huginn 的不同物理层可以重用槽编号，同一 coda 层的不同读出深度仍用不同地址。
- LoopFill 的 L20X BF16 decode-only 加速比及 SpecBench temperature 1.0 连续吞吐仍是独立复验；PackLoop 的上下文/持续并发、LoopCache 4K+ 和 WFD 强制接受率也单列，不用历史短输入的结果验证其绝对性能。

## 运行入口

`scripts/run_shared_a800_cell.py` 可在固定快照和一张空闲物理卡上顺序运行预检、PackLoop 校准、正确性、计时和汇总。`--dry-run` 只打印命令；`--preflight-only` 只检查共享 AR。`--calibration` 与 `--width-sweep` 可复用同卡已有文件，子命令仍正常核对模型、引擎、数值配置和网格。驱动和运行中的子进程共同持有 GPU 与输出目录锁，防止重复派发写同一个档位。结果目录内的 `pipeline.json` 保存执行命令与已完成产物的摘要；同参数重启时，正在运行或失败的 benchmark 阶段由原 checkpoint 校验并续跑。默认严格入口遇到逐 token 不一致会停止；`--drift-collection` 则继续采集原始配对和首错证据，不直接发放正确性资格或倍率。

从 A800 `/gx` 下新建并固定提交的工作树运行只读预检。历史源来自旧项目，只读，不修改其数据、环境或结果：

```bash
assets=/data0/bjh/LoopSpec_bench
"$assets/.venvs/loopspec/bin/python" -m bench.recurrent.matrix --assets "$assets"
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" "$assets/.venvs/wfd/bin/python" -m bench.recurrent.matrix \
  --assets "$assets" --write-cohort "$PWD/results/shared_a800_inputs/cohort.json"
```

预检校验 canonical 样本文件、五个 reference 文件及其 job 清单的 SHA-256、checkpoint 标识、上下文、种子和原始 input IDs；输出两个面板共 84 个计划单元，不启动 CUDA。`--write-cohort` 还会核对原始数据文件、扩样哈希以及每个模型逐数据集的 prompt 去重与上下文上限。

独立 AR 输出沿用 `bench.worker` 的 `reference`。可用已冻结的 cohort 生成三个可续跑任务：

```bash
"$assets/.venvs/loopspec/bin/python" -m bench.recurrent.matrix --assets "$assets" \
  --cohort "$cohort" --write-reference-jobs results/shared_a800_references
CUDA_VISIBLE_DEVICES="$free_gpu_uuid" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$assets/.venvs/wfd/bin/python" -m bench.worker \
  --job results/shared_a800_references/reference_ouro-1.4b_expanded.job.json
```

任务使用历史精度、全循环、种子和上下文，读取冻结 token IDs，并核验 cohort 及 checkpoint 清单。不将 HF 参考的耗时用于倍率。正确性和计时均使用 `bench.recurrent.benchmark`，传 `--a800-assets "$assets" --executor sglang_model_runner --loopfill-index indexed` 和模型、batch、草稿深度、模型根目录、新输出文件；Huginn 加 `--deterministic`。`--workload historical` 不另传参考；`--workload independent` 必须传完整扩样 `--reference`（带 job 清单），逐条核对参考的输入 IDs。

2026-11-30 已独立核验三套 HF 参考：每个模型 384/384 条均覆盖冻结输入，且与历史面板重叠的 15 条输出逐 token 一致。三套 JSONL 的 SHA-256 分别为 Ouro-1.4B `862b7015725e22592944c02b73f5b8ee34408a0a6ea2bd6145fd525e4f770af7`、Ouro-2.6B `59b6c6803f2e6cbb69b79cde3f0d408af63a13417b76e3ba09ab7780f49cb639`、Huginn-3.5B `7b9e1c4863d0417837198de121cd6df71810640f9c99b4491b259f6fc9c20921`。

独立档位的启动器在占卡前校验参考及 job 清单、冻结输入覆盖和历史重叠题的输出。`--dry-run` 也运行这些检查；通过只表示参考可以用于该档，不表示 SGLang AR 已逐 token 对齐。

如 SGLang 默认显存规划给出的 KV 池不足，可在独占 GPU 验证工作区余量后设 `--sglang-memory-fraction`，并在该档的正确性和计时使用同一值。该选项只改变 SGLang 的静态显存预算，不改变 batch、KV 精度或分配不足时的失败条件。

2026-11-30 的 Huginn 独立 `B=32` 容量诊断：默认预算只给出 300,716 个槽；`0.86` 给出该矩阵档所需的 368,896 个槽。用最重的冻结请求组各生成 6 token 时，五条路径均真正推进 32 条请求，PyTorch 峰值约 65.85 GiB（含权重和工作区）。LoopFill、LoopCache M3 和固定 PackLoop split 匹配共享 AR；固定 packed 有两条差异。此诊断不是 128-token 正式正确性测试或加速比。

Huginn 可选 `--huginn-compact-kv`：在同一 SGLang Triton 路径中，prelude 层仅分配一个时间线，recurrent 层保留全部 32 个，coda 层仅分配启用的读出深度。该配置必须在正确性与计时保持一致，PackLoop 校准也须加同一选项。按冻结批次和 BF16 层形状核算，独立 `B=64` 的 KV 从约 113.34 GiB 降至 61.10 GiB，历史 `B=32` 从约 100.71 GiB 降至 54.29 GiB；历史 `B=64` 仍约 108.58 GiB。以上只计 KV，不计权重、映射表或算子工作区；紧凑模式的该档尚须实测。

可选 `--huginn-share-prompt-kv` 仅用于确定性 Huginn 历史面板。相同 prompt 和读出布局的副本共享只读 prompt KV，但分别推进和提交生成 token。共享 AR 与所有方法使用同一模式，正确性和计时逐 arm 核验共享次数及完整解码批。此模式改变了预填充工作量，其端到端数据应与无共享结果分开报告；独立面板、采样和分块预填充不使用该选项。与紧凑池同时启用时，历史 `B=64` 保持 8,128 个映射行，按冻结输入估算需要 11,776 个逻辑槽和约 31.96 GiB KV；此处仍须 A800 上的逐 token 对照和实际峰值验证。

加 `--correctness-only --packloop-calibration "$calibration" --packloop-narrow-at "$threshold"` 检查该档位的全部冻结样本，一组只计算一次共享 AR。该模式覆盖矩阵所有方法，其中 PackLoop 分别检查已校准的 packed 与 split 路径。校准必须匹配实际 GPU 和引擎，并覆盖该档位的上下文长度及宽度。输出 `kind=shared_a800_correctness`：含每请求输入和输出哈希、相对 HF 和共享 AR 的首个差异（从零计数）、完整批次证据及 PackLoop 宽度与准入计数。完整执行后如有 token 差异或未达到完整 `B`，保存 `status=mismatch` 并以状态码 1 退出。

新模型或数值配置可先将 `--correctness-only` 替换为 `--a800-ar-preflight`，并去掉 PackLoop 校准和阈值参数。预检仍使用该档位的冻结请求组、128 token、完整批要求和按矩阵方法配置的 KV 池与 Huginn coda 地址，只执行共享 AR。产物 `kind=shared_a800_ar_preflight` 可定位基线首次分歧，但即使全通过也不能作为 `--verified-correctness`。

新生成的 Huginn 校准先检查合成均匀 KV 池的最低容量，超过所选卡的物理总显存就拒绝，包括 `--dry-run`。以两种草稿深度的 `B=64` 为例，即使上下文上限分别裁到历史 575、独立 618 token，仅紧凑校准 KV 也需要 96.88、104.02 GiB；A800 单卡为 80 GiB。这不包含模型权重和工作区，也不判断实际异长推理能否运行。此检查不阻止 `--preflight-only`，也不替代已提供校准文件的适用性核验。

`bench.recurrent.packloop_calibrate` 生成双布局版本的校准：packed 用 Triton `EXTEND`，split 用 `DECODE`；两臂各自测 pipeline 和深层块的 attention 成本，均读取预初始化的 KV，关闭写回。冻结矩阵拒绝旧版共用 `EXTEND` 成本表。校准示例（Ouro-1.4B、历史 `B<=4`，同一物理卡）：

```bash
CUDA_VISIBLE_DEVICES="$free_gpu_uuid" "$assets/.venvs/loopspec/bin/python" \
  -m bench.recurrent.packloop_calibrate --model ouro-1.4b --model-root "$assets/models" \
  --draft-depth 1 --batches 1 2 4 --contexts 8 64 256 576 --output "$calibration"
```

其他模型、草稿深度和 GPU 分别标定；更大档位或更长输入须扩展网格。Huginn 加 `--deterministic --huginn-backend-root "$assets/local/huginn_backends/loopspec"`。该 attention-only 校准不选择 `w_n`，也不输出吞吐倍率。

正式阈值用 `bench.recurrent.packloop_width --assets "$assets" --calibration "$ouro14_depth1_calibration" --max-batch 64 --output "$sweep"` 在同一张卡上扫参。成本网格须覆盖 `B=1…64` 和上下文 `256…1055`。开发题和上下文填充均来自冻结 MATH-500 后的样本；256／1024 两档使用同一批题，固定 32 输出 token，宽度 3 和 8 交替测量，均须匹配共享 AR。仅当宽度 3 的配对中位耗时比在两档上下文和所有更高已测 batch 都小于 1 时，才从该 batch 切换；无交叉则在已测范围保持宽度 8。这是本 A800 固定批实现的选参规则，与论文持续到达设置分开报告。要生成可用于计时的正确性报告，使用 `--packloop-width-sweep "$sweep"` 替代手工阈值，正式计时复用同一文件。

候选后端 `--unified-decode-attention` 让原生 DECODE 和 packed EXTEND 使用同一 SGLang Triton attention 归约。DECODE 仍保留单查询索引行，不把 split 改成 packed；共享 AR 和所有方法使用同一后端。复验候选时，校准和 `benchmark` 都须显式加 `--deterministic --unified-decode-attention`，宽度扫参加 `--unified-decode-attention`（自动启用确定性算子）。校准和扫参记录适配器与 kernel 的联合哈希，旧产物不能用于候选后端。冻结样本、精度、128-token 双 AR 门槛不变；候选与原生配置的结果不能合并。

候选后端的 CUDA 回归验证了四种布局的逐元素一致性、校准未改写 KV，以及小批自适应 packed/split 与共享 AR 的 token 一致性。但 Ouro-2.6B `B=8` 的 `gsm8k:14` 是独立 HF 反例：第 41 个输出前缀完全相同，确定性原生 DECODE 对 `1058` 和 `6219` 均给出 `23.015625`，选出 HF 的 `1058`；候选归约把 `6219` 提至 `23.03125`，改变了 argmax。非确定性原生 AR 也在同一位置选 `6219`。此反例不是投机策略出错，仍判为双 AR 检查不通过。原始同前缀日志在集群 `results/ouro26_ar_logit.Cf19YUc6/`。

同日 GPU 7 的 Ouro-1.4B 候选校准和开发集宽度扫参均完成。`B=1/2/4/8/16/32/64`、上下文 256/1024，三次重复共 42/42 个配对均匹配候选共享 AR 且达到完整批。该 GPU、版本与数值配置下的切换点为 `B=64`。集群 `results/unified_packloop_matrix.TGv12qKJ/width.json` 的 SHA-256 为 `18904c50885be17c198ac825933819cb0128aa9db617a97c072646e8ca204077`。该扫参不替代冻结矩阵对独立 HF 的正确性检查。

独立配置 `--native-packloop-attention` 只替换 PackLoop packed forward 的 attention。共享 AR、split 和普通 prefill 保持原生 Triton 路径；packed 每个物理 tile 最多共享两个相邻查询的 KV 读取，只合并原生 split 边界相同的查询，并复用 SGLang 的第二阶段归约。校准和 `benchmark` 都要加 `--deterministic --native-packloop-attention`，宽度扫参加 `--native-packloop-attention`。该选项与 `--unified-decode-attention` 互斥；校准、宽度扫参、正确性证明和计时必须来自同一数值配置。不得复用 GPU 7 的 unified 校准或扫参来验收此配置。

2026-11-30 的 GPU 4 回归中，异长 FP16/BF16 内核输出逐元素匹配原生 DECODE。Ouro-2.6B 的 `gsm8k:8…15` 在同一 `B=8`、128-token 批次中，宽度 3/8 的固定 packed 和 split 均匹配共享 AR 和独立 HF（包括 `gsm8k:14`）；packed 的实际内核调用数分别为 6720/6480，AR 与 split 均为 0。日志保存在集群 `/gx/LoopSpec_bench_native_packloop.pp4m6Az7/repo/results/native_packloop_real.v4U5ism1/run.log`。这只是正确性回归，不是任一正式档位的加速比。

同日 GPU 4 的 Ouro-1.4B 原生算术配置完成 packed/split 各 84 个 attention 校准点。开发集的七个 batch 档位各测两档上下文和三次重复，42/42 配对匹配共享 AR 且达到完整批，宽度切换点为 `B=8`。原始 `width.json` SHA-256 为 `14d9ca1e253c782be3ee60c37711fd82ce6f3f1f4ddfb5d31445c4a262b29054`。这是该 GPU 和配置的开发集结果，不是独立 HF 正确性证明或正式加速比。

若任一轮出现 token 分歧，扫参以状态码 1 退出，并写入 `status=mismatch` 的诊断文件，记录批大小、上下文、宽度以及每条分歧请求的首个不同 token（索引从零开始）。失败文件不含阈值或耗时，不能用于正式计时。

正式计时把 `--correctness-only` 换为 `--verified-correctness "$verified_result"`，其余设置保持不变，另选输出文件。入口核对所有样本与方法、实际完整 `B`、每条 token 哈希、代码和 GPU 身份、校准和调度参数；部分通过不能替代整个档位。PackLoop 正式配对使用 packed，split 仅作正确性对照。PackLoop 阈值随校准固定并记录，调参不得使用正式测评结果；这不等同于复现论文的 `w_n`。测速会重新验证每对输出，保存原始延迟与输出哈希，不生成逐对或通过子集的严格倍率；完整档位才能用于后续聚合。

两种正式入口都在完整样本组结束后保存 checkpoint。中断后在同一张空闲物理卡上重复原命令，加 `--resume` 并保留原 `--output`。续跑校验 checkpoint 摘要和完整配置（含代码、模型、GPU、输入及计时所用的正确性证明），从下一个样本组重新预热；半组不合并，完整组中的不一致仍计为失败。终态或未带 checkpoint 的旧记录不覆盖、不续跑。

根盘空间有限时，正式计时建议使用 `--output results/<cell>/timing.json.gz`；正确性证明仍写为 `.json`。压缩仅在写入完整组的 checkpoint 时发生，计时范围、可恢复性和逐 token 校验不变。汇总和矩阵审计都直接接受压缩或未压缩的计时文件，并记录实际输入文件的 SHA-256。

单个档位可用 `python -m bench.recurrent.a800_summary --assets "$assets" --correctness "$verified_result" --timing "$timing" --output "$summary"` 在 CPU 上汇总。独立扩样另传计时用的 `--reference`。汇总重新核对冻结参考、资格文件和所有重复；缺失配对或 token 不一致时，只报告覆盖数，不给任何该档位的性能数字。完整档位按方法和数据集输出 TTFT、TPOT、峰值显存、整批输出吞吐、decode 吞吐及相对共享 AR 的两种倍率。时间先按请求组取重复中位数；倍率为同一组集的 AR 总时间除以方法总时间。区间按请求组配对重抽样 1000 次，单组不估区间；少数组的区间不宜外推。

`python -m scripts.check_a800_pair_order --assets "$assets" --profile native-packloop --pipeline "$cell" --output "$order_report"` 可检查计时顺序敏感性。只读取完整严格档位，对每道题的五次重复在对数耗时上比较 AR 先跑和方法先跑，再用中间重复对比两侧重复，减少慢变耗时趋势的影响。分别报告 AR、方法和两臂耗时比；固定交替仍可能与非线性时间趋势混杂，不用该对照校正正式倍率。

2026-12-01 对新版七档的 4,725 个严格配对复验。189 个「档位 × 方法 × 数据集」组合中，端到端耗时比的顺序差异绝对值中位数为 0.30%，13 个组合超过 1%。最大组中位数约 2.96%，来自 Ouro-1.4B 深度 1、`B=64` 的 LoopSpec 双草稿（GSM8K）。这不是两个方法之间的差异；对百分点接近的排名，需另做反转起始顺序的同卡对照。原始报告在 `/gx/a800-pair-order.614bvMip/repo/results/order.json`，SHA-256 `745a5964449a73ab3d9b88173631eb5fb901a07b0c2d51f74b74f0328a3bfffc`。

总表覆盖率可用 `scripts/audit_shared_a800.py` 核对。每档传一份证据：用 `--cell CORRECTNESS TIMING` 核对计时配对；尚未计时时，用 `--check RESULT` 核对共享 AR 预检或多方法正确性文件。独立扩样另传 `--reference MODEL HF_JSONL`；每次审计只接受 `--profile` 指定的数值配置。同一模型还须使用相同的执行源码指纹；允许仅改汇总工具，不混入更换运行时版本后的数据。`ar_mismatch` 表示共享 AR 本身未达门槛，`timing_ready` 表示所有方法都通过正确性检查但尚无完整计时；两者都不计为已完成档位。

在同一命令加 `--performance-csv PATH` 可一并导出已验收的速度表。每行对应一个档位、方法和数据集，记录两臂吞吐、TTFT、TPOT、峰值显存及两种加速比与区间，并保留验收档、GPU、执行指纹和原始计时哈希。未完成、部分通过或未归因的档位只出现在覆盖审计中，不写入速度表。覆盖 JSON 记录输出 CSV 的 SHA-256；矩阵尚未跑齐时仍返回状态码 1。

覆盖审计会保留每档的 KV 布局和 prompt KV 共享模式。同一模型同一面板内不能混用启用和未启用共享的档位，也不能混用紧凑池和矩形池；分别做覆盖审计，避免把预填工作量或 KV 布局变动误读为 batch 收益。不同面板可使用适合自身的配置；容量可按档位调整。

同一执行组的后续档位用 `scripts/run_shared_a800_cell.py --execution-anchor "$anchor"` 固定源码。锚点为该模型、同一矩阵和 attention 配置下已完成的正确性或正式计时 JSON（也支持压缩计时文件）。runner 在占用 GPU 和创建结果目录之前就会拒绝源码不一致的运行，并列出变动文件；`--dry-run` 也执行这个检查。正在运行的旧任务使用原入口继续，不修改其快照和恢复清单。

已有同卡、同档位输入的成功 AR-only 预检时可传 `--ar-preflight-proof "$proof"`。runner 会独立复核冻结 token、真实组批、模型、执行指纹、上游版本、运行环境以及目标档位的 KV 池和 coda 深度；变更草稿深度只有在不改变 AR 几何时才允许。该选项只省掉重复的单独 AR 预检，仍需为目标档位运行完整多方法正确性检查及五次同卡配对。`--dry-run` 也会验证证明并读取该物理卡 UUID，但不占卡。先前已完成的档位和计时不因此复用或合并。

独立诊断用 `--methods loopcache2 loopcache3`；默认 `--loopcache-cyclic-profile matrix` 采用本矩阵的草稿档位，`upstream-tuned` 采用原实现选定的模型参数。输出明确标记 `fixed_active_compaction`，不能直接当作原生固定形状 Graph 的速度。PackLoop 独立诊断用 `--methods packloop_adaptive_packed packloop_adaptive_split --packloop-calibration "$calibration" --packloop-narrow-at 4`。两种布局按自身轮时作 EOQ 决策，配对结果记录校准和准入轨迹；诊断阈值不是论文 `w_n` 的校准结果。
