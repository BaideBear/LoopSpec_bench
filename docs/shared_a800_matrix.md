# A800 统一性能矩阵

**状态：** 已实现冻结输入检查、全方法正确性和配对计时入口；尚无通过完整双 AR 门槛的正式计时结果。旧的原生、共享工程试跑和 LoopFill 论文数字均不进入这张表。

LoopCache M2/M3 和校准后的 PackLoop packed/split 已接入同一配对入口。2026-11-30 在 A800 GPU 4 上，两组 Ouro-1.4B `B=4` 异长输入各生成 32 token：四种诊断均真正同轮推进 4 条请求，合计 8 个配对匹配共享与独立 AR。Huginn-3.5B 的两组 `B=2`、32-token 输入，M2/M3 共 4 个配对匹配共享 AR，2 个配对通过双 AR；另两对均因共享 AR 在 `gsm8k:0` 的第 21 个 token 与 HF AR 不同而失败。原始诊断在集群 `/gx/LoopSpec_bench_pairs.fTU29LM5/repo/results/paired_diagnostics/`。诊断不发布严格倍率，不纳入正式矩阵。`setup.method_draft_depths` 记录各方法实际草稿深度；`setup.draft` 是矩阵选定的档位。

## 档位与输入

共同档位为 **外部请求数 `B = 1/2/4/8/16/32/64`**。WaveFront 附录 B 图 5 到 `64`（固定接受率对照，非真实草稿主表）；LoopFill 表 7 为 `1/2/4/8/16`；LoopCache 图 11 在 4K 上下文扫到 `32`；PackLoop §5 和图 3 主网格扫到 `64`，附录 E 的 `128–192` 是 H100 额外测试，不进 A800 主表。LoopSpec 附录 D 的 effective batch 指同次前向的内部活跃分支数，不是外部请求数；CopyLoop 的候选链宽度也不作为外部档位。两者都跑相同的 A800 档位。这些档位不改变各论文的上下文、采样和计时协议。

来源：[WaveFront](https://arxiv.org/pdf/2609.23033)、[LoopSpec](https://arxiv.org/html/2609.17184)、[CopyLoop](https://arxiv.org/pdf/2610.38822)、[LoopCache](https://arxiv.org/pdf/2611.24301)、[LoopFill](https://arxiv.org/html/2611.19649v1)、[PackLoop](https://arxiv.org/pdf/2611.30205)。

| 面板 | 同一模型每档位的样本 | 用途 |
| --- | --- | --- |
| 历史原样 | GSM8K、MATH-500、HumanEval 各 5 道历史题。同一题的 `B` 个副本具有独立请求状态；共 15 组。 | 回归历史 A800 结果；明确标注为同题副本，不以此评估自然请求多样性。 |
| 独立扩样 | 同三套数据各按历史版本与顺序取前 128 条；旧题沿用逐模型 canonical token IDs。同一组的 `B` 条输入不同，不跨数据集分组；每个档位完整覆盖 384 条，`B=64` 时每个数据集两个不相交组。 | 真正的固定 batch 横比；不替代独立的连续到达/closed-loop 测试。A800 已固定扩样输入，独立 HF AR 的输出待生成。 |

模型是 Ouro-1.4B/2.6B（4 循环，FP16，草稿深度 1、2）和 Huginn-3.5B（32 循环，BF16，同套位置初始化库和 deterministic 内核，草稿深度 8、16）。在固定 128 输出、greedy、五次测量重复下比较 WaveFront、LoopSpec 单/双提议、CopyLoop、LoopCache 1/2/3、LoopFill 和 PackLoop。各算法专用参数应在独立开发集固定；例如 LoopFill 的浅深度是 Ouro `(1,2)`、Huginn `(4,8)`，不受矩阵的单草稿深度字段影响。固定配置出现在两个深度面板时，不作两种独立调参结果。历史面板和固定批扩样面板的 LoopFill 均从 local-only 历史配置开始；在线历史另测。

## AR 与验收

- 唯一性能分母是共享 SGLang `ModelRunner` 上同模型、同精度、同输入、同 `B`、同预算、同后端和同物理 GPU 的全深度 `ar`。每个方法在同一进程内与该实现交替计时，保留每次 AR 原始时间；不从历史报告抄一个分母，也不把独立 HF 参考的耗时作为分母。
- 两臂都要和独立 HF AR 的固定长度 token 对齐，且两臂也要互相对齐。若某次配对不严格一致，记录首个差异和原始性能，不填严格加速比；不能把该配对删掉再代表整格。待发布时分数据集报告覆盖数、配对通过率、端到端与 decode-only 吞吐/倍率、TTFT、TPOT 与峰值显存；置信区间以历史原题或独立 prompt 组重抽样，不能将副本或重复视为独立样本。
- 正式入口要求每个 arm 至少有一次包含全部 `B` 个外部请求的实际循环 forward；候选位置数不是 `B`。记录最大同轮请求数、跨请求 forward 数和候选宽度。不用串行拆批填缺失档；显存超限、数值不一致或算法不支持须单独列明。`setup.arena` 分别记录映射行数和逻辑 KV 槽数。PackLoop 的候选链不按前向行数重复预留 KV；Huginn 的不同物理层可以重用槽编号，同一 coda 层的不同读出深度仍用不同地址。
- LoopFill 的 L20X BF16 decode-only 加速比及 SpecBench temperature 1.0 连续吞吐仍是独立复验；PackLoop 的上下文/持续并发、LoopCache 4K+ 和 WFD 强制接受率也单列，不用历史短输入的结果验证其绝对性能。

## 运行入口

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

如 SGLang 默认显存规划给出的 KV 池不足，可在独占 GPU 验证工作区余量后设 `--sglang-memory-fraction`，并在该档的正确性和计时使用同一值。该选项只改变 SGLang 的静态显存预算，不改变 batch、KV 精度或分配不足时的失败条件。

2026-11-30 的 Huginn 独立 `B=32` 容量诊断：默认预算只给出 300,716 个槽；`0.86` 给出该矩阵档所需的 368,896 个槽。用最重的冻结请求组各生成 6 token 时，五条路径均真正推进 32 条请求，PyTorch 峰值约 65.85 GiB（含权重和工作区）。LoopFill、LoopCache M3 和固定 PackLoop split 匹配共享 AR；固定 packed 有两条差异。此诊断不是 128-token 正式正确性测试或加速比。

加 `--correctness-only --packloop-calibration "$calibration" --packloop-narrow-at "$threshold"` 检查该档位的全部冻结样本，一组只计算一次共享 AR。该模式覆盖矩阵所有方法，其中 PackLoop 分别检查已校准的 packed 与 split 路径。校准必须匹配实际 GPU 和引擎，并覆盖该档位的上下文长度及宽度。输出 `kind=shared_a800_correctness`：含每请求输入和输出哈希、相对 HF 和共享 AR 的首个差异（从零计数）、完整批次证据及 PackLoop 宽度与准入计数。完整执行后如有 token 差异或未达到完整 `B`，保存 `status=mismatch` 并以状态码 1 退出。

`bench.recurrent.packloop_calibrate` 生成双布局版本的校准：packed 用 Triton `EXTEND`，split 用 `DECODE`；两臂各自测 pipeline 和深层块的 attention 成本，均读取预初始化的 KV，关闭写回。冻结矩阵拒绝旧版共用 `EXTEND` 成本表。校准示例（Ouro-1.4B、历史 `B<=4`，同一物理卡）：

```bash
CUDA_VISIBLE_DEVICES="$free_gpu_uuid" "$assets/.venvs/loopspec/bin/python" \
  -m bench.recurrent.packloop_calibrate --model ouro-1.4b --model-root "$assets/models" \
  --draft-depth 1 --batches 1 2 4 --contexts 8 64 256 576 --output "$calibration"
```

其他模型、草稿深度和 GPU 分别标定；更大档位或更长输入须扩展网格。Huginn 加 `--deterministic --huginn-backend-root "$assets/local/huginn_backends/loopspec"`。该 attention-only 校准不选择 `w_n`，也不输出吞吐倍率。

正式阈值用 `bench.recurrent.packloop_width --assets "$assets" --calibration "$ouro14_depth1_calibration" --max-batch 64 --output "$sweep"` 在同一张卡上扫参。成本网格须覆盖 `B=1…64` 和上下文 `256…1055`。开发题和上下文填充均来自冻结 MATH-500 后的样本；256／1024 两档使用同一批题，固定 32 输出 token，宽度 3 和 8 交替测量，均须匹配共享 AR。仅当宽度 3 的配对中位耗时比在两档上下文和所有更高已测 batch 都小于 1 时，才从该 batch 切换；无交叉则在已测范围保持宽度 8。这是本 A800 固定批实现的选参规则，与论文持续到达设置分开报告。要生成可用于计时的正确性报告，使用 `--packloop-width-sweep "$sweep"` 替代手工阈值，正式计时复用同一文件。

若任一轮出现 token 分歧，扫参以状态码 1 退出，并写入 `status=mismatch` 的诊断文件，记录批大小、上下文、宽度以及每条分歧请求的首个不同 token（索引从零开始）。失败文件不含阈值或耗时，不能用于正式计时。

正式计时把 `--correctness-only` 换为 `--verified-correctness "$verified_result"`，其余设置保持不变，另选输出文件。入口核对所有样本与方法、实际完整 `B`、每条 token 哈希、代码和 GPU 身份、校准和调度参数；部分通过不能替代整个档位。PackLoop 正式配对使用 packed，split 仅作正确性对照。PackLoop 阈值随校准固定并记录，调参不得使用正式测评结果；这不等同于复现论文的 `w_n`。测速会重新验证每对输出，保存原始延迟与输出哈希，不生成逐对或通过子集的严格倍率；完整档位才能用于后续聚合。

单个档位可用 `python -m bench.recurrent.a800_summary --assets "$assets" --correctness "$verified_result" --timing "$timing" --output "$summary"` 在 CPU 上汇总。独立扩样另传计时用的 `--reference`。汇总重新核对冻结参考、资格文件和所有重复；缺失配对或 token 不一致时，只报告覆盖数，不给任何该档位的性能数字。完整档位按方法和数据集输出 TTFT、TPOT、峰值显存、整批输出吞吐、decode 吞吐及相对共享 AR 的两种倍率。时间先按请求组取重复中位数；倍率为同一组集的 AR 总时间除以方法总时间。区间按请求组配对重抽样 1000 次，单组不估区间；少数组的区间不宜外推。

独立诊断用 `--methods loopcache2 loopcache3`；默认 `--loopcache-cyclic-profile matrix` 采用本矩阵的草稿档位，`upstream-tuned` 采用原实现选定的模型参数。输出明确标记 `fixed_active_compaction`，不能直接当作原生固定形状 Graph 的速度。PackLoop 独立诊断用 `--methods packloop_adaptive_packed packloop_adaptive_split --packloop-calibration "$calibration" --packloop-narrow-at 4`。两种布局按自身轮时作 EOQ 决策，配对结果记录校准和准入轨迹；诊断阈值不是论文 `w_n` 的校准结果。
