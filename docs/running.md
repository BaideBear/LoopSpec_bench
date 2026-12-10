# 原生框架 Benchmark 运行说明

用户已授权构建并运行。原论文代码保留在固定版本 submodule 中；`bench/` 提供输入、启动、计时、汇总，以及已记录来源的图执行和 Huginn 初始化适配。

## 已提交的实验摘要

- [NVIDIA T4 四方法实验总结](t4_benchmark_summary.md)：保留 T4 的历史测量与一致性标记。
- [NVIDIA A800 四方法实验总结](a800_benchmark_summary.md)：A800 主比较、完整表格和审计摘要。

A800 当前依赖快照在 `configs/environments/`；T4 原提交的快照归档在 `configs/environments/t4/`。两套后端不同，不用于推断纯硬件倍率。

## WFD 真实生成 CUDA Graph 增量实验

Ouro-1.4B/2.6B、深度 1/2、batch=1 的四方法首 token 延迟已补测完成，见 [TTFT / TPOT 报告](a800_benchmark_summary.md#latency)。所有 prefill 仍为 eager；TTFT 包含首 token 之前的耗时，TPOT=(完整请求时间−TTFT)/127。服务方法采用客户端 SSE 时间，进程内方法采用 engine 时间。可选配置是 `configs/latency_ouro.json`，执行入口是 `scripts/run_latency_ouro_full.sh`；结果不替代历史吞吐矩阵。

Huginn 与 HumanEval 的扩展协议见 [扩展实验](#huginn-humaneval)。Huginn 的严格参考序列差异保留在报告中，性能数据按诊断结果解释。

已新增可选的 `configs/wfd_cuda_graph.json`，当前支持 batch=1、Ouro-1.4B/2.6B、固定完整四循环的 greedy 生成。核心 R 计算使用 CUDA Graph，继续调用原生真实接受、拒绝和回滚调度器。默认主矩阵及历史结果保持原来的 eager 配置。

实测 360 条交替 A/B 请求：graph 与相同计算路径 eager 的 120 对输出和接受计数全部一致；图重放相对该对照加速 3.11–3.45×，另列相对原始 eager 的总变化。首次捕获时间单列；不以作者 exp5 的强制接受实验替代真实生成。配置、限制和完整表格见 [WFD CUDA Graph 报告](a800_benchmark_summary.md#wfd-cuda-graph)。

## 当前主评测：原生优化路径

2026-11-25 的主矩阵已完成：32 个支持配置全部执行成功，16 个配置原生不支持。2600 条测量记录、640000 个输出 token、模型与数据哈希及四套环境依赖均通过结构审计。64 个已测配置/数据集结果中，44 个通过严格序列校验，20 个保留差异并排除出有效排名。详见本机 [比较报告](../results/a800_20261125/comparison_native/report.md)、[统计表](../results/a800_20261125/comparison_native/comparison.csv) 和 [审计](../results/a800_20261125/comparison_native/audit.json)。每数据集仅 5 题，属于固定长度性能诊断。

主配置为 `configs/native_matrix.json`，也是 `bench.run` 的默认配置。WFD 选作者默认的 `torch` 后端，使用融合 SDPA/varlen Flash 路径；`sdpa` 是作者的慢速显式 mask/逐序列参考路径，仅作对照。两种配置的原始记录和计时分别保存，不混合为同一种性能结果。

本次主比较固定如下来源：

| 方法 | 后端 | 原始结果目录 |
| --- | --- | --- |
| WFD | 原生默认 `torch`，AR 与投机相同后端 | `results/a800_20261125/full_wfd_torch/main/` |
| LoopCache | 原生 `flash`，method 1 | `results/a800_20261125/full/main/` 中仅 LoopCache 配置 |
| LoopSpec / CopyLoop | 原生默认 `triton`，8192 物理 KV 槽位 | `results/a800_20261125/full_servers_8192/main/` |

各方法使用同一份固定样本、模型 manifest、FP16、四次循环、128 输出 token 和 5 次重复。独立参考统一使用 `results/a800_20261125/full/reference/`。保留原框架的 kernel、调度和 graph 优化，结果反映完整原生系统；不解释为单独算法的纯收益。服务端 client 与进程内 engine 计时保持分栏。

本次运行的汇总与最终审计命令为：

```bash
source scripts/project_env.sh
.venvs/tools/bin/python scripts/collect_comparison.py --watch --native-wfd \
  --server-run full_servers_8192 --output results/a800_20261125/comparison_native
.venvs/tools/bin/python -m bench.finalize --watch --native-wfd
```

输出在 `comparison_native/`：`report.md`、`summary.{json,md}`、`correctness_differences.json`、`comparison.csv`、`analysis.json`、`audit.json` 及吞吐/同框架 AR 加速比的 PNG/PDF 图表。两个 watch 命令分别作为独立进程运行；已有实例时不重复启动。原生 WFD 的短输出/正式运行入口是 `bash scripts/run_wfd_native.sh smoke` 和 `bash scripts/run_wfd_native.sh full`。

重新准备模型时，可用以下入口生成固定 revision 的官方文件元数据、下载并验证权重，不依赖本机未提交的历史 metadata：

```bash
.venvs/tools/bin/python -m bench.assets \
  --data-root "$BENCH_DATA_ROOT" --model-root "$BENCH_MODEL_ROOT" \
  --output "$BENCH_DATA_ROOT/loopspec_bench/fixed_samples.json" \
  --record-model-sources --models ouro-1.4b ouro-2.6b \
  --verify-models ouro-1.4b ouro-2.6b
```

全新复现也可在新的结果目录按 `configs/reference.json` 运行参考，再按 `configs/native_matrix.json` 运行全部方法，最后使用 `bench.report --reference` 汇总。不要在当前已有运行的目录另起 runner；不同配置使用不同目录。

## 环境恢复、SDPA 对照与早期诊断

本节保留环境恢复与早期诊断过程；本机正式执行已完成，当前结果以上文主比较报告为准。迁移到新机器后，请先完成短输出验证，再启动完整矩阵。

当前约定：环境、数据、模型、缓存、临时文件与结果全部保存在项目内，不修改项目外的任何文件（包括不清理共享缓存）。所有安装、下载和运行命令前先执行：

```bash
source scripts/project_env.sh
```

该脚本设置 `BENCH_DATA_ROOT=<项目>/data`、`BENCH_MODEL_ROOT=<项目>/models`，并将缓存、uv 管理的 Python 与临时文件放在项目内。工具环境可使用系统 Python 3.12 创建；uv 可安装到 `.local/bin/`。模型与数据集来源版本固定在 `configs/assets.json`，升级时显式修改版本并使用新的样本 manifest 和结果目录。

当前服务器为 A800。主矩阵使用 WFD 的 `torch` 和 LoopCache 的原生 `flash`；`configs/matrix.json` 及旧 `full/` 中的 WFD 是 `sdpa` 对照。权重下载后使用 `bench.assets.verify_models` 对照官方文件元数据检查大小及 SHA-256，并写入各模型目录的 `benchmark_manifest.json`；worker 在加载模型前要求存在已验证的 manifest。

LoopSpec/CopyLoop 环境需要 `nvidia-cuda-cccl==13.0.85`。安装依赖后执行 `.venvs/tools/bin/python scripts/configure_cuda_toolkits.py`，补齐 pip CUDA toolkit 的 `lib64` 和 `libcudart.so` 兼容链接。全部链接都在项目内。`project_env.sh` 同时设置 `TVM_FFI_CACHE_DIR`，避免 SGLang JIT 默认写入用户主目录；请求使用当前 SGLang API 的 `sampling_seed` 字段。

完成环境安装和权重核验后，可分别运行：

```bash
bash scripts/run_native_benchmark.sh smoke 0,1,2,3,4,5,6,7
# 检查 smoke 的 worker 日志和正确性结果，再执行正式矩阵。
bash scripts/run_native_benchmark.sh full 0,1,2,3,4,5,6,7
```

脚本先检查依赖及 CUDA/Flash SDPA，记录实际依赖与硬件，再运行独立参考、原生矩阵和汇总。结果在 `results/a800_20261125/{smoke,full}/`；不支持、失败和正确性不一致的结果仍须保留。8-token 冒烟结果不能作为正式性能结论。

2026-11-25 先启动的队列为：`full/` 中的 WFD SDPA 对照及原生 LoopCache，`full_servers_8192/` 中的 LoopSpec/CopyLoop；随后以 `full_wfd_torch/` 补齐作者默认优化 WFD 的主比较。原生 `torch` 后端的 12 个 WFD 短输出配置均通过独立参考核验；完整 128-token 测量也已完成。短输出通过不能替代正式结果的完整序列核验。

旧服务队列 `full_servers/` 保留为容量不足的失败诊断：最长固定输入为 418 token，四次循环下输入及 128 输出至少需要 `4*(418+128)=2184` 个物理 KV 槽位，旧配置的 2048 槽位不足。新服务队列使用 `server_max_total_tokens=8192`，逻辑上下文仍为 2048；AR 与投机服务均使用相同物理池容量。不得混合两次配置的计时结果。

`comparison_8192/` 保留以 WFD SDPA 对照为基础的汇总；主比较使用上文的 `comparison_native/`。`execution_finished` 为真仅表示全部 48 个配置已结束（其中 16 个 batch 组合为原生不支持），正确性及排名资格另行核查。旧 `comparison/` 另外保留 2048 槽位服务队列的失败诊断。

独立数值诊断针对 WFD SDPA 对照（不作为原生 torch 主比较的归因），已复现 WFD/Ouro-1.4B、depth=2、batch=1 在 `math500:3` 的分歧：第 123 个输出 token 处，参考 AR 和原生 AR 给 `Therefore`/`Answer` 的 logits 均为 `17.234375`，而投机完整深度路径给 `Answer` 的 logit 为 `17.25`，相差 `0.015625`。原生 AR 与投机序列均复现了原始结果，说明此例对 FP16 舍入敏感；仍保留严格序列失败标签，不能据此认定其他差异都具有相同原因。诊断在空闲 GPU 4 上单独执行，额外同步的耗时不用于性能统计；记录见 `results/a800_20261125/diagnostics/greedy_margin_math500_3.json`。

最终导出命令为 `.venvs/tools/bin/python -m bench.finalize --watch`。它等待完整矩阵结束后，重新核查两个模型的全部 manifest 文件哈希、数据来源与前 5 条固定样本、32 个支持配置的 2600 条请求记录、批大小与输出预算、输入 token 哈希、模型身份、参考覆盖及四套环境的依赖一致性，再在 `comparison_8192/` 导出：

- `audit.json`：逐项审计汇总；运行完成与序列正确性分别记录。
- `comparison.csv`、`analysis.json`：吞吐、请求延迟、同框架 AR 加速比及 95% bootstrap 区间。
- `throughput.{png,pdf}`、`own_ar_speedup.{png,pdf}`：按模型、数据集、batch 和草稿深度比较；序列差异用叉号标记。

先对每题 5 次重复取耗时中位数，再按原始样本 ID 做 1000 次配对 bootstrap；同题重复与 batch 内副本不作为独立样本。主加速比为配对样本中位耗时总和之比，CSV 另保留每题加速比的几何均值。LoopCache 没有合格原生 AR，相关加速比留空；服务端 client 时间与进程内 engine 时间保持分栏。每个数据集仅 5 题，区间不代表全数据集任务能力或稳定排名。工具环境使用 Python 3.12，并包含固定版本的 Matplotlib/NumPy；图表是正式数据齐全后的导出，不以局部结果代替完整比较。

```bash
git submodule update --init --recursive
uv venv --python 3.12 .venvs/tools
uv pip install --python .venvs/tools/bin/python -r configs/environments/tools.txt
```

`configs/environments/` 记录实际安装的依赖版本，供复现与排查使用，不是跨硬件验证的锁文件。当前 A800 上的四套环境均已完成依赖检查和原生推理。各方法需要独立环境：LoopSpec/CopyLoop 使用 Python 3.11，WFD/LoopCache 使用 Python 3.12。可用 `uv venv --python <版本> .venvs/<方法名>` 创建，再用 `uv pip install --python .venvs/<方法名>/bin/python -r configs/environments/<方法名>.txt` 安装。LoopCache 还需 `uv pip install --python .venvs/loopcache/bin/python --no-deps -e third_party/loopcache`。WFD 由 worker 从固定 submodule 直接导入。

新机器应先确认 GPU、驱动、glibc 与上游 wheel 的要求。旧机器的 SGLang 0.5.14 wheel 要求 glibc >= 2.34；宿主机不满足时才使用兼容容器。当前容器启动代码只挂载项目目录，不依赖旧主机的 `/data1` 或用户目录。环境里的解释器和系统运行库必须也能在容器内兼容访问。

模型、数据、环境、缓存和本机实验结果都不包含在 Git 中。迁移时应保留 `fixed_samples.json` 及模型来源记录。默认模型目录为 `models/Ouro-1.4B` 与 `models/Ouro-2.6B`。如果使用旧版本兼容目录 `Ouro-1.4B-bench`，需显式修改配置中的 `model_directories`；其权重链接也必须指向项目内文件。

## T4 历史运行与新增恢复功能

T4 的 32 个可运行配置已全部结束，16 个配置原生不支持；详情见 [T4 摘要](t4_benchmark_summary.md)。其原始数据位于该机器的 `results/main/` 和 `results/reference/`，本机没有这些原始数据，不以本机 A800 结果覆盖 T4 结论。

T4 使用 WFD `sdpa`、LoopCache `math`，其服务端 AR/投机物理 KV 池分别为 2048/4096；A800 主比较使用上文的后端和统一 8192 槽位。T4 需要 `FLASHINFER_USE_CUDA_NORM=1` 避开默认 CuTe norm 的架构限制；worker 会在计算能力低于 8.0 的 GPU 上设置该变量，也可在启动前显式设置。T4 编译器组件版本以 `configs/environments/t4/` 为准，不能用 A800 的快照替代。

已合并 T4 提交的服务日志归档、原生 decode 指标提取和逐请求断点恢复。日志读取位于 HTTP 计时区间外；仅在原生日志的 decode token 数等于输出长度减一时采用 decode 时间。A800 本轮测量发生在这次代码合并之前，其服务端结果没有该 decode 指标，仍保留为空，不追补或改写历史耗时。

恢复时校验配置、模型 manifest、样本、重复编号、输入哈希和输出形状，仅跳过有效的已完成请求；遇到中断留下的最后一条残缺 JSON 时保留之前的完整记录。任务锁阻止同一输出被多个 worker 同时执行；不同任务仍可分配不同 GPU。

## 数据与模型

工具环境为项目内 `.venvs/tools/`。模型与数据目录通过 `scripts/project_env.sh` 设置，再由命令行传入。数据准备复用已有 GSM8K test parquet，下载 MATH-500 test，固定两者原始顺序的前 5 条；完整题目、答案及 manifest 存在项目内的 `data/` 目录。

```bash
.venvs/tools/bin/python -m bench.assets \
  --data-root "$BENCH_DATA_ROOT" --model-root "$BENCH_MODEL_ROOT" \
  --output "$BENCH_DATA_ROOT/loopspec_bench/fixed_samples.json"
```

额外模型可使用同一工具的 `--models ouro-2.6b` 下载。已有且索引中分片完整的 checkpoint 优先复用，模型身份应以实际文件哈希为准。

已有带 `model.safetensors.index.json` 的旧版 1.4B 权重但模型 Python 代码与 Transformers 不匹配时，可加 `--canonical-local ouro-1.4b` 下载官方配置/代码并创建 `Ouro-1.4B-bench`，复用本地权重。该入口要求原始权重有分片索引；全新官方单文件 checkpoint 可直接使用并相应调整 `model_directories`。目录存在不等于权重完整，运行前需确认实际权重文件。

## 实验矩阵

`configs/native_matrix.json` 定义四种原生方法、Ouro-1.4B/2.6B、草稿深度 1/2、用户 batch 1/2/4、greedy、128 个固定输出 token 和 5 次重复；`configs/matrix.json` 保存相同轴的 WFD SDPA 对照设置。固定输出忽略 EOS，是性能诊断，不能作为任务准确率报告。

batch 使用同一固定题目的多个独立副本，确保 WFD 原生 batch 入口要求的等长输入，不引入 padding 语义变化。每份副本计入实际 batch 和输出 token；这是受控重复输入负载，不代表不同题目混合批次。所有方法均采用同一规则。

- LoopSpec/CopyLoop 原生投机服务明确只允许用户 batch=1；较大 batch 写入 `unsupported`，不会以串行循环冒充批处理。
- WFD batch 路径调用原生调度器并传入 `emus=None`，使用真实接受判定；禁止伪造固定接受率。
- LoopCache 使用原生 batch API 的 `options.draft_depth`，固定 method 1。没有公开同路径 AR 时不计算配对加速比。
- 默认按“贪心采样”运行 greedy。若显式扩展 temperature 模式，能力检查会记录原生不支持的组合，不改写策略。

## 规划、运行与恢复

仅生成规划，不加载模型：

```bash
.venvs/tools/bin/python -m bench.run \
  --model-root "$BENCH_MODEL_ROOT" \
  --samples "$BENCH_DATA_ROOT/loopspec_bench/fixed_samples.json" \
  --output results/main
```

加上 `--execute --gpus 1,3` 才开始执行。应事先检查 GPU 占用，不抢占已有任务。每个方法使用 `.venvs/<方法名>/bin/python`；测试阶段可通过 `--methods wfd --tokens 8 --repeats 1` 缩小配置，但必须使用独立输出目录，不能混入正式结果。

可用 `--models ouro-1.4b`、`--depths 1 2`、`--batches 1 2 4` 筛选配置。每个结果目录只启动一个 runner；不要对相同任务并发重试。`plan.json` 反映最近一次调用的筛选范围；最终可用完整配置、不带 `--execute` 再生成完整规划，补齐待运行与不支持项。

宿主机 glibc 不满足某些原生 wheel 的要求时，可以 `--container nvcr.io/nvidia/pytorch:25.04-py3` 使用现有容器与项目内环境。容器启动配置集中在 `bench/run.py`，当前挂载路径针对本机；迁移机器需要调整。该方式隔离操作系统运行库，仍调用原论文代码。

已完成或已确认不支持的配置不会重复执行；失败配置需加 `--retry-failed` 明确重试。使用新参数时应选择新的输出目录。每个 worker 保存原始逐请求 JSONL、状态文件、日志和配置。当前批次失败会保留已完成记录，整批不会计入正式成功汇总。

## 汇总与正确性

```bash
.venvs/tools/bin/python -m bench.run \
  --config configs/reference.json \
  --model-root "$BENCH_MODEL_ROOT" \
  --samples "$BENCH_DATA_ROOT/loopspec_bench/fixed_samples.json" \
  --output results/reference --execute --gpus 1

.venvs/tools/bin/python -m bench.report results/main --reference results/reference
```

输出 `summary.json`、`summary.csv`、`summary.md` 和四方法并排的 `comparison.md`。同方法 AR 与投机结果先进行完整 token 序列比较；不一致明确标记，不作为合格速度排名。各框架的绝对请求时间与各自 AR 加速比均保留。服务端路径当前测客户端请求时间，进程内路径测 engine 请求时间，不把两者当成同一测量层级。

prefill、graph capture 和 decode 仅在原生接口提供可靠分界时记录。缺失 decode 时间用 `null`，不会将完整请求时间伪装成纯 decode 时间。独立参考 AR 由 `ReferenceRuntime` 使用 WFD 环境的 Transformers 动态缓存运行，用于验证目标模型，不作为跨框架性能分母。汇总按模型、样本与输入 token 哈希匹配参考，对 batch 内每份输出做完整 token 比较。仅参考覆盖全部投机请求且没有差异的行标记 `eligible_for_ranking=true`；未提供参考时显示 `unverified`。当前 A800 的正式报告已生成，见本文开头；迁移后仍须重新运行并生成该机器的报告。


<a id="huginn-humaneval"></a>

## Huginn / HumanEval 扩展实验

Huginn 固定 `tomg-group-umd/huginn-0125@bb6621b65e90b6a4b9b29ef88dc83866d450470c`，官方 FP32 权重约 15.65 GB 原样存放在 `models/Huginn-3.5B/`，推理使用 BF16；目标 32 循环、草稿深度 8/16、greedy、128 输出 token、batch=1。LoopCache 另测 batch=2/4。WFD 仅 R 使用 CUDA Graph，prefill、P/C 和调度仍为 eager。服务 KV 池 120000、mem_fraction_static=0.85、逻辑上下文 2048、seed=20261125。CopyLoop 使用 k=6、shallow、chain flatten、W_CAP=80。

HumanEval 取 `evalplus/humanevalplus@d32357cf319e50e9c8d8dab5ea876c72b0fd321b` 中的函数补全提示词，完整文件 SHA-256 为 `908377f1daf28dcb36846db73a5662b2e05a9907407c2696c89ad9d3b0b04492`。固定前 5 题加入独立的 `data/loopspec_bench/fixed_samples_with_humaneval.json`，原 GSM8K/MATH-500 面板不改写。Ouro-1.4B/2.6B 和 Huginn 均测此数据集；本轮不执行生成代码、不统计 pass@1。

Huginn 使用统一位置状态库：固定容量 2048，FP32 截断正态按 seed=20261125 创建并缩放，再转 BF16；初始化/预热后，请求内只按绝对位置索引。LoopCache 的原生随机库、WFD 的按位置初始化与服务端按调度顺序抽样由此对齐。这是明确记录的初始化对照协议，不等同于各项目原生默认 RNG 的消耗顺序。LoopSpec 的 Huginn 模型层由同一固定 CopyLoop Huginn 后端移植，调度器保留 LoopSpec；服务端适配副本位于 `local/huginn_backends/`，上游 submodule 不修改。哈希随结果发布。

准备命令（所有写入均在项目内）：

```bash
source scripts/project_env.sh
bash scripts/prepare_huginn.sh
.venvs/tools/bin/python scripts/prepare_humaneval.py
.venvs/tools/bin/python scripts/prepare_huginn_backends.py
```

确认对应 GPU 空闲后运行。后端准备脚本拒绝覆盖已有副本；历史结果目录保留只读语义，重跑应另选目录并调整汇总来源。主矩阵先跑 8-token 冒烟、独立 HF 参考，再跑 128-token 正式测量；Huginn 冒烟还包含同路径 AR。每题正式测量重复 3 次，TTFT/TPOT/吞吐均从同一轮完整请求提取。

```bash
bash scripts/run_huginn_humaneval.sh huginn --gpus 4,5,6,7 --tag huginn_bank_v2
bash scripts/run_huginn_humaneval.sh ouro_humaneval --gpus 0,1,2,3
bash scripts/run_huginn_extra_batches.sh huginn_bank_v2 --gpus 4,5,6,7
bash scripts/run_huginn_extra_batches.sh ouro_humaneval --gpus 0,1,2,3
bash scripts/run_ouro_batch_latency.sh
CUDA_VISIBLE_DEVICES=0 .venvs/wfd/bin/python scripts/validate_huginn_graph.py
.venvs/tools/bin/python scripts/prepare_canonical_inputs.py
.venvs/tools/bin/python -m bench.run --config configs/latency_ouro_humaneval_servers.json \
  --model-root models --samples data/loopspec_bench/fixed_samples_with_humaneval_canonical.json \
  --output results/huginn_humaneval_20261126/ouro_humaneval_canonical/main \
  --gpus 0,1,2,3 --execute
.venvs/tools/bin/python -m bench.report results/huginn_humaneval_20261126/ouro_humaneval_canonical/main \
  --reference results/huginn_humaneval_20261126/ouro_humaneval/full/reference
.venvs/tools/bin/python scripts/publish_huginn_humaneval.py
```

主表与扩展审计位于 [A800 统一对比](a800_benchmark_summary.md#comparison) 和 [新实验审计](a800_benchmark_summary.md#huginn-humaneval)。原始记录在 `results/huginn_humaneval_20261126/`；早期 Huginn 8192 KV 池失败记录只作诊断，不混入主表。数值/适配导致的严格序列差异保留 †，不认定为全数据集答题准确率差异。

HumanEval 的 Ouro 服务实验使用上述 canonical token ID 重跑，避免不同 tokenizer 版本对代码符号的切分差异。最初 120 条服务请求保留但排除出主表；最终所有输入均以 token 哈希与模型 manifest 匹配参考。缺少对应参考的汇总现在明确标记 `unverified`。

## 三模型 / 三数据集投机命中统计

扩展统计见 [统一报告的命中章节](a800_benchmark_summary.md#speculation-counters-all)。新增 225 条 CPU 整数计数诊断请求，合并 720 条已完成记录，共 945 条；覆盖三个模型、三个数据集、batch=1、128 token、每题 3 次重复。性能耗时保留原表，诊断运行不替换延迟或吞吐。

LoopSpec 双候选：Ouro first=1/second=2，Huginn first=8/second=16；单候选和 WFD 复用对应两个草稿深度的性能记录。CopyLoop 补测细分 token/block 比较计数，k=6，270 条输出和既有计数均与对应性能记录一致。使用统一输入 token ID；Huginn 保持 BF16、32 循环、同一位置状态库和 120000 KV 槽位。

```bash
source scripts/project_env.sh
.venvs/tools/bin/python scripts/prepare_expanded_speculation.py
bash scripts/run_expanded_speculation.sh
.venvs/tools/bin/python scripts/summarize_expanded_speculation.py
```

后端准备依赖已有的 `local/huginn_backends/` 和早期 Ouro 计数后端；拒绝覆盖，启动前核对 8 张 GPU 均空闲。原始补测在 `results/speculation_huginn_humaneval_20261126/`，新后端副本在 `local/speculation_huginn_humaneval/`；版本控制仅保存源码、配置、聚合计数和审计哈希。x2 实际启动、候选读出、不同候选产生、最终验证分别计数；CopyLoop 的无拷贝比较、零命中、token 比较失败和分支重启采用不同分母。
