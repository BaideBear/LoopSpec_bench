# 原生框架 Benchmark 运行说明

用户已授权构建并运行。原论文代码保留在固定版本 submodule 中；`bench/` 只提供外层输入、启动、计时和结果处理。

## 迁移到新服务器

当前提交是构建中的代码快照，不是四种方法全部通过验证的发布版本。请先完成短输出验证，再启动完整矩阵。

```bash
git submodule update --init --recursive
uv venv --python 3.11 .venvs/tools
uv pip install --python .venvs/tools/bin/python -r configs/environments/tools.txt
```

`configs/environments/` 记录迁移前实际安装的依赖版本，供复现与排查使用；其中 LoopSpec/CopyLoop 的依赖组合仍有下述 CUDA 编译问题，不代表已验证的锁文件。各方法需要独立环境：LoopSpec/CopyLoop 使用 Python 3.11，WFD/LoopCache 使用 Python 3.12。可用 `uv venv --python <版本> .venvs/<方法名>` 创建，再用 `uv pip install --python .venvs/<方法名>/bin/python -r configs/environments/<方法名>.txt` 安装。LoopCache 还需 `uv pip install --python .venvs/loopcache/bin/python --no-deps -e third_party/loopcache`。WFD 由 worker 从固定 submodule 直接导入。

新机器应先确认 GPU、驱动、glibc 与上游 wheel 的要求。旧机器的 SGLang 0.5.14 wheel 要求 glibc >= 2.34；宿主机不满足时才使用兼容容器。当前容器启动代码的 `/data1` 与 Python 解释器挂载针对原机器，需要在 `bench/run.py` 的 `worker_command` 中适配新路径。环境里的解释器必须也能在容器内访问。

模型、数据、环境、缓存和本机实验结果都不包含在 Git 中。迁移时应保留 `fixed_samples.json` 及模型来源记录；兼容模型目录若含绝对符号链接，需要在新机器重建。默认配置的 1.4B 目录是 `Ouro-1.4B-bench`，2.6B 目录是 `Ouro-2.6B`；实际布局不同时修改配置中的 `model_directories`。

截至迁移前的验证状态：

- WFD、LoopCache 已完成 1.4B、batch=1 的 10 条短输出推理；正式矩阵仅部分完成，不能据此宣称四方法最终排名。
- 1.4B 独立参考已完成；已观测到 LoopCache depth=1、batch=4 在一条 MATH-500 样本上与参考输出不一致，汇总会标记 `correctness_failed`。
- LoopSpec/CopyLoop 服务尚未完成端到端验证。T4 上默认 CuTe norm 报 `sm_75` 不支持；worker 已选 FlashInfer 自带 CUDA norm，但本机 CUDA 编译器与 toolkit headers 版本不一致导致编译失败，尚未修复验证。
- 本机长任务已为迁移停止，原始与部分结果保留在本机 `results/`，未提交。请在新服务器使用新的结果目录重新完整运行。

## 数据与模型

工具环境为项目内 `.venvs/tools/`。模型与数据的实际目录由命令行传入，不写入公开配置。数据准备复用已有 GSM8K test parquet，下载 MATH-500 test，固定两者原始顺序的前 5 条；完整题目、答案及 manifest 存在外部数据目录。

```bash
.venvs/tools/bin/python -m bench.assets \
  --data-root "$BENCH_DATA_ROOT" --model-root "$BENCH_MODEL_ROOT" \
  --output "$BENCH_DATA_ROOT/loopspec_bench/fixed_samples.json"
```

额外模型可使用同一工具的 `--models ouro-2.6b` 下载。已有且索引中分片完整的 checkpoint 优先复用，模型身份应以实际文件哈希为准。

已有带 `model.safetensors.index.json` 的旧版 1.4B 权重但模型 Python 代码与 Transformers 不匹配时，可加 `--canonical-local ouro-1.4b` 下载官方配置/代码并创建 `Ouro-1.4B-bench`，复用本地权重。该入口要求原始权重有分片索引；全新官方单文件 checkpoint 可直接使用并相应调整 `model_directories`。目录存在不等于权重完整，运行前需确认实际权重文件。

## 实验矩阵

`configs/matrix.json` 定义四种原生方法、Ouro-1.4B/2.6B、草稿深度 1/2、用户 batch 1/2/4、greedy、128 个固定输出 token 和 5 次重复。固定输出忽略 EOS，是性能诊断，不能作为任务准确率报告。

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

输出 `summary.json` 和 `summary.md`。同方法 AR 与投机结果先进行完整 token 序列比较；不一致明确标记，不作为合格速度排名。各框架的绝对请求时间与各自 AR 加速比均保留。服务端路径当前测客户端请求时间，进程内路径测 engine 请求时间，不把两者当成同一测量层级。

prefill、graph capture 和 decode 仅在原生接口提供可靠分界时记录。缺失 decode 时间用 `null`，不会将完整请求时间伪装成纯 decode 时间。独立参考 AR 由 `ReferenceRuntime` 使用 WFD 环境的 Transformers 动态缓存运行，用于验证目标模型，不作为跨框架性能分母。汇总按模型、样本与输入 token 哈希匹配参考，对 batch 内每份输出做完整 token 比较。仅参考覆盖全部投机请求且没有差异的行标记 `eligible_for_ranking=true`；未提供参考时显示 `unverified`。最终报告仍需在新服务器完成实际运行后生成。
