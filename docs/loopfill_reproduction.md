# LoopFill v1 复刻规范

本文以 [论文 v1（2026-11-14）](https://arxiv.org/html/2611.19649v1) 的 §2–5、图 2–3 与附录 A 为准。未找到可验证的作者实现。本规范把论文约束、工程约定和性能变体分开；默认 `paper_v1_fixed_c` 是重实现，不声称复原作者的所有数据结构或超参数。

已实现、未对齐与实测证据见 [两篇未发布实现的论文审计](closed_source_fidelity_audit.md#loopfill)；本规范包含尚未完成的验收项。

## 1. 对象与不变量

- 每请求一棵前缀树；根表示**当前已验证 token 前缀**，其状态是用来预测下一个 token 的最后输入位置。节点键为 `(parent, token_id)`，不是 `(position, token_id)`；相同 token 在不同路径上不能合并。一个节点保存已完成循环数 `r`、hidden/KV 引用、父边权、首创建来源和可选全深度读出。
- 用全深度 prefill 给出首 token，按协议决定是否停止；若继续，下一轮的根代表含该 token 的前缀。输入 token 已经提交，不代表它自己的循环状态已经算完。`T` 是完整循环数；计算步对当前选中且 `r<T` 的节点推进 **一轮**，不是一次对单条分支做完 `T`。
- 提交只能读当前根的全深度分布。草稿来源、top-k 概率、suffix 频率和剪枝都不能更改目标 token 的决策。只有同路径同深度的已计算状态才可复用。树重设根后评分相对新根重算，不用旧分数除以根旧分数，因后者可能为零。

## 2. 后缀提议（§3）

1. 本地索引包含当前请求的 prompt 和**已经提交**的输出；全局索引只含已经完成请求的输出。查询键可以含还未提交的候选前缀（requery），但候选不能写入索引。每条已完成输出独立成序列，不在请求边界拼接匹配。对同一目标模型/tokenizer 的运行，使用 token IDs。
2. 对查询前缀的每个长度 `p=1..min(64, len(prefix))`，分别在本地与全局找匹配。对**每一对** `(index, p)` 构造候选续写树。沿匹配位置统计后继 token 的条件频率 `q(v)`；续写节点的局部分数是沿该续写路径的条件频率乘积。从根开始用最大堆取最佳可扩展节点，总计最多 `min(Q,p)` 个非根节点。`Q` 限制节点数，不是链长度上限；例如 `p=1,Q=4` 最多也只能取一个节点。
3. 选取**所有候选树中节点分数之和最高的一棵**，不是合并所有 suffix 长度或选最长匹配。把胜出的续写树接到查询节点。每条新边权为 `min(1,c*q(v))`，已有边不被检索覆盖；去重后仍合并新后代。检索内部用于选候选树的累计分数不乘 `c`，也不替代主树评分。
4. CPU 参考先用逐序列扫描 + 计数实现。高速索引用相同定义做增量 token trie/后缀转移表；只看前 `Q` 层的续写计数已经足以构造最多 `Q` 节点的子树。候选增多时不把近似索引或 CopyLoop 最长后缀当成等价替代。构造测试需能区分「多分支高总分」胜过「单节点高分」和「短后缀胜过长后缀」。

## 3. 浅层提议、剪枝和推进（§3 式 2–4）

1. 节点到达指定浅层 `d<T` 后，执行该深度的 coda/LM head，得到全词表分布中的 top-k token 和概率。对该节点所有出边重打分：top-k 按模型概率覆盖，未进 top-k 的既有边权重变零；缺少的 top-k 节点新建。去重时保留既有节点的 hidden、KV 和首创建来源，不重复执行。
2. 主树分数从 `s(root)=1` 开始，`s(child)=s(parent)*w(edge)`，两种候选同池排名。每次浅层提议或换根后保留根与最多 `N` 个非根节点。祖先必须先于等分后代；零分路径排末尾，有空位仍可保留，不见零就删。没有选择的节点释放，已完成工作记入浪费计数。
3. 开始 decode 和每次换根都查根。对本次保留下来的新浅层提议再查一次以扩展后缀，随后重新全树打分和裁剪。只对新浅层提议触发二次查找，不能让检索产生的后代无界递归触发检索。下一轮才执行本轮新增节点；同一轮已在计算组里的同深度祖先/子孙用层内「写完再读」路径。

### 提交顺序（§3 式 5）

全深度根按 greedy argmax 或目标分布反 CDF 选 token；采样使用每个请求的每个输出位置一个均匀随机数，浅层提议不消耗它。将真实 token 写入输出和本地索引。命中直接子节点就提升该节点，保留它的循环进度、读出与存活后代，丢弃其他分支；未命中则创建新的 `r=0` 根。若提升后的根已完成 `T` 轮，立即在同一外层步再次提交，不补打一轮；每个提交后分别检查 EOS、停止规则和预算，不输出越界 token。

```text
prefill -> commit first token -> seed retrieval at the new root
while not stopped:
    capture the current live frontier; advance each ready unfinished node one loop
    collect shallow and final endpoints from that frontier
    for each shallow event in deterministic order:
        apply top-k weights -> prune -> requery retained new proposals -> prune
    while root has a final readout and not stopped:
        commit argmax or position-keyed inverse CDF; update local index
        promote a matching child or replace root; retrieve at the new root; prune
```

## 4. 论文未规定的工程约定

| 问题 | 首版实现与验证 |
| --- | --- |
| 同分和多事件顺序 | 分数相同用路径深度优先保证祖先，再按 token ID 路径稳定排序；候选子树同分固定 index/`p`/路径排序。一次 step 的浅层事件按祖先先后处理，再验证根；已剪节点的过期读出忽略。以上是本地约定，正式参数清单记录 `event_order`；用图 2–3 和另一种合理事件顺序做敏感性核查，不声称作者逐步 trace 与本地完全同序。 |
| requery 的「新」 | 新接入树的浅层子节点，以及首次由浅层提出的既有检索子节点，各触发一次；反复出现的相同浅层提议不重复查。去重节点保留首创建来源，同时记录本步提议来源用于分析。可切换仅结构新节点的对照，防止这一约定解释全部增益。 |
| 频率与重复匹配 | 计数默认以匹配出现次数为分母，允许重叠匹配，不读尚未提交的后继。边界处终止视为没有下一 token，不发跨序列候选。把终止如何计入条件频率写入配置，并在终止占比高的检索样本做对照。 |
| `c` 和索引生命周期 | §5.2 说明在线规则从 `c0=0.7` 开始，根据验证时后缀草稿是否命中调整，但没有更新公式、步长或统计窗口。附录 A.4 也做了固定 `0.5/0.7/1.0` 的对照。首版用固定 `c=0.7`，并扫 `c=0.5/1.0`。全局历史起点、请求完成后发布时刻、是否淘汰及淘汰策略全部显式记录。 |
| 目标状态与 KV | 论文附录 A.1 将验证通过路径的 KV 移入验证前缀，候选状态继续存活。共享底座以所有权转移减少物理拷贝，要求可见 KV、提交 logits 和节点循环进度与显式拷贝参考一致。Ouro `T=4,d=(1,2)`；Huginn `T=32,d=(4,8)`，不是本仓库历史性能面板的 `(8,16)`；取自附录 A.4。Huginn 的 coda 有 attention，不可把浅层读出简化为直接调用 LM head。 |
| 采样及数值 | 论文的温度采样由目标分布驱动。greedy 验收之后补 temperature 1.0；AR 与 LoopFill 使用相同 `(seed, request_id, output_position)` 随机流。在共享 RNG 外再检查分布与反 CDF 边界。结果标明 BF16/FP16、kernel 与批形状；不把目标分布理论一致性当成浮点 token 实测一致。 |

## 实验与验收

- **CPU golden trace**：图 2–3 的 `T=3` 示例应在 5 步生成 5 个 post-prefill token，AR 15 步、SuffixDecoding 9 步；第 4 步连续提交 `join Lean Club`。用人工 logits/候选模拟图所披露的行为，不能把论文未给出的概率当作者数据。单独覆盖两来源合并、权重不覆盖/重打分、零分节点仍保留、根旧分数为零后重算、双兄弟不串读、中间拒绝、所有候选拒绝、EOS 在连发中间和 `N=0` 退化为 AR。
- **语义差分**：扫描索引 vs 增量索引、串行 vs 树批、显式 KV 拷贝 vs 槽位接管，逐步比较候选树、边权、存活节点、深度和提交 token。首个不一致保留行索引、KV 可见域、top-2 margin。先 Ouro-1.4B 后 Ouro-2.6B 和 Huginn；全深度验证与独立目标 AR 比较。
- **检索控制**：运行 A 从同一个空全局库和固定请求轨迹开始，允许完成结果实时进入（对应在线行为；完成顺序可能随配置改变，需记录命中及 history fingerprint）。运行 B 使用相同、仅基于已验证 AR 输出构建的冻结历史，且每个请求可见的记录事先定好，仅用于控变量；不把同一待测样本的答案预装给它。均标注 Local-only 对照；各次重复重新初始化，避免热历史泄漏产生假收益。
- **论文消融**：默认 `N=16,k=2,Q=4`；按图 4/5/7/8 比 `N=8/16/32/64`、`k=1/2/4`、`Q=2/4/8`、单浅层 vs 双浅层。再独立比较浅层-only、后缀-only、两者无 requery、完整 LoopFill。后缀-only 流水线不是 SuffixDecoding；后者是整树同起点全深度验证、验证轮间无跨轮流水线，若要复刻论文的控制组要单独实现。超参只能在开发轨迹定，最终主表不挑测试集中最快的配置。参考附录 A.4 与 §5.2；不要强制 A800 的最佳 `N` 等于论文 L20X。
- **计数**：`gamma = sum_i(n_i*T_i) / sum_i(K_i)`，`n_i` 排除首 prefill token，`K_i` 只数该请求实际推进的 decode 循环步，空队列/停等及 GPU 全局 call 单独统计。论文的 `gamma` 是串行循环减少，不等同 wall-clock 加速。另报 `sum(真实 node-loop rows)/sum(n_i)`，含后续丢弃的行但不含 padding；记录候选首提议来源、命中时已有的 `r/T`、requery 命中、CPU lookup 时间和后缀索引内存。相同 trace 的 eager/Graph 耗时必须包含 CPU 调度和检索。
- **论文性能对照**：首批跑 §5 Table 2/3 与 Appendix Table 7/8 的可比子集：GSM8K、MATH-500、BBH、HumanEval+、MBPP+、Spider、SpecBench；论文吞吐图/表使用完整 SpecBench、BF16、128-token chunked prefill、连续并发 `1/2/4/8/16`，温度 1.0 的结果独立于 greedy。主矩阵要求的 CopyLoop/LoopCache 不在论文主 baseline 列表里；未实现/未训练的 LoopAhead、DFlash 或 SuffixDecoding 不冒充已复现实验。现有 GSM8K/MATH-500/HumanEval 前五题用于 smoke，不等同完整论文数据集。共同执行和统计口径见 [运行时方案](unified_recurrent_runtime.md)。

## 性能复现判断

论文 Table 2/8 的 greedy 指标是在 L20X、BF16、并发 1 上做的 **decode-only** 七数据集算术平均；按 Ouro-1.4B / Ouro-2.6B / Huginn-3.5B，LoopFill 的 `η` 是 5.47× / 5.85× / 5.13×，`γ` 是 6.67 / 6.97 / 7.45。单独的 SpecBench 端到端吞吐比较使用温度 1.0；同样模型顺序下并发 16 的吞吐比是 2.50× / 2.81× / 2.67×。计时包括 CPU 调度与后缀操作。A800 历史输入、Ouro FP16 的配对只做工程回归，不与这些论文数字直接比较。

先对齐 `γ` 和每输出 token 的计算行数，再比较 GPU 执行和 CPU 查找：如果 `γ` 已接近而时间加速仍低，优先核对图重放、投影、KV 映射和后缀开销；如果 `γ` 本身低，先排查 N、浅层提议、requery、历史生命周期和输入分布，不靠更慢的 AR 分母抬倍率。对 `N` 的选择分开做低并发解码和高并发吞吐验证，最终设置用独立开发轨迹固定。

### SpecBench 输入准备

`scripts/freeze_specbench_inputs.py` 校验上游题集的字节摘要和 480 个问题的覆盖率，以固定顺序用三套 checkpoint 原生聊天模板编码首轮用户消息：

```bash
python scripts/freeze_specbench_inputs.py \
  --source "$specbench_question_jsonl" --model-root "$assets/models" \
  --output results/specbench_first_turn/cohort.json
```

输出包含源版本、模型与模板摘要、逐请求 token 和整个有序请求集摘要。A800 上冻结结果 `6d6e757726315540c057cbe90075d8e914b91b89c3c3ab92de104e455e4bca58` 中，Ouro-1.4B/2.6B 输入长度是 29–1588，Huginn-3.5B 是 20–1577。这是首轮固定输入，可用于同一请求流的工程对照。论文含多轮对话；上游 80 个两轮问题的后续 prompt 要在其第一轮生成完成后按模板构造，不能把这个首轮产物当作论文吞吐追踪。论文是否复用前一轮 KV 在此处不作假设。

`SpecBenchTurns` 校验原始题集顺序、首轮文本摘要和 checkpoint 模板，再用每一臂实际生成的第一轮回答构造后续请求。`Runtime.run(..., continuous=True, on_followup=...)` 在第一轮关闭 KV 后释放后续轮；新请求优先使用空位，其 prefill 仍受同一分块预算限制。第二轮采用独立请求 ID 与位置采样流。这个实现会重新预填对话上下文，不复用第一轮 KV；输入超出上下文时显式失败，不截断。这个工程协议已执行完整 560 轮共享 AR，尚未通过完整配对吞吐验收。

连续回放入口以同一进程和物理 GPU 交替运行 AR 与 LoopFill。计时包括分块预填、解码、后缀检索以及生成后续轮所需的模板编码。

```bash
CUDA_VISIBLE_DEVICES="$free_gpu_uuid" HF_HUB_OFFLINE=1 \
python scripts/run_specbench_shared.py \
  --source "$specbench_question_jsonl" --cohort "$specbench_cohort" \
  --cohort-sha256 "$specbench_cohort_sha256" --model-root "$assets/models" \
  --model ouro-1.4b --batch 2 --temperature 1 --repeats 3 \
  --output results/specbench_shared/ouro14_b2.json
```

只有全部重复都覆盖 480 个对话和 560 轮、两个方法都实际达到指定并发、每轮输入和输出逐 token 一致，才生成对共享 AR 的吞吐比。`--limit` 小样本、部分运行或任意分歧都不给倍率。

复验 Table 3 / Table 7 的负载时，两个入口都加 `--profile loopfill-paper-throughput`。此配置固定 BF16、温度 1、单轮最多 1,024 个输出 token，分块预填仍为 128 个 token。默认上下文 4,096 是本实现的容量设置，不是论文参数；任何超长后续轮会报错而非截断。完整配对必须传同配置的独立 HF 参考与文件摘要，且两臂逐轮一致才给吞吐比。记录标为 `shared_sglang`；不填入固定 A800 矩阵，也不能把 A800 的比值当作原论文 L20X 结果。默认 `engineering` 配置仍用于短冒烟。

两臂按配置预热后，完整论文负载先验收第一轮的 AR 臂。若未匹配独立 HF 或未跑到实际并发，保存不含耗时的 AR 预检证据，不启动正式 LoopFill 计时；通过时同一次 AR 测量直接用于第一对。后续配对有任一正确性或并发失败就停止，不发布已跑通过子集的倍率。所有指定重复都通过才发布完整比值。

完整论文负载也可显式加 `--collect-numeric-drift`。该模式仍要求冻结的独立 HF 参考和实际并发，只允许共享 AR 对 HF 的差异暂不阻断采集。两臂仍按同一队列和交替顺序运行，记录全量时间及 HF 差异；若 LoopFill 偏离同卡共享 AR，保存首个失败配对并停止。产物标为 `specbench_shared_numeric_drift_collection`，不计为严格正确或已归因，不发布吞吐倍率。

采集报告同时保留两臂逐轮输出。`scripts/audit_specbench_drift.py` 用各臂自己的第一轮答案重建第二轮输入，核对完整 token、摘要、EOS 与真实并发，再分开列出 `loopfill_vs_shared_ar` 和 `shared_ar_vs_hf` 的同前缀见证。由首轮答案改变引起的第二轮输入差异不会被列为同前缀反例。HF 重放可读取该采集报告；共享 AR 的快速重放仍只重跑第一对、第一批的见证，以保留原先的准入和预热。方法侧见证是后续固定 logits 核验的输入，不是 kernel 归因。

数值漂移采集在首个 AR 臂完成后、启动 LoopFill 前，另存 `<output>.first-ar.json.gz`。如果任务中断，`audit_specbench_drift.py --shared-report` 可读取这份未配对的诊断存档（仍需原始文件摘要和冻结 HF 参考），输出 AR 对 HF 的同前缀见证与继发输入变化。存档不含耗时，不能补做计时配对，也不能用于 LoopFill 正确性或加速比结论。

独立校验先用 `scripts/run_specbench_hf.py` 生成参照。两条命令的题集、模型、精度、温度、seed、长度、上下文和 `--limit` 须相同；下面的 `$common` 指这些共同参数。独立模型环境和 tokenizer 环境可以分开，但聊天模板、答案解码和 EOS 始终用与冻结输入一致的 tokenizer。A800 的 Ouro checkpoint 用 `wfd` 环境加载模型，`loopspec` 环境提供冻结 tokenizer；后者的子进程不使用 GPU。

```bash
"$assets/.venvs/wfd/bin/python" scripts/run_specbench_hf.py "${common[@]}" \
  --tokenizer-python "$assets/.venvs/loopspec/bin/python" --output "$hf_reference"
"$assets/.venvs/loopspec/bin/python" scripts/run_specbench_shared.py "${common[@]}" --batch 2 \
  --hf-reference "$hf_reference" --hf-reference-sha256 "$hf_reference_sha256" \
  --output "$paired_result"
```

参照用同一 checkpoint 的 HF eager 全深度 AR 逐请求生成，按相同的 `(seed, 请求 ID, 输出位置)` 取均匀值，并独立计算逆 CDF。传入参照后，两臂每个重复都要与 HF 对齐；报告区分同输入下的首个 token 分歧和第一轮答案变化导致的第二轮输入分歧。HF 不进入计时或倍率分母。未传参照时只报告共享 AR 的一致性。该诊断检验的是给定随机数下的逐位置一致性，不等同于论文采样分布的统计检验。

HF 入口在完整对话结束后写原子检查点。中断后，在同一源码快照和同一物理 GPU 上以原参数、原输出路径加 `--resume`。只重做未完整保存的对话；已保存的后续轮用第一轮实际输出重建并复核输入摘要。建议长任务使用 `.json.gz` 输出。只有完整终态文件能供共享运行时验证；旧版未完成的进度文件没有可验收的检查点，不能原地续跑。

2026-11-30 在 A800 GPU 5 上完成两组工程冒烟：Ouro-1.4B BF16，4 段双轮对话，`B=2`，每轮最多 8 个输出 token，128-token 分块预填和在线历史。贪婪两臂与独立 HF 逐轮一致；温度 1.0 两臂互相一致，但同样偏离 HF：`specbench:81/1` 的索引 6、`specbench:84/0` 的索引 4 首次选出不同 token，后者的第二轮因而构造了不同输入。索引从零计。温度 1.0 不发布严格倍率；两组都不是全量 560 轮吞吐实验。原始报告在 `/gx/LoopSpec_bench_specbench_pair.JhSIZshD/repo/results/independent_hf_ouro14_b2.WJhfLK3G/` 的 `paired-t0.json` 和 `paired-t1.json`。

同日，A800 GPU 7 的 Ouro-1.4B BF16、并发 `2`、温度 `1`、1024-token 上限的共享 AR 完成 480 个对话、560 轮；两条请求实际同轮推进，分块 prefill 上限为 128。独立 HF 完全一致的为 65/560 轮；其余 495 轮中，423 轮在同一输入上产生 token 分歧，72 轮的后续输入已改变。执行在首个正式 LoopFill 计时臂之前拒绝，**没有吞吐倍率**；这些是 AR 对 HF 的差异，不是 LoopFill 算法错误。原始记录 `/gx/LoopSpec_bench_main_a470380.hJZnpRqI/repo/loopfill_paper_specbench_shared_b2_gpu7.vQSAjpHq/pair.json.gz`，SHA-256 `3f521bcbc218a41ce5ddbdc1120e18897791c384785226308e5912382ee8663e`。

在共享入口的原参数上加 `--ar-preflight`，可先在相同的连续准入与分块预填下只运行共享 AR，并与传入的独立 HF 参考逐轮比较。报告不含计时或倍率，也不替代 LoopFill 的正确性检查。温度大于零时可再加 `--audit-sampling`：只保存每个同前缀分歧处的采样区间、实际随机数和两个候选的 logits。由上一轮回答变化引起的后续输入差异单独记录，不算同前缀的采样反例。

[`audit_specbench_drift.py`](../scripts/audit_specbench_drift.py) 从每一臂自身的回答重建三份对话。对于同输入的首个 token 分歧，审计保留前缀哈希和位置随机数；提前结束或停止条件不同单列，不能作为采样器反例。跟进输入变化会记录父轮请求 ID 及两臂父轮回答的哈希，不计作新的同输入分歧。2026-12-01 已在集群 CPU 上用冻结 HF 参考重建 480 个对话的 560 轮，其中 80 个是跟进轮。这是参考与因果审计预检，不是 LoopFill 的完整 CUDA 结果。

[`replay_specbench_hf_sampling.py`](../scripts/replay_specbench_hf_sampling.py) 用两个产物的摘要固定共享报告和独立 HF 参考，在原 HF 环境及物理卡上只重跑这些同前缀反例。它不强制喂入参考答案，只有 HF 自然采样逐 token 重现归档前缀才比较。然后分别将同一份 HF logits 交给独立和共享采样器；共享侧同时测试单行和复制到该档并发宽度的相同 logits。这能检验替换采样实现本身是否重现分歧，不能替代真实多请求激活或直接定位模型算子。`--plan-only` 不用 GPU，只验证源文件、环境和回放目标。

[`replay_specbench_shared_sampling.py`](../scripts/replay_specbench_shared_sampling.py) 在原共享运行时快照保留完整准入队列和预热，在 `--request-id` 指定的分歧全部复现后停止，无需再次跑完 560 轮。默认只允许首批请求；加 `--allow-later-turns` 可选后续入队的请求或输入未变的续轮，不抽出这些请求单独推理。只有实际可见前缀、采样位置、随机数和首错 token 与原记录匹配才保存。捕获的原始共享 logits 也用独立采样器复算；两个诊断入口都不输出吞吐。

每个 LoopFill 测量臂从空检索历史开始。预热和上一轮计时的输出不会进入本轮索引；`online` 只发布本轮已完成的输出，`local-only` 不发布跨请求历史。[`audit_specbench_drift.py`](../scripts/audit_specbench_drift.py) 按原始归档的轮次完成顺序重算历史摘要，并核对续轮的父轮先完成。保留原始 JSON 键顺序，不用重新排序的副本做审计。该检查验证封存记录及历史隔离，不代替温度 1 的数值归因。

### 共享历史检索

共享历史索引用相邻两 token 的倒排表缩小长度 ≥2 的查询范围；长度 1 直接用后继计数，终止匹配仍保留在分母。同分优先级、候选树预算及本地索引不变。CPU 回归用扫描 oracle 对照逐步追加和真实组批提交轨迹。

2026-12-01，A800 主机 CPU 从封存的 560 轮 LoopFill 输出构建三档历史，并从后续输出选取前缀查询。每档 768 个查询、五次交替测量；新旧候选路径、概率和节点分数完全一致。

| 历史轮次 | 检索中位耗时（旧 → 新） | Python 索引保留内存（旧 → 新） |
| ---: | ---: | ---: |
| 32 | 121.5 → 61.5 ms | 2.0 → 5.5 MiB |
| 224 | 671.5 → 108.4 ms | 9.0 → 22.3 MiB |
| 512 | 2001.5 → 201.5 ms | 17.2 → 38.7 MiB |

该对照只测固定历史上的检索，不代表原在线查询顺序、总吞吐或 GPU 加速；最大档索引构建从约 42 ms 增至 320 ms。脚本和原始日志在 `/gx/LoopSpec_bench_loopfill_index.wcNlXRND/`。旧计时归档与已排队的原卡回放继续使用各自固定的执行版本。

2026-12-01，GPU 7 在真实 `B=2` 读出上复现 `specbench:81/0`（索引 14，SGLang/HF token `253/260`）及 `specbench:82/0`（索引 159，`2667/2545`）。两边使用完全相同的 token 前缀与随机数。交换采样器后，两处输出都跟随 logits 的来源：独立采样器用共享 logits 选 `253/2667`，共享采样器用 HF logits 在单行和两行复制对照中均选 `260/2545`。第一处的归一化抽样点紧邻 token `253` 的 CDF 上边界，logits 变化移动了采样区间。证据排除了这两个反例由采样实现造成，不足以判定是哪个上游模型算子，也不代表其余 421 个同输入分歧已归因。共享产物为同一快照的 `specbench_shared_sampling_replay.snFW7hmG/capture.json`（SHA-256 `5259f75f1c54a2cc4dddeba203cd3e0155403553d3e4099149081d585089e501`）；独立 HF 产物 `/gx/LoopSpec_bench_main_a126ad7.2oVWKxzm/repo/specbench_hf_sampling_witness.ulpt9cRk/replay.json`（SHA-256 `9681aa9cd431ae934f574c391607763a6a85ae25e76d9e4673fd6ccb38cc37bd`）。

[`audit_specbench_sampler_swap.py`](../scripts/audit_specbench_sampler_swap.py) 在 CPU 上固定原失败报告、独立 HF 参考和两份回放的 SHA-256，重建同输入见证并核对抽样点、半开 CDF 区间和实际读出批。真实产物经此复核覆盖 **2/423** 个候选见证，两处换采样器后均跟随原 logits 来源。归档只保存了观测到的区间与选择，没有完整的全词表 logits；这是对交换采样器记录的复核，不是重算模型算子，也不是全量漂移归因或吞吐验收。

## 采样与来源诊断入口

[目标采样](../bench/recurrent/sampling.py) 已用于 Ouro、SGLang Ouro 和 SGLang Huginn 的 prefill 与全深度读出。共享 AR 和 LoopFill 以 `sha256-position-u24-inverse-cdf-fp32-v1` 复用 `(seed, 稳定请求 ID, 输出位置)` 的均匀值。prefill 使用位置 `0`；decode 读出预测位置是 `lane.position + 1 - len(prompt)`。每个候选分支使用自己的全词表 CDF；浅层概率不消耗随机数。CPU 对照覆盖 CDF 边界、越过浅层 top-k 的真实输出、EOS 前的连续提交、拒绝与批次重排；小型 Ouro 张量模型另与不共享 KV 与采样实现的密集 AR 比较。

[连续多轮固定 logits 回归](../tests/test_audit_specbench_drift.py)让共享 AR、LoopFill 和独立标量采样器在同一位置使用相同 BF16 logits。测试包含并发 2、超过 128 token 的分块预填、候选丢弃、EOS 和从实际答案构造的续轮。两种臂顺序的 transcript 均一致。仅扰动 LoopFill 首轮的一处 logits 时，审计须定位该输出位置，并把续轮输入变化另记，不能将它计为第二个同前缀见证。这是 CPU 语义回归，不是实卡 kernel 归因或吞吐验收。

```bash
CUDA_VISIBLE_DEVICES="$free_gpu_uuid" HF_HUB_OFFLINE=1 \
"$assets/.venvs/loopspec/bin/python" -m bench.recurrent.benchmark \
  --executor sglang_model_runner --model ouro-1.4b --model-root "$assets/models" \
  --reference "$ouro14_greedy_jsonl" --workload heterogeneous --batch 2 \
  --tokens 128 --cases 1 --repeats 1 --loopfill-index indexed \
  --loopfill-temperature 1 --loopfill-sampling-seed 20261125 --loopfill-audit-emissions \
  --output results/loopfill_sampled/ouro14_b2.json
```

此模式只用原有独立 greedy 文件的输入，不使用其中的输出做温度采样校验，`both_arms_hf_match` 留空；只看 `shared_ar_match` 和首个分歧，不报告严格加速比。它是固定批正确性入口，不是论文的连续组批吞吐实验。

加 `--audit-target-logits` 可在首个采样分歧处按请求和实际可见 token 前缀对齐两臂。`sampled_divergences` 记录同一输出位置的预期随机数、两臂实际提交 token，以及匹配前缀读出的实际随机数与 CDF 区间。区间直接取自选择该 token 的 FP32 CDF，不另算一遍；无匹配前缀或无匹配的提交记录时，不把它归因为单纯的数值误差。审计运行不作性能比较。

独立诊断可加 `--prefill-chunk-tokens 128`。共享 AR 和 LoopFill 使用同一预算，调度器每轮最多提交 128 个新 prompt token，然后推进已有请求的 decode。每块使用原 token 位置及已写入的 KV；首 token 只在 prompt 完成后才提交。结果记录 `steps`、`interleaved_steps` 和 `max_prompt_tokens`。本实现的预填和解码仍是独立 role forward，只验证交错和因果性，不等同于作者引擎的内核融合或 SpecBench 请求到达协议。仍需实机验证、独立采样 HF AR 及完整 SpecBench 到达轨迹；主 A800 矩阵保持 greedy、不启用此诊断。

`--loopfill-audit-emissions` 记录每个 post-prefill 输出的候选来源、浅层读出深度和 rank、匹配子节点 ID，以及晋升前的 `r` 和 `T`。`candidate_status` 区分从未提出、容量剪枝、匹配但未计算、匹配且已计算，以及没有下一次预测可加速的终止输出。`first_proposed_step` 对同一父节点与 token 保留最早提议步；如果候选被剪后重建，`matched_proposed_step` 与 `capacity_prunes` 分别给出最终匹配实例的创建步和此前的容量剪枝次数。这些步数是共享运行时的调度步，不是论文定义的延迟类别，也不表示不存活分支的完整轨迹。关闭记录时不维护候选生命周期；开启时不发布严格加速比。
