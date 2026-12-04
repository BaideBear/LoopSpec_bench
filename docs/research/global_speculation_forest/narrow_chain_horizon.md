# 下一项假设：轻量窄链增加后缀前瞻

当前证据：全局/等分分支缓存的 B64 开发臂都恢复 100 个分支、116 个 loop，实际行只少 152/35556（0.43%），core 少 3/268（1.12%）。它没有跨请求借用，也没有建立净速度优势。继续只调缓存优先级无法证明有足够的收益空间。

原思路明确区分 Horizon 和 Branching Width：多 token suffix 能增加前瞻，不要求同时计算宽树。下一项从原 LoopCache M1 的 argmax/当前子节点 logit 差值出发，尝试用本地 suffix 单路径填充原本没有候选的位置，保留中间深度纠错；不恢复完整 Top-2 概率读取或 N16 多分支执行。

第一版已实现，并通过六项 CPU 检查，包括真实 Ouro tensor/KV 对 dense target、错误前缀下已完成 target 的失效，以及多节点 target 级联提交。A800 验证与性能结论仍待实验。当前缓存策略和已冻结 Huginn 队列不变；此版本是逐请求单链原语，不标记为已实现的全局联合优化。

## 必须先解决的执行语义

1. 原 M1 每次只新建一个子节点，节点出生时间错开；suffix 一次生成多代时，多节点可能在同一 core pass 达到全深度。不能直接复用每轮只提交一个根的旧 step。
2. 必须保存各节点的 target readout，按真实父前缀顺序连续提交。上游 target 改判时先删除全部不兼容后缀，不能使用错误前缀下已完成的 target。
3. 同 pass 新建的链在 loop 0 可以同时执行，但每层 attention 必须读取同层祖先 KV；后续暂停与恢复不能破坏该因果关系。用现有真实 executor 验证，不靠 token oracle 单独下结论。
4. 后缀索引仅包含 prompt 与已提交输出，不能把待验证预测写入历史。输出终止时清空全部未提交状态。
5. 关闭 suffix 的控制必须逐行保持 M1 的 key、读出、最早冲突、0.125 hysteresis、提交和回收轨迹。原 baseline 不改。
6. 先确认单路径前瞻能减少真实串行 core 与总行数，再接跨请求生成预算。全局评分须明确 suffix 频率、draft logit 差值和 loop 进度的含义，不能冒称已校准接受概率。

## 判定依据

先对重复与异质前缀做 CPU/tensor 精确性，再做同卡 B1/B64 开发对照，每臂一次、共享 SGLang AR。B1 保留 LoopFill N16；B64 保留 LoopCache M1 和关闭 suffix 的物理等价控制。记录 suffix 命中、产生节点、完整 target 级联提交、core、全部计算行与失败原信号。没有净收益就停止扩大，不使用旧慢点作为唯一对照。

正式验收沿用原跨 batch 64 次计划和摘要；此假设不授权额外校准，也不改变目前正在运行的条目或参数。

## 实现入口与第一版边界

新增 `bench/recurrent/narrow_chain.py`，开发入口 `chain_suffix0` / `chain_suffix4`；原 LoopCache 源文件不变。关闭 suffix 时直接使用原 M1 的 plan/step，并逐行验证草稿1/2、B1/3/32的 Lane、提交、丢弃和输出。开启后使用同一本地 suffix 索引和最多四个候选的检索结果，只沿最高分的一条后缀路径填充空位，保留 M1 最大链宽。没有新概率读取、阈值扫描或成本校准。

每条 input node 的全深度 readout 单独保存；目标提交先验证真实新根和 token 祖先关系，错误后代已完成的 target 也立即作废。审计要求 `completed_targets = decoded_tokens + discarded_complete_targets`，并核对级联 trace 中父 key、输入token、目标token、位置和完整深度。输出 trace 和检索 trace 有固定上限，不重复计时。

第一版只开放 Ouro，Huginn attention coda 的多位置同深度生命周期尚未验证。下一步同卡短验证后做 B64/B1 的一次开发对照，明确全局 budget 尚未接入；若收益不足，保留负结果，不自动扩展正式64次验收。
