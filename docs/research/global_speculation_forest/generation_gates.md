# 第四轮开发控制：生成前的 Extend / Fork / Wait

沿用跨请求候选预算与相同 SGLang 路径，在 `ForestTree._shallow` 中先决定是否创建候选。
其他原基线不变，完整目标验证和祖先闭合仍是强制要求。开发阈值在本轮启动前固定，
不拟合目标答案，不用冻结 mixed64 选阈值，不追加成本校准。

| 控制 | 分支生成 | 读出检查点 |
|---|---|---|
| 原先 `pruneNglobal` | 每次允许 Top-2 | Ouro (1,2)，Huginn (4,8) |
| `generateNsingle` | 每次仅提议 Top-1 | 同上 |
| `generateNmargin` | Margin ≤0.15 且 Top-2 概率和 ≥0.5 时提议两条，否则一条 | 同上 |
| `generateNwait` | 早期 Top-1 概率 <0.2 时不创建浅层候选，到最后检查点恢复 Top-2 | 同上 |
| `generateNjoint` | 先判断 Wait，再作 Margin 单/双分支选择 | 同上 |
| `generateNlate` | Top-2 | 仅 Ouro 2 / Huginn 8 |
| `generateNsinglelate` | Top-1 | 仅 Ouro 2 / Huginn 8 |

保留 `generateNmarginlocal`，与全局版同样生成规则、同总候选上限比较预算分配。
开发先测 Ouro B1 的 N16、B64 的 N4，强对手同卡重测；每臂仅一次。
阈值属于启发式，尚不是模型校准出的风险规则，更没有预先假定存在加速。

## 语义边界

- 信号来自本就取得的 full-vocabulary Top-2 概率，没有额外逐 Loop 词表投影。
  `late` 独立控制取消早期检查点，所有方法仍在完整目标深度读出并提交。
- 门控只约束**本次新提议的浅层分支**。已有备用路径会接受最新边权反馈，由全局预算下一窗口决定存活；
  没有因预测变化而立即将旧状态认作错误。
- 原有根节点 suffix 检索与新浅层节点的 requery 保持不变，因此 `single` 不表示整棵树只有一条链，
  `wait` 也不是停止所有 context-copy 工作。后续若改变 suffix 来源，必须作为单独消融。
- Wait 不暂停父节点、目标验证或必要的精确根。它仅减少子节点提前量；最后一个 draft 检查点不再 Wait。
- Top-k 与 argmax 的同分排序可能不同；固定单分支采用 Top-k 第一项，最终正确性仍由完整目标决定。
- 记录每请求、每深度的 Extend/Fork/Wait 次数、提议数和实际新建节点数（含 requery），
  并保留实际全局配额及全部废弃计算。

CPU 检查覆盖集中双峰与平坦长尾、等待时的反馈和父节点推进、晚检查点的完整目标验证、
置信但错误的 draft、EOS/异步到达、候选 KV 上限、执行/提交/废弃守恒。

[GPU 开发结果](experiments/20261203-generation-gates/README.md)已完成三模型共 32 个臂。
全部匹配共享 AR，但 Margin/Wait 尚未显示稳定的独立收益，当前候选不晋升为正式矩阵默认。
