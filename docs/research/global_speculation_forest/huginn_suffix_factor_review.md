# Huginn B4 后缀检索的单因素验证

Astra补充审查：agent `01a23ffa-7096-7f03-9027-b6ec7fca0f50`，模型gpt-6.2-astra，只读审查已完成并关闭，没有使用GPU或修改文件。这不是重新完成三个模型的全部baseline交叉审查，范围仅为Huginn低batch的CopyLoop/Forest路径。

## 已核对的差别

- CopyLoop按本地短后缀找到后续token并构造同阶段的多位置链，进行R8分组推进、截短及链尾生子，沿R32完整结果提交。其原代码核对限于本地pin75f802ee的Huginn实现。
- Forest的 `suffix_max_active` 是树检索门控，不是CopyLoop的分组链primitive。`load_joint16_quiet_metadata`只在活跃数≤2时开启Q4。审查原B4/B8九组收据的 `suffix_enabled_prepares` 全为0，因此不能把B4/B8的低速说成已经检验了开启复制的结果。
- Forest开启检索后仍按c=0.7乘经验边频率插入树，使用R8/R16/R24反馈和全局裁剪；相同候选token不代表相同物理执行或提交轨迹。逐token匹配AR只是这批输出的正确性证据。

代码入口：bench/recurrent/copyloop.py、loopspec.py、forest.py、policies.py、scripts/probe_forest.py；结果见experiments/20261204-huginn-frozen64-d8-historical。

## 预声明的下一项实验

固定原historical/d8/B4的slot0，原请求顺序、输入token、输出预算128、精度、模型种子不变。这个已经观察过的样本用于机制检查，不是盲测，不重新抽样，也不计作完成64次新候选验收。

六个同卡同arena臂：共享全深度SGLang AR、CopyLoop、LoopFill、当前Forest、`lowload_n16q0_quiet_metadata`、`lowload_n16q4_quiet_metadata`。后两者保持相同候选容量、R8/R16/R24、单分支、c=0.7和执行方式，仅改变Q。加入当前Forest以展示容量差异，不能把容量+Q的联合差直接归因于检索。CopyLoop与LoopFill都重新作为同卡控制测一次，不用其他GPU的旧绝对速度作为唯一对手。

新入口scripts/run_huginn_suffix_factor.py先重新核对原完整B4收据、冻结计划与输入，再使用原superset几何扩展到Q4容量需要的共同arena。它复用正式执行、六臂各一次、预热4-token、统一逻辑空闲槽位、原始序列checkpoint及OOM分类。不做新硬件校准或HF AR。

判定：Q4必须确实创建/执行后缀行且输出匹配AR。如果core不减少，该组不支持减少串行等待；core减少而token/s不提高则不支持吞吐收益；无后缀行说明机制没有触发。任何单组优势都不能外推整档或全档SOTA。
