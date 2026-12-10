# 轻量活跃链与全局可恢复分支缓存

当前 Ouro 的正式 B64 结果中，原 Forest、输出头门控和零分暂停仍未超过 LoopCache M1。
减少行数也未稳定转化为吞吐。新研究策略从 LoopCache 的实际高效路径出发，保留 argmax、
当前子节点 logit 差值、0.125 hysteresis 和最早冲突切换，不要求全词表归一化或 Top-2。
这是新增研究臂，不修改原 LoopCache 基线，也不是已经验证的新 SOTA。

## 第一版行为

- 每个请求只有一条计算中的活跃链，宽度和每层读出沿用 M1。切换掉的后缀不再计算。
- 旧后缀保留同一 NodeKey、hidden、分层 KV 和 completed loops；同一个父节点再次预测
  相同 token 时恢复，并继续原来选定的后缀。只有相同 token 前缀才能共享已有状态。
- 每次全深度提交后，只保留真实新根的子树；错误分支及其全部后代失效。EOS、预算结束
  和连续队列结束均释放所有状态。未验证 draft 从不提交输出。
- 活跃链先保留。非活跃节点在整个当前 batch 中共享 `2 × active_requests` 的缓存预算。
  叶节点按 `completed_loops / (1 + last_replacement_logit_gap)` 从低到高淘汰，保持祖先闭包。
  这个分数是未校准启发式，不是接受概率，不把已计算量直接算成最终收益。
- 等分对照每请求最多两个缓存节点；零预算对照直接执行原 M1 step。三个入口分别为
  `shadowcache_global2`、`shadowcache_local2`、`shadowcache_zero`，不会在线扫参数。
- 第一版只允许 Ouro 的独立分层 KV。Huginn attention coda 的分支缓存尚未验证，明确拒绝。
  已在运行的 Huginn Forest 和全部正式队列保持源码与参数不变。

## 验证和实验

CPU 检查逐行比较零预算与原 M1 的 Lane、NodeKey、提交和丢弃；覆盖草稿 1/2、batch 1/3/32。
另检查真正暂停后同一 key 的连续进度恢复、跨请求预算转移、祖先闭包、连续到达、EOS 和回收。
真实 CPU Ouro tensor 模型强制 draft 翻转，而 target logits、hidden、KV 完全来自实际模型；
恢复结果与逐前缀 dense 全深度 AR 比较。检查不替代 A800 的 SGLang 验证。

接下来 GPU 开发对照同卡、同输入、同物理 arena、共享 SGLang AR，每臂一次。先 B32/16 token
短验证，再 B64/128 token 和 B1/128 token。B1 同时包含 LoopFill N16 强对照。记录吞吐、core、
全部实际计算行、恢复节点/loops、淘汰/失效节点和跨请求借用；失败保留原始阶段与 OOM 信号。
这些开发输入不计入原固定 64 次验收。只有开发收益成立后才进入原冻结条目，保留全部负结果。

零预算的物理轨迹一致不代表耗时严格相同：controller 仍有主机调用开销，需要实际零预算控制。
缓存仅避免重算，不会因为缓存本身而增加前向并行量；命中率太低时应停止推广。
