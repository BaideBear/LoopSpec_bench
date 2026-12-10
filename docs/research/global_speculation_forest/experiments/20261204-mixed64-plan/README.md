# 原冻结64批的候选输入规划

状态：**输入规划已验证，GPU验收未启动**。本轮候选配置仍为已有load_joint16；后续算法若变化，另建新计划，不能覆盖这份。

- 代码15bdf6d；3模型×2草稿标签×2面板×7batch=84档，共768组批推理。
- 每模型/草稿/面板合计64批，每臂一次；包含一个优化全深度SGLang AR、九个原始对手和Forest。
- 原冻结文件SHA-256仍为1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc。
- [输入计划](input-only-plan.json.gz) SHA-256为2574c077b2fa2160a05f162e19f7ff17cdb277ee87b52b5f415f4193bfb3ebd5。
- [显式候选配置](candidate-selection.json)；本机及A800各12项CPU检查通过，含原条目顺序、摘要、64批配额和篡改拒绝。

Huginn B64输入规划的KV下界约36.8–37.4GiB（历史）与65.5–66.5GiB（独立）。
未包括模型与工作区，这不是实测容量通过或OOM信号。CopyLoop活跃行上界和共享coda的实际历史数均纳入规划。

计划明确execution_ready=false；仍须绑定既有PackLoop成本/宽度工件和验证实际cell运行器。
没有GPU准入、权重加载、HF AR或新校准。本目录没有新性能成绩。
