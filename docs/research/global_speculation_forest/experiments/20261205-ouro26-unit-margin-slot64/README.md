# Ouro-2.6B B64：实际冻结slot0的共同arena

预声明：只运行原冻结Ouro-2.6B / d1 / historical的B64 slot0一次，15个计时臂。不是完整64次，不重跑已成功的B16，不覆盖[原实验的KV容量拒绝](../20261205-ouro26-unit-margin-controls/README.md)。

输入条目、顺序、batch=64、每请求128输出、warmup的4输出token、所有方法配置与5120候选行预算保持相同。唯一配置差异是所有方法共同arena按本轮实际slot0分配，而非按未执行的其他八组最长输入预留。逻辑槽从40064降为16640，T4物理槽从160256降为66560。保留原arena与整个cell的冻结slot摘要，不提高memory fraction、不减少输入或候选预算。配置、成本和KV分配见每臂绑定。

共同SGLang AR、九个投机基线、unit Forest、同算法fast、精确margin .125、margin fast、linear split均实际执行一次。PackLoop沿用原B16成本的既有批轴估算，明确是近似调度输入，无新校准。失败单列原始阶段、信号、退出码，不填0×或降低batch。

CPU范围37项检查已通过，包括共同arena保留全部方法行数、读出深度映射、实际输入和完整输出空间，以及未改动原输入。GPU仍需独立通过实际加载、逐token共同AR、规范KV槽、逐臂绑定和终态GET备份检查。不得将本变体拼接成原未改配置的B64曲线。

[入口](../../../../../scripts/run_ouro26_unit_margin_controls.py) · [启动器](launcher.py) · [有限驱动](driver.py)
