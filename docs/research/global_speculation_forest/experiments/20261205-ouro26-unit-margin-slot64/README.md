# Ouro-2.6B B64：实际冻结slot0的共同arena

预声明：只运行原冻结Ouro-2.6B / d1 / historical的B64 slot0一次，15个计时臂。不是完整64次，不重跑已成功的B16，不覆盖[原实验的KV容量拒绝](../20261205-ouro26-unit-margin-controls/README.md)。

输入条目、顺序、batch=64、每请求128输出、warmup的4输出token、所有方法配置与5120候选行预算保持相同。唯一配置差异是所有方法共同arena按本轮实际slot0分配，而非按未执行的其他八组最长输入预留。逻辑槽从40064降为16640，T4物理槽从160256降为66560。保留原arena与整个cell的冻结slot摘要，不提高memory fraction、不减少输入或候选预算。配置、成本和KV分配见每臂绑定。

共同SGLang AR、九个投机基线、unit Forest、同算法fast、精确margin .125、margin fast、linear split均实际执行一次。PackLoop沿用原B16成本的既有批轴估算，明确是近似调度输入，无新校准。失败单列原始阶段、信号、退出码，不填0×或降低batch。

状态：15臂已完成并独立审计，全部逐token匹配共同AR。unit fast为917.572 token/s、精确margin fast为901.578、linear为947.769；PackLoop为1024.744、AR为302.092。unit fast仅为最强参考的0.8954倍，不晋级完整64。

所有unit/margin/linear均为136 core、32960实际行；margin本组没有减少工作。PackLoop为105 core、38656行，更多行但较少推进次数，仍获胜。PackLoop的B64批轴成本来自原B16估算，不能当作新精确校准。

CPU范围37项检查已通过，包括共同arena保留全部方法行数、读出深度映射、实际输入和完整输出空间，以及未改动原输入。GPU加载、逐token共同AR、规范KV槽、逐臂绑定、源码/计划、终态GET备份均已核验。不得将本变体拼接成原未改配置的B64曲线。

源码`eddd51d79e5481a88a56d9500a74566af6e41756`；结果SHA256 `8a144c00e500eacf913b0fd8b4b1e23e3a4c180f8905700203ca818e17797539`。
终态备份587014 bytes，GET回读SHA256 `aed4572ad2d7a8bc0530b9a708832e107b2c5f9b6098d16f72ad44481d0ab80f`。
最初手工传错完整revision，在snapshot checkout前置阶段失败，未打开CPU测试或GPU；部分目录另名保留，见[事后工具输出记录](setup-failure.json)。修正为实际commit后完成，不重复成功臂。

[图表](report.html) · [CSV](metrics.csv) · [独立审计](audit.json) · [终态](terminal-matrix.json) · [GET备份](terminal-backup.json)

[入口](../../../../../scripts/run_ouro26_unit_margin_controls.py) · [启动器](launcher.py) · [有限驱动](driver.py)
