# Ouro 深度与宽度联动：预声明机制对照

本轮以已完成的Ouro负结果为依据。相对gap三档均变慢，不再沿用；中间档linear仍不如PackLoop，单靠树管理优化也未解决B1质量损失。先检验浅层读出与分叉宽度的组合。

使用原冻结Ouro-1.4B/d1/historical的slot0，在B1、B16、B64各一组。每档15臂：共同SGLang AR、原九基线、原Forest、固定R1/R2单分支、固定R1/R2 Top2、在线深度/宽度联动、linear split。128输出token，warmup生成4个token并排除计时，每组每臂仅计时一次，使用同一GPU7及共同arena；没有新校准。

在线候选的预声明规则：

- 实际活跃数A≤2：R1/R2、全局N16×A候选预算、Top2、Q4。
- A>2：回退原load_joint16_ouro的R1/R2/R3、单分支、Q0与原预算规则。
- 每次prepare共同边界更新未来读出；保留已有hidden/KV和completed，不补造跳过的反馈、不重放已执行深度。完整R4始终负责提交。
- 只先支持Ouro T4。共享coda和Huginn动态深度仍未获资格；不以新配置字符串声称其已实现。

两个静态对照都保留原预算与后缀开关，仅改变读出深度或分叉规则，区分浅读出、Top2与在线联动的影响。B1在线规则与静态R12 Top2应逐物理调用相同；高负载在线规则应回退原Forest。

本轮是三个已观察开发槽位，不是新64次验收或盲测。首先要求输出与同轮AR一致、完整target不变、规范KV槽位与工作守恒成立；若没有速度/机制支持，不扩大到64次。OOM或其他失败保留原始信号，不填零、不降batch。

CPU检查涵盖真实tiny Ouro稠密AR、到达/尾部活跃数变化、quiet工作守恒、实际SGLangOuroExecutor.advance过滤R3后不进入coda/LM-head，以及配置拒绝域。物理R3读出消失不代表总工作或总时间必然下降，仍须读取GPU结果。

[执行入口](../../../../../scripts/run_ouro_depth_breadth_controls.py) ·
[CPU行为测试](../../../../../tests/test_recurrent_forest_readout_bands.py) ·
[有限驱动](driver.py) · [启动器](launcher.py)
