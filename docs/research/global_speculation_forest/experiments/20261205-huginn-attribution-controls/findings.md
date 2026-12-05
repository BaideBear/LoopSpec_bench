# 首轮Huginn归因结果：54臂完成

源码 `c5cbf42a51e2a8cf6873dc2e90ae66a1dea5ee8d`。六个已知slot0开发组，每组九臂；全部匹配共同SGLang AR，无OOM、容量失败、中断或重测。

## 当前shared-coda候选：全局与逐请求分配

| 面板 | B | 共同AR token/s | 原global/metadata | independent/metadata | global / independent | 工作计数相同 |
| --- | --- | --- | --- | --- | --- | --- |
| historical | 1 | 4.342 | 21.246 | 21.481 | 0.9890× | True |
| historical | 8 | 34.997 | 157.937 | 166.598 | 0.9480× | True |
| historical | 64 | 301.494 | 563.871 | 560.373 | 1.0062× | True |
| independent | 1 | 4.318 | 21.984 | 22.021 | 0.9983× | True |
| independent | 8 | 34.867 | 96.288 | 96.085 | 1.0021× | False |
| independent | 64 | 263.127 | 393.068 | 401.160 | 0.9798× | False |

## 可以支持的结论

1. 24对plain/metadata控制的GPU工作、读出与每请求generation计数完全相同；此前CPU物理桥逐调用检查通过。metadata观察到5.07%–42.52%的净吞吐改善。这里GPU证据是工作计数，不冒充完整GPU逐lane/state轨迹。
2. shared-coda改变draft上下文和实际工作，收益随面板/配置变化，不能归类为单纯kernel优化，也没有证明它普遍优于独立coda。
3. 当前shared/metadata配置下，historical三档与B1 independent的global/local工作计数相同；不能从其单遍时间差推断更好的候选分配。B8 independent只差约0.21%，B64 independent的global慢约2.02%。
4. **该版本纯全局path-score分配未通过独立净收益的Go门槛**，不扩大该配置的正式64，也不把总体Huginn领先全部归因于全局算法。此结论不否定尚未实现/验证的依赖闭包、部分循环状态与边际物理成本调度。

## 解释限制与下一步

- 每臂一次，六个开发组，不能提供稳定性或统计显著性结论；所有组slot0采用同一预声明臂顺序，存在运行顺序/系统状态混杂。计数相同而速度有差别的项不能直接解释为算法收益。
- warmup按约定仅生成4token，未证明覆盖128token推理中所有动态shape。未单独排查首次shape/JIT/workspace效应；它是仍需区分的计时因素，不作为已经诊断出的减速原因。此轮不追加校准或重复来追逐最快点。
- 这是actual-slot共同arena，包含独立R24 coda bank；historical沿用prompt-KV共享，independent不共享。不能与旧正式64均值拼接成新候选曲线。
- 此轮未重新计时九个外部基线，只有共同AR和八个归因臂。因此不声称新增SOTA，也没有证明原始全模型/全batch目标完成。
- 后续先验证新的状态/成本决策能否改善相同上下文和执行底座下的工作，再进入正式64。逐请求版本保留为强控制。Raven先解决固定revision权重与适配资格，元数据已部分核实但集群读取超时。
- 所有失败、源码、输入、配置、arena、规范KV和输出见证均保留；精简终态证据包2,501,020字节，PUT后GET SHA均为 `968c1066ef67ab37a11dbd38480db6ecb01a6a25567a566b0bfb39a06d5e69f6`。

[审计](audit.json) · [速度CSV](metrics.csv) · [因子CSV](factor-effects.csv) · [图表](report.html) · [预声明](README.md)
