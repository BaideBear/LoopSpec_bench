# Ouro-2.6B：结构快速路径与精确margin的跨模型资格检查

状态：已结束并独立审计，终态`complete_with_failures`。B16完成15个计时臂、全部匹配共同AR；B64在模型加载、计时前触发`kv_capacity_rejected`，退出码1，没有吞吐点。不能把Ouro-1.4B的计时或正确性结果改标签后当成2.6B结果。

B16：unit 270.613、unit fast 270.765、unit+margin 266.292、margin fast 266.934、linear 269.587 token/s，均低于PackLoop的326.310；共同AR为79.633。原始B64信号：`SGLang KV pool is too small: need 160256 slots, have 133734 available`，不是CUDA OOM。失败原样保留；按实际slot0重建共同arena的变体尚未GPU测量，不计入本实验结果。

[图表与结果](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [终态](terminal-matrix.json) · [原始失败日志](b64.log) · [GET回读备份](terminal-backup.json)

本轮补上另一个目标模型的直接证据：使用原冻结Ouro-2.6B/d1/historical的B16/B64各一个slot0，每档共同SGLang AR、原九基线、unit Forest、unit fast、unit+.125精确margin、margin fast、linear split，共30计时臂。每请求128输出token、warmup生成4个token排除计时、每臂一次，共同GPU7、相同输入与arena。所有方法都实际加载2.6B manifest绑定的模型，不运行HF AR。

为什么即使1.4B未胜出仍测此项：核心尺寸、GPU边际行成本和原生draft轨迹不同，结构优化及margin的收益不能跨模型外推。这里只做两个有限组，若没有支持，不扩大完整64。原方法行为和两类因素与[1.4B对照](../20261205-ouro-unit-margin-controls/README.md)相同，但源输入、模型权重、成本绑定和计时重新检查。

B16沿用原成本工件；B64因原成本形状缺项，显式启用既有`allow_ouro26_batch_estimates`，使用原2.6B/d1/B16历史成本表按现有估算器扩展。估算只影响PackLoop调度输入，保持独立披露，不称精确同卡校准或论文最优调度。无需新增成本校准；若输入资格或估算域检查失败则保存失败，不能静默绕过。

原冻结输入条目、顺序和摘要不变；CPU配置测试只验证模型资格入口，不能替代实际2.6B推理。CUDA OOM、KV拒绝、容量预检和进程信号分别保存，不降batch或填0×。本项是开发证据，不计作新的完整64次。

[执行入口](../../../../../scripts/run_ouro26_unit_margin_controls.py) ·
[有限驱动](driver.py) · [启动器](launcher.py)
