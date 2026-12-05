# Ouro原生gate：core之后的Extend/Wait

预声明有限开发实验，尚无GPU速度结果。原冻结Ouro-1.4B / d1 / historical的B1/B16/B64各一个slot0，每档15臂（共同SGLang AR、九基线、unit fast、native gate阈值0/.1/.5、linear）。每臂一次，128输出，warmup生成4个输出token排除计时。不是完整64，也不再扫描阈值追逐单遍最快点。

背景：[Ouro-2.6B B64共同arena](../20261205-ouro26-unit-margin-slot64/report.html)中，少行的unit需要136 core，而PackLoop为105 core；精确margin没有省工作。尝试原生gate只是一条可证伪的读出成本控制，不能假定会解决推进轮次缺口。

保持unit fast的R1/R2/R3及完整T4。R1/R2本次core完成后，在归一化hidden上计算checkpoint的early_exit_gate，使用float32 sigmoid信号，低于固定阈值时显式返回DeferredDraft，不执行该行LM-head/coda、不生成新子token，hidden/KV进度照常推进。R3、完整target永远不gate；target仍决定所有提交。阈值0是all-pass开销控制，分数未经本项目命中校准。

真实GPU入口先把已加载gate的weight/bias逐元素与manifest绑定的safetensors核对，缺失、不匹配或未验证权重则拒绝；不初始化替代头。回调正常/异常均恢复。gate投影、索引、sigmoid、GPU到CPU同步和所有判断均在实际runtime计时内，验证checkpoint的准备工作排除计时。记录后端eligible/deferred与实际head行，以及策略收到/同step结算的deferred数。

本地55项CPU检查（53执行、2个环境相关跳过）已通过：all-pass逐Lane/Retention/head行/工作一致；强制defer真实tiny Ouro输出匹配dense AR，R3/target保留，实际head行减少；真实SGLang advance方法的core/post/head调用边界；safetensors权重证明、缺失/改权重拒绝、并列阈值、非有限信号、普通策略拒绝、callback异常恢复。同套件包含B1/B16/B64冻结profiles未改动参考与阈值绑定的检查；不用CPU结果代替GPU性能或普遍正确性。

成本沿用原工件，无新校准；所有参考保留原配置、输入、共同arena和规范空闲KV。每组sealed绑定、退出码、原始OOM/KV失败与GET备份独立保存；不补0、不降batch。没有机制与端到端支持则不扩大正式64。

[机制与权重证明](../../../../../bench/recurrent/native_gate.py) · [执行入口](../../../../../scripts/run_ouro_native_gate_controls.py) · [CPU检查](../../../../../tests/test_recurrent_native_gate.py)
