# 下一轮：用原生 Ouro gate 决定 Extend 与 Wait

状态：预声明机制已实现并通过CPU行为检查，GPU速度尚待独立对照。依据是R12/Top2联动45臂、结构margin30臂和Ouro-2.6B独立B16/B64均未超过强参考；不是继续扫描同一阈值来追逐单遍最快点。

新增[正式开发对照预声明](experiments/20261205-ouro-native-gate-controls/README.md)、[代码](../../../bench/recurrent/native_gate.py)和[测试](../../../tests/test_recurrent_native_gate.py)。采用显式DeferredDraft，不含伪token；运行前核对真实checkpoint gate weight/bias，只有R1/R2本次读出可延后。完整target与R3保留。CPU行为证据不能替代GPU速度。

## 已检查的真实代码路径

新集群LoopSpec源码`41aa710ed7c9ce908cffa03597be5d1df19d7b56`：

- `sglang_recurrent/modeling/ouro.py`的`OuroRecurrentExecutor`保留已加载的`early_exit_gate`，当前固定深度forward不执行它。
- HF模型定义每个recurrent step的norm后都可计算该gate。SGLang核心输出同样经过step_norm，可在核心完成后、coda/LM-head之前检查，而无需额外recurrent forward。
- 当前统一执行器只有真正选择的readout行进入coda/LM-head；R3固定跳过虽有物理节省，但上一实验没有端到端收益。下一实验应保留成熟R3，只在R1/R2按廉价信号选择是否读出。
- 原生gate输出不是经过本项目校准的draft命中概率，更不是提前提交证书。用户归档材料中的AUROC是动机，不能当成当前冻结输入已经证实的性质。

## 预声明机制

完整T4、现有全局预算与后缀规则不变。只在R1/R2的本次core完成后计算原生gate；R3和完整target始终读出。

保留三个研究臂：gate阈值0（all-pass成本控制）、0.1、0.5；不用本轮答案拟合阈值，不重新做PackLoop成本校准。低于阈值时不执行本次coda/LM-head，也不生成新子节点或伪造预测；父节点继续完成必要循环，已有合法分支可保留。这里的Wait不是提前提交或改变target。

接口必须显式表达“draft被延后”：不能用token=0假装模型预测，不能让目标行被gate。普通策略收到延后信号应明确拒绝。研究回调只在指定臂启用，正常/异常退出都恢复，原基线不读gate。

## 必须先证实的内容

1. gate权重确实来自当前模型manifest绑定的checkpoint；缺失时拒绝，不随机初始化或静默回退。
2. 实际LM-head/coda行被省略；额外gate投影、索引与GPU到CPU同步全部计入计时。跳过head不表示总行数或循环次数必然减少。
3. all-pass与原Forest输出、每个计算前缀、Lane与KV状态一致，只增加实际gate成本。
4. forced-defer仅跳过R1/R2；R3/target永不跳过，精确输出和KV回收仍通过真实tiny Ouro与稠密AR验证。
5. 区分后端发出的延后行数、策略收到的延后行数及因target提交已经废弃的反馈；所有额外工作入账。
6. 先在原B1/B16/B64各一个开发slot做共同AR和九基线对照；没有机制和速度支持不进入完整64次。

同时已确认LoopSpec有`RecurrentCudaGraphRunner`，但它管理自己的持久状态bank、metadata payload、DecodeSlotPool和请求映射。当前统一执行器有独立KV租约，不能只开开关就宣称获得等价Graph；这需要单独的状态/KV/packed路径适配和共同底座对照，不把未验证的Graph加速混入本轮算法收益。
