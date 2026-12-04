# 读出算子首次基线停止：参考输出ABI错误

源码741c36d的有限GPU6任务在正式64组结束后启动。硬件和静态契约通过，算子基线正确性失败，
未执行有效计时或NCU，未生成优化kernel。进程3040321已终止；正阈值模型实验按队列继续。

错误是reference返回了dict，但bundled benchmark忽略返回值、读取原地输出缓冲，导致参考值全为零。
这属于本项目的参考接口错误，不能归因于SGLang、算法、精度或OOM，也不计为模型测速失败。
当前reference已补ids.copy_/probs.copy_；验证器使用独立参考输出，防止参考提前填充候选输出造成假通过。
9项CPU检查通过，包含忽略返回值的ABI验证，以及空实现、错归一化、输入改写和错误ID拒绝检查。
修正后的版本还没有GPU速度或NCU资格证据。

另发现bundled Triton路径将contract_pass留为inconclusive，只有静态preflight不能令严格门禁通过。
后续需提供真实运行时张量/输出/不改输入契约证据，不可手动把inconclusive翻成pass。
原始输出、state和stop保持原样；failure阶段记录baseline_benchmark，不补零倍速。

此前54个人工CPU用例覆盖257/49152/65536词表、三种精度、六类分布和布局。
[CPU记录](adversarial-cpu.json)分别记录legacy兼容性与独立公式/FP64误差；
9例原CPU softmax与独立FP32公式概率超过1e-7/1e-5阈值，但ID一致。
这份数值诊断不代表GPU测试，也不替代尚未通过的GPU门禁。

[停止状态](status.json) · [基线失败收据](baseline-bench.json) · [基线阶段日志](baseline_benchmark.log) ·
[stop](stop.json) · [完整小型证据直传回读备份](backup.json) · [初次硬件发现](hardware-discovery.json) ·
[数值与输出契约说明](../../readout_qualification.md)
