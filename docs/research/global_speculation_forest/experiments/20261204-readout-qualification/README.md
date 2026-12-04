# 完整词表Top-2：基线资格检查排队

真实等待进程3040321，等待固定64组driver 3035259终态后，再申请空闲GPU6。
等待时不持有GPU lease或CUDA模型，不占用第三张卡。
GPU7仍为唯一常驻模型进程，正式GPU6队列使用冻结代码；没有向活跃执行器注入修改。

硬件检查在选定GPU7上创建过短暂CUDA context并解析工具，未运行模型或算子计时。
该检查仅证明工具/运行环境可用；`can_read_counters=true`由metrics查询派生，不能替代实际NCU采集成功。
A800 CPU参考契约检查3项通过，本地静态preflight通过；尚无GPU算子基线速度或优化kernel。

计划基线尺寸R192/V49152/D128，FP16。复用既有softmax+Top2，完整词表分母；
成功后仍须检查NCU实际kernel名称并打开优化迭代，才能生成候选。
若稳定计时或计数器采集失败，停止该kernel路径并保存stop原因；不会把不完整门禁当成功。
算子资格检查不能作为真实推理加速结论。

[排队启动清单](launch.json) · [等待状态快照](status.json) · [硬件发现记录](hardware-discovery.json) ·
[CPU检查](cpu-validation.log) · [有限诊断driver](driver.py) · [参考契约说明](../../readout_qualification.md)
