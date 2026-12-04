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

后续数值检查新增54个人工算子用例：三个词表尺寸257/49152/65536，三种精度，以及随机、均匀、
相同峰值、下溢、近似并列和非连续行。兼容现有PyTorch行为的契约全部通过。
独立FP32归一化公式在9例概率上超出1e-7/1e-5阈值，token ID仍一致；
进一步用FP64检查，原CPU softmax最大绝对误差约3.752e-6，独立公式约2.355e-7。
[完整CPU数值记录](adversarial-cpu.json)保留两类误差；这不代表GPU实测、kernel已优化或算法不等价。

新的validate入口对旧实现兼容性和独立公式误差分别记录；不会把后者静默计为零。
原GPU资格队列仍运行冻结741c36d快照及其独立reference，不因新增兼容性检查而放松其门禁。
若独立reference、稳定计时或NCU失败，仍须停止并保留失败。新增检查将在未来候选生成后复用。
7项CPU测试会主动注入错归一化、输入改写、错误ID，确认验证器能拒绝它们。
