# 完整词表读出：运行时契约与真实GPU基线

源码e0aef46，独占的临时GPU6；GPU7保留常驻真实模型。未运行模型推理或重新生成PackLoop成本表。
代表形状R192/V49152/D128，FP16。这里只抽出现有gather→FP32完整softmax→Top-2，未生成优化kernel。

三组seed7/19/41通过独立参考比较：token ID完全一致，最大概率差约2.33e-10，输入未改写。
实际张量ABI检查覆盖形状、dtype、device、合法行索引、独立存储、输出形状/顺序；
不会用任意int64随机值重写语义索引。参考通过原地输出缓冲传回结果，和基准接口一致。
memcheck为0 errors，racecheck为0 hazards/0 errors/0 warnings，日志及SHA绑定到实际代码、设备和尺寸。

五次CUDA事件耗时为0.43008/0.42496/0.42496/0.46899/0.42496 ms，平均0.43479 ms。
三次预热排除计时；这是一个事件计时批，不是五次模型推理、独立吞吐收敛或SOTA证据。
基线适配包含两次小输出copy，后续候选需使用匹配的包装；最终仍必须用真实模型验证端到端收益。
独立展开公式参考约0.52081 ms，仅用于比较数值与接口，不是更强的算法基线。

首次NCU命令中的launch-count=0被该版工具拒绝，停止发生在采集前，无有效NCU报告。
原失败状态、日志和读出计时已保存；后续以合法上限16重试采集，复用此份计时，不重新测速。
该目录不能证明NCU已通过或允许生成候选。重试结果另存，失败不覆盖也不补零指标。

[原始事件与契约收据](baseline-bench.json) · [sanitizer绑定](sanitizer-proof.json) ·
[memcheck](memcheck.sanitizer.log) · [racecheck](racecheck.sanitizer.log) ·
[原NCU失败](ncu-top.json) · [失败原文](ncu-failure.log) · [整包回读备份](backup.json)
