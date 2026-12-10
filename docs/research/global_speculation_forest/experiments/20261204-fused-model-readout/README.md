# 共同融合读出的真实模型开发对照

Ouro-1.4B/d1，独立Diverse16输入，B64/8/1各一次共同SGLang AR，27个测速臂与9个短验证臂均匹配。
同卡GPU6、同物理arena、每方法变体一次，无OOM。全部收据已直传备份并回读。

| B | Forest global变化 | Forest local变化 | LoopFill N16变化 |
|---|---:|---:|---:|
|1|−1.50%|−1.71%|+0.77%|
|8|+0.48%|+3.61%|+1.09%|
|64|−3.32%|+1.90%|+0.95%|

core和行/token在每对中一致，但算子3.30倍没有转为显著一致的模型收益。
B64等分869.60 token/s比本次LoopCache M1 864.94高约0.54%，单次差距不足以宣称SOTA；
全局置信度版本834.16更慢。B8、B1仍低于本次融合LoopFill。没有全九baseline或正式64组覆盖。

每对legacy固定先跑、fused后跑，未反转顺序；只有fused有额外Python调用计数和包装copy，
不能从这些单次差距分离顺序/主机开销/数值差异，不能挑最快结果替换正式点。
legacy的calls=0表示未调用fused hook，不代表没有普通Top-2操作。

后续[额外反例](../20261204-readout-regressions/README.md)还证实了概率下溢/舍入并列及-inf块问题，
候选不作为通用legacy替代，不切入正式64组。这里已测输入全部匹配AR，工作量相同；范围必须保留。

[HTML与图](report.html) · [完整CSV](metrics.csv) · [配对CSV](paired.csv) ·
[审计](audit.json) · [直传备份](backup.json)
