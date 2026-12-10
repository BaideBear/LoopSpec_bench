# 完整词表读出融合：算子验证

实验源码ab82faf，kernel SHA256 `5c84c6af2b544c622bb929f4af4b1d3cc03d5a2479c4225c15d61a1baeadcabf`。
硬件A800 GPU6；R192/V49152/D128/FP16。严格open-iteration在代码生成前通过，记录已保存。

原算子平均0.43479ms，融合候选0.13189ms，约3.30倍；一个五事件批、原始耗时全部保留，
不是模型速度或独立重复的置信区间。候选robust CV约5.11%，通过预声明10%阈值。
完整basic NCU显示23个kernel变为2个（chunk reduction与全局合并）。

三seed ID完全相同，最大概率差4.66e-10。54个真实GPU边界条件覆盖FP16/BF16/FP32、
词表257/49152/65536、uniform/tied peaks/underflow/near tie/strided/重复索引，全部满足legacy契约。
目标argmax不变；完整词表分母保留。真实memcheck与racecheck均零错误。

流程失败也保留：第一次候选NCU查找了错误文件位置；第二次自定义profile入口漏收通用artifact参数。
第三次仅补采同一候选NCU成功，代码与原计时复用。原严格iteration保持stopped，
verified_iterations=0，不能声称完成严格优化循环或已通过SASS/归因验证。
这些是采集适配问题，未在失败后重新生成候选或放宽数值契约。

后续以显式实验开关接入共同SGLang读出，对每个baseline及Forest进行legacy/fused同卡配对，
共用AR。默认执行路径保持原设置；端到端固定64批尚未测这个融合候选。

[事件计时](forest-readout-fusion-ab82faf/bench.json) ·
[54例边界验证](forest-readout-fusion-ab82faf/adversarial.json) ·
[真实NCU](forest-readout-fusion-ncu-ab82faf.retry2/ncu_top.json) ·
[完整证据包回读](forest-readout-fusion-ab82faf/backup.json) ·
[补充NCU包回读](forest-readout-fusion-ncu-ab82faf.retry2/backup.json)

后续发现[额外有限输入反例](../20261204-readout-regressions/README.md)，候选并非通用legacy兼容。
原54例通过只限该覆盖范围，模型开发对照收益也未一致；不切入正式固定64组。
