# 完整词表Top-2读出的优化资格检查

已有Nsight轨迹显示Forest在读出选择上比LoopCache M1消耗更多时间，同时也执行更多计算行。
因此先分离选行、FP32完整softmax与Top-2，再决定是否值得融合；不预设所有端到端差距都来自它。

`bench/readout_probe/baseline.py` 只抽出现有操作，没有新优化kernel。
输入为真实模型的词表尺寸：Ouro 49152、Huginn 65536；首个代表形状为192个logits行、其中128个草稿行。
这些是算子诊断尺寸，不是新推理测试条目，也不改变固定64批的预算。
独立reference显式计算稳定指数和完整分母，再使用相同PyTorch Top-2。
CPU检查涵盖FP16/BF16/FP32、均值相同的ties、softmax下溢、重复索引和非二次幂词表。
target argmax仍由原路径产生；任何后续kernel都必须通过其单独检查，不得改成Top-2内重归一化。

硬件门禁已在被选定的GPU7上验证CUDA context和工具可用性，未对该卡执行新的模型计时。
Nsight Compute的metrics查询通过不等于已经采到性能计数器，实际NCU报告仍须取得。
正式64组对照期间仅准备代码；算子GPU计时/NCU在该有限队列终态后才申请空闲GPU6。
保持GPU7唯一常驻，总卡数不超过两张。当前轮正式对照继续使用a6a17a6冻结代码。

基线包装器为统一测量接口增加两个小输出copy，未来候选必须保留相同包装开销。
微基准输出不能直接当作模型吞吐提升；它只用于定位瓶颈及验证数值契约。
算子计时采用一个计时批、少量kernel重复以检查计时稳定性，模型测试仍每臂只执行一次。
NCU单独捕获一次算子，排除随机数据生成和预热；使用全部实际算子launch，不能把初始化kernel当成瓶颈。

使用cuda-kernel-optimizer的硬件、参考契约、正确性、稳定计时、实际NCU五道检查。
在它们全部通过前不生成候选kernel；失败保留停止原因，不能把未知指标当作零。
截至本记录，只有硬件与CPU/静态契约通过，没有候选kernel或新的速度提升结论。

CPU真实词表扩展发现9/54例原softmax与独立公式概率差异（ID一致），已用FP64进一步核对。
新增adversarial验证器将“兼容原执行结果”和“独立公式误差”分开记录，不能混为数学恒等验证。
原GPU门禁保持独立reference；新增验证器不替代其基线、稳定计时或NCU证据。

新typed适配器e0aef46已通过三seed GPU独立参考、运行时ABI、memcheck/racecheck和单批事件计时，
现有算子平均0.43479ms；不是新算法或模型加速。NCU首命令因launch-count=0无效失败，
已保留原记录并只重试剖析；完整指标超时后切换basic，尚须以实际终态判定门禁。

完整读出NCU重试已通过：basic采到全部23个kernel，导入成功，36个指标可解析。
原计时不重跑；缺失DRAM字节/stall保留unknown，不作roofline或模型加速结论。
[紧凑证据](experiments/20261204-readout-ncu-complete/README.md)及原失败均已保留。

后续完整模型开发对照已完成27测速臂，收益不一致；额外18项GPU条件中出现10项有限输入排序差异和6项-inf块失败。
候选不进入正式64组。原54例通过和0.132ms保留为有限覆盖范围的诊断，不能证明通用替换。
[模型HTML](experiments/20261204-fused-model-readout/report.html) · [新增反例](experiments/20261204-readout-regressions/README.md)。
