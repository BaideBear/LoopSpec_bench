# 读出融合：首次候选的预声明

baseline e0aef46，通过typed ABI、三seed、真实memcheck/racecheck、稳定事件计时和完整basic NCU。
严格open-iteration在GPU6通过后才生成候选。完整报告含23个读出kernel，排除初始化和预热。

本轮只选`memory.kernel_fusion`（memory P1）：相邻gather、转换、softmax和Top-2使用完整中间矩阵。
候选用1024词块计算FP32局部max/sum/Top-2，再合并所有块的完整词表分母与全局Top-2，两个kernel。
保留和原基线一致的两个输出copy。没有两候选重归一化、缩词表或改变target argmax。

其余预算不填充：DRAM字节和stall缺失，compute利用率unknown；不据低tensor计数引入矩阵方法。
连续词表访问原本已合并，无新增coalescing方法；不引入低精度、异步流水或图捕获。
roofline工具仅给出bottleneck-gap heuristic，不把带宽分类当成完整瓶颈证明。

固定单分支、1024词块、4 warps；首次不做超参数扫描。CUDA Top-k平分行为必须通过legacy严格检查，
不能静默放宽ID契约。先检查三seed及54个adversarial条件；任一失败不计时、不集成到模型。
若全部通过，再运行memcheck/racecheck、单批五事件计时与匹配NCU。算子提升不等于模型吞吐提升。
