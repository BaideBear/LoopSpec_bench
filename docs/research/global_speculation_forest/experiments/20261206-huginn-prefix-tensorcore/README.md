# Tensor Core 前缀路线：生成前检查

此前的成对scalar KV加载复用在真实B64上无正收益，见
[修正版负面结果](../20261206-huginn-shared-prefix/continuation-v2/report.html)。
下一假说是对共享前缀query使用Tensor Core attention，降低scalar归约成本。
这只是待检验的实现假说，不是新颖性或性能结论。

遵循 `cuda-kernel-optimizer` 的生成前硬件、正确性与NCU证据门槛；
用户已取消重复计时与校准矩阵，所以只允许一个预声明实现，
没有kernel微基准排名或超参数网格，不新增正式推理批次。

2026-12-06的基线检查使用现有scalar kernel、真实Huginn的D96与55个heads，
以及11个合成query的只读资格负载。它不是完整B64推理工作。
硬件/工具发现通过，但NCU 2024.1准备kernel失败：

```text
Failed to prepare kernel for profiling
Unknown Error on device 0.
The application returned an error code (9).
No kernels were profiled.
```

`generation_allowed=false`，没有生成Tensor Core候选。
不能把工具发现成功误当作实际counter采集成功；
错误本身也不能证明根因一定是CUDA13兼容性。
原始日志、hardware结果与stop收据见 `baseline-ncu/group-archives/`。
兼容工具未取得前，此路线停止，不绕过门槛生成或测速。
