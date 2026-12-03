# Ouro 两模型端点：低 batch 改善，但仍未超过强对照

[HTML 图表](report.html) · [CSV](metrics.csv) · [审计](audit.json)

代码 `8e3e8b8`，Ouro-1.4B/2.6B各B64/B1十一臂，共44个开发测速臂、22个短验证臂。
每请求128 token，每臂一次；全部逐token匹配各组同卡共享SGLang AR，无OOM。
两模型分别运行41项远端CPU检查，全部通过。

| 模型/B | 本轮最强对照 | 对照 token/s | 在线全局 | 相对对照 | 在线等分 | 相对对照 |
|---|---|---:|---:|---:|---:|---:|
|1.4B / 64|LoopCache M1|910.338|861.095|0.946×|878.966|0.966×|
|1.4B / 1|LoopFill N16|36.852|33.521|0.910×|34.007|0.923×|
|2.6B / 64|LoopCache M1|603.916|585.387|0.969×|579.543|0.960×|
|2.6B / 1|LoopFill N16|16.613|14.934|0.899×|14.990|0.902×|

在线规则与Huginn一致：候选总预算max(3A,16)，A≤2启用Q=4。
模型读出改为R1/R2/R3、T=4，不套用Huginn的coda共享或bulk metadata路径。
低batch比静态窄树更快，但仍落后于LoopFill约8%–10%；高batch距LoopCache M1约3%–5%。
这排除了直接将当前参数当作完整目标的结论；全局与等分的优势也不一致。

对照覆盖WaveFront、双草稿LoopSpec、CopyLoop、LoopCache M1、LoopFill N16，
不包含全部九个方法。B64重复Diverse16四份，B1只有第一条并复用同模型的B64物理arena。
没有正式mixed64验收结果；不能跨模型或旧集群拼接加速比。

有限GPU6进程结束后释放，GPU7仅保留一个真实模型服务。
两份小型证据包均由服务器直接上传共享存储并完整回读校验：

- [1.4B备份](ouro-1.4b/backup.json)：134059字节，SHA-256 `1649b57d8d986b0a13bcc200addac2e02e9d1bf7c0c1db34ca03477130c92997`。
- [2.6B备份](ouro-2.6b/backup.json)：132313字节，SHA-256 `aada421f9fe5f010d6fac5becee141754833597f7c5b438b78b8cbaf69e7e460`。
