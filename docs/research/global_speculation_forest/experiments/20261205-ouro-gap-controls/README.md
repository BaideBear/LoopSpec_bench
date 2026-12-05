# Ouro 相对 logit gap：三个开发槽位的负结果

2026-12-05 收回并独立审计。原冻结 Ouro-1.4B / d1 / historical 的 slot0，B1/B16/B64 各一组、每组八个臂：共同 SGLang AR、M1、LoopFill、PackLoop、原 Forest、gap Forest、unit Forest、linear split。每请求输出128 token，warmup生成4个token且排除计时；每个臂只计时一次。

源码 `17d195500e744a6f382d9e13de1f8b2abcff4a7a`；物理 GPU7
`GPU-58be08bf-a633-ff91-026d-3b66305e451e`；候选计划 SHA256：
`09ea117142675b377cffb9c1054e3df1ae52b5c819353d2f6691464e76773c3d`。
原输入、请求顺序、arena、原成本及width绑定保持一致，没有新校准。

| B | 原 Forest token/s | gap Forest token/s | 相对变化 |
| --- | --- | --- | --- |
| 1 | 36.983 | 36.468 | −1.39% |
| 16 | 462.600 | 449.087 | −2.92% |
| 64 | 1357.185 | 1295.300 | −4.56% |

24个臂全部精确匹配各自共同AR，gap没有得到加速支持。B64 linear split 1467.975 token/s略高于同轮M1 1452.446，但只覆盖所选参考和单个组，不能称九基线最强或正式64次领先。不同卡/组的既有端点结果不能拼入。

相对gap用两个logits的差值代替全词表概率，是排序算法变化，不能称kernel精度漂移。完整target的选择不变，但候选排序和实际工作量可能变化。

`summarize.py`独立重建原输入与顺序，验证sealed结果和绑定、源码SHA、原arena、规范空闲KV槽位、原成本来源、配置默认值归一化，以及逐输出见证。原Forest配置新增的中性默认字段在旧计划中未显式保存，两侧通过`ForestConfig`归一化后核对；这不更改测量结果。

证据限制：原外层启动脚本没有保存最终退出码或driver终态JSON；早期输入路径/配置预检失败日志未完整保存。事后清单明确标记未知，不从成功的sealed结果倒推出原进程退出码。已完成24个计时臂的sealed结果没有中断记录。不要将“成功测量未中断”扩大为“整个启动过程没有重试”。

远端只读收回小型结果后，直接从集群向持久存储PUT备份并GET验证，未通过本机中转模型/环境。精简包589254 bytes，SHA256：
`46bf5b8b8a121ce46146afe9726184e8a73fe7d0184e8536d89490fe1db33b58`。
它是事后证据包，不补造原始终态。

[HTML图表](report.html) · [CSV](metrics.csv) · [审计](audit.json) ·
[事后清单](retrospective-inventory.json) · [GET备份收据](backup.json) ·
[运行脚本](run_gap.sh) · [运行日志](run.log) · [测量入口](../../../../../scripts/run_ouro_gap_controls.py)
