# Ouro TTFT / TPOT 实测（A800，2026-11-25）

两个模型、两种草稿深度的 batch=1 矩阵已结束。

FP16、greedy、每份输出 128 token；GSM8K/MATH-500 各固定原始前 5 题，每题重复 3 次，预热 1 次。所有 prefill 保持 eager；WFD 核心 R 使用新增的真实 CUDA Graph 路径，其他方法保留原生解码实现。

TTFT 从请求开始到首个已提交 token 可用；TPOT=(完整请求时间−TTFT)/127，排除首 token 之前的时间。每题先取三次测量中位数，再对五题取均值。服务方法按客户端 SSE 接收首 token 计时，进程内方法按 engine 首 token 可用计时，计时层级分开解读。

本轮测量投机生成路径，未补测 AR；一致性检查依据独立 HF 参考，不使用历史 AR 时间作为当前延迟分母。

LoopCache 在首 token 之后的请求内 graph 捕获成本计入 TPOT；它不同于旧报告排除捕获时间的 native decode TPOT。未记录首 token 边界的旧数据不补造 TTFT。† 表示完整序列与独立参考或同路径 AR 存在差异，不参与严格速度排名。

| 模型 | 深度 | 数据集 | 方法 | TTFT（ms） | TPOT（ms/token） | 计时层级 | 校验 |
| --- | ---: | --- | --- | ---: | ---: | --- | --- |
| ouro-1.4b | 1 | gsm8k | copyloop | 82.32 | 4.158 | client_streaming | 通过 |
| ouro-1.4b | 1 | gsm8k | loopcache | 91.15 | 8.095 | engine_first_token | 通过 |
| ouro-1.4b | 1 | gsm8k | loopspec | 69.50 | 4.564 | client_streaming | 通过 |
| ouro-1.4b | 1 | gsm8k | wfd | 78.46 | 9.614 | engine_first_token | 通过 |
| ouro-1.4b | 1 | math500 | copyloop | 81.78 | 4.033 | client_streaming | † |
| ouro-1.4b | 1 | math500 | loopcache | 117.32 | 8.651 | engine_first_token | 通过 |
| ouro-1.4b | 1 | math500 | loopspec | 68.70 | 4.649 | client_streaming | † |
| ouro-1.4b | 1 | math500 | wfd | 80.59 | 10.019 | engine_first_token | 通过 |
| ouro-1.4b | 2 | gsm8k | copyloop | 77.90 | 5.326 | client_streaming | 通过 |
| ouro-1.4b | 2 | gsm8k | loopcache | 89.68 | 13.391 | engine_first_token | 通过 |
| ouro-1.4b | 2 | gsm8k | loopspec | 73.38 | 6.400 | client_streaming | 通过 |
| ouro-1.4b | 2 | gsm8k | wfd | 80.43 | 13.085 | engine_first_token | 通过 |
| ouro-1.4b | 2 | math500 | copyloop | 75.89 | 5.181 | client_streaming | † |
| ouro-1.4b | 2 | math500 | loopcache | 110.39 | 13.907 | engine_first_token | † |
| ouro-1.4b | 2 | math500 | loopspec | 72.24 | 6.580 | client_streaming | † |
| ouro-1.4b | 2 | math500 | wfd | 81.93 | 13.582 | engine_first_token | 通过 |
| ouro-2.6b | 1 | gsm8k | copyloop | 132.40 | 6.278 | client_streaming | 通过 |
| ouro-2.6b | 1 | gsm8k | loopcache | 174.26 | 14.616 | engine_first_token | 通过 |
| ouro-2.6b | 1 | gsm8k | loopspec | 144.98 | 7.772 | client_streaming | 通过 |
| ouro-2.6b | 1 | gsm8k | wfd | 152.61 | 17.129 | engine_first_token | 通过 |
| ouro-2.6b | 1 | math500 | copyloop | 133.95 | 5.916 | client_streaming | 通过 |
| ouro-2.6b | 1 | math500 | loopcache | 212.77 | 15.275 | engine_first_token | 通过 |
| ouro-2.6b | 1 | math500 | loopspec | 142.68 | 7.956 | client_streaming | † |
| ouro-2.6b | 1 | math500 | wfd | 152.54 | 17.871 | engine_first_token | 通过 |
| ouro-2.6b | 2 | gsm8k | copyloop | 136.93 | 8.846 | client_streaming | 通过 |
| ouro-2.6b | 2 | gsm8k | loopcache | 178.83 | 25.422 | engine_first_token | 通过 |
| ouro-2.6b | 2 | gsm8k | loopspec | 127.72 | 11.928 | client_streaming | 通过 |
| ouro-2.6b | 2 | gsm8k | wfd | 157.70 | 24.996 | engine_first_token | 通过 |
| ouro-2.6b | 2 | math500 | copyloop | 139.85 | 8.026 | client_streaming | † |
| ouro-2.6b | 2 | math500 | loopcache | 223.14 | 26.338 | engine_first_token | † |
| ouro-2.6b | 2 | math500 | loopspec | 124.31 | 12.165 | client_streaming | 通过 |
| ouro-2.6b | 2 | math500 | wfd | 158.99 | 25.795 | engine_first_token | 通过 |

[完整 CSV](benchmarks/latency_ouro_20261125/summary.csv)、[汇总/校验信息](benchmarks/latency_ouro_20261125/summary.json) 和 [完整性审计](benchmarks/latency_ouro_20261125/audit.json)。原始记录位于本机 results/latency_ouro_pilot/main，未纳入 Git。Huginn 面板将在权重和一致性验证完成后单独补充。
