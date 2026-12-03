# 第二轮：精确链段打包正确，但未提升开发批吞吐

代码 `2315fec86984aa05a56e8b89aaca5107aea9dfc4`，沿用首轮的四条手写开发提示，
Ouro-1.4B FP16，128 输出 token，GPU4 测 B64，GPU5 测 B1。每臂一次，不属于 mixed64 正式结果。

树按同请求、同 Loop 的合法路径拆成因果链。另一分支可读取本轮写入的祖先 KV，
前提是 Native PackLoop 先发布全部 K/V 再 attention。普通 EXTEND 不允许作为后备路径。
读出与 policy 仍使用原来的节点顺序，打包仅重排 core 执行的物理布局。

A800 CUDA 测试对 FP16 Ouro 和 BF16 Huginn 的 attention 形状验证逐位一致，
包含分裂 KV 边界及故意用 NaN 污染、随后必须正确写回的共享祖先槽。
这是 attention 算子验证，Huginn 全模型尚未运行此新布局。
10 项集群测试中 9 项通过，一项需要 HF 参考的旧集成测试未执行。

| 方法 | B1 / AR | B64 / AR |
|---|---:|---:|
| 原 CopyLoop | 3.281× | 2.365× |
| 原 WaveFront | — | 2.285× |
| 原 LoopCache M1 | — | **2.496×** |
| 原 LoopFill N16 | **3.763×** | — |
| 相同 N16 候选，split 控制 | 3.764× | — |
| 相同 N16 候选，tree 打包 | 3.634× | — |
| 原 LoopFill N8 | 3.549× | 1.291× |
| 相同 N8 候选，split 控制 | 3.494× | 1.229× |
| 相同 N8 候选，tree 打包 | 3.421× | 1.135× |
| 全局执行预算 4，split | — | 1.230× |
| 全局执行预算 4，tree | 2.938× | 1.174× |
| 全局执行预算 8，tree | 3.540× | 0.992× |

全部 20 个臂匹配同卡 AR，没有 OOM 或运行错误。same-candidate 的 split/tree 臂计算 cell 数、
前向次数和 gamma 均相同，因此可隔离布局效果。B64 N8 打包将 52,448 个 query cell 归为
40,768 条链，实际共用读取的机会有限，吞吐反而下降约 7.7%。全局预算 4 打包下降约 4.5%。
结果说明目前这套划分与 staging 的额外成本高于收益，尚无理由把它作为默认路径。

下一步分别采集一次短 Nsight trace，比较 split、tree 和 WaveFront 的 GPU core、readout、
候选选择及 CPU 元数据时间。采样窗口属于诊断，不能以其受 profiler 影响的速度代替测速结果。
需要先确认浅层读出、无效分支或排布开销哪个占主导，再设计 Row Bundle 的预算与前瞻策略。

[逐臂指标](metrics.csv) · [审计](audit.json) · [CUDA 检查](forest-cuda-test.log) ·
[B1 收据](b1.json.gz) · [B64 收据](b64.json.gz)
