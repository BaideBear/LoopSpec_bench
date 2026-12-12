# 在 prompt 完成前起草第一段输出

[执行器](boundary.py) · [计时复算](audit_boundary.py) · [环境](README.md) · [首轮数据](../evidence/boundary01.json)

## 动机与先前工作

[开放到达](open_loop.md) 暴露了只看 TTFT 的问题。一个请求拿到首 token 之后可能要等很久才能拿到第二包。上一实验有意限定了新请求的解码通道。这里去掉该条件，所有方法都可以在 prefill 后立即解码。目标是缩短用户看到前 k 个有效 token 的时间，并显式报告首 token 代价。

[LoopMax](https://arxiv.org/abs/2612.11533) 已经支持让 drafter 读取尚未算到全深度的 KV，见[原始接口](https://github.com/haiquanlu/LoopMax/blob/4b63e10/loopmax/sglang/runtime/drafter.py#L43-L52)。[Callo](https://arxiv.org/abs/2611.18459) 在分离式系统上利用失效历史 KV 推测后续输出。[DepthPivot](https://arxiv.org/abs/2612.07221) 根据负载在中间层交接。这里要验证的增量是对首次到达、无历史缓存的请求，把已算到 R8 的 prompt 用在本请求的首次起草，未完成的 prompt 和草稿在同一 R32 因果序列里结束。单独把草稿启动提前不足以说明创新。

## 执行与对照

- normal 将 P 个 prompt token 完整预填充并发出一个 token，下一次直接调用原版单块解码。
- defer 将前 P−1 个 token 完整预填充，用最后一个已知 token 做 anchor，调用 drafter 和目标模型。这是可以拿到完整前缀 KV 的强度对照，需要额外一次 R32 路径。
- cross 只将 P−1 个 token 算到 R8。用同一个已知 anchor 和纯浅层前缀 KV，取 15 个候选。将 anchor 和候选算到 R8，再对 P+15 个位置按原序列做一次 R9–32，最后 16 个位置用目标读出做精确贪心验证。
- seed 在第二次实验加入。完整 P 个 token 算到 R8，预测首 token 作为临时 anchor，用浅层前缀起草后续 15 个。R32 对最后一个 prompt 位置和 16 个候选共 17 个位置读出。若第一个候选就错，只发出目标纠正 token。

已有的输入按项目 cohort 顺序取题，默认套用上游 LoopMax 的题型模板。BF16、H800 PCIe、确定性推理。所有方法从输入驻留显存后开始主机计时，包含 CUDA Graph replay、主机读取和各轮筛掉已完成请求。各批图提前捕获，不含分词、传输、图初始化或 HTTP。后续完全复用原版单块解码，最后一个已输出 token 是下轮 anchor，其 KV 未提交。以目标长度截断，重新用 prompt 加输出前缀做零缓存 R32 teacher forcing，检查每一位置。按哈希去重后检查每种输出。逐 lane 用包含第 k 个 token 的包的到达时间计算 Tₖ，先对同一批次的各次运行取中位数，再对请求等权平均。整批耗时取最晚完成的 lane。

## 24 条请求的初筛

每题型前 8 条，每批 4 条，生成 8 个 token，2 次交错计时。同一批各方法输出相同，完整重评分无分歧。单位 ms。

| 方法 | 首包平均 token 数，截到 8 | T₁ | T₂ | T₄ | T₈ | 整批 |
|---|---:|---:|---:|---:|---:|---:|
| normal | 1.00 | 555.72 | 638.25 | 654.93 | 690.45 | 741.34 |
| defer | 2.58 | 637.55 | 670.41 | 707.43 | 746.03 | 793.61 |
| cross | 2.50 | 587.80 | 621.69 | 659.49 | 702.32 | 747.30 |

cross 只在总体 T₂ 上优于 normal。GSM8K 首包均值 1.25，HumanEval 3.88，MATH-500 2.38。即使首包平均多发出 1.5 个 token，额外的浅层起草和目标前向也可能使整批变慢。下一步直接测试 seed，区分首词过早猜错与后续位置的接受率。

```bash
RECLAIM_DETERMINISTIC=1 bash run.sh 4 220 boundary.py --groups 2 --pairs 2 --tokens 8 --output boundary01.json
python3 -B audit_boundary.py ../evidence/boundary01.json
```

## R8 预测首词后再起草

[第二次原始证据](../evidence/boundary02.json)。复用相同 24 条请求，重新执行 normal，使用 seed。各组重评分无分歧，8 个输出位置完全匹配。

| 类型 | 首包数，seed 截到 8 | T₁，normal → seed | T₈，normal → seed | 整批，normal → seed |
|---|---:|---:|---:|---:|
| GSM8K | 1.38 | 424.35 → 442.78 | 574.16 → 582.55 | 621.44 → 638.88 |
| HumanEval | 6.25 | 249.03 → 283.72 | 328.98 → 302.75 | 328.98 → 359.82 |
| MATH-500 | 4.38 | 988.51 → 1037.52 | 1162.79 → 1149.51 | 1268.19 → 1237.87 |
| 三组合计 | 4.00 | 553.96 → 588.01 | 688.64 → 678.27 | 739.54 → 745.52 |

整体平均 T₈ 缩短 1.51%，首 token 和整批时间分别增加 6.15%、0.81%。HumanEval 每批中有一条首 token 预测错误，导致其他请求提前完成时仍需要一次原生解码。该模板让模型在输出开头可能重述已有代码。要另测无需模型的复制对照，不能把重复开头的全部收益归于循环模型。

```bash
RECLAIM_DETERMINISTIC=1 bash run.sh 4 200 boundary.py --groups 2 --pairs 2 --tokens 8 --modes normal,seed --output boundary02.json
```

**预设第二个负对照。** 从第 8 条开始取 12 个新 HumanEval 输入，单条到达。copy 直接用输入第一个代码块的开头 16 个 token，和 prompt 拼接做一次完整目标前向，验证后才发送。该策略使用题型格式，没有使用答案或任何模型运行结果。复制候选在计时前准备。

## 代码复制对照

[12 条留出请求](../evidence/boundary03.json)。每条请求单独计时，固定 8 个输出，交错两次。全部输出与重评分通过。

| 方法 | 平均首包数，截到 8 | T₁ ms | T₈ ms |
|---|---:|---:|---:|
| normal | 1.00 | 88.30 | 162.80 |
| seed | 6.83 | 114.52 | 126.89 |
| copy | 5.67 | 95.03 | 119.91 |

虽然 seed 比 normal 的 T₈ 低 22.06%，只复制输入的对照却更快，且首 token 延迟代价更低。seed 有 10/12 条能直接生成足够多的 token，copy 有 8/12 条。额外两条成功未能抵消起草需要的时间。这一组不能支撑把 R8 起草当作独立论文主张。在没有其他请求提供可共用的计算时，暂停这条路线。

```bash
RECLAIM_DETERMINISTIC=1 bash run.sh 4 200 boundary.py --batch 1 --groups 12 --offset 8 --pairs 2 --tokens 8 --datasets humaneval --modes normal,seed,copy --output boundary03.json
python3 -B audit_boundary.py ../evidence/boundary*.json
```
