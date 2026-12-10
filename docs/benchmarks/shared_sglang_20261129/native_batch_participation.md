# A800 历史面板：实际组批复验

2026-12-01 在 A800 主机 CPU 上重新核对了新版 `native-packloop` 已封存的七个档位，共 4,725 个计时配对。每档均重验冻结输入、正确性证明、PackLoop 校准绑定和计时哈希，再独立核对各方法及共享 AR 的请求步数。

| 模型 | 草稿深度 | 复验的历史 batch |
| --- | ---: | --- |
| Ouro-1.4B | 1 | 64 |
| Ouro-1.4B | 2 | 1、2 |
| Ouro-2.6B | 1 | 1、2、4 |
| Ouro-2.6B | 2 | 1 |

在上述记录中，每次 recurrent executor forward 都推进了该档的全部 `B` 条请求，所有方法和共享 AR 均如此。这里的 `B` 是外部请求数，不是候选行数；候选行数另计。共享 AR 还逐配对核验每条请求解码 127 步、每步运行全部 4 个循环、每次 forward 中每请求恰好一行。

```bash
python -m scripts.check_a800_batch_execution \
  --assets "$assets" --profile native-packloop \
  --pipeline "$cell" --output "$output"
```

审计脚本按方法、数据集及计时臂分别计算实际请求步数除以循环 forward 数。不能从聚合计数唯一恢复满批次数时，输出上下界而不是估计值；候选行和请求数不混算。这是调度层参与度，不是 GPU occupancy。历史面板用同题副本，本结果不能用于判定异长独立请求的持续满批比例，也不改变任何加速比。

原始报告：`/gx/LoopSpec_bench_main_d6c0f3d.3qbzlGuX/ready/results/batch-execution-check.MUnIccAO/participation.json`，SHA-256 `5cc24dc5d16a63df7da3166671646131a92b4f8a569fe2d911b9bc5d8fd2e8b4`。
