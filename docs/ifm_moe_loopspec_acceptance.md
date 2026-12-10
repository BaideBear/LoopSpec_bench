# IFM MoE Huginn：LoopSpec 接收率

模型：`IFM/LoopedLM-P1-moe-huginn-500b`，500B 是训练 token 数；8.783B resident / 1.566B activated 参数。25 专家、top-2、8 次循环，8 层 prelude / 12 层 core / 8 层 coda。

使用官方已训练 BF16 权重与原生类，manifest 全文件哈希验证、严格 state-dict 加载。保留原生 sigmoid router、专家及权重、对角注入、位置哈希初始化、RoPE 与编译的官方 RMSNorm CUDA 算子。A800 上用 PyTorch SDPA 替代发布环境的 FA3，专家计算选用官方 sequential GEMM 后端。

使用未修改的 LoopSpec `continue_pipelined` 调度器，适配 IFM pre/core/post 计算及分支独立的逻辑 KV。每个循环深度、post 读出深度均有独立缓存；命中复用在途分支，失败丢弃错误后代。为保持自身 AR/验证运算形状一致，lane 逐个执行；这是接收率诊断适配，不是完整 SGLang 服务适配，不报告加速比。

GSM8K / MATH-500 / HumanEval 各前 5 题，batch=1，greedy，每题固定 128 输出 token，忽略 EOS。输入是此前固定面板中的同一提示文本，使用本模型 tokenizer 重新编码并保存 token ID/hash。

**口径：** 接收率为最终完成验证的位置中，x1 草稿与完整 target argmax 相同的比例。首个 prefill token 不计；被丢弃分支上的未验证草稿不计分母。双草稿在第1次循环后采样 x1、第4次循环后采样 x2，第8次循环后完整验证；x2 条件接收率分母为所有 x1 失败，联合接收率为 x1 或 x2 命中数 / 最终验证数。

| 数据集 | 草稿采样时机 | x1 命中 / 最终验证 | x1 接收率 | 首 EOS 前 x1 接收率 | x2 命中 / x1 失败 | 联合接收率 | 与自身 AR 完整一致 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gsm8k | 第1次循环后采样 | 171/635 | 26.93% | 25.73% | — | 26.93% | 5/5 |
| gsm8k | 第2次循环后采样 | 169/635 | 26.61% | 26.25% | — | 26.61% | 5/5 |
| gsm8k | 第4次循环后采样 | 229/635 | 36.06% | 36.10% | — | 36.06% | 5/5 |
| gsm8k | 第1次循环后采样、第4次循环后采样 | 171/635 | 26.93% | 25.73% | 109/464 | 44.09% | 5/5 |
| math500 | 第1次循环后采样 | 147/635 | 23.15% | 23.15% | — | 23.15% | 5/5 |
| math500 | 第2次循环后采样 | 122/635 | 19.21% | 19.21% | — | 19.21% | 5/5 |
| math500 | 第4次循环后采样 | 150/635 | 23.62% | 23.62% | — | 23.62% | 5/5 |
| math500 | 第1次循环后采样、第4次循环后采样 | 147/635 | 23.15% | 23.15% | 78/488 | 35.43% | 5/5 |
| humaneval | 第1次循环后采样 | 162/635 | 25.51% | 25.51% | — | 25.51% | 5/5 |
| humaneval | 第2次循环后采样 | 164/635 | 25.83% | 25.83% | — | 25.83% | 5/5 |
| humaneval | 第4次循环后采样 | 191/635 | 30.08% | 30.08% | — | 30.08% | 5/5 |
| humaneval | 第1次循环后采样、第4次循环后采样 | 162/635 | 25.51% | 25.51% | 90/473 | 39.69% | 5/5 |

仅统计到首个 EOS（包含 EOS 决策，最长 128 token）的对照：

| 数据集 | 每配置验证位置数 | 第1次循环后采样 | 第2次循环后采样 | 第4次循环后采样 | 第1次和第4次循环后采样，联合接收率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gsm8k | 579 | 25.73% | 26.25% | 36.10% | 43.70% |
| math500 | 635 | 23.15% | 19.21% | 23.62% | 35.43% |
| humaneval | 635 | 25.51% | 25.83% | 30.08% | 39.69% |

总计 60 条投机请求，60 条与同适配器全深度无 draft AR 完整一致。另外用官方整个前缀 forward 检查 45 个位置，argmax 一致 44 个；该项与同框架 AR 比较分别保留，不将数值差异隐藏为投机错误或忽略。

关闭 TF32、使用 BF16 权重上转 FP32 的独立控制：每个数据集首题的完整提示各检查 4 个输出位置，argmax 一致 12/12，最大 logit 绝对差 2.86102e-05。这支持缓存路径与整段重算的数学语义一致；仅覆盖这些检查位置，不代表 BF16 全序列等价。官方 loader 默认开启 TF32；已运行的各组精度对照单独保存在 precision_controls.json。

固定长度协议会继续生成 EOS 之后的 token。为避免 EOS 后的重复输出抬高接收率，汇总 JSON/CSV 额外提供首个 EOS、遇到 EOS 的请求数，以及仅统计到首个 EOS（包含 EOS 决策）的 x1 接收计数；分母为零时记为 null。

接收率不等于任务正确率；此处不执行 HumanEval 代码，也不报告 pass@1 或数学准确率。样本较小，不能据此外推所有 MoE 或所有输入。

复现：[模型适配与环境说明](ifm_model_adapter.md)。先按 `scripts/prepare_ifm.py` 固定版本下载模型，再 source `scripts/ifm_env.sh`，使用 `.venvs/loopspec/bin/python scripts/test_ifm_loopspec.py --dataset <dataset>`，最后运行 `scripts/summarize_ifm_loopspec.py`。

模型 revision：`f1321d5272a11348d5093ad7ab1d310eb9de2e11`；IFM commit：`755c7b3a91081fe0f83500eabd53bd2490b8b745`；LoopSpec commit：`41aa710ed7c9ce908cffa03597be5d1df19d7b56`。

[计数、协议与来源哈希](benchmarks/ifm_moe_loopspec_20261127/full/summary.json)、[CSV](benchmarks/ifm_moe_loopspec_20261127/full/acceptance.csv)、[逐请求 token 与验证事件](benchmarks/ifm_moe_loopspec_20261127/full/requests.jsonl)、[精度控制](benchmarks/ifm_moe_loopspec_20261127/full/precision_controls.json)。
