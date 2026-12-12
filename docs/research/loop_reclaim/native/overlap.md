# 与 LoopCache 的实现重合及直接对照

核对了主工作区第三方子模块固定的 [LoopCache b61003fc](https://github.com/zZzZ9zZ9/LoopCache/tree/b61003fcae086f15be302a7f35a2fb95b39d3023)，2026-12-13。以下是逐文件读码结论，优先于此前关于“合并读出”新意的推测。

- [批量动态更新第 123–177 行](https://github.com/zZzZ9zZ9/LoopCache/blob/b61003fcae086f15be302a7f35a2fb95b39d3023/loopcache/batching/dynamic.py#L123-L177) 一起选择可读的多位置状态，调用一次 finish_rows 和一次 lm_head，并根据现有子 token 比较提案。有稀疏读出优先级、连续一致、成本和间距等选项。
- [finish_rows 第 221–231 行](https://github.com/zZzZ9zZ9/LoopCache/blob/b61003fcae086f15be302a7f35a2fb95b39d3023/loopcache/batching/model.py#L221-L231) 对 Huginn 已成批执行 coda。另一路[循环 KV 版本第 222–264 行](https://github.com/zZzZ9zZ9/LoopCache/blob/b61003fcae086f15be302a7f35a2fb95b39d3023/loopcache/batching/decoder.py#L222-L264)在全局指定间隔批处理可信和推测状态。本仓库原有的 [SGLang 路径](../../../../bench/recurrent/sglang_loopcache.py#L119-L143) 也合并读出。
- [批量执行第 74–121 行](https://github.com/zZzZ9zZ9/LoopCache/blob/b61003fcae086f15be302a7f35a2fb95b39d3023/loopcache/batching/__init__.py#L74-L121)在进入解码循环前准备给定的整个输入组。这里仅确认该入口的行为；不能据此排除其他工作实现持续入场调度。

**撤回作为独立贡献的说法**　多位置合并 coda、按固定间隔读出、途中纠错、对低价值读出降频均不能单独支撑本文新意。上轮 15.24% 是相对拆开输出图的实现消融，不能写成对 LoopCache 的优势。

**新的证据要求**　给对照同样的合并和纠错能力。重点检查不同时刻到达的请求如何在共享的物理 KV 与准确的循环深度下同时调度。要与立即入场、直接等齐、固定间隔和已经合并读出的强对照比较。对单份共用页、同一输入独占物理页、多文档交织和独立提示分别计时。只有在这种条件下的新增机制和收益才值得继续作为论文候选。
