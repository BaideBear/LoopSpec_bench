# SGLang 原生队列中的循环前裁剪

[驱动器](serve_queue.py) · [RoundCache 适配](serving_rounds.py) · [复核](audit_schedule.py)

状态为待真机验证。n33 CPU 已能构造当前环境的 TokenizedGenerateReqInput 并用模拟的两次发包检查接收端。该项检查不覆盖调度器推理。

目标是排除前一轮[自定义队列](when_to_compact.md)中固定补位和独立 prefill 的影响。使用当前 SGLang Scheduler 的非重叠事件循环，输入截在已分词请求到达时，输出截在把确认后的 token 送给 detokenizer 时。直接调用原生请求处理、准入、批次规划、KV 分配、前向和结果处理。没有 HTTP、文本分词、反分词和跨进程传输。用单进程前台任务保持资源边界。

- 活跃请求上限 32，最多 4 条时使用双块门控。纯解码且恰好 32 条时允许改变验证图。复用作者的行地址、剩余预算、预留、输出拷贝和终止条件处理。混合 prefill、短批次和降级路径保持原版。每次记录实际走过的分支。
- 各臂先运行完整队列以捕获所需图，随后两次交错计时。若计时过程中出现新的图捕获，则整组性能比较无效。每次排空都核对 KV 余量，按整段输出哈希去重后，从空 KV 做目标验证。
- 默认 48 条同时到达，复用上次 GSM8K 输入以便核对。也支持每隔固定时间到达一批。首 token 和完成时间从计划到达时刻起算，包含等待下一次调度的时间。该版本固定输出长度且忽略 EOS。

集群有空闲卡时，从本目录执行。

```bash
RECLAIM_DETERMINISTIC=1 bash run.sh "$GPU" 220 serve_queue.py --output schedule01.json
CUDA_VISIBLE_DEVICES="" python3 -B audit_schedule.py schedule01.json
```
