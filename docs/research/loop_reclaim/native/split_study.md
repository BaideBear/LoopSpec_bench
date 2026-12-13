# 在四轮计算边界复用同一段长历史

[第 67、68 批开发结果](rolling_window.md) · [两段事件和内存顺序](split_window.py) · [相同调度循环](split_policy.py) · [实机入口](split_bench.py) · [CPU 时序测试](test_split_window.py)

## 第 69、70 批方案

用两个预先指定的新输入种子 133、134。保留 48 条历史，8 个完整槽，一个 36 层暂存区，32 行计算图，历史长度 1024，4 秒到达 40 条新会话，其中 10 条只保留已确认状态。每种方法正反各跑一次。相同的 500 ms 首项加每项 100 ms 前缀期限为主检验，继续同时报告 750 ms 相邻间隔、主机和设备流量、尾延迟、每秒输出。均按整批墙钟计算。初始生成和预填充不计时。

Huginn 一步内有两次四轮的循环核心调用。前四轮完成后，立即在上传流等待该次 GPU 读结束，再用下个八轮段的前 16 层覆盖这 16 个已读位置。后四轮同理。若下个计算步仍使用暂存区，计算流分别在两个半段开始前等待对应完成事件。私有短尾、输入层和输出层不覆盖。若要提前重入，交接与上传位于同一流，搬运时复用已经上传的那个段，并按需要补齐其他段。

- joint_fifo 固定末段，只做一次提前确认。
- walk24 从 R24 起步。guarded 从任意深度起步，但先估计前三个前缀期限。两者均相同于上轮，最多提前确认三项。
- guarded_first 保留相同准入检查，只允许确认一项。这是本次分离准入和后继执行贡献的关键对照。
- lead24、lead_guarded 在上述两种调度下只传确定需要的下一段。若当前根尚未完成最后八轮，下个跟随该根的执行步一定需要紧邻的更深循环段。若被正式接收或换出，仍可能没有用到。
- predict24、predict_guarded 在 R24 确认期间额外预测，假设下一候选会被接受，提前加载其当前深度对应的下一段。若被否决，实际继续时必须重新载入正确的段。入场前用错的段不可提前执行。

主比较分别为 guarded 对 guarded_first，lead_guarded 对 guarded，predict_guarded 对 lead_guarded。在 walk24 上重复后两项比较。报告已发起传输中有多少被下一次暂存计算实际使用，以及 GPU 上多久的复制与后四轮重合。两种设计都不增加显存。更高的事件覆盖率不能直接证明系统提速。如果只在筛选规则上有收益，保留更简单的执行方法。

### n33 复现

`LOOP_ROOT` 指向集群项目根目录，`N=docs/research/loop_reclaim/native`。各批必须单独核对空闲卡和本项目运行状态，依次前台运行，结束后复查释放。

```bash
CUDA_VISIBLE_DEVICES="" "$LOOP_ROOT/runtime/.venvs/loopspec/bin/python" -B "$N/test_split_window.py"
bash "$N/run.sh" "$GPU" 300 "$N/split_bench.py" traffic69.json --population 48 --horizon-ms 4000 --seed 133 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10
bash "$N/run.sh" "$GPU" 300 "$N/split_bench.py" traffic70.json --population 48 --horizon-ms 4000 --seed 134 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10
```
