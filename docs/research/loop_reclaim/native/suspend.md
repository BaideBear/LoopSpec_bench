# 从运行中产生可执行的暂停状态

[论文方向](../paper.md) · [此前的暂停深度](live_depth.md) · [调度器](suspend.py) · [内存实现](suspend_memory.py) · [模型入口](suspend_bench.py) · [集群 CPU 测试](test_suspend.py)

## 第 63、64 批实验设计

两条预定到达序列分别用种子 129 和 130。每条有 8 个初始用户，16 个在 1800 ms 内陆续到达的用户。历史长度为 768。每条会话在计时开始时只有已确认的 token 和相应 KV，包括最初的 8 个用户。全部从 R0 重新起草。预填充、初始已确认历史的生成、静态图准备和模型参照不计时。首次请求从主机恢复属于计时区间。最初 8 条模拟没有主机备份，每次首次换出都要在计时内将整份长历史写回。参照副本仅用于初始化和核验。其余用户已在主机有长历史副本。短尾按实际变动保存。

共同使用 8 个完整槽、一个额外的 34 层末段和一个 64 位置短尾，图宽为 32 行。Huginn-3.5B 的 32 轮贪心序列为逐 token 参照。每种方法跑正序和反序各一次。对比每秒全程达标数、首项和后续间隔、被暂停者的等待、额外传输及输出吞吐。全程达标需要到达后 500 ms 内收到第一项，其后每次交付间隔都不超过 750 ms。每秒全程达标数按总达标数除以总秒数计算。

**抢占规则。** 除普通排队 order 外，其他方法在所有槽都忙且装载完毕时，若队首当前换入来得及、等到最早预期空槽就来不及，允许换出一条运行中的会话。按剩余配额和根深度估算最早空槽，取一步 40 ms、整份传输 50 ms。队首已等待 1250 ms 时不另行抢占。保护前两条会话。暂停者至少交付过三项、剩余至少三项且距下次期限还有四步加两次传输的时间。优先剩余配额最多者，平手时优先最近交付者。每条流只暂停一次。同时最多一条等待重入，获得下一个空槽。策略看得到已声明的配额，不使用未来到达和实际接受长度。

| 方法 | 被暂停者如何恢复 |
|---|---|
| order | 使用既有 sany+order@3/path，不主动抢占 |
| whole | 换出整条会话，重入时等全部历史就绪再计算 |
| path | 保存相同状态，恢复时依候选所需 KV 的就绪进度执行 |
| retain | 若根为 R24，换出时在设备暂存末 34 份长历史和短尾，重入才继续计算 |
| immediate | 暂存区有 R24 且计算行有余量就完成一次确认 |
| bridge | 暂存后距最后交付至少 375 ms 时，利用一个空行完成一次确认 |
| pick_retain 与 pick_bridge | 相同规则，只把可暂停者中的 R24 放在首位 |

末段和私有短尾的两次设备内搬运各计实际字节。保留时省去短尾往返和最后 34 份长历史的回传，未备份者仍完整写出长历史。提前确认不需要取回其余 98 份。下一项仍在重入后按真实候选深度继续。若根不在 R24，退回 path。

**判断标准。** 主检验用 bridge 对 retain，隔离执行与仅驻留的差别。比较 immediate 检查交付时间是否重要。再看与 order、path 的整体差异。选择谁暂停的变化单列。交付间隔缩短但全组达标速率没有提升时，只报告局部效果。若多数会话在 375 ms 前已获得空槽，不以少数暂存事件推断一般负载效果。

## n33 复现

在集群实验根目录设置 `LOOP_ROOT` 为已有模型和语料的项目根目录，`N=docs/research/loop_reclaim/native`。先确认空闲卡和无其他项目任务，每次只运行一条前台命令，完成后检查释放状态。

```bash
CUDA_VISIBLE_DEVICES="" "$LOOP_ROOT/runtime/.venvs/loopspec/bin/python" -B "$N/test_suspend.py"
bash "$N/run.sh" "$GPU" 300 "$N/suspend_bench.py" traffic63.json --population 24 --horizon-ms 1800 --seed 129 --length 768 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --stagger --committed 16
bash "$N/run.sh" "$GPU" 300 "$N/suspend_bench.py" traffic64.json --population 24 --horizon-ms 1800 --seed 130 --length 768 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --stagger --committed 16
```
