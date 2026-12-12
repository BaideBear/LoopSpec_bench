# 在未筛选的输入上检验重入和末段确认

## 事先固定的实验设计

[第 53–54 批](joint.md)有意选取完整槽分配冲突已经出现的输入。在这两批上，重入时先来先服务已经能达到基于后继深度排序的达标人数。本轮使用 [884e99fa 的实现](https://github.com/BaideBear/LoopSpec_bench/tree/884e99fa/docs/research/loop_reclaim/native)，不调整准入参数、重入策略、到达强度或输出上限。先固定种子 125 和 126，依次生成突发和指数间隔两种负载。两批均保留，包括没有角色冲突、达标人数不变或整体变差的情形。

- **主方案 joint_fifo**。暂存区可轮换，若首项已经交付则按其交付时间排队重入。分配完整槽时，已交付者优先于暂存区内还未确认的请求。未确认者仍可用暂存区内的末段和空闲行完成验证。其他入场及首项超时预测规则不变。
- **系统比较**。主对照为短借槽 need。另报告普通排序 order 和只预取末段的 prefetch。达标要求恢复后首项至多 500 ms，所有相邻输出间隔至多 750 ms。主指标为整批达标数除以从开始到排空的总秒数。分开报告人数和时长，按种子和运行顺序分别给出差异。看两种负载方向是否一致，不能把重复计时当作独立输入。
- **机制比较**。保留后继深度排序时，joint 与 protect 只改变谁先拿到完整槽。用 joint_fifo 对 joint 检查简化的代价。逐条核对同一步的完整槽重入和暂存确认，区分直接参与者和其他会话。若同一步执行没有发生，就不把系统收益归给这条决策。
- **代价与范围**。检查主机传输、设备交接、原有两组会话完成时间、新到请求 P95 完成时间、无投机状态的请求和各深度的得失。按完整历史哈希、题号与前 54 批及同轮较早批次核对重合。只验证有限长度的人造到达流，预填充和初始快照不计时。两批结果不能用于估计稳态服务容量。

## 复现

n33 上在实验目录指定 LOOP_ROOT，使用已核对空闲的单张 GPU，前一批结束并释放后再启动下一批。数据按每组 24 条会话生成，从 GSM8K、MATH500 和 HumanEval 取题，补足 1536 个历史位置，8 条原有会话，16 条陆续恢复，其中 4 条只保留已确认状态。各个策略按正反顺序各运行一次。审计在集群 CPU 上完成。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic55.json --seed 125 --length 1536 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --backed --stagger --committed 4 --arms sany+order@3/path sany+need@3/path prefetch protect joint joint_fifo
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic55.json > traffic55_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic56.json --seed 126 --length 1536 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --stagger --committed 4 --arms sany+order@3/path sany+need@3/path prefetch protect joint joint_fifo
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic56.json > traffic56_audit.json
```
