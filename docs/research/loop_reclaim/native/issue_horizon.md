# 更长到达序列中的暂存验证

## 预先指定的检验

[前一轮](issue.md)在 24 条会话、1536 个历史位置和集中到达时观察到完整入场之前执行的作用。此处回到[短借槽第 45–46 批](need.md)曾经只有微小收益的配置，用两个新种子 127、128，检验更短历史、到达持续更久时收益是否还在。方法固定在 [23c5f59d](https://github.com/BaideBear/LoopSpec_bench/commit/23c5f59d) 的运行时版本，初始长度、传输时间预算和预设到达参数沿用第 45 批。两个种子都保留。完整历史和末尾题号分别检查重合。

每轮 48 个不同的暂停会话，8 个已经驻留，其中 2 个受保护。其余 40 个在 4000 ms 内到达，间隔由指数变量生成并按最后一次到达缩放到指定时长。10 个新到请求仅保留已确认状态。1024 个历史位置，8 个完整槽，1 个共享的末段暂存区，最多 32 个执行行，按 8 轮一步、R32 确认的 Huginn-3.5B 原生自投机执行。没有压低传输速度或插入额外的延时。计时从开始提供解码服务到全体排空，初始快照与预填充在计时外。固定生成上限。每个方案按正序和逆序各跑一次。

- **主要检验**。joint_fifo 对普通排队 order 和允许短借槽的 need。比较全程符合时限的请求数除以排空秒数，以及去掉新到队列首尾各 8 条之后，中间 24 条的达标数除以对应到达区间秒数。首项从到达开始计时限 500 ms，全部后续间隔至多 750 ms。若中间组没有一致改善，不能用集中到达时的优势主张持续服务容量提高。
- **机制检验**。对仅预取且预留下个空位的 prefetch，以及可以轮换暂存区、保留相同优先重入规则却不执行暂存确认的 ticket。报告真实完整槽入场顺序的重合程度，区分前两项等待、暂存请求与其他请求、是否保留投机状态。
- **代价**。逐轮检查主机传输、设备内交接、原有非保护和保护流完成、新到 P95 完成、远离时限 25 ms 的请求得失、排空时间和长等待人数。计时重复用于看抖动，输入只有两条到达序列。不能据此声称已达到稳态。

## 集群命令

在 n33 实验目录激活项目环境，设置 LOOP_ROOT、确认单卡空闲并指定 GPU 编号。每次必须等前一进程结束，分开执行。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic61.json --population 48 --horizon-ms 4000 --seed 127 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --arms sany+order@3/path sany+need@3/path prefetch ticket joint_fifo
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic61.json > traffic61_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic62.json --population 48 --horizon-ms 4000 --seed 128 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --arms sany+order@3/path sany+need@3/path prefetch ticket joint_fifo
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic62.json > traffic62_audit.json
```

## 第 61 批

[原始记录](traffic61.json) · [核验](traffic61_audit.json) · [指标对照](issue_horizon_tables.md) · [逐请求记录](issue_horizon_report.json)。10 次运行，9240 个计时内输出逐一匹配 R32 贪心参照。48 份完整历史均未与前 60 批重复，末尾题号有 35 个以前出现过。监控在进程成功退出时查询超时，随后设备空闲复查通过。

两轮 joint_fifo 均达标 32/48，短借槽 need 为 30、31 条。合并后每秒达标提高 5.38%，中间组达标从 28/48 提高到 32/48，每秒达标提高 14.29%。每秒输出从 152.8 增至 153.5 个 token，仅提高 0.44%。主机传输下降 8.50%，每轮另有 4.58 GB 的设备内复制。两轮共 24 次提前确认，全部全程达标。相对 need，实际得到提前确认的人多达标 4 次，其他新到请求多达标 2 次且失去 3 次。

普通排队 order 为 26、23 条。逆序有一个约 480 ms 的计算步，其间又到达 6 条会话。need 正序有一次约 97 ms 的长步。测到的时长从发出调度到主机看到完成，不能确定抖动来源。保留所有记录。单独看 order 没有长步的正序，joint_fifo 每秒达标高 19.70%。单独看 need 没有长步的逆序，joint_fifo 每秒达标高 4.21%。与 prefetch 比，两轮仅保留已确认状态的请求达标由 12/20 降为 8/20。与 ticket 比，两轮的选人序列和完整槽分配序列均不同，无法通过这一组把全部差异直接归给提前执行。

## 复算

在集群实验目录将 k 设为本轮最后一批批号，使用集群上已有的模型数据路径 LOOP_ROOT。

```bash
export CUDA_VISIBLE_DEVICES=""
python -B "$N/issue_horizon_report.py" . "$k" > issue_horizon_report.json
python -B "$N/issue_horizon_report.py" . "$k" --table > issue_horizon_tables.md
bash "$N/verify_issue_horizon.sh" . "$k"
```
