# 暂存会话在什么条件下能加入本步计算

[前一轮传输诊断](split_study.md) · [策略](gate_window.py) · [实机入口](gate_bench.py) · [事件测试](test_gate_window.py)

第 71、72 批复用第 69、70 批输入种子 133、134，检验等待的来源。第 73、74 批留出种子 135、136，检查同一规则能否迁移。每批 48 个会话，按正序和反序各运行一次。已暂停会话从主机状态恢复。初始预填充和暂停点构造在计时前完成，计时包含传输、排队和排空。所有方案均有 8 个常驻槽、一个 36 层暂存区和最多 32 行计算图。

固定四项对照为仅在末段提前确认一次的 joint_fifo、任意深度准入但只提前确认一次的 guarded_first、只预取确定段的 lead_guarded，以及在 R24 还会预测后继的 predict_guarded。后两者会让整个图等待可选行所需的设备事件。新组均采用与 predict_guarded 相同的准入和最多三项提前确认上限，按两个条件交叉。

- predict_first 看前 16 个循环层的搬运完成事件，predict_both 看同一流上后 16 层的完成事件。未就绪时让常驻行先走，本步不加这条可选行。两次设备端依赖仍保留，前半就绪不保证后半不会等待。
- predict_idle_first 和 predict_idle_both 再增加一项限制。若本步调度快照里任一完整槽尚有循环段没恢复，抑制 R24 的推测性后继搬运。已知的下一段仍可发送。快照反映调度时的信息，不能证明实际发起时传输流仍忙。

主比较为 predict_both 对 predict_guarded 的实际等待时间、前缀达标请求数除以整批墙钟。同步对照 guarded_first 和 joint_fifo。记录被延后的决策、被抑制的上传、主机字节、每秒输出、原相邻间隔标准及新到请求首项 P95。主期限为到达后 500 ms 加每后续项 100 ms，每个前缀均须满足。正反两次是重复测量。消除等待本身不足以证明提升服务能力。

在 n33 先检查空闲物理 GPU 和本项目进程。设置 LOOP_ROOT 指向集群项目，D 指向本目录，每次只运行一批并复查释放。第 71 批命令如下。后续批次同时替换文件名和种子。

```bash
bash "$D/run.sh" "$idle_gpu" 300 "$D/gate_bench.py" traffic71.json --population 48 --horizon-ms 4000 --seed 133 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10
```
