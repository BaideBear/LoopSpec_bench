# 单路径Forest的线性执行对照

共享歧义借用已发生，但没有减少串行core，通用Forest的unit控制在Ouro B64仍比M1慢约4%。在增加联合预算策略前，先隔离通用树表示/堆管理和执行布局的成本。此项是既有单路径策略的实现控制，不是新的跨请求算法，也不是PackLoop论文复现。

新增`ouro_unary_split/packed`通过现有PackLoopFixed线性原语执行T4/R1/R2/R3、无copy、cadence1、每请求根之外最多三个候选、完整R4提交。它不延后target，不做softmax置信度，不跨请求移用KV。split与packed只改Lane的布局标记，物理布局是否实际变化必须以GPU证据判断。原M1保留margin0.125，所有基线入口和参数不变。

CPU资格覆盖非单调深度反馈、平分logit、EOS、零/短输出、40组随机请求长度和连续到达。逐pass比较实际计算的完整前缀/loop/读出请求，与`ouro_readout_unit`一致；target行的topk占位符由后端明确忽略，按语义归一为零后比较。真实tiny Ouro的tensor/KV另外逐token核对独立dense全前缀target，并检查结束后KV全部释放。CPU支持精确性及工作等价，不能证明A800吞吐。

有限开发计划为Ouro-1.4B、B64/B1各一次、七臂：共同SGLang AR、原M1、原unit Forest、线性split、线性packed、双草稿LoopSpec、LoopFill N16，共14个计时臂。128输出、warmup4排除，同卡同输入同物理arena，统一空闲槽位。不加入正式64次，不重做校准，沿用已观察的开发输入v1；未包含PackLoop EOQ和全部九个方法，不能给出SOTA结论。

只能在GPU7原历史64次队列完整结束且终态备份GET校验通过后启动；不改变当前GPU6独立面板或GPU7历史队列。有限驱动先在CPU等待、不占GPU，执行期间总并发最多两卡，结束后释放。若线性实现不能净胜M1，不把同算法的调度差异包装成新算法成功；如胜出，再安排原冻结输入和全强对照确认。

本地干净暂存快照与A800端均通过29项CPU检查，无跳过。源码cfca957，根目录`/root/gs/forest-unary-specialization-cfca957`，驱动PID3332782。2026-12-04 20:46北京时间实测该进程存活，状态为`waiting_existing_actual_work`；GPU计算进程仍只有两条原Huginn队列的worker，该驱动没有GPU上下文。这是准备状态，不是14臂已执行的证据。

[冻结开发计划](plan.json) · [启动绑定](launch.json) · [远端CPU检查](cpu-validation.log) · [实际等待快照](status.json) · [启动证据GET回读](launch-backup.json)。服务器直传精简启动包4703bytes，SHA `267f85a12074f068d70c5ec59b621b4c77a752ba337d1acf73935b6ab32b6413`，回读一致。模型和环境没有经本机中转，尚无本轮GPU终态速度。
