# Huginn d8：异质输入B32/B64，同一统一候选

原GPU6有限队列已自然结束：B32九组成功，B64首次在模型加载时被KV容量预算拒绝；之后同卡0.94共同预算重试成功。根目录`/root/gs/huginn-independent-high-07b66de`。原计划B32九组、B64六组，共15次batch执行，来自原独立面板64次计划，不另外抽题。每臂一次、共享全深度SGLang AR、输出128、warmup4排除。同组各方法同GPU同arena、统一空闲槽位，不共享prompt KV。没有HF AR或新校准。

B32已完成99个计时臂，全部逐token匹配AR。Forest为285.365 token/s，同轮最强WaveFront为259.871，领先9.81%，相对AR为2.179×。见[HTML与图表](report.html)、[输入与成本重新绑定审计](audit.json)、[CSV](metrics.csv)和[B32终态备份回读](b32-backup.json)。本目录只覆盖原独立64次中的高两档15次，其余49次尚未排入该队列。这是前一N16/N3候选，不能并入新N16/N12/N3候选的成绩。

B64原0.92静态预算失败为`kv_capacity_rejected`，不是CUDA OOM：需要71383572480bytes，可用70598197928bytes，缺785374552bytes。原失败发生在warmup和计时之前，成功计时臂为0；[原始信号](b64-original-rejection.json)与[原日志](b64-original-rejection.log)均保留。没有以0×或更小batch替代。

同卡原六组使用所有方法共同的0.94静态预算重新执行，arena槽位、输入和输出预算不变，不重跑B32。新源码42cadee仅显式传递/记录共同内存预算；17项本地/远端CPU检查通过。驱动PID3266282，根目录`/root/gs/huginn-b64-memory94-42cadee`，2026-12-04 18:16北京时间实测仍在GPU6推理，已通过原先失败的分配阶段。见[重试计划](b64-retry-launch.json)、[实际绑定](b64-retry-binding.json)、[CPU预检](b64-retry-preflight.json)与[启动备份回读](b64-retry-launch-backup.json)。该重试于2026-12-04 18:37北京时间自然完成：六组、66计时臂全部逐token匹配共同AR，无OOM、中断或重复。Forest为363.232 token/s，同轮最强WaveFront为341.401，领先6.39%，相对AR为1.468×。B32与B64合计验收原独立面板15/64次；其余49次未测。原0.92失败与0.94成功分别保留。

候选仍为`load_single16_copy8_quiet_metadata`：活跃数≤8为N16/Q4，>8为N3/Q0，R8/R16/R24单分支。源码07b66de；17项干净快照和新端CPU检查通过。新证据工具没有修改模型kernel或原生baseline，Forest/AR与B4生产者b597284逐Lane、提交、丢弃、work/suffix和负载转移逐项一致。设计见[独立高batch方案](../../huginn_independent_high_batch.md)。

GPU7的历史面板剩余55次保持原快照和顺序。GPU6只执行本有限实际工作，最多两卡并发、最多一张常驻，不运行空转占用。

## 仅恢复原计时引用的字节

B32成本表27621bytes，SHA `470ba6790b1c0870e8ea9ca870be518bd47f3d194826a5a771cf541b9198fa14`，与原收据引用完全一致。新证据包额外收录原字节及原manifest；原22526982byte证据包保持不变。没有制造新成本值、跨模型借表或新的宽度扫描。两档实际依赖均已通过CPU预检，但容量和速度仍以GPU实测为准。

B32共同KV估算36490460160bytes，B64以[预检](preflight.json)记录为准；不把估算当作分配成功。若发生CUDA OOM、KV拒绝或进程信号，保存原始阶段和文本，不降batch替代或填0×。跨卡UUID造成的成本近似仍会写入每档终态收据。

## 启动历史与证据

启动前发生4次编排错误：收据目录校验一次，恢复上下文缺少plan/selection两次，以及项目模块路径一次。全部发生在GPU推理之前；恢复时复用已通过的CPU结果与原成本包，没有重复GPU计时。各错误分类和恢复上下文在精简包内保留；它们不是OOM或算法失败。

启动精简包312889bytes已由服务器直传共享存储并GET回读，SHA `cf5dfb61910cd0b0b6b236b189f6527a643ce80303330b2f3d9e538c4051d932`。
[启动审计](launch-audit.json) · [绑定与命令](launch.json) · [原成本恢复](closure.json) · [CPU预检](preflight.json) · [精简完整启动包](launch-evidence.tar.gz) · [线上回读](launch-backup.json) · [原队列终态备份回读](initial-full-backup.json)。原终态精简包2230584bytes，SHA `1d0d7be1fd63fbc93905ed44ab19e43c1b7c661983426ab43ce1fbb2c65d4528`，服务器上传后GET回读一致。


[B64实际压缩收据](b64.json.gz) · [六组终态](b64-retry-terminal-matrix.json) · [B64精简包回读](b64-backup.json) · [完整终态包回读](b64-retry-full-backup.json)。完整终态包3706350bytes，SHA `7a1670a047102085046e78181427a39b48f365e1945f3f99255a6f6d6156952a`。原始日志与各阶段收据保存在服务器直传包，Git仅新增终态压缩收据和必要小证明。
