# 无树共享coda链：原64批中的高batch配额

2026-12-06，A800到期前的有限跟进。原冻结计划总共64次batch推理；
本轮仅覆盖其中B64的6组、B32的9组、B16的9组，先完成高batch，
不把每档扩成64组，不新增AR、校准或重复计时。

比较已保留的`forest_full`与`huginn_shared_chain`，每个新组先reference后candidate，
统一GPU7、BF16、确定性ordinary DECODE、四coda bank `[8,16,24,32]`、
quiet-window8、metadata bulk、pinned metadata、128输出、warmup4排除。
两个方法同一进程加载一次模型，每个方法每组计时一次。
原同卡SGLang AR完整输出及计时直接复用。

B64 slot00的reference与candidate已经分别实测414.797/415.841 token/s，
全部tokens匹配，独立备份及main发布完成；此处携入sealed packet和原SHA，不重跑。
这两条carry来自不同进程/时间与源码提交，保留该限制；
其余新组在各自进程配对执行。单点约0.25%的差距按基本持平解释。

无树链checkpoint8/16/24、最大五entry、无suffix/Top-N/候选树，
直接沿LoopCache动态链primitive构建，不继承LoopFill；
这里不启用已无净收益的硬保护、信用代理或提前出生。
共享coda本身改变draft前缀/轨迹，属于单独的已知贡献因素，
不能将它归为精度差异或新的跨batch剪枝贡献。

执行顺序：B64 slot01–05、B32 slot00–08、B16 slot00–08，
单GPU串行；每个arm完成立即独立上传并GET/SHA读回，随后发布main。
只有完成本档原配额后才能给出本档聚合吞吐，否则明确部分配额。
源代码`run_huginn_chain_high_a800.py`登记原配额和精确jobs，
`probe_huginn_credit_a800.py --source-slot`核对原输入/请求顺序/同卡AR。

到期为北京时间2026-12-06 14:35:04，14:25:04以后不启动新arm。
未执行、CUDA OOM、KV/容量预检和其他错误分开保存，不补0×或降batch。
n33继续最多一张实际工作卡、无holder，A800数据不替代H800数据。
这不是全档64批SOTA完成声明，也尚未建立独立论文新颖性。

## 14:26终态与完整B64结果

B64原配额6/6组、两方法12臂已收齐。按总输出token/总inclusive时长：
原型376.993264，无树共享coda链382.027696 token/s，比值1.013354。
每个slot两方法都完整匹配原同卡AR；外部GPU进程快照均为空，无CUDA OOM。
逐组比值为1.00252、0.99859、1.03653、0.96075、1.02698、1.04712，
四组观测更快、两组更慢；没有重复测量或显著性结论。

B64 slot02首试在计时前被GPU准入拒绝，原始包保留；
确认队列终态、该组没有attempt计时文件后，以新输出根接续，
等待最多60秒允许前一个进程释放GPU，不重复已完成的slot00/01。
slot02后来完成配对，报告标注这一失败已被接续完成，不将它称为OOM。

B32 slot00在`deadline_precheck`阶段停止，没有新计时；
B32的9组与B16的9组均未完成，留待后续H800有空闲资源后处理。
A800队列PID4189069已退出，14:26检查GPU7没有计算进程，
之后不再启动A800任务。原先“先B64、再B32/B16”是队列顺序，不是完成声明。

终态launch、declaration、status、catalog汇成5,813字节证据包，
已独立上传并GET/SHA读回；原始逐臂packet另行独立保存和main发布。
见[终态receipt](terminal/receipt.json)与[重算报告](report.html)。

14:29再次直接GET核对全部25个独立存储对象：22个成功计时包、
2个失败信号包、1个终态元数据包，共2,602,825字节，全部SHA/字节数一致。
核验记录本身也独立上传并读回，见[独立GET记录](terminal/independent-get-verification.json)。
14:31从已fetch的`origin/main`直接读取所有24个逐臂tar字节与终态包，
逐成员SHA、manifest及执行源的main祖先关系均验证通过，
见[main字节核验](terminal/main-readback.json)。
