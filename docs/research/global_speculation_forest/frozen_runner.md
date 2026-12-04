# 固定64次候选对照入口

`scripts.run_forest_mixed64` 首先支持既有成本依赖齐全的 Ouro-1.4B。
保持原模型/草稿/面板合计64批、原始token输入与顺序；每组一个全深度SGLang AR，
九个原始基线加一个预先固定的Forest配置。每个成功臂仅计时一次，预热4token排除在计时之外。
同一cell共用同一物理GPU、模型、KV arena；不运行HF参考，不生成成本表。
运行前重新验证84档输入计划和所选cell，禁止改输入或删除不利基线。

PackLoop读取原档位收据引用的成本表与宽度工件，逐文件核对SHA-256，
验证模型、权重、精度、软件版本、深度与batch/context覆盖。
新卡UUID和native PackLoop源码摘要允许不同，但差异原样记录，明确标为近似调度成本；
原始成本字节和source identity不修改。实际吞吐在新卡计时。
这不是重新校准、同卡成本资格验证或对论文最优调度速度的保证。
其他身份字段不同会拒绝运行。不能将这些近似对照隐藏为严格的同卡校准SOTA结论。

每个方法完成后，在计时区间外独立保存输入摘要、输出token/hash、实际工作量和时间。
原始完整输出用于恢复和hash核对；最终汇总只携带发生差异的token witness。
中断后使用相同代码、GPU和配置恢复，已成功保存的臂不重跑；
未完成尝试保留独立started/failed文件，并在最终结果中披露。
校验输入、输出长度、混合请求推进、单次AR、臂顺序及首差异。
不把未知token漂移自动归因于kernel，也不为失败档填0倍速。

父进程记录退出码和原始日志，区分实际CUDA OOM、KV拒绝和进程信号；
子进程异常仍有阶段记录。新实验目录与原84档基线结果相互独立。
入口的CPU检查不等于GPU运行完成，实际进展以独立运行收据为准。

模型loader现在接受显式seed/context，默认值不改变已有入口。
本入口将冻结计划的20261125/2048传给实际ModelRunner，而不只是写在报告中。

## 三模型入口扩展（GPU资格仍按实际收据判断）

入口现在可选择Ouro-2.6B和Huginn的原有草稿档位；不更改原冻结84档计划或九个对手。
Huginn复用已经验证的compact KV、确定性初态、历史prompt共享以及metadata quiet/atomic执行，
每臂实际切换执行模式。coda容量按stored_readout_depths分配；R24共享读出不额外建立R24历史。
Ouro两模型仍传入同一冻结seed/context。Huginn B64 independent沿用现有入口的0.92显存池比例。

Huginn B64读取原ragged surface，先对原source identity与原冻结slots验证，再显式披露新卡/adapter摘要差异。
原工件不改名、不重写identity；历史surface的未测shape继续以原nearest_measured_shape_v1规则估计，
在结果中记录measured/estimated points。历史原表为461个测点、493个估计点，不能称为全测量成本。
宽度cutoff仍复用原正式基线所引用的Ouro held-out设备工件，不宣称Huginn专门重新调过宽度。
这与常规成本转移一样是近似调度输入，实际吞吐必须重新实测。没有启动新校准。

20项相关CPU检查通过；另用原Huginn B64历史工件与原冻结条目完成真实成本绑定核对。
以上不表示Huginn九对手的GPU新轮已经完成。其余9份未恢复成本依赖仍按原清单明确缺项，
选中缺项cell会在GPU准入前拒绝，不默默换成本或删掉PackLoop。

历史Huginn B32新增显式--allow-huginn-b64-costs：只在原calibration字节缺失时借用原B64 ragged成本面。
两档九组的ID/顺序/prompt/输出预算一致，原面含所有n=1..32可行形状；不把32请求变成64请求运行。
缺失原SHA、借用source/target几何、493个估计点及approximate标记写入结果。缺失width或摘要错误不借用。
[原输入几何复核](experiments/20261204-b32-cost-reuse/README.md)覆盖d4/d8各3456次lookup；没有新校准。
新增可选暂停字段默认关闭时，已对实际05a08f1生产者做跨版本物理lane/提交/丢弃/工作与剪枝轨迹回放一致检查，
适用4/32目标深度和B1/3/32；runtime、两模型executor及基础policy源码摘要也与原版本一致。
该检查支持保留已完成B64收据并继续相同候选，不要求为新增关闭字段重测已完成臂。
