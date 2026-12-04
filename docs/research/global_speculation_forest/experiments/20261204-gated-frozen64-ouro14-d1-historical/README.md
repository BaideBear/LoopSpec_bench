# 置信度读出门控：原冻结B64九组完整基线确认

源f38fb47，候选load_joint16_conditional08_ouro，Ouro-1.4B/d1/historical。
原冻结64次跨batch执行计划的B64九组，全部九个baseline加Forest与共享AR，预计99个计时臂。
每组每臂一次；输入ID、顺序与token保持原样；所有方法统一预热后空闲逻辑KV槽位顺序并记录SHA。
其他档位没有在本轮重跑，不把缺项写作0倍速。

启动计划已服务器直传并回读，实际终态以原始result、status和terminal-backup为准。
本historical面板已被观察，属于探索确认；不能把同一条目上后续改参当盲测。
PackLoop沿用原成本/宽度字节，跨卡和adapter摘要差异保持近似标记，不新增校准。

重建：`PYTHONPATH=项目根目录 MPLCONFIGDIR=/tmp/forest-mpl python 本目录/summarize.py`。
脚本重新核验原冻结输入、源码摘要、全部逐组token、共同AR、门控计数和11个方法的canonical槽位收据。

## 九组终态

全部99个计时臂完成，所有九个对手与Forest均匹配同组AR，无OOM或中断。
共享AR535.906 token/s；Forest1094.229（2.042×AR），最强LoopCache M1为1192.019（2.224×AR）。
Forest仍落后8.20%，没有达到SOTA；当前候选只验证了此一档，其余六档未在本轮执行。

Forest累计1400次core、329344实际行；LoopCache M1为1419次core、315520行。
少1.34%的core并未抵消多4.38%的行和其他开销。R2跳过51072/85312、R3跳过56640/80896，
R1不跳过，合计107712/256192=42.04%的draft读出被省略；target保持完整。
这些计数不能证明剩余差距全部来自core行数，更不能用旧轮绝对时间推导门控因果收益。

最终1,751,444bytes证据包已服务器直传并GET回读SHA一致，包含可恢复的每臂完整token收据。
本目录仅保留紧凑最终结果、绑定、源码/输入计划、状态、CSV、图和校验；不拷贝模型或环境。
下一轮Huginn-3.5B/d8/B64使用已有固定R8/R16/R24全局Forest，对全部九个基线确认。

[HTML与图](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [逐组](per-group.json) · [直传回读](terminal-backup.json)。
