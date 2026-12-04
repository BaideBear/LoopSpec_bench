# Ouro-1.4B / d1 / historical：固定64组完整对照

本目录已完成Ouro-1.4B/d1/historical这一面板的全部64组、七个batch档位。每模型/草稿/面板跨七个B合计64组，每方法每组计时一次。
共享同卡全深度SGLang AR，输出128token；4token预热不计时。源码a6a17a6，候选load_joint16_ouro。
本轮正式条目已观察，后续据此修改参数须标记探索，使用独立确认输入检验收益。

B64的9组全部完成，覆盖GSM8K/MATH500/HumanEval各3组；所有九基线和Forest均匹配共享AR。

| 方法 | token/s | 相对AR |
|---|---:|---:|
| AR |506.842|1.000|
| LoopCache M1 |1103.733|2.178|
| LoopSpec双草稿 |1073.162|2.117|
| PackLoop |1061.173|2.094|
| Forest |1017.129|2.007|
| LoopFill N16 |523.783|1.033|

Forest相对最强对手落后7.85%。9组累计core为1398，LoopCache M1为1419（少1.48%）；
实际loop行329216 vs315520（多4.34%）。单纯减少串行core不足以消除多余行和读出代价。
这支持继续研究生成前的深度/分支门控与公共读出算子开销，但不证明任何尚未实现的优化已提速。

原始B64收据包含每请求输入/输出hash、首差异、实际工作量、同组AR与所有对手时间；
重新加载原证据包的canonical输入、冻结组配额和顺序，再逐组核验并重新计算汇总。
当前PackLoop成本身份仅GPU UUID与来源不同，成本近似标记保留；没有重新校准。
不将旧卡成本字节改名为新卡成本，也不保证它已达到新卡最优调度。
当前仅d1/historical，本目录不能证明跨草稿最优、其他模型表现或全部档位SOTA。

[HTML与图表](report.html) · [CSV](metrics.csv) · [逐组结果](per-group.json) · [审计与缺项](audit.json) ·
[B64原始收据](b64.json.gz) · [B64执行绑定](b64-binding.json) · [B64直传回读备份](b64-backup.json)

重建：`PYTHONPATH=项目根目录 MPLCONFIGDIR=/tmp/forest-mpl python 本目录/summarize.py`。

B32随后完成9组，累计18/64组，所有方法匹配AR、无OOM。Forest为692.265 token/s（AR的2.466倍），
本档最强PackLoop为742.644 token/s，Forest落后6.78%。
[B32原始收据](b32.json.gz)与[服务器回读备份](b32-backup.json)已保存；后续B16等档位仍在进行。

B16完成9组，累计27/64组。Forest 398.426 token/s（AR的2.721倍），
PackLoop 454.795（3.106倍），Forest落后12.39%；所有输出匹配AR，无OOM。
[B16原始收据](b16.json.gz)及[服务器备份](b16-backup.json)已保存。当前固定候选在B16/32/64均未达最优。

B8完成后累计36/64组，所有方法匹配AR，无OOM。Forest 215.774 token/s（2.846倍AR），
PackLoop 253.757（3.347倍AR），Forest落后14.97%。[B8收据](b8.json.gz)与[直传备份](b8-backup.json)已保存。

[逐组预算触发分析](load-activation.json)发现B8/16/32/64的活跃数始终等于初始B，
复制开关从未触发，九个对应组的core、首请求计算行和输出hash均相同。
[后续算法假设](../../steady_load_budget.md)据此要求稳定负载下也能调整整体行预算；尚无新规则速度。

B4完成，累计45/64组。Forest为113.379 token/s（3.011倍AR），
PackLoop为137.774（3.659倍AR），Forest落后17.71%；计算行更少但core约多27.2%。
所有方法匹配共享AR，无OOM。[B4收据](b4.json.gz)与[服务器备份](b4-backup.json)已保存。

B2完成，累计54/64组。Forest为69.118 token/s（3.639倍AR），
本档最强LoopFill为72.517（3.818倍AR），Forest落后4.69%；所有方法逐token匹配AR，无OOM。
[B2原始收据](b2.json.gz)与[直传回读备份](b2-backup.json)已保存；仅剩B1十组未汇总。

首轮面板最终完成：64次共享AR、每个被比方法64次，合计704次计时臂（不含预热）。
九个对手与Forest全部逐token匹配各组AR，无OOM、中断或重测。
B1 Forest为36.103 token/s（3.711倍AR），LoopFill37.462（3.851倍AR），距最强约3.63%。
当前Forest在本面板七档均未超过最强基线。完整目标尚包括其他模型、草稿和面板，不能称为所有研究完成。
[B1收据](b1.json.gz) · [完整队列终态](terminal-matrix.json) · [整轮3.85MB服务器备份](full-backup.json)。
