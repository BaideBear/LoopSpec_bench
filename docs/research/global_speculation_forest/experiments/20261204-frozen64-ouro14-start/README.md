# 首轮固定64组完整候选对照：Ouro-1.4B

北京时间2026-12-04 08:11检查：GPU6真实推理，GPU7为唯一常驻工作卡，总数两张。
Ouro-1.4B / draft 1 / historical，固定候选load_joint16_ouro。
按B64/32/16/8/4/2/1顺序，原配额9/9/9/9/9/9/10，合计64组；每组AR、九基线、Forest各计时一次。
同卡同arena，warmup 4token，不跑HF、不新校准。PackLoop借用原档位成本，明确标注近似来源。

执行源码a6a17a6；新计划SHA-256为83301f2952ce0b93faeff77d8dea29f69ffc5e47e95b71ca6abe8ff15cd3d29f。
原输入SHA-256仍为1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc。
原15b计划缺后来新增的默认active_bands=[]字段，首轮全部在GPU加载前被拒，没有推理/OOM；
新计划只补该默认值，逐项核对其余84档内容相同。拒绝日志也在服务器启动证据包中保留。

CPU验证：本地干净快照23通过、2项GPU检查跳过；A800 CPU 21通过。
这是启动记录，不能当作完成收据、完整成绩或SOTA结论。正式结果尚待逐档终态审计。

[启动清单](launch.json) · [候选计划](candidate-plan.json.gz) · [计划版本核对](plan-migration.json) ·
[CPU记录](cpu-validation.log) · [启动与拒绝证据备份](launch-backup.json) · [执行器说明](../../frozen_runner.md)

首个B64组已另存[完整组收据](b64-first-slot.json.gz)、[执行绑定](b64-binding.json)和[输入/输出审计](first-slot-audit.json)。
十个被比方法全部与同组AR一致；它只证明第一组完成，不代表9组B64或64组全档完成。
