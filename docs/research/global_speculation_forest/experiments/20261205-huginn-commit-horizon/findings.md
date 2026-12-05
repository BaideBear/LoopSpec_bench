# 提交前沿守卫诊断结果

只分析原完整执行轨迹上的相同状态，不产生新策略实际吞吐或工作结论。
每个选择使用当前信息；hindsight标签只用于下表的最终提交行归因。

|轨迹|选择|选中行|省下原行|遗漏原提交行|比路径保护多选行|其中原提交行|
|---|---|---:|---:|---:|---:|---:|
|independent-b64-separate.jsonl.gz|none|277288|16144|1360|0|0|
|independent-b64-separate.jsonl.gz|stage8|282368|11064|1232|5096|144|
|independent-b64-separate.jsonl.gz|position_all|283384|10048|1024|6096|336|
|independent-b64-shared.jsonl.gz|none|276360|15536|1448|0|0|
|independent-b64-shared.jsonl.gz|stage8|281184|10712|1360|4840|104|
|independent-b64-shared.jsonl.gz|position_all|282360|9536|1056|6000|392|

independent-b64-separate.jsonl.gz：stage8额外选中的行只有2.83%属于原最终提交节点；同时挤掉16行原提交计算。该守卫缺乏进入GPU试验的依据。

independent-b64-shared.jsonl.gz：stage8额外选中的行只有2.15%属于原最终提交节点；同时挤掉16行原提交计算。该守卫缺乏进入GPU试验的依据。

进度守卫相对不使用stage的位置守卫，必须比较多算的代价和遗漏提交行的变化；不能单看恢复了多少提交行就宣布调度改善。选择改变后的反馈、候选树、epoch和core调用数尚未模拟，原正式64面板维持冻结策略。
