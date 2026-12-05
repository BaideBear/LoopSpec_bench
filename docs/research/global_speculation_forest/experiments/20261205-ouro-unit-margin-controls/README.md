# Ouro 原生 argmax、精确旧分支差值与结构快速路径

**终态：**源码`8aed5401a27aafb17e75f1734f3ab2753492a7e8`，GPU7，两组30臂全部精确匹配共同AR；原始退出码均0，没有OOM或计时中断。输入、配置、arena、原成本、源码、KV槽位、输出见证、终态和服务器GET备份均独立核验。所有候选仍未达到最强参考，不晋级完整64。

| B | unit | unit fast | unit+margin | margin fast | linear split | 同轮最强 |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 469.318 | 479.896 | 479.663 | 481.459 | 486.281 | PackLoop 556.066 |
| 64 | 1415.941 | 1462.442 | 1347.926 | 1435.474 | 1498.189 | PackLoop 1541.475 |

各fast与非fast对照的core、实际行、串行loop steps、工作与反馈诊断完全相同。margin将两档core从146降到142，实际行从8400/33600降到8336/33344；但B64普通margin反而更慢，不能把更少工作直接当作加速。B64 unit fast相对最强0.9487倍，margin fast为0.9312倍。单遍数据无误差条，不把小时间差称为稳定提升。

[HTML与图](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [原始终态](terminal-matrix.json) · [GET备份](terminal-backup.json)

预声明：只使用原Ouro-1.4B/d1/historical的B16/B64各一个slot0，15臂/档，共30臂。共同SGLang AR与九基线、原unit Forest、同算法fast unit、unit+.125旧分支margin、同margin的fast unit、linear split；128输出token，warmup生成4个token不计时，每个臂一次，共同GPU7和arena，不新增成本校准。这是开发筛选，不是完整64次或盲测。

依据：上一轮跳过R3/增加Top2未胜出。高负载M1的原生argmax与精确logit margin能保留既有计算，而此前Forest incumbent实验仍支付全词表softmax/Top2成本。现在只在受限单链结构权重域中组合它们。

- 完整T4与R1/R2/R3保持不变，无suffix。
- 每条非根边仅为0/1结构标记，不解释为接受概率；N3足以保留正权重单链。
- 精确比较`argmax_logit - current_child_logit`，低于0.125时保留旧子；明确允许正在执行首个loop的子参与；等于0.125时不hold。完整target始终决定提交。
- 这与原unit算法是不同候选。没有声称它与M1逐状态等价；两者反馈处理顺序仍可能不同。
- fast只省略路径乘积与路径元组构造：在0/1结构域，“所有非根边为1”等价于“所有候选路径分数通过零阈值”。检测到非0/1权重直接拒绝。fast与非fast必须逐物理Lane、Retention、输出和工作一致。

CPU检查覆盖真实tiny Ouro与全并列logits、固定/连续到达、稠密target、KV回收、0.125精确边界、首loop比较、零祖先路径与非法结构权重。仍须以真实GPU吞吐决定晋级，不能用CPU路径减少或margin命中数代替速度。

[入口](../../../../../scripts/run_ouro_unit_margin_controls.py) · [测试](../../../../../tests/test_recurrent_forest_unit_incumbent.py) · [有限驱动](driver.py) · [启动器](launcher.py)
