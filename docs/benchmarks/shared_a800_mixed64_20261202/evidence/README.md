# A800 实验数据证据包

[下载压缩包](a800-evidence-2026-12-03.tar.gz) · [SHA-256](SHA256SUMS) · [实验汇总](../README.md)

证据包保存 84 档固定批的原始计时、24 档 LoopFill 消融的 120 个计时分支、10 份 LoopFill 论文负载收据，以及 PackLoop 的 36 份有效收据和 6 档容量预检证据。包内还有冻结输入及调度成本表、原始容量拒绝信号、对应补测收据、最终签封，以及报告引用的两份性能追踪。

`manifest.json` 记录每份文件的原始路径、用途、字节数和 SHA-256。解包内容保留原路径结构，放在 `files/` 下。最终成绩在提交 `fa9d68f34fd54735a7c0d6fb4f188749537a7009` 归档。

下载 `SHA256SUMS` 和压缩包到同一目录后可校验文件。需要查找一份收据时，先读包内清单。

```sh
shasum -a 256 -c SHA256SUMS
tar -xOf a800-evidence-2026-12-03.tar.gz manifest.json
```


后续复现依赖检查（2026-12-04）：原84档计时仍完整，但这份精简包未收录10份后续补测成本表。
[补充清单](../../../research/global_speculation_forest/experiments/20261204-cost-dependencies/README.md)
已恢复其中1份并保留原摘要，余下9份尚待定位。执行新轮测试时不能把“计时证据齐全”等同于“所有调度成本依赖齐全”。
