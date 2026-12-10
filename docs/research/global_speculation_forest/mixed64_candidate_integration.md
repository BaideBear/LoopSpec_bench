# 候选正式 mixed64 的接入位置

已实现输入规划器 `scripts.plan_forest_mixed64` 与 [Ouro-1.4B正式入口](frozen_runner.md)。
首次冻结64组完整对照已在新卡启动，其他模型尚未接入；此前开发探针只运行独立开发输入。
原 84 档、756 个基线成绩不改写。

冻结文件直接复用 `docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz`，
文件 SHA-256 为 `1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc`。
不要解压再以新文件字节计算这个摘要；gzip 文件与解压后的 JSON 有不同的文件摘要。
核对其三个模型的实际配额一致：

| 面板 | B1 | B2 | B4 | B8 | B16 | B32 | B64 | 合计批执行 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| historical |10|9|9|9|9|9|9|64|
| independent |10|10|10|10|9|9|6|64|

每个模型、草稿标签、面板复用以上条目顺序、样本 ID 和 token hash，输出预算为 128。
每臂一次，不额外重采样、不扩成每个 batch 64 次、不运行 HF AR、不校准。
`configs/shared_a800_matrix.json` 中历史 `repeats=5` 是冻结源配置的一部分，
不能用其默认值恢复旧测试流程；新入口必须显式采用 single-pass 协议，且不修改冻结配置指纹。

直接复用的代码如下：

- `paired64.load_cases/frozen_slots` 验证输入来源、配额、case 顺序、token hash 和矩阵指纹。
- `measure_shared_slot` 为同一批构造相同 request ID，按 slot 奇偶交替臂顺序；
  每组只执行一次共享 AR，并保存输出 hash、首差异和发生差异的完整 token witness。
- `measure_fixed_arm(..., formal=True, shared_ar_only=True, forest=...)` 已支持 Forest，
  底层仍是同一 SGLang executor。候选和基线使用同一物理 arena；配置切换在臂之间执行。
- `CellCheckpoint(timing=False)` 按完整 slot 原子保存；恢复时不重复已完整落盘的组。
  中断的半组须保留失败证据，以独立尝试记录处理，不能覆盖后选择最好一次。
- 继续使用 GPU lease、`stage_failure`、原始异常和进程状态，区分 CUDA OOM、KV 拒绝、
  容量预检与进程信号。失败不补零倍速、不降 batch。

输入规划器现可固定代码、每模型候选配置、执行模式、
共有 AR、九个对手及其原生布局/优化覆盖；不得根据某一冻结输入的已知答案路由方法。
LoopSpec 的原子执行已经验证；CopyLoop 的多链阶段已有物理 oracle 和 B64/B1 GPU 对照，
但强制拆分的独立 CUDA 回放仍未完成。LoopFill 固定批执行有独立等价验证。
PackLoop native EXTEND、LoopCache 轮转边界仍要分别处理，不能一律给出 metadata 标签。
旧卡旧代码的成绩仅作历史目标，不与新候选拼成同轮配对；新卡同卡测量须有独立收据。

先冻结配置再观察正式结果。若根据正式输出继续调参，应明确标为探索并安排独立确认。
报告分别呈现吞吐、相对共有 AR、相对本档最强对手、跨草稿最强对手，以及未验证覆盖。
聚合使用实际输出总量除以计时总量，不对单 case 加速比取平均来替代总吞吐。
任何精度偏差保留证据；没有因果重放时不擅自归因于 kernel。


规划器接受显式的 `model -> Forest alias` 映射，不从已知答案或评测速度选方法。
它逐条验证原冻结文件、ID、顺序和输入摘要，输出84档/768批的计划；每个模型、草稿标签、
面板仍恰好64批。Huginn各可复用对手和共有AR均声明metadata；LC M1/M2/M3及PackLoop
保持各自原执行路径，不伪造复用覆盖。Ouro当前不声明Huginn专用bulk模式。

容量规划额外覆盖CopyLoop的实际行上界，并按 `stored_readout_depths` 分配coda历史。
Forest共享coda时R24读出不意味着额外R24历史，仍记录真实读出深度；不改变公共arena的公平性。
KV字节仅为输入计划估计，不是已实测OOM信号。

输入规划器输出仍显式标记 `input_only_not_executed` 和 `execution_ready=false`。
Ouro-1.4B入口已绑定既有PackLoop成本/宽度工件，保留跨卡与源码变化的近似成本标记；
按臂保存和恢复、失败信号、token witness已通过CPU验证，并已启动真实GPU对照。
其他模型的成本依赖与运行器仍待接入；没有启动新校准。

三模型入口与Huginn B64 ragged绑定现已补齐代码及CPU检查，详见[执行入口](frozen_runner.md)。
新增模型的实际GPU资格尚待新轮收据；不把代码支持等同于测试完成。
