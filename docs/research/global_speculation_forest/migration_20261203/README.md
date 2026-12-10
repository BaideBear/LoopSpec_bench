# 2026-12-03 集群迁移证据与恢复

旧实例 22628 → **n32 流式管道** → 新实例 22384。模型与环境未通过本机中转，
n32 未落盘保存大型归档。本目录只保存小型清单、校验结果和控制脚本；权重不入 Git。
按用户更正，旧实例到期窗口为北京时间 12 月 4 日 00:00–01:00，按 00:00 保全。

截至北京时间 23:12，三套模型、环境与冻结输入的持久副本均已完成整包回读校验。
[清单](backup-manifest.json)记录各文件字节数和 SHA-256；
[服务器回读记录](persistent-verification.json)不依赖 FUSE 缓存中的文件可见性。

| 内容 | 验证情况 |
|---|---|
| Ouro-1.4B / Ouro-2.6B / Huginn-3.5B | [全部 30 个文件](model-verification.json)与源模型清单逐文件、逐字节数和 SHA-256 一致 |
| Python / SGLang 环境 | 原 CPython 3.11.14，199 个分发包版本与源环境完全一致；[环境记录](environment-verification.json) |
| 冻结输入 | canonical 和 cohort 摘要保持一致；[环境恢复收据](restore-status.json) |
| 上游代码 | LoopSpec / CopyLoop 固定 gitlink 与 Huginn 后端摘要均保留 |
| GPU 执行 | 三模型 B2、16 token、共享 SGLang AR 的迁移验证全部通过，六臂输出一致；不是正式测速 |

新卡驱动为 550.163.01，源环境为 torch 2.11.0+cu130。仅对本任务设置
`LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat` 后，CUDA Driver API 初始化返回成功；
之后三模型真实推理验证也已通过。未改变系统驱动或其他任务环境。
首次尝试的输出目录在项目根之外，随后一次缺少 venv bin 的 PATH，均在正式测量前失败。
修复路径并为本任务 PATH 加入 venv bin 后通过；失败记录保留在新实例的 migration 目录及项目 results 中。

## 新实例的目录与持久性

- 代码：`/root/gs/LoopSpec_bench`，Git main。迁移时运行版本 `8c07355`，后续迁移控制脚本另行提交。
- 执行环境：`/root/gs/LoopSpec_runtime`，20 GiB 的 **exec tmpfs**。
- 执行权重：`/dev/shm/loopspec-models-20261203`；runtime 下 `models` 指向它。
- 原环境路径 `/data0/bjh/LoopSpec_bench` 指向 runtime，保留 venv 的绝对解释器引用。
- 环境与模型的上述执行副本会在重启后消失；以下 HTTP 服务副本用于恢复。
- 新实例自己的持久目录：`/webdav/Storage(default)/MyData/LoopSpec_bench_20261203/backups/`。
  服务地址为 `http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/`。
  旧、新实例的 MyData 属于不同账户，不能仅凭同名路径认为已迁移。
- 完整代码与已有实验结果另有 `code-8adceac.bundle`，整包回读摘要见 [代码备份收据](code-backup.json)。

环境归档保留 venv、独立 Python、两个上游源码及 gitlink 元数据、Huginn 后端和 canonical 输入。
三个模型保持原始精度和原文件，未做量化或精度转换。
根盘空间不足，最初 FUSE 写入因缓存占根盘而失败；后续改为直接 HTTP 上传和回读，
所有成功状态只来自完成后的校验记录。初期 `LoopSpec_assets/models` 的部分原始上传不是恢复来源。

## 重启恢复（只在新实例上执行）

先确认目标目录为空、至少约 60 GiB 可用 RAM；现有非空执行目录禁止覆盖。
重新挂载空的 runtime 为 exec tmpfs，模型目录使用 `/dev/shm`。在已取回本仓库后运行：

```bash
mkdir -p /root/gs/LoopSpec_runtime
mount -t tmpfs -o size=20G,mode=0755,nosuid,nodev,exec loopspec-runtime /root/gs/LoopSpec_runtime
python3 docs/research/global_speculation_forest/migration_20261203/restore.py \
  --manifest docs/research/global_speculation_forest/migration_20261203/backup-manifest.json \
  --base-url 'http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/' \
  --runtime /root/gs/LoopSpec_runtime \
  --models /dev/shm/loopspec-models-20261203
```

该脚本在新实例 RAM 中逐包下载，核对可信 Git 清单中的完整摘要后才解压；
拒绝覆盖非空环境或模型目录。完整恢复脚本尚未做第二次大型恢复演练，
已有环境的成功恢复对应 `restore-status.json`，模型逐文件验证对应 `model-verification.json`。

之后确认原路径符号链接、代码目录中 `third_party/loopspec` 和 `third_party/copyloop` 指向
runtime 内相应上游目录。不要用 `ln -sf` 覆盖已有真实目录。保持
`XDG_CACHE_HOME=/root/gs/LoopSpec_runtime/cache`，需要加载的编译库不能放在 noexec 的 `/dev/shm`。
冻结 cohort 位于 runtime 的 `data/loopspec_bench/cohort.json`。

## GPU 等待与后续工作

用户先授权等待任意空闲卡，随后要求固定**一张卡且必须是真实工作进程**。
当前选中新实例 GPU6，UUID `GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d`，本任务合计最多一卡。
[集群策略](cluster-policy.json)记录卡 UUID；[迁移验证队列](smoke_queue.py)按策略限制并发，
每项再由既有租约机制检查空闲、加锁并复查，遇忙卡继续等待。不得停止已有任务。
迁移检查只有三模型各一个 B2 开发批、AR 与一个 Forest 臂，收据保存在本目录；
不把迁移计时并入旧集群曲线，不计入 mixed64，也不作 SOTA 判断。
完成后 GPU6 接续真实 Huginn 不同 batch 研究实验，没有启动空转占卡程序。
旧实例仍可用时，GPU4/5 并行运行两套 Ouro 的新 batch 对照，并继续保全新增结果。

后续逐项退出的队列在切换时曾被外部进程接手 GPU6，已如实保留失败日志。
北京时间 12 月 3 日 23:58 左右重新取得 GPU6 后，改用
`scripts/run_forest_work_queue.py`：**同一个实际推理进程**持有租约并连续处理多个 batch，
只运行冻结队列中的实际实验，不运行空转矩阵乘或重复已完成测量。
截至 12 月 4 日 00:00，进程 2864113 已完成第一项并进入第二项，GPU6 利用率约 92%。

常驻队列在旧集群的[成功收据](persistent-worker-proof/status.json)证明同一 PID 连续完成
Huginn B2/B4，四个短验证臂均匹配 AR。每次重建 ModelRunner 前清理 SGLang 并行组。
不同模型的 Python 后端注册仍需隔离，所以此常驻队列明确限制为同一模型；
不宣称同一进程跨 Ouro/Huginn 的后端切换已支持。

最后增量证据另有 **2,780,300 字节**持久归档，覆盖新增 batch 实验、原始 Nsight 轨迹、
失败记录及常驻验证；去掉可重建 SQLite 和空租约目录。
[最终归档收据](late-evidence-backup.json)记录文件名、内容范围和完整服务器回读 SHA-256。

研究进度保持为 129 个已归档开发臂，尚无完整 mixed64 候选验收。
下一步继续 draft 置信度跨 batch 剪枝与深层读出反馈，保持既定冻结输入、单次计时和共同 AR。
