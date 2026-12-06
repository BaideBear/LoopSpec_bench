# 当前固定批测试的 SGLang 运行范围

2026-12-06。这是对已冻结运行配置的说明，不更改正在执行的主矩阵，
不启动新 GPU 实验、不重测已保存计时。当前执行源为
`982dacbb61e1ae0389c578b2b26a305f6b594e9f`。

## 从实际入口确认的配置

`scripts/run_h800_fixed_main.py:worker` 调用
`scripts/run_forest_mixed64.py:load_executor`。后者设置
`deterministic=True`、`native_packloop=True`，Huginn 使用 BF16、
compact KV 和面板指定的 prompt KV 共享模式。每个方法及其配对 AR
使用同一物理 GPU、同一冻结请求组和该 cell 的共同 arena。

`bench/recurrent/sglang_ouro.py:load_recurrent_runner` 创建实际的
SGLang `ServerArgs` 和 `ModelRunner`，配置包含：

| 设置 | 当前值 |
|---|---|
| `attention_backend` | `triton` |
| `enable_deterministic_inference` | `True` |
| `disable_cuda_graph` | `True` |
| `disable_overlap_schedule` | `True` |
| `disable_radix_cache` | `True` |
| `chunked_prefill_size` | `-1` |
| `page_size` | `1` |
| `mem_fraction_static` | H800 主矩阵显式传入 `0.94` |

模型由 SGLang 加载并执行，循环状态通过 recurrent bridge 接入。
当前的固定批比较直接调用执行器，不经过 HTTP 服务或完整在线调度器。
“同卡 SGLang AR”准确指这套共同执行路径上的完整目标深度 AR，
不能将其扩大解释为所有 SGLang 原生优化路径均已启用。
`native_packloop=True` 是本地 PackLoop 适配开关，也不代表所有算法均使用
论文作者的原始完整服务端。

这些配置在上述三个实现文件中与冻结执行源一致。它们允许解释当前
共同底座内的比较；本说明没有测量任何开关的性能代价，也不从开关
名称推断具体 kernel、融合或 GPU 利用率。

## 两种固定批负载的实际含义

`bench/recurrent/paired64.py:load_cases` 对历史面板构造
`(key,) * batch`：一批中的 B 个逻辑请求使用相同历史样本的输入。
独立面板由 `bench/recurrent/matrix.py:independent_batches` 分组，
每批包含 B 个不同样本，批内输入 token 序列也不同。
这两个名称表示冻结输入的构造方式，不表示在线调度模式。

| 面板 | B1/2/4/8/16/32/64 的计划批数 | 每个方法的计划逻辑请求数 | 跨档覆盖的不同样本 ID |
|---|---|---:|---:|
| 历史 | 10/9/9/9/9/9/9 | 1,144 | 10 |
| 独立 | 10/10/10/10/9/9/6 | 966 | 384 |

每个模型、草稿深度、面板、方法的固定计划仍是 64 批，每批的请求数为该档 B，
不是每档 64 批或合计 64 道题。失败与容量预检按各方法单独记录，
不能把计划请求数当成实际成功执行数。不同 batch 档位可以重复覆盖相同样本 ID；
“独立”不能扩大解释成跨档统计独立或新的 holdout。
上表不把同一个输入复制出的多个请求算成多个不同样本。

`scripts/plan_forest_mixed64.py:build_plan` 仅为 Huginn 历史面板启用
`share_prompt_kv=True`，同 cell 的 AR 与各方法使用相同设置；
Huginn 独立面板及两个 Ouro 面板均为 `False`。
这是执行器显式提供的 prompt KV 共享，不表示开启了上表中禁用的
SGLang RadixCache。它与改变浅层读出前缀上下文的 shared-coda 因子不同，
不能把共同底座的 prompt KV 共享归为候选独有的 shared-coda 收益。

[输入条件审计](workload-input-audit.json)逐个检查当前恢复队列的 49 份
已归档输入及其 launch、输入文件和 cell 摘要，覆盖七个新增面板的 448 批。
上述批内不同输入数、配额、样本 ID 覆盖数和共享开关均由这些输入重算。
它包括尚在排队的配置，只证明输入准备的性质，不代表推理已经执行或正确性完成。
复用的 D8 独立面板仍沿用其原有输入与终态审计，不计入这 49 份新增输入。

当前两种面板均为固定批执行，没有异步到达流量。
历史样本重复负载不能作为线上全局后缀历史、动态请求到达或尾延迟的性能证据；
两面板的绝对吞吐也不能拼接成同一负载的曲线。
本说明不修改冻结样本、共享模式、计时或正在运行的队列。

## 主矩阵之后的性能资格边界

先完成用户要求的主矩阵。当前不改变算子模式、候选、coda 上下文、
state bank、KV 布局或计时设置，所有已保存成功与失败结果保持原样。

后续若检验非确定性算子路径，应先做有界资格检查，并对兼容的 AR、
参考方法和候选开放相同设置。此时每种模式都使用自己同轮的完整目标
AR；不能只给候选打开优化、继续沿用另一模式的较慢 AR。
当前 loader 明确约束 shared prompt KV、native PackLoop 等模式，
不能简单翻转一个布尔值便宣称整个面板已兼容。

数值漂移与算法差异分别处理：保持输入 hidden、注入状态、前缀 KV、
token/位置和初始 bank 相同，才能通过固定前缀的目标状态/logit 见证
定位算子差异。自由生成 token 相同只是有限观察，token 不同也不能
直接判作算法不等价。改变 KV 依赖、目标深度、初始化或 coda 条件
应单独说明，不能归入 kernel 精度误差。

这些资格要求不是新校准任务或已取得的优化收益。完整图执行和在线调度
需要各自实现及验证后再比较；目前不支持外部原生实现 SOTA 声明。
已有 shared-coda 组合原型及其观测优势继续保留，并单独归因。
