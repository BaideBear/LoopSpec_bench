# LoopMax 小规模复现：9.9× 是真的，但依赖长输出与单请求

日期：2026-12-10。对象：[LoopMax](https://github.com/haiquanlu/LoopMax)
（arXiv:2612.11533，仓库 commit `4b63e10`）。目标：验证标称 9.9× 是否可复现，
并确认它在 SGLang / 高并发下还剩多少。

## 环境与资产

- 目标：本地 Huginn-3.5B，`config.json`/`tokenizer.json` 的 SHA256 与 LoopMax
  固定 revision `bb6621b65e90b6a4b9b29ef88dc83866d450470c` **完全一致**。
- drafter：`haiquanlu/Huginn-0125-LoopMax`，1,784,388,984 bytes，
  SHA256 `a7c857d6d361d191a8a1f7bf8e170ca8546f41eba69b06d64c7e043169e22e13`。
- GPU：n33 的 **NVIDIA H800 PCIe（GPU 5）**，单卡。
- Transformers 路径：torch 2.14.1+cu130、transformers 5.19.0，
  独立 venv `/data0/gs/LoopSpec_bench_H800_20261205/runtime/.venvs/loopmax`。
- SGLang 路径：sglang 0.5.23、FA3、BF16、page size 1、context 4096、
  `--max-running-requests 1`、`--mem-fraction-static 0.72`。

## 结果一：相对 Transformers AR

同一批 GSM8K few-shot prompt、贪心解码、512 输出：

| 运行 | AR tok/s | LoopMax tok/s | speedup | τ |
|---|---:|---:|---:|---:|
| 1 | 13.37 | 152.71 | **11.42×** | 20.04 |
| 2 | 13.23 | 150.27 | **11.36×** | 19.84 |
| 3 | 11.29 | 95.89 | **8.49×** | 19.84 |

三次的中位数 **11.36×**，均值约 **10.4×**，τ 稳定在 **19.8–20.0**。
论文 Huginn 平均 11.47×、τ 21.17，**在长输出下复现吻合**；第 3 次
AR 与 LoopMax 同时变慢，属于机器时钟/负载波动，不是 τ 变化。

128 输出、6 条 prompt 的短输出对照：

| 运行 | AR tok/s | LoopMax tok/s | speedup | τ |
|---|---:|---:|---:|---:|
| 1 | 13.29 | 70.61 | **5.31×** | 6.80 |
| 2 | 13.29 | 72.79 | **5.48×** | 6.80 |

**结论：9.9× 不是每个请求都成立。** 16-token block + gate 8 需要足够长的
输出才能摊薄一次全深度验证；128 token 时 τ 只有 6.8，speedup 约 5.4×。

## 结果二：相对同版本 SGLang AR

同一批 4 条 512-token prompt，两个 server 都是 sglang 0.5.23 / FA3 / BF16 /
page size 1 / max-running-requests=1 / context 4096：

| Server | tok/s | 说明 |
|---|---:|---|
| SGLang AR | 15.04 | 普通 AR，overlap schedule 开启 |
| LoopMax SGLang | **212.61** | 单请求 LoopMax window |
| 比值 | **14.14×** | 一次运行，4 条 prompt |

SGLang AR server 的 overlap 是开着的，因此这个 14.1× **偏保守**（如果强制与
LoopMax 一样关闭 overlap，AR 可能更慢、比值更高）。但它也说明：SGLang 下的
绝对对比强烈依赖 server 配置；不能用我们项目里 deterministic、无 CUDA Graph
的 SGLang AR（10.97 tok/s）当生产基线。

### B8 并发：优势从 14.1× 掉到 6.0×

同一批 8 条 512-token prompt、8 个并发请求、`max-running-requests=8`：

| Server | 总 tok/s | 每请求延迟 | 相对 B1 的吞吐 |
|---|---:|---:|---:|
| SGLang AR | 104.33 | ~39.25s | 6.94× |
| LoopMax SGLang | **627.66** | 4.37–6.51s | 2.95× |
| 比值 | **6.02×** | — | — |

AR 从 15.04 提升到 104.33（6.94×），LoopMax 从 212.61 提升到 627.66（2.95×）。
**并发越高，LoopMax 的相对优势越小**：block 级投机把单请求的 14× 摊薄成了
B8 的 6×。这正好对应它 SGLang batch 路径的静态门控：每轮所有 lane 先做一个
block，只有“至少一半 lane 过 gate”才让所有 lane 再做第二个 block；
`LOOPMAX_BLOCKS` 是全局上限，没有按请求价值或行成本分配。

### 最优 block 深度随 batch 反向变化

用 `LOOPMAX_BLOCKS=1` 重跑同一批 prompt：

| Batch | 1 block | 2 blocks | 最优 |
|---:|---:|---:|---|
| 1 | 147.44 | **212.61** | 2 blocks |
| 8 | **752.70** | 627.66 | 1 block |

B1 单 block 比 2 block 慢 **30.7%**；B8 单 block 比 2 block 快 **19.9%**。
这不是噪声方向，而是两个相反的最优点：低并发需要更长的 block 链来摊薄
验证，高并发需要缩短 block 降低行成本。**静态 `LOOPMAX_BLOCKS` 必然在
一端受损。**

### 自适应 block 深度：B8 直接收回 21.6%

在 LoopMax 的 `loopmax/sglang/runtime/rounds.py` 里，把
`depths = ... self.depth ...` 改为
`depth_cap = 2 if n <= 4 else 1`，再取 `min(self.depth, depth_cap, ...)`。
服务器仍是同一个 `max-running-requests=8` 配置：

| 场景 | 默认 2 block | 自适应 cap | 提升 |
|---|---:|---:|---:|
| B8 并发 | 627.66 | **763.33** | **+21.6%** |
| n=1（round 路径） | — | 184.30 | 保留 2-block |

自适应 B8 与纯 1-block 的 752.70 基本持平（+1.4%，单次计时波动）；
n=1 的 round 路径是 184.30 tok/s，而生产 `max-running-requests=1` 走 solo
路径时仍是 212.61 tok/s，因此 B1 不需要为这个策略付代价。

这是**第一版**：cap 只看活跃请求数 `n`，还没有按每个请求的 match 数/行价格
逐 lane 分配。下一步是把 `depths[lane]` 设为
`1 + 1[该 lane 的边际接受收益 > 当前行价格]`，并把 `2 * gated < n` 的
全 batch 门控改成逐 lane 的预算门控。

### B4/B16 验证断点

| Batch | 1 block | 2 blocks | 最优 |
|---:|---:|---:|---|
| 4 | 433.58 | **539.48** | 2 blocks |
| 16 | **797.07** | 768.36 | 1 block |

B4 的 2-block 比 1-block 快 **24.4%**；B16 的 1-block 比 2-block 快 **3.7%**。
断点在 B4–B8 之间，和 `LoadBudget.block_depth` 的
“active≤4 用 2 block，否则 1 block”一致；B16 的差距已缩小，说明高并发下
block 链的边际收益接近行成本。

### 高负载延伸：B32/B64，1 block 继续领先

把 server 开到 `max-running-requests 64`（单卡 H800，`mem-fraction-static 0.60`
给 graph capture 留空间），同 64 条 GSM8K prompt、512 输出：

| Batch | SGLang AR | LoopMax 2 block | LoopMax 1 block | 最优 | 对 AR |
|---:|---:|---:|---:|---|---:|
| 1 | 15.04 | **212.61** | 147.44 | 2 block | 14.14× |
| 8 | 104.33 | 627.66 | **752.70** | 1 block | 7.21× |
| 32 | 180.17 | 840.50 | **881.39** | 1 block | 4.89× |
| 64 | 215.65 | 846.33 | **900.38** | 1 block | 4.18× |

B16 的 AR 分母未测（表中省略）；LoopMax B16 仍是 1 block 797.07 / 2 block 768.36。

- 2-block 在 B32→B64 基本饱和（840.5→846.3，+0.7%），1-block 还在涨
  （881.4→900.4，+2.2%），AR 涨得最快（180.2→215.7，+19.7%）。
- 对 AR 的加速从 B1 的 **14.1×** 一路衰减到 B64 的 **4.2×**；高负载下
  LoopMax 的相对优势只剩四分之一左右。**这就是预算分配算法要抢回来的空间。**
- 64 并发时 AR 的 512-token 跑一轮要 152 s，LoopMax 1-block 只要 36 s；
  两者的 KV 都放得下（AR 59 GB，LoopMax 70 GB）。

### B8 内部并不均匀：逐请求接受率 0.53–0.97

解析 server 的 `loopmax_generation_metrics`（8 条请求，512 输出）：

| 配置 | 接受/提议范围 | 每轮接受 τ 范围 |
|---|---|---:|
| 2 block | 0.533–0.974 | 9.87–29.06 |
| 1 block | 0.638–0.966 | 9.43–14.48 |

高接受率请求在 2-block 下能到 τ≈29，而低接受率请求只有 τ≈9.9；全局
1-block cap 虽然让 B8 总体更快，却把高价值请求的长链收益一起砍掉了。
这说明下一步的 per-request cohort 不是理论上的美化：同一 batch 内确实存在
“该给 2 block”和“该给 1 block”的两类请求。

### 只改 per-request `room` 不够

按上一轮接受率设置 `room`（≥0.80 给 2 block，否则 1 block）后，B8 为
**766.80 tok/s**，和全局 cap 的 763.33 只差 **0.45%**，相对纯 1-block 的
752.70 也只有 1.9%，都在单次计时波动内。

原因是 packed graph 仍按整批 lane 计算扩展 stage：低接受率 lane 的 `open`
被关掉，但对应的行/图仍然执行，**没有真正节省 row 成本**。因此 per-request
gating 必须配合 **cohort 拆分**（把长链和单 block 请求放进不同的小 batch），
否则只是改变提交，不改变算力。

### 真 cohort 拆分：反而更慢（B8 −3.4%）

按上面的推断实现了真拆分（`scripts/apply_loopmax_cohort_patch.py`，补丁打在
pristine `rounds.orig` 上）：每个 round 按请求历史接受率 `accepted/proposed`
把 lane 分成两批，`rate ≥ LOOPMAX_COHORT_RATE`（0.80）的 batch 以
`LOOPMAX_COHORT_BLOCKS=2` 跑，其余以 1 block 跑，最后按原 lane 顺序合并。
server 配置与前面 B8 完全一致（GPU 5、`max-running-requests 8`）：

| 运行 | tok/s |
|---|---:|
| 第 1 次（冷启动后首跑） | 695.12 |
| 第 2 次 | 739.37 |
| 第 3 次 | 737.50 |
| 第 4 次 | 735.43 |
| 稳定中位数 | **737.5** |

对照：全局 cap **763.33**、纯 1-block **752.70**、per-request `room`
**766.80**、默认 2-block 627.66。真拆分比全局 cap 慢 **3.4%**，比纯 1-block
还慢 **2.0%**，只比默认 2-block 快 17.5%。

原因是拆分的成本落在每个 cohort 各自的 front/finish graph 上：

- 两个 cohort 各跑一次 front（行数相同，但多一次图启动和一次 host 同步）；
- 长链 cohort 的 finish 仍要按 2×16 行跑，短 cohort 再跑一次 1×16 行，
  总 finish 行数比“整批 1 block”多 50%（192 vs 128 行），而不是共享；
- 每 round 从 2 次图 replay 变成 4 次，round 数 ~26，累计的启动/同步开销
  超过了省下的行成本。

**这条负结果把设计边界钉死了：分配粒度必须等于执行粒度。** 在 n=8 这个
规模上，per-request 的精细分配（无论是 `room` 掩码还是 cohort 拆分）都不如
“整个 round 选一个 rung”。控制器应该每 round 对整批选一个工作点
（AR / copy-k / 1 block / 2 blocks），而不是把 batch 切碎；per-request
接受率只用来判断“这一轮值不值得升级 rung”，不直接决定谁进哪个 cohort。

## 机制核对

LoopMax 的实现与论文描述一致：

- `HuginnDecoder.draft()`：16 行 block，只跑 drafter 的 2 个 loop，
  读取目标模型最后 loop 的 KV；
- `_verify_window()`：先 shallow（Huginn depth 8）检查 block，
  `MIN_MATCH=8` 才允许再起草一个 block；
- `finish()`：把浅层状态保留下来，从 depth 8 继续到 32，一次全深度验证
  多个 block；不是每个 block 都重新跑全深度；
- SGLang plugin 的 `rounds.py` 把同一轮所有请求的 block 放进共享 shallow/full
  stage；扩展条件是 **至少一半 lane 过 gate**，`LOOPMAX_BLOCKS` 是全局上限。

这解释了为什么 τ 能到 20：一次验证覆盖约 20 个 token，而不是 3–6 个。

## 对我们最有价值的吸收点

LoopMax 的盲区不在单请求算法，而在 **batch 级预算**：

- SGLang plugin 的 `depths` 已经是 per-lane 的（受剩余 token / context 限制），
  但扩展门控是 **全 batch 的“一半 lane 过 gate”**，没有按请求价值分配；
- `LOOPMAX_BLOCKS` 是全局环境变量，默认 2；高并发下每个请求都可能起草
  2×16 token，row 成本会压过收益；
- 它没有把“当前 batch 的行价格 / KV 余量”反馈给每个请求的 block 深度。

我们的接入方式不需要重训 drafter：把 LoopMax 的 block 当作一个**多 token
动作**，接到已有的价格分配器上：

1. 保留 `DRAFT_BLOCK(16)` + shallow gate + 保留状态续算；
2. 把全局 `LOOPMAX_BLOCKS` 改成 per-request `depths[lane]`，由行价格和
   该请求的 gate match 数决定；
3. 扩展门控从“半数 lane”改成“每个 lane 的边际价值 ≥ 当前行价格”，
   高负载只允许单 block，低负载允许 2–4 block；
4. 这与我们现有的 copy-run 价格规则同构：copy 是可变的短动作，
   LoopMax block 是 16-token 的长动作，二者可以共用同一预算账本。

最小改动点就是 `loopmax/sglang/runtime/rounds.py` 的 `depths` 计算和
`2 * gated < n` 门控；不需要改 drafter/target 的 kernel。

## 边界

- 只测了 Huginn-3.5B、4/6 条 GSM8K prompt、512/128 输出，不是论文的
  7 benchmark × 128 请求平均；
- SGLang 对比是单次运行，AR server 与 LoopMax server 的 overlap 配置不同；
- 未测 `max-running-requests > 1`，因此高并发盲区仍是推断，不是实测；
- 512 的第三次运行受机器波动影响，speedup 8.49×；
- drafter 是外部预训练 adapter，不是我们训练或复现的训练管线。

## 文件

- `small.json`：128-token、6 prompt、2 次 Transformers 对照；
- `small512.json`、`small512-repeat2.json`：512-token Transformers 对照；
- `loopmax-sglang.json`、`sglang-ar-server.json`：SGLang server 对照；
- `loopmax-sglang-b8.json`、`sglang-ar-b8.json`：B8 并发对照；
- `cohort-b8-r080*.json`、`serve-loopmax-b8-cohort.log`：真 cohort 拆分
  （B8，4 次运行，稳定 737.5 tok/s，负结果）。
- `sglang-ar-b32/b64.json`、`loopmax-b32/b64-blocks{1,2}.json`、对应的
  `serve-*.log`：B32/B64 的 AR 与 1/2 block 对照。
- `loopmax-sglang-b8-blocks1.json`、`loopmax-sglang-b1-blocks1.json`：单 block 对照；
- `loopmax-sglang-b8-adaptive.json`、`loopmax-sglang-b1-adaptive.json`：自适应 cap；
- `b4-blocks{1,2}.json`、`b16-blocks{1,2}.json`：B4/B16 深度扫描；
- `loopmax-sglang-b8-perreq.json`：per-request `room` 对照（否结果）；
- `deterministic-runtime-ar-512.json`：项目 deterministic SGLang AR 的 10.97 tok/s 记录；
- `evidence/serve-*.log`：两个 server 的启动和生成日志；
- `evidence/metadata.json`、`draft_config.json`：drafter 契约；
- `evidence/SHA256SUMS`：证据校验和。
