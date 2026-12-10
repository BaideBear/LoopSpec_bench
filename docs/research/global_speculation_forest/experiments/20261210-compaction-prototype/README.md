# 中段行压缩原型：机制能跑，但在可达并发下是平的

日期：2026-12-10。对象：LoopMax 1-block，Huginn-3.5B，H800 GPU 5。
补丁：`scripts/apply_loopmax_compaction_patch.py`（打在 pristine `rounds.orig` 上，
单开 `loopmax-compact-20261210` 副本，用 `PYTHONPATH` 指过去，未污染共享仓库）。

## 做了什么

1. depth=1 也计算浅层 verdict（`_verdict(0)`），拿到每 lane 的 `match`；
2. 每 lane 保留 `min(match+1, 16)` 行，整体向下取整到 `LOOPMAX_COMPACT_STEP`
   （32）得到 bucket，差额从 keep 最大的 lane 上逐行削掉；
3. 用 gather 索引把存活行的 `carried`、input ids 收进一个恰好 `bucket` 行的
   dense batch，按 bucket 懒捕获深阶段图（每 Round 最多 8 个桶）；
4. 深阶段跑完后 `verify_packed` 以每 lane 的 keep 为上限提交；
5. 其余 round（有 fused prompt slab、size<8、bucket 越界）回退到原图。

## 结果

| 配置 | tok/s |
|---|---:|
| 基线 1-block（mem 0.72） | 900.38 |
| 压缩原型（mem 0.72） | **892.65** |
| 压缩原型（mem 0.60，KV 更小） | 828–836 |

**没有收益**（−1%，在单次计时波动内）。机制本身跑通了：修掉“capture 前没
`bind()` 导致 FA3 读未初始化 page table”的崩溃后，64 请求 ×512 输出完整跑完，
没有非法访问。

## 关键发现：这里的 “B64” 不是 64 条 lane

server 启动日志：`KV Cache is allocated ... #tokens: 18911`（mem 0.72）。
每条请求约 290 prompt + 512 output ≈ 800 token，**KV 池最多容纳 ~23 条并发**。
日志里实际解码 batch 的 `size` 只有 17–24；`compact big` 采样从未出现 32/64。
所以此前所有 “B64” LoopMax 数字（900.38、846.33 等）都是
**提交并发 64、有效 lane ~23** 的结果；B32/B64 的吞吐接近是 KV 池封顶所致，
不是调度器不想 batch。

## 为什么压缩在这个点上是平的

- 有效 lane ~23 → 1-block 每轮 368 行；压缩后 bucket ~192–224，深阶段
  24 loop 的行数确实少了约 45%；
- 但压缩路径每轮多了：`match[0].tolist()` 同步、Python 削行、构造 index 并
  H2D、`set_widths()` 的 cumsum、`stage.bind()`（23×(4096/128) ≈ 736 个
  Triton program）、一次额外的图 replay；
- 23 lane 的一轮只有 ~3 ms，上述 host/bind 开销估计占到 20–30%，
  把深阶段省下的行成本吃掉了。

## 结论与下一步

- “浅层精确截断（k=0）”的 oracle 仍然成立（+30% 是 64 lane / 1024 行的账），
  但**当前 workload 到不了 64 lane**；在 ~23 lane 上，朴素实现是平的。
- 要让压缩有意义，二选一：
  1. **设备侧压缩**：match→gather index、slot 收集、cu_seqlens 全部在 GPU 上
     完成，复用 front 的 out_cache_loc，避免 host 同步和 `bind()`；
  2. **换一个能到高 lane 数的 regime**：128 输出（每请求 ~420 token，
     KV 池可容 ~45 lane）或 Ouro-1.4B，先把 lane 数拉上去再测。
- 在那之前，不建议把压缩写进论文主线；先把“有效 batch 被 KV 池封顶”这个
  事实写进所有 B32/B64 结论的脚注。

## 数据

- `results/compact-b64-mf72.json`（892.65）、`compact-b64-run1/2.json`
  （850/858，mem 0.60）、`compact-b64-diag*.json`；
- 启动日志：`#tokens: 18911`（mem 0.72）、15329（mem 0.60）；
- 复现：`loopmax-compact-20261210` + `PYTHONPATH` 指向该副本 +
  `LOOPMAX_COMPACT=1 LOOPMAX_COMPACT_STEP=32`。

## 追加：128 输出、有效 lane 34–42 的 A/B

为了把有效 lane 数拉高，把输出改成 128（每请求约 290 prompt + 128 output
≈ 420 token；KV 池 18911 token 可容 ~45 lane），同一副本、同一 server 配置
（mem 0.72、max-running-requests 64、LOOPMAX_BLOCKS=1）做 A/B：

| 配置 | run1 | run2 |
|---|---:|---:|
| COMPACT=0（同副本，含浅层 verdict） | 538.97 | 553.80 |
| COMPACT=1 | **554.04** | **554.65** |

压缩相对基线 **+0.2%**（对 run2），在单次计时波动内。日志里实际解码
batch 的 `size` 为 34–42，说明这次确实跑到了 ~40 lane；但压缩仍然是平的。

结论不变：**每轮的 host 同步 + 削行 + index H2D + set_widths + bind
开销与深阶段省下的行成本同量级**，在 23–42 lane 都抵消掉了。要把压缩
变成正收益，必须把 match→gather index、slot 收集、cu_seqlens 全部搬到
GPU 上，复用 front 的 `out_cache_loc`，去掉 host 回读和 `bind()`；否则
这条线在 SGLang/LoopMax 的 round 粒度上不划算。

## 结构性约束：KV 层把高并发 regime 锁死了

两条旁证：

1. **FP8 KV 被 LoopMax 直接拒绝**：
   `--kv-cache-dtype fp8_e5m2` 启动即报
   `ValueError: LOOPMAX needs unquantized BF16 KV and --page-size 1`。
2. **前缀共享被 radix cache 关闭挡住**：64 条 GSM8K prompt 的公共前缀
   229 token / 平均 319 token（71.6%），但 LoopMax 用
   `--disable-radix-cache` + request-owned KV；要共享前缀需要 CoW/refcount KV，
   是 KV 层改造，不是调度层能解决的。

因此当前 runtime 的有效 lane 上限是：512 输出 ~23、128 输出 ~34–45。
所有依赖“更高 lane 数”的算法（包括压缩的 +30% oracle）在这个 runtime 里
都到不了目标 regime；要么做 KV 层（FP8/CoW 前缀共享），要么把论文主张
改成不依赖高并发的形态。

## v2：GPU 侧 gather + 双 filler，仍然平

把 v1 的 Python 削行 + index H2D 换成 GPU 上的 `repeat_interleave`
gather，并用两条 ≤16 行的 filler 序列补齐 bucket（不再削 keep）：

| 配置 | 128 输出（基线 539/554） | 512 输出（1-block @0.72 ≈1004） |
|---|---:|---:|
| v2 压缩 | 540.1 / 556.7 | 977.3 / 966.3 |

128 输出 +0.5%（噪声内），512 输出反而低 2–4%。**去掉 host 往返并没有
把压缩救活**：剩余开销在 `bind()`、额外图 replay 与 FA3 对 ragged width
的 q padding；在这套 runtime 里，round 粒度的动态行压缩没有正收益空间。
