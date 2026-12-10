# 论文图（v0.1）

由 `scripts/plot_paper_figures.py` 生成（matplotlib，无集群依赖）。
数据来源：`experiments/20261210-loopmax-reproduction/`、
`experiments/20261210-adaptive-cap-envelope/`、`experiments/20261210-compaction-prototype/`。

- `fig1_depth_envelope`：512 输出，2-block 在 B1/B4 领先、B8 起 1-block
  反超；B1 为 mem 0.72 的 solo 路径，其余为 mem 0.60。
- `fig2_adaptive_cap`：mem 0.72，`n≤4→2，否则 1` 相对静态 2-block
  在 B8 +17.0%、B16 +4.5%、B32 +6.5%、B64 +4.6%。
- `fig3_saturation`：128 输出提交并发扫描，~32 lane 后吞吐饱和。
- `fig4_negative_space`：room/cohort/W8/compaction 相对匹配对照的变化。
