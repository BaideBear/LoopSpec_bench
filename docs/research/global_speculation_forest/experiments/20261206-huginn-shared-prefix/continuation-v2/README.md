# 显式 forward scope 修正版

完整协议与结论见[上级实验记录](../README.md)。
本次修复EagerRunner重建batch丢弃字段的接线问题，原v1记录未覆盖。
运行来源、冻结输入、实际kernel调用数、逐臂时间、输出、工作量及
独立n32备份回执均在此目录的 `group-archives/` 中。

本轮真实执行通过，WaveFront / forest_full 吞吐相对原pinned控制
分别为 −0.18% / −7.82%，完整输出和计算量相同。
本轮无CUDA OOM，停止扩大当前实现；不构成正式64批或SOTA结果。
