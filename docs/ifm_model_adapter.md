# IFM MoE Huginn 加载和计算适配

模型固定为 `IFM/LoopedLM-P1-moe-huginn-500b`，版本和官方源码 commit 见
[实验配置](../configs/speculation_ifm_moe.json)。`500b` 指训练 token 数；模型有
8,783,251,968 个常驻参数，每个 token 激活约 1.566B 参数，25 个专家中选择 2 个。
28 个物理层分为 8 层 prelude、12 层循环核心和 8 层 coda；核心执行 8 次。

## 加载与 A800 计算

[ifm_native.py](../bench/ifm_native.py) 调用官方 `load_native_model`，校验 artifact
manifest 中所有文件的 SHA256，严格加载 state dict，并检查总参数量与 BF16 dtype。
保留官方模型类、sigmoid top-2 router、专家、对角输入注入、位置哈希初态、RoPE 和
RMSNorm。RMSNorm 直接编译官方 CUDA 源码，未用手写近似替代。

A800 使用 PyTorch SDPA 替代官方发布环境的 FlashAttention 3；GQA 与下右对齐 causal
mask 保持相同语义。专家选用官方支持的 sequential GEMM 后端。未使用的训练算子
遇到调用会报错；适配器不会默默用空操作替代模型计算。

## 循环和分支缓存

[ifm_loopspec.py](../bench/ifm_loopspec.py) 使用未修改的 LoopSpec
`continue_pipelined` 调度器。每次执行 prelude 后，以 token 的绝对位置建立官方初态，
执行输入注入与循环核心，在指定深度经过完整 coda 读出草稿，深度 8 读出 target。

缓存分别以 prelude 物理层、核心循环编号加物理层、coda 读出深度加物理层为键，
防止不同循环或草稿深度混用 KV。分支继承父分支的完整因果前缀，通过拼接建立新 KV，
不修改父分支或兄弟分支。调度器选择命中的在途分支，丢弃错误后代。

本次 lane 逐个执行，使投机验证与同适配器无 draft AR 的算子形状一致。
这项适配用于测试接收率，尚未接入完整 SGLang 服务和 CUDA Graph，耗时不用于计算加速比。

## 复现

在已有的项目内 LoopSpec 环境上补充依赖，单独准备与 Torch CUDA 版本配套的编译器。
以下命令均在项目根目录运行，环境、源码、模型、缓存和结果都写在项目内：

```bash
source scripts/project_env.sh
.local/bin/uv pip install --python .venvs/loopspec/bin/python -r configs/environments/ifm-extra.txt
.local/bin/uv pip install --python .venvs/loopspec/bin/python --target local/ifm/cuda130 --no-deps -r configs/environments/ifm-cuda130.txt
export HF_HUB_DISABLE_XET=1
.venvs/loopspec/bin/python scripts/prepare_ifm.py
source scripts/ifm_env.sh
CUDA_VISIBLE_DEVICES=0 .venvs/loopspec/bin/python -m unittest tests.test_ifm_loopspec -v
.venvs/tools/bin/python scripts/run_ifm_acceptance.py
# 可选：补跑短前缀控制及官方默认 TF32 数值策略的对照。
CUDA_VISIBLE_DEVICES=3 .venvs/loopspec/bin/python scripts/validate_ifm_precision.py
CUDA_VISIBLE_DEVICES=3 .venvs/loopspec/bin/python scripts/validate_ifm_precision.py --allow-tf32
```

准备脚本固定模型 revision 和官方源码 commit，不自动覆盖已有的其他源码版本。
运行器先测试真实权重的 8 token pilot，再在 GPU 0–2 分别运行三组数据；默认每组
5 题、128 token，支持在协议完全相同的情况下从已有结果继续。运行器还会补跑完整提示的
FP32 控制，然后生成汇总报告。

## 校验口径

CUDA 集成测试覆盖官方 prefill 等价、绝对位置初态、四种流水线配置与自身 AR
一致、兄弟分支 KV 隔离，以及关闭 TF32 的 FP32 缓存语义控制。
真实模型实验逐题保存输入与输出 token ID、最终验证事件、命中计数、源码哈希与协议。

接收率的 target 是同适配器的全深度 AR。另行比较官方整个前缀 forward；BF16
整段重算和缓存解码具有不同 GEMM/attention 形状，可能出现 argmax 差异。
`validate_ifm_precision.py` 使用 BF16 权重上转 FP32，关闭官方 loader 默认启用的 TF32，
对三条短前缀执行独立控制；其结果只说明检查到的输入和位置，不替代 BF16 全序列验证。
`--full-prompts` 对三个数据集首题的完整提示执行同样的检查。

[接收率报告](ifm_moe_loopspec_acceptance.md) 由结果审计脚本生成，并同步写入
[A800 总报告](a800_benchmark_summary.md)。
