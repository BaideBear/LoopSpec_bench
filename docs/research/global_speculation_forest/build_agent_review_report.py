"""Build the review report from committed per-study aggregates, without new timings."""
import base64
import csv
import json
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import markdown
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import re

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE/"experiments"
BATCHES = (1, 2, 4, 8, 16, 32, 64)
STUDIES = (
    ("d8 historical", "20261204-huginn-middle12-b8"),
    ("d8 independent", "20261204-huginn-middle12-independent64"),
    ("d4 historical", "20261204-huginn-middle12-d4-historical64"),
    ("d4 independent", "20261204-huginn-middle12-d4-independent64"),
)


def load(study):
    with (EXPERIMENTS/study/"metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    return {(int(r["batch"]), r["method"]): r for r in rows}


def number(rows, batch, method, field="tokens_per_second"):
    return float(rows[batch, method][field])


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |",
        "| "+" | ".join("---" for _ in headers)+" |",
        *["| "+" | ".join(str(v) for v in row)+" |" for row in rows]])


def main():
    data = [(name, study, load(study)) for name, study in STUDIES]
    for _, _, rows in data:
        assert sum(int(rows[b, "forest"]["groups"]) for b in BATCHES) == 64
        assert len(rows) == 77 and all(r["exact"] == "True" for r in rows.values())
    throughput = table(["Batch", *[n for n, _, _ in data]], [
        [b, *[f"{number(rows,b,'forest'):.3f}" for _, _, rows in data]] for b in BATCHES])
    relative = table(["Batch", *[n for n, _, _ in data]], [
        [b, *[f"{100*(number(rows,b,'forest','relative_to_strongest_baseline')-1):+.2f}%"
                for _, _, rows in data]] for b in BATCHES])
    high = table(["面板", "B", "相对最强九基线", "相对共同 AR", "相对 max(AR, 九基线)"], [
        [name, b, f"{number(rows,b,'forest','relative_to_strongest_baseline'):.4f}×",
            f"{number(rows,b,'forest','speedup_vs_ar'):.4f}×",
            f"{min(number(rows,b,'forest','relative_to_strongest_baseline'),number(rows,b,'forest','speedup_vs_ar')):.4f}×"]
        for name, _, rows in data for b in (16, 32, 64)])
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for ax, (name, _, rows) in zip(axes.flat, data):
        for label, values in (
            ("Forest candidate", [number(rows,b,"forest") for b in BATCHES]),
            ("Strongest of 9 references (envelope)", [
                number(rows,b,"forest")/number(rows,b,"forest","relative_to_strongest_baseline") for b in BATCHES]),
            ("Shared SGLang AR", [number(rows,b,"ar") for b in BATCHES])):
            ax.plot(BATCHES, values, "o-", label=label)
        ax.set(title=name, xlabel="Batch size", ylabel="Output tokens / second")
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Huginn: four separate complete64 panels; Forest R8/R16/R24 in all panels")
    fig.savefig(HERE/"agent_review_huginn_throughput.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for ax, (name, _, rows) in zip(axes.flat, data):
        ax.plot(BATCHES, [number(rows,b,"forest","relative_to_strongest_baseline") for b in BATCHES],
            "o-", label="vs strongest 9 references")
        ax.plot(BATCHES, [min(number(rows,b,"forest","relative_to_strongest_baseline"),
            number(rows,b,"forest","speedup_vs_ar")) for b in BATCHES], "s--", label="vs max(AR, references)")
        ax.axhline(1, color="black", lw=1)
        ax.set(title=name, xlabel="Batch size", ylabel="Speed ratio")
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Single-pass observed ratios; no confidence intervals or cross-draft SOTA claim")
    fig.savefig(HERE/"agent_review_huginn_relative.png", dpi=150)
    plt.close(fig)
    ouro = load("20261204-frozen64-ouro14-d1-historical")
    ouro_table = table(["B", "Forest token/s", "相对同轮最强九基线"], [
        [b, f"{number(ouro,b,'forest'):.3f}", f"{number(ouro,b,'forest','relative_to_strongest_baseline'):.4f}×"]
        for b in BATCHES])
    middle = load("20261204-ouro-middle-controls")
    middle_table = table(["B", "PackLoop token/s（本轮最强参考）", "unit Forest", "wide N16/Q4", "linear split", "linear / 最强参考"], [
        [b, *[f"{number(middle,b,n):.3f}" for n in ("packloop","forest_unit","forest_wide16q4","linear_split")],
            f"{number(middle,b,'linear_split','relative_to_strongest_reference'):.4f}×"] for b in (4,8,16,32)])
    gap = load("20261205-ouro-gap-controls")
    gap_table = table(["B", "原 Forest", "gap Forest", "gap / 原 Forest", "最强所选参考", "linear split"], [
        [b, f"{number(gap,b,'forest'):.3f}", f"{number(gap,b,'forest_gap'):.3f}",
            f"{100*(number(gap,b,'forest_gap','relative_to_original_forest')-1):+.2f}%",
            f"{gap[b,'forest_gap']['selected_reference']} / "
            f"{number(gap,b,gap[b,'forest_gap']['selected_reference']):.3f}",
            f"{number(gap,b,'linear_split'):.3f}"] for b in (1,16,64)])
    depth = load("20261205-ouro-depth-breadth-controls")
    depth_table = table(["B", "原 Forest", "R12 single", "R12 Top2", "在线联动", "在线/最强参考"], [
        [b, *[f"{number(depth,b,m):.3f}" for m in ("forest","r12_single","r12_all","depth_breadth")],
            f"{number(depth,b,'depth_breadth','relative_to_selected_reference'):.4f}×"]
        for b in (1,16,64)])
    unit = load("20261205-ouro-unit-margin-controls")
    unit_table = table(["B", "unit", "unit fast", "unit+margin", "margin fast", "linear", "最强参考"], [
        [b, *[f"{number(unit,b,m):.3f}" for m in ("forest_unit","forest_unit_fast","unit_hold","unit_hold_fast","linear_split")],
            f"{unit[b,'forest_unit']['selected_reference']} / "
            f"{number(unit,b,unit[b,'forest_unit']['selected_reference']):.3f}"]
        for b in (16,64)])
    ouro26 = load("20261205-ouro26-unit-margin-controls")
    ouro26_table = table(["方法", "B16 token/s", "相对共同AR", "相对最强参考PackLoop"], [
        [m, f"{number(ouro26,16,m):.3f}", f"{number(ouro26,16,m,'speedup_vs_ar'):.4f}×",
         f"{number(ouro26,16,m,'relative_to_selected_reference'):.4f}×"]
        for m in ("ar","packloop","forest_unit","forest_unit_fast","unit_hold","unit_hold_fast","linear_split")])
    slot64 = load("20261205-ouro26-unit-margin-slot64")
    slot64_table = table(["方法", "独立共同arena B64 token/s", "相对共同AR", "相对PackLoop"], [
        [m, f"{number(slot64,64,m):.3f}", f"{number(slot64,64,m,'speedup_vs_ar'):.4f}×",
         f"{number(slot64,64,m,'relative_to_selected_reference'):.4f}×"]
        for m in ("ar","packloop","forest_unit","forest_unit_fast","unit_hold","unit_hold_fast","linear_split")])
    native = load("20261205-ouro-native-gate-controls")
    native_table = table(["B", "共同AR", "PackLoop", "unit-fast", "gate0", "gate.1", "gate.5"], [
        [b, *[f"{number(native,b,m):.3f}" for m in
              ("ar", "packloop", "forest_unit_fast", "gate0", "gate01", "gate05")]]
        for b in (1,16,64)])
    attribution_dir = EXPERIMENTS/"20261205-huginn-attribution-controls"
    with (attribution_dir/"metrics.csv").open() as stream:
        attribution = {(r["workload"], int(r["batch"]), r["method"]): r
                       for r in csv.DictReader(stream)}
    attribution_audit = json.loads((attribution_dir/"audit.json").read_text())
    assert (attribution_audit["completed_groups"], attribution_audit["timed_arms"]) == (6,54)
    assert attribution_audit["all_outputs_exact"] and attribution_audit["complete_queue_and_backup_verified"]
    attribution_table = table(["面板", "B", "共同AR", "原global/metadata", "independent/metadata", "global / local"], [
        [w,b,*[f'{float(attribution[w,b,m]["tokens_per_second"]):.3f}' for m in
               ("ar","shared_metadata_global","shared_metadata_independent")],
         f'{float(attribution[w,b,"shared_metadata_global"]["tokens_per_second"])/float(attribution[w,b,"shared_metadata_independent"]["tokens_per_second"]):.4f}×']
        for w in ("historical","independent") for b in (1,8,64)])
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    text = f"""# Global Speculation Forest：近期实验思路与结果审查报告

**更新时间：{now}（Asia/Shanghai）**

**用途：**供其他 Agent 审查机制、实现、实验公平性、证据完整性与下一步取舍。

**结论：**Huginn 当前候选在 d4/d8 × historical/independent 四个固定 64 次面板中，均观察到七档领先同轮九个投机基线；Ouro-1.4B 首轮完整面板七档均未胜出，新增中间档、相对 gap、深度/宽度联动和结构 margin 对照也未解决这一问题。全模型、全档位目标仍未完成。这里的领先是项目内已测配置的结果，不是外部 SOTA 或跨 draft 最强的证明。

**最新补充：**Ouro-2.6B独立资格检查已收回：B16的15臂全部匹配共同AR，候选仍慢于PackLoop；
B64在计时前被KV容量检查拒绝，原始信号与退出码保留，无速度点。本报告没有将计划、CPU检查或失败启动记作成功测速。
另存的实际slot0共同arena变体已完成B64的15臂，全部匹配AR，最快Forest仍未超过PackLoop，见4.7。
原生gate有限检查现也完成45臂，全部匹配AR但均未胜出，见4.8。
用户提供的规划MD与ChatGPT历史包已归档，研究优先级调整见[论文收敛方案](paper_convergence_20261205/README.md)。
后续Huginn六组54臂归因也已收回：metadata的已记录工作计数一致并有提速，
当前global分配没有通过独立净收益门槛，见4.9。

## 1. 研究目标、输入思路和测试契约

用户的核心判断是：大 batch 时，即便将 LoopFill 的 N 降到 8，额外投机工作仍可能抵消收益。研究要联合处理各请求的置信度、候选预算、循环进度与执行形状，使高 batch 超过现有强基线，B1 达到或尽量接近最强。

原始材料已归档：[Global Speculation Forest](Loop_Global_Speculation_Forest.md)、
[Depth–Breadth Forest](Loop_Depth_Breadth_Forest_Research.md)。它们是研究思路材料；以下分别记录已实现内容、观测结果和待验证假设。

- 冻结计划 SHA256：`1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc`。
- **每模型 × draft 标签 × 面板，总共 64 次 batch 推理**，分配到 B=1/2/4/8/16/32/64。historical 配额 `10/9/9/9/9/9/9`；independent 配额 `10/10/10/10/9/9/6`。
- 每组每方法计时一次；每请求输出 128 token；**warmup 是生成 4 个输出 token，排除在计时外，并非重复测速 4 次**。
- 每组共用一次同卡全深度 SGLang AR。正式比较包含九个投机基线：WaveFront、LoopSpec、LoopSpec dual、CopyLoop、LoopCache M1/M2/M3、LoopFill、PackLoop。
- token/s = 总输出 token / 总 batch 时间，采用汇总时间加权；不能平均各组速度或把 decode-only 指标混入。
- 辅助指标 γ = T × prefill 后输出 token 数 / 请求串行解码 loop steps 总和（Ouro T=4，Huginn T=32）；实际 loop rows / decoded token 包含执行后被剪掉的行。γ、逻辑 steps 和物理 GPU 行不能互相替代。
- 每个计时臂核验输入、顺序、配置、arena、规范化空闲 KV 槽位及输出见证。历史面板的确定性复制请求限制了异质预算分配的可解释性；独立面板更适合检查请求间差异。
- 失败区分 CUDA OOM、KV admission、容量预检、进程信号和缺失依赖。不填 0×、不降 batch 补点、不将开发 slot0 当作正式 64 次。
- 同一条候选曲线不能拼接不同配置、GPU、draft 或面板。图中的“最强参考包络线”明确是比较用包络线，不能冒充一个已部署方法。

## 2. 当前到底实现了什么

### 2.1 共享执行底座

入口复用 LoopSpec 兼容的 SGLang `ModelRunner` 和 `Runtime.BatchPolicy` 路径，
在 `bench/recurrent/` 中管理循环状态、候选与 KV。完整 target 决定提交 token，Forest 改变候选生成、驻留和推进顺序。
“使用 SGLang”不表示其服务调度、CUDA Graph、前缀复用等所有优化均已自动启用；每项能力需要以实际运行路径证明。

关键代码：[ForestController](../../../bench/recurrent/forest.py)、
[基准执行](../../../bench/recurrent/benchmark.py)、
[候选配置](../../../scripts/probe_forest.py)、
[固定64计划](../../../scripts/plan_forest_mixed64.py)。

本轮新集群为 A800-SXM4-80GB，Python 3.11.14、Torch 2.11 cu130、
Triton 3.6、SGLang 0.5.14；详细运行绑定以各 sealed 结果的 `runtime` 和 `sources` 为准。
实验使用 GPU6/GPU7，同一组的所有方法共用同一张卡；不同面板不是同一物理卡上的交叉随机实验。

### 2.2 跨 batch 联合剪枝

把同一个活跃 batch 中每个请求的树视为逻辑 Forest。先保障每请求精确根的推进，再在全局预算内按路径分数选择可执行候选；
祖先依赖、循环深度和 KV 可见性限制合法推进。暂停候选保留已有进度；恢复、淘汰和后续废弃工作均计入实际成本。
这里的“跨 batch 联合”主要指**同一执行 batch 的跨请求分配**，没有证明跨独立历史 batch 搬运未来信息的收益。

当前成功候选为 `load_single16_middle12_copy8_quiet_metadata`：

| 实际活跃请求数 A | 候选上限 / 后缀预算 | 其他行为 |
| --- | --- | --- |
| A≤4 | N16 / Q4 | single 分支；固定 R8/R16/R24 |
| 5≤A≤8 | N12 / Q4 | 同上 |
| A>8 | N3 / Q0 | 关闭后缀查询；保留完整 target |

这是在线按活跃数切换的统一候选，不是事后按 B 挑最优点。但收益包含负载规则、共享 coda 缓存、quiet metadata 执行和候选管理，**不能全部归因于置信度跨请求分配**。同样没有完成完整 Depth–Breadth Forest：当前 Huginn 仍固定三个读出深度，没有在线选择 R4。

### 2.3 新相对 gap 读出

`RelativeGapTop2` 取 native argmax 与 logits 上的另一个 Top2 候选，用 `sigmoid(logit1−logit2)` 形成相对分数，减少完整词表 softmax。
它不等于全词表概率，会改变路径排序，属于明确的算法变体。完整 target argmax 不变；回调只在研究臂启用并在退出时恢复。

代码：[readout_gap.py](../../../bench/recurrent/readout_gap.py)、
[开发测量入口](../../../scripts/run_ouro_gap_controls.py)。47 项本地干净快照检查通过，远端运行前 7 项针对性 CPU 检查通过；
测试覆盖真实 tiny Ouro KV、并列、极值、旧 callback、异常恢复。测试通过只说明这些行为域通过检查，速度结论见后文。

## 3. Huginn 正式固定64结果：四个面板已完成

每面板 64 组 ×（共同 AR + 九基线 + Forest）=704 个计时臂。四面板合计 256 组、2816 个臂，
输出全部逐 token 匹配各自共同 AR；最终成功面板无推理 OOM、计时中断或重复。此前开发候选的失败另有记录，不能据此称整个研究从未失败。

### 3.1 Forest 吞吐（输出 token/s）

{throughput}

![四个面板的吞吐与共同 AR](agent_review_huginn_throughput.png)

### 3.2 相对同轮最强九个投机基线

{relative}

![同时考虑 AR 后的相对表现](agent_review_huginn_relative.png)

d8 historical 的 B16 只有 +0.45%，B64 为 +2.12%；按约定每组仅执行一次，没有估计置信区间，不能宣称稳定领先。
四个面板均为已反复用于开发的冻结计划，**完整64验证不等于未见输入上的盲测**。

### 3.3 大 batch：将 AR 也纳入最强参考

{high}

例如 d4 historical B64 相对九基线为 1.7726×，但相对 AR 约 1.729×；
d4 independent B64 相对九基线为 1.6498×，相对 AR 仅 1.4644×。
当投机基线比 AR 更慢时，应以包含 AR 的比较评估实际价值。

### 3.4 draft、代码与运行配置边界

d4/d8 是对手的草稿标签；**Forest 四个面板自身均为 R8/R16/R24**。因此 d4 的大优势不是把相同 Forest 相对跨 draft 最强提高了同样幅度。
同一面板内所有方法同卡、同输入，但不同面板分配到不同物理卡，不能直接用跨卡基线结果拼出最终最强结论。

| 面板 | 运行源码 | 物理卡 | 候选计划 SHA256 |
| --- | --- | --- | --- |
| d8 historical | `188c396` | GPU7 | `ab4d6796d281dbfe0206aa89be3ada56b1e5aed6ba84cd0b47f277cf45664ef4` |
| d8 independent | `42cadee0c60ddec7fa4d6b5ec756328befd36f70` | GPU6 | 同上 |
| d4 historical | `42cadee0c60ddec7fa4d6b5ec756328befd36f70` | GPU7 | 同上 |
| d4 independent | `a8bccbfc651db71c1f412b8dcad566a2867a8e79` | GPU7 | `ef2a3bdf6643aeb6a33714c059726506764672623796cde9a1d874c38020dd27` |

Huginn 成功候选计算代码已在各面板审计中核对；运行器支持不同配额和内存边界，所以计划摘要并非全部相同。
independent B64 所有方法共同使用 memory fraction 0.94；此前 0.92 的 KV 容量拒绝属于旧配置开发记录。

PackLoop 按用户要求没有做新校准，使用原成本/width 工件。跨 GPU 转移成本、
部分 B32 绑定 B64 成本形状包络及估计条目均在每面板 `audit.json` 披露。
这会影响 PackLoop 调度决策，仍是**近似成本输入**，不应称为对论文最优调度的完全公平证明。

## 4. Ouro：完整负结果和新增机制对照

### 4.1 Ouro-1.4B / d1 / historical：完整64，七档未胜出

{ouro_table}

这否定了“把 Huginn 当前配置直接迁移到 Ouro 就能全档领先”的预期。Huginn 的共享 coda 优势不能直接套用到 Ouro。

### 4.2 中间档：同输入的窄链、宽树与线性执行

来源：[Ouro middle controls](experiments/20261204-ouro-middle-controls/report.html)。
原冻结 slot0，B4/B8/B16/B32 各一组；每组共同 AR、九基线和三个候选，共 52 个臂。源码 `ace6aa7`、GPU6；全部匹配 AR，已独立复核输入、配置、arena、成本绑定、分配器与终态备份。

{middle_table}

linear split 与 unit Forest 的 core、loop rows、loop steps、decoded tokens 相同，linear 在这些槽位更快，
但四档仍低于 PackLoop。相同总工作量不等于逐 pass 完全等价，也不能仅据此把全部差距归因于 Python。
N16/Q4 宽树在 B16/B32 明显更差，继续简单加宽没有得到支持。

### 4.3 最新相对 gap：三档均未加速

来源：[Ouro gap controls](experiments/20261205-ouro-gap-controls/report.html)。
源码 `17d195500e744a6f382d9e13de1f8b2abcff4a7a`、GPU7；原 historical slot0 的 B1/B16/B64，
每档共同 AR、LoopCache M1、LoopFill、PackLoop、原 Forest、gap Forest、unit Forest、linear split，
总计 24 个计时臂，全部匹配 AR。

{gap_table}

gap 相对原 Forest 在三个槽位均退化，实际 loop rows 也增加；省掉全词表 softmax 的预期没有转化为端到端收益。
**当前不应将 gap 推广到完整64。**
B64 linear split 为 1467.975 token/s，比同轮 M1 的 1452.446 高约 1.07%，但这里只测了所选参考和一个组，不能称全基线或正式 SOTA；
B1/B16 仍未胜过同轮 PackLoop。

本次 gap 独立审计重算输出见证、规范 KV 槽位、原输入与配置、arena、源文件 SHA 和成本来源。
三个 sealed 结果齐全，但原外层 driver 退出码/终态收据未保存，早期启动配置错误日志也未完整保留。
现有事后清单和 GET 备份不会补造这些信息。这是该开发实验的证据缺口。

### 4.4 在线深度/宽度：45臂完成，未晋级

源码 `20b22108727b92df6e33d4100cf3f9eacb697539`、GPU7，原B1/B16/B64各一个slot0；
每组共同AR、九基线、原Forest、固定R12 single、固定R12 Top2、在线联动和linear，共45臂，全部匹配AR。
在线规则A≤2时R12/N16/Top2/Q4，较高负载回退原R123窄链；三组的退出码、sealed结果和GET备份均已核验。

{depth_table}

B1在线与静态Top2对照均为115 core、1869行；原Forest为116 core、1530行。
少一次成熟读出与稍高γ没有抵消22.2%的实际行增长。B16/B64在线回退与原Forest的core和行完全相同，
它们的单遍时间差不能当作新的算法节省。所有候选仍低于同轮最强参考。
初次误传短Git ref在CPU测试/GPU准入前失败；失败目录和日志保留，以完整SHA重新准备后完成，没有重复成功计时臂。

![深度与宽度开发对照](experiments/20261205-ouro-depth-breadth-controls/performance.png)

### 4.5 原生argmax + 精确旧子margin：30臂完成，仍未晋级

源码 `8aed5401a27aafb17e75f1734f3ab2753492a7e8`、GPU7，只测原B16/B64各一个slot0。
每组共同AR、九基线、unit Forest、同算法fast、unit+.125精确margin、同margin的fast和linear，共30臂，全部匹配AR。
不支付全词表softmax/Top2；只比较argmax与既有子token的精确logit差，严格低于0.125时保留旧子，
等于阈值时不hold。完整T4不变，无suffix，0/1权重是结构标记而非概率。

{unit_table}

fast与非fast的CPU逐Lane/Retention检查通过；GPU收据中的core、实际行、loop steps、
工作及反馈诊断也分别相同。结构快速路径省去了不必要的路径乘积/元组构建，不能将其观察速度差扩大为普遍纯主机收益。
margin将B16/B64从146 core降到142，实际行从8400/33600降到8336/33344；
但B64普通margin吞吐反而低于普通unit。少算与更少迭代仍不足以证明端到端加速。
B64 unit fast为最强参考的约0.9487倍，margin fast约0.9312倍，未达到SOTA；不扩大正式64。

![结构与精确margin开发对照](experiments/20261205-ouro-unit-margin-controls/performance.png)

### 4.6 Ouro-2.6B资格检查：B16负结果，B64计时前KV拒绝

源码`a40d457e3de3d23f44b09db435ac04d577a8e611`、GPU7；实际加载2.6B模型，
使用原冻结d1/historical的slot0，不能从1.4B结果改标签。本轮计划B16/B64各15臂；
**仅B16完成15个计时臂且全部匹配共同AR**，队列终态为`complete_with_failures`。

{ouro26_table}

B16各unit/fast/margin/linear候选均为136 core、8240实际行，当前margin没有降低工作量；
fast只比普通unit高约0.06%，按单遍测量不能视为稳定收益。最好的unit fast为PackLoop的0.8298倍。
PackLoop本轮为105 core、9664实际行：它增加了行数但减少推进次数，说明仅追求少算行不能覆盖执行轮次的代价。
这些总计数不能进一步证明各kernel或主机阶段的精确贡献。

B64失败阶段为模型加载、任何计时臂之前，退出码1，分类`kv_capacity_rejected`，不是CUDA OOM。
原始信号为：

```text
[rank0]: ValueError: SGLang KV pool is too small: need 160256 slots, have 133734 available
```

没有B64吞吐或0×结果，也未降batch补点。原始日志SHA256：
`ea48cd78cb789bbf8255c67e4f3b4bee56972f6d0631802273171f1bb3e7c49d`。
终态精简备份444171 bytes，PUT后GET回读SHA256：
`347e0dee79798aaf4e2b4348245aa2c3727b3ff5ee84f600274e0d5806732c0b`。

定位到开发入口仍按原B64整个cell的九组最坏长度预留arena，而本轮只计时slot0。
原arena逻辑40064槽、T4物理160256槽；同样5120行预算、按实际slot0输入和128输出重建的arena为逻辑16640槽、
物理66560槽。该容量修正作为独立共同arena变体完成，见4.7；所有方法一致处理。
当前失败仍保留，不能覆盖原失败或当作原配置的B64成功点。
B16成本来自原工件的跨卡转移；B64预定按原B16成本表做已披露的批轴估算，未进行新校准。

来源：[Ouro-2.6B报告](experiments/20261205-ouro26-unit-margin-controls/report.html)、
[独立审计](experiments/20261205-ouro26-unit-margin-controls/audit.json)、
[原始失败日志](experiments/20261205-ouro26-unit-margin-controls/b64.log)。

### 4.7 Ouro-2.6B B64独立共同arena：15臂完成，仍未胜出

源码`eddd51d79e5481a88a56d9500a74566af6e41756`，原slot0输入/顺序、B64、128输出、5120候选行和各方法参数不变；
所有方法采用16640逻辑槽/66560物理槽的共同arena。15臂全部精确匹配共同AR，独立核验输入、配置、成本、
规范KV位置、源码/计划、退出码0及终态GET备份。这是独立配置的一个开发组，不能与原B16拼成未改配置曲线。

{slot64_table}

unit/margin/linear均为136 core、32960实际行；PackLoop为105 core、38656行。
margin未减少本组工作量；unit fast为PackLoop的0.8954倍，不晋级正式64。
该结果支持进一步检查每轮执行与读出成本的平衡，不能推导某个未测门控必然提速。
原生gate阈值0/.1/.5的独立GPU检查现已完成，见4.8。
首次snapshot checkout手工传错revision，发生在CPU测试及GPU之前，部分目录保留；事后工具输出记录不冒充原远端raw log。

来源：[单独图表](experiments/20261205-ouro26-unit-margin-slot64/report.html) ·
[审计](experiments/20261205-ouro26-unit-margin-slot64/audit.json) ·
[GET备份](experiments/20261205-ouro26-unit-margin-slot64/terminal-backup.json)。

### 4.8 Ouro-1.4B原生gate：45臂完成，未通过净收益门槛

源码`34645cf4f9d428f53acd541bbdfed46b872b4c15`，原historical slot0 B1/B16/B64每档15臂；
全部匹配共同AR，无失败。独立核验配置、arena、规范KV、checkpoint权重、
eligible/deferred/readout守恒、all-pass工作一致、退出码及终态GET备份。
这是3个已知输入开发组，不是完整64或45个独立样本。

{native_table}

gate0与unit-fast保持146次core及相同计算/生成行为，但观察到额外判断路径开销；
gate.1/.5减少部分读出和token-loop工作，却将core增至201/383。三阈值均未胜出，
不扩展Ouro阈值扫描或正式64。PackLoop仍沿用原跨卡成本近似，无新校准。

来源：[完整图表](experiments/20261205-ouro-native-gate-controls/report.html) ·
[独立审计](experiments/20261205-ouro-native-gate-controls/audit.json) ·
[预声明和限制](experiments/20261205-ouro-native-gate-controls/README.md)。

### 4.9 Huginn上下文/执行/分配归因：54臂全部收回

同一R8/R16/R24、活跃数N/Q规则，交叉coda上下文separate/shared、
执行plain/metadata、分配global/independent。B1/B8/B64 × 两面板六个slot0开发组，每臂一次，
共54臂全部匹配共同AR，无OOM/容量失败或中断。独立复核输入、配置、共同arena、规范KV、工作、
退出码和终态GET备份。不是完整64或盲测，也没有重新测九个外部基线。

{attribution_table}

24对plain/metadata的core/readout、每请求work与generation计数相同，
metadata观察提速5.07%–42.52%；CPU物理桥逐调用检查另行通过，GPU计数不冒充完整lane/state轨迹。
Shared-Coda改变浅层draft上下文，不是等价kernel优化；其收益非普遍正向。
固定shared/metadata时，historical三档和independent B1的global/local计数相同，
independent B8仅+0.21%、B64为−2.02%。当前纯global path-score分配未通过独立净收益门槛，
不扩大该配置正式64。单遍、固定臂顺序及actual-slot arena限制均保留，不与旧正式均值拼接。

来源：[因子图表](experiments/20261205-huginn-attribution-controls/report.html) ·
[结果判断](experiments/20261205-huginn-attribution-controls/findings.md) ·
[独立审计](experiments/20261205-huginn-attribution-controls/audit.json)。

## 5. 其他近期尝试：保留失败与机制限制

| 方向 | 已有证据 | 当前取舍 |
| --- | --- | --- |
| 全局候选驻留、路径置信度重分配 | [confidence pruning](experiments/20261203-confidence-pruning/README.md)：真实配额转移，但无一致速度收益 | 分配有效不代表吞吐领先 |
| 生成前分叉/等待门控、suffix 门控 | [generation gates](experiments/20261203-generation-gates/README.md)、[suffix gates](experiments/20261203-suffix-gates/README.md)：减少部分无效工作 | 单分支可用；更多检索并非总有益 |
| target 反馈分桶、跨请求共享命中统计 | [CPU 对照](experiments/20261204-target-feedback-cpu/README.md)：30 配置，六类场景中共享反馈未减少 core | 未推广 GPU |
| 暂停、恢复、保护已投入链、剩余工作优先 | [shadow](experiments/20261204-shadow-chain-cache/README.md)、[protected budget](experiments/20261204-protected-narrow-budget/README.md)、[incumbent](experiments/20261204-incumbent-margin/README.md) | 有真实恢复/hold，尚无一致端到端领先 |
| 正置信度阈值、条件读出、quiet window | [positive confidence](experiments/20261204-positive-confidence/README.md)、[row cap](experiments/20261204-rowcap-selective/README.md) | 降低策略计数未必减少实际 head/coda 行 |
| Huginn shared-coda 与 metadata quiet | [shared coda](experiments/20261204-shared-coda/README.md)及四个完整64面板 | 当前最有效组合；公共执行优化与算法贡献尚未拆净 |
| 单路径/原生 argmax 特化 | [unit readout](experiments/20261204-unit-readout/README.md)、新增 middle/gap | 大 batch 有局部收益，中间档和 B1 不够 |
| 全词表融合读出 kernel | [regressions](experiments/20261204-readout-regressions/README.md)：microbench约3.30×；实际 B1/B8/B64 为 −1.50%/+0.48%/−3.32%，边界反例违反 ID/概率契约 | 未作为通用等价替换 |
| 相对 logit gap | 本报告三槽位负结果，排序是算法变化 | 停止直接扩大测量 |
| 在线R12/Top2联动、unit精确margin | 本报告新增45+30个开发臂，全部匹配AR，均未超过强参考 | 不晋级；完整收据和备份已保存 |

这些开发组来自已知冻结输入，不能累计成“额外正式64”，也不能把各方向最快点拼成最终策略。

## 6. 正确性、数值漂移与归因审查

1. **已测行为证据：**本报告成功计时臂的输出均精确匹配共同 SGLang AR；这不等于证明所有输入的算法等价。
2. **kernel 精度误差：**用户允许有依据的 token 漂移，但应保留相同算法条件下的 logits/argmax 与算子对照。不能将任何差异自动解释成精度误差。
3. **算法变更：**gap 分数、分叉门控、N/Q 策略本身改变候选顺序或计算路径，必须独立命名、计时和核验 target 提交。
4. **语义与执行归因：**目前 Huginn 最好结果包含 shared-coda、metadata quiet、宽度/检索策略。
shared-coda改变浅层draft上下文，不是等价kernel优化；metadata quiet属于执行路径。
首轮54臂因子对照已完成，但不支持纯全局置信度的独立收益；完整模型/输入范围仍需进一步检验。
5. **统计限制：**按要求单遍测速，不额外重复/校准；小优势按观察值报告，不能凭空添加误差条。
6. **SOTA 范围：**当前只相对本项目的统一实现与指定配置；LoopFill/PackLoop 复刻及近似成本仍需审查，不是论文原报告加速比已复现的证明。

## 7. 论文方向收敛后的实验顺序

**暂停Ouro新机制搜索。**原生gate检查已收尾，负结果保留。任意深度/宽度联动与shadow扩展暂缓。

**Huginn首轮归因后，先验证新的工作机会，再做Raven-Llama资格检查。**
当前global分配未过门槛，不再直接扩大；新的依赖/进度/成本机制需要独立工作证据，
逐请求版本保留为强控制。Raven作者config/README部分字段已核实，
集群元数据读取超时，尚无权重身份/适配或速度结果。

**晋级条件。**跨请求机制要超过强per-request和MFH式yield/cost admission，
再扩大正式64及真实共享在线服务。当前未证明Raven兼容性、在线goodput或全局机制独立收益。
不追加独立成本校准，每臂一次的协议不变。详细机制、强对手审计、历史来源和Go/No-Go见
[论文收敛方案](paper_convergence_20261205/paper_plan.md)。

## 8. 提交给审查 Agent 的问题

请按“已证实 / 有反例 / 证据不足”给出结论，并引用文件、函数、收据和必要的反例。

1. Forest 是否始终保证每请求根推进、祖先闭包、合法循环深度、KV 所属和精确 target 提交？暂停/恢复是否存在陈旧状态？
2. 真正跨请求的置信预算分配是否带来独立收益？historical 同质复制请求是否让所谓联合分配退化为等配额？
3. N/Q 变化和跳读出是否减少实际 GPU 工作，还是只减少主机策略计数？实际行是否包含后来废弃工作？
4. metadata公共优化与shared-coda上下文变体是否已正确区分？本轮54臂归因是否足以限制global收益主张，仍缺哪些控制？
5. d4/d8 标签和 Forest 固定 R8/R16/R24 是否造成误读？包含 AR 的参考与跨 draft 最强应该如何公示？
6. PackLoop 跨卡成本转移、B32 成本包络和估计项是否影响结论？无需重新校准的前提下，哪些比较应降级为有限证据？
7. gap 负结果是否已足以停止该方向？相对分数改变累计路径尺度、native Top2 和额外读出成本分别可能造成什么影响？
8. linear split 工作量相同但速度不同，能否定位真正差异？不能仅用总计数断言纯主机优化。
9. 当前64计划已被多轮用于开发，是否需要在目标达成后做额外的未见输入泛化确认？这应独立于用户约定的主验收。
10. 对下一深度—宽度方案，最小能证伪的机制测试和晋级门槛是什么？
11. Ouro-2.6B B64的arena预留范围是否确实过宽？实际slot0的共同arena是否完整保留输入、输出、候选行预算、KV生命周期和各方法公平性？

## 9. 证据与复核入口

每个完整面板目录包含 `metrics.csv`、`audit.json`、逐组结果、sealed 原始结果/绑定、
源码与计划摘要、终态/备份收据、`summarize.py` 和独立 HTML 图。

"""+ "\n".join(f"- [{name}](experiments/{study}/report.html) · [CSV](experiments/{study}/metrics.csv) · [审计](experiments/{study}/audit.json)" for name, study, _ in data)+"""
- [Ouro 首轮完整64](experiments/20261204-frozen64-ouro14-d1-historical/report.html)
- [Ouro 四个中间档](experiments/20261204-ouro-middle-controls/report.html) · [终态](experiments/20261204-ouro-middle-controls/terminal-matrix.json)
- [Ouro gap 三槽位](experiments/20261205-ouro-gap-controls/report.html) · [独立审计](experiments/20261205-ouro-gap-controls/audit.json) · [事后备份校验](experiments/20261205-ouro-gap-controls/backup.json)
- [Ouro深度/宽度45臂](experiments/20261205-ouro-depth-breadth-controls/report.html) · [审计](experiments/20261205-ouro-depth-breadth-controls/audit.json) · [终态GET备份](experiments/20261205-ouro-depth-breadth-controls/terminal-backup.json)
- [Ouro结构margin30臂](experiments/20261205-ouro-unit-margin-controls/report.html) · [审计](experiments/20261205-ouro-unit-margin-controls/audit.json) · [终态GET备份](experiments/20261205-ouro-unit-margin-controls/terminal-backup.json)
- [Ouro-2.6B：15臂与KV拒绝](experiments/20261205-ouro26-unit-margin-controls/report.html) · [审计](experiments/20261205-ouro26-unit-margin-controls/audit.json) · [终态GET备份](experiments/20261205-ouro26-unit-margin-controls/terminal-backup.json)
- [Ouro-2.6B：B64实际slot共同arena15臂](experiments/20261205-ouro26-unit-margin-slot64/report.html) · [审计](experiments/20261205-ouro26-unit-margin-slot64/audit.json)
- [原生gate的独立预声明](experiments/20261205-ouro-native-gate-controls/README.md)
- [全部实验索引](experiments/index.html) · [按时间保留的研究记录](README.md)

原始输入与已有正式基线证据位于 `docs/benchmarks/shared_a800_mixed64_20261202/`。
gap 最新精简远端包 589254 bytes，GET 回读 SHA256：
`46bf5b8b8a121ce46146afe9726184e8a73fe7d0184e8536d89490fe1db33b58`。
该包保留运行脚本、日志、候选计划、逐臂结果和事后清单，明确没有原外层退出码。

复核时从仓库根设置 `PYTHONPATH="$PWD/tests:$PWD"`，使用 Python≥3.10 和所需依赖运行各目录 `summarize.py`；
不要重新运行 GPU 计时入口来“修复”结果。本文和汇总图由
`docs/research/global_speculation_forest/build_agent_review_report.py` 从已审计 CSV 生成，没有新增计时。
"""
    path = HERE/"agent_review_report_20261205.md"
    path.write_text(text)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"])
    (HERE/"agent_review_report_20261205.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Forest 近期算法与实验审查报告</title><style>'
        'body{font:16px system-ui;line-height:1.7;max-width:1300px;margin:40px auto;padding:0 24px;color:#1f2937}'
        'h1,h2,h3{line-height:1.3}h2{margin-top:2em;border-bottom:1px solid #ddd;padding-bottom:12px}'
        'table{display:block;overflow:auto;border-collapse:collapse;max-width:100%;font-size:14px}'
        'td,th{padding:9px 12px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}'
        'th{background:#eef4fb}img{max-width:100%;height:auto}a{color:#1755b0}'
        'code{background:#f1f5f9;padding:2px 4px;overflow-wrap:anywhere}pre{overflow:auto}'
        '@media print{body{font-size:11px}h2{break-after:avoid}img,table{break-inside:avoid}}</style>'
        '<p><a href="agent_review_report_20261205.md">Markdown 原文</a> · '
        '<a href="experiments/index.html">实验索引</a></p>'+body+"</html>")
    standalone = (HERE/"agent_review_report_20261205.html").read_text()
    for src in re.findall(r'<img[^>]+src="([^"]+)"', standalone):
        encoded = base64.b64encode((HERE/src).read_bytes()).decode()
        standalone = standalone.replace(f'src="{src}"', f'src="data:image/png;base64,{encoded}"')
    (HERE/"agent_review_report_20261205_standalone.html").write_text(standalone)
    print(escape(str(path)))


if __name__ == "__main__":
    main()
