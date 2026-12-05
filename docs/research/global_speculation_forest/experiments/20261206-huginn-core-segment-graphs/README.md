# 无树循环片段图：真实GPU资格与首次负结果

2026-12-06，Huginn-3.5B，A800 GPU6/7及H800 GPU0。
此开发实验与H800正式64批分别归档，原baseline结果保持冻结。
最新完整开发汇总见[HTML与配对图](report.html)及[机器可读数据](screen-summary.json)：
8个配置组中6组完整、2组保留CUDA OOM。H800正式64批现已另行完成。
当前图路线没有足够净收益，不扩大为正式64批候选；原组合原型继续保留。

## 真实资格检查

源码`0ca99aa4003d5563678eacaa59055d9404b923a5`，
首个原冻结B8组，每请求4输出token，无计时速度结论。
WaveFront候选、quiet horizon、KV arena、coda上下文和目标32循环不变。
图直接调用原SGLang recurrent模型与原Triton attention；
不使用LoopFill、树候选、作者单请求图allocator或新prefix overlay。

首个片段的行身份、长度一致；输入hidden、输出hidden和四层recurrent K/V
均逐元素一致、有限，最大绝对差为0。
完整四token诊断的输出、调度工作计数一致。
捕获7张图、重放9次，无容量回退。
这只覆盖本诊断，不证明所有slot生命周期或所有batch的普遍等价。

原始张量证据7,785,649字节已直接从A800传到n32，n33独立GET/SHA回读通过。
Git中保存3,525字节精简包，包含输入、输出、资格JSON与日志；
大张量副本保留在n32，完整与精简包SHA见收据。

## 首个128-token组：负结果

源码`51c05af`，同一个冻结B8首组。
诊断4token作为warmup，随后metadata、graph、同卡共同AR各计时一次。
未增加校准或重复测速，不当作正式64组结论。

| 路径 | inclusive token/s | 墙钟秒 | 调度loop rows |
| --- | ---: | ---: | ---: |
| WaveFront + metadata | 67.040645 | 15.274316 | 39,808 |
| WaveFront + segment graph | 41.722725 | 24.542980 | 39,808 |
| 共同SGLang AR | 29.375813 | 34.858610 | 32,512 |

两条WaveFront路径全部token匹配共同AR。
图臂计时期间新捕获9张图，重放167次，缓存容量回退41次；
新增捕获和回退成本全部在墙钟内，没有挑选稳态片段替代。
图缓存上限16，键包含精确行数与片段长度，动态形状组合导致容量压力。
当前版本没有给出各阶段独立设备耗时，因此不能把全部退化精确归因于捕获。

精简原始包为`core-graph-b8-speed1-compact.tar.gz`，
SHA256 `7e2b1a86351da950aba900401b1ad987c64b224b8ee92f58c441366a475d1417`。
资格与速度包均保存在n32独立证据目录。

## 下一次迭代

保留上述失败版本，验证one-step rolling graph：
图内推进路径、write slot与hidden状态，重复重放相同步数，
将片段长度从图缓存键移除。返回状态仍clone，避免后续重放覆盖存活节点。
显式记录图预热的额外forward/rows和容量fallback，不将它们隐入算法工作量。
它是待测的执行机制，尚无SOTA或论文创新性结论。

## Rolling版本首轮

执行源码`4604854`，缓存上限128。
B8首组metadata 65.491554 token/s、rolling graph 35.581893 token/s、
共同AR 30.697382 token/s，两种WaveFront输出均匹配AR。
graph测速新增21次捕获、1456次一步重放，无容量回退，
捕获预热额外执行42次core/760行，全部计入inclusive墙钟。
这仍是负结果，不能通过只报告重放片段来消除。

B64通过短程资格检查，但graph测速在新增图捕获的attention metadata分配处
发生**CUDA OOM**，申请30MiB失败，GPU剩31MiB，图私有池已占4.90GiB。
metadata臂已保存；graph没有完整速度值，共同AR尚未执行，
因此该组不产生完整共同AR加速比，不填0×。
这是CUDA分配失败，区别于之前coda-only容量预检拒绝和H800 SIGKILL。

原始JSON与日志见`core-graph-rolling1-compact.tar.gz`，
SHA256 `132d7e8e419279384dd8e703def223fdf474301623951f4c7c7c7401d80ef3c9`。
下一配置仅将缓存上限改为16，保持B64、冻结输入、128输出和arena；
额外在B1检查低batch收益。它们是独立开发配置，尚未得到结果。

## 缓存16项的一步图结果

仍使用`4604854`，B1/B64首个原冻结组各计时一次，每请求128输出。
两档短程资格的首片段hidden与四层K/V逐元素一致、工作一致；
两种WaveFront路径的128-token输出均匹配同组SGLang AR。

| B | metadata token/s | graph token/s | 共同AR token/s | graph / metadata |
| --- | ---: | ---: | ---: | ---: |
| 1 | 11.194393 | 11.679130 | 3.872519 | 1.043302 |
| 64 | 329.265732 | 277.365305 | 222.356567 | 0.842375 |

B1计时期间无新增捕获，无回退，重放1141次。
B64没有OOM，计时新增4次捕获；197个窗口回退，
回退执行230,223个core行，图执行40,621行。
新增捕获预热为8次core、1708行，包含在墙钟中。
这是“限制图缓存后仍不能获得高batch净收益”的负结果，
不能把B1的小幅单组差异推广为正式64批提升。

精简包`core-graph-rolling16-compact.tar.gz`：
SHA256 `2da95796cf9d667600ba5ef01461144bdcf3457d4cebcdff526cf592f22dde78`。
该版本不扩大为完整64批性能候选。
下一步若继续，应先解决动态宽度覆盖与图scratch/状态内存的所有权，
同时检验节省的主机开销是否足以覆盖staging、copy和fallback成本。
普通图接入本身不构成已证明的新颖性或加速贡献。

B1/B64 rolling16的原始首片段张量另作去重保全：
CPU重读两种路径的`.pt`并逐元素比较、记录逐张量SHA后，仅保存相同张量的一份，
完整包31,586,876字节，已从A800直接传到n32并由n33读回核验。
包SHA和各精简结果包的独立回读见`graph-final-readback.json`。
不将31MB张量副本重复写入Git，线上精简结果与存储指针均保留。

## H800接续资格

`ad57faa`在n33独立研究checkout运行成功，使用原H800环境/私有工具链，
缓存16的一步图，B1原冻结首组，128输出/请求、每臂一次。
首片段hidden/KV逐元素一致、工作一致，两种WaveFront输出均匹配共同AR。
metadata 30.293472 token/s、graph 32.459475 token/s、同组AR 11.055398 token/s；
graph计时没有新增捕获或fallback。这是单组约7.15%差异，不是正式64批结论。
首次路径预检错误发生在GPU接纳前，修复后才运行；原失败日志保留在包内。
原始完整包`h800-core-graph-b1-920679bbf493585c.tar.gz`及收据均已归档。

下一实现假设是affine KV metadata复用：quiet window内相同请求、token位置与
序列长度保持不变，各深度的物理KV地址只加固定stride。
仅在原连续lease、因果检查和coda边界证明成立时，
使用SGLang持久attention scratch，在窗口开始构建一次indices/indptr/splits，
图内推进indices与write slot。此版本尚未进行真实GPU资格与速度检查。
它不改变候选或目标循环，能否带来净收益仍待测。

实际执行过、后续rebase可能不再处于main祖先链的源提交，另有只读证据tag保全：
`evidence/core-graph-qualifier-0ca99aa`、
`evidence/core-graph-speed-51c05af`、
`evidence/core-graph-rolling-4604854`。
报告、数据和当前实现继续同步main；证据tag不覆盖任何分支。

## Affine KV版本结果与阶段纠正

源码`466196f`，固定原组，cache=128，每臂一次。
B8 metadata 67.198418 token/s、affine graph 40.573380 token/s、
共同AR 31.877636 token/s，全部输出匹配共同AR。
图计时新增21次捕获，无容量回退；仍没有inclusive净收益。

B64 metadata臂与graph臂都已保存：分别327.297337、77.974593 token/s。
图计时新增99次捕获，无容量回退；捕获预热额外198次core、28,824行，
这些开销均进入105.059863秒graph墙钟。
之后共同AR在prefill阶段申请48MiB失败，原始CUDA OOM当时显示
图私有池仍占3.21GiB。**失败阶段是AR prefill，不能写成graph臂未完成。**
由于共同AR缺失，该组不发布完整AR加速比，保留两条已有测时和失败信号；
开发图中失败配置不画0×柱。

精简包SHA与n33独立读回见`graph-affine-readback.json`。
本轮停止扩大普通片段图/一步图/affine图的参数搜索。
下一轮先依据已归档墙钟、core/coda工作与prefill/decode分布定位真实收益空间，
检查确定性算子配置对公共SGLang性能底座的影响。
任何公共执行收益都要对兼容baseline开放，不能把开关或图接入本身当作新算法贡献。
