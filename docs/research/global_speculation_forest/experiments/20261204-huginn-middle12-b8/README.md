# 统一活跃负载N16/N12/N3：完整B8九组确认

原 B8 九组已完成，原进程自然退出。根目录`/root/gs/huginn-middle12-b8-188c396`，源码188c396，物理GPU7。单一候选`load_single16_middle12_copy8_quiet_metadata`：活跃数≤4为N16/Q4、5..8为N12/Q4、>8为N3/Q0，单分支R8/R16/R24；同一个ForestController随真实活跃数切换，不按样本ID或答案切换。

使用原冻结历史B8九组、原请求顺序与token，九个baseline+候选+共享全深度SGLang AR，每组每臂一次，共99计时臂，全部逐token匹配AR，没有OOM或中断重复。Forest为149.250 token/s，同轮最强CopyLoop为133.260，领先12.00%，相对AR为4.299×。输出128、warmup4排除、同卡同arena、统一空闲槽位；沿用原PackLoop成本并标记跨卡UUID近似，不做新校准或HF AR。这只证明本候选在本面板B8的同草稿对照领先，尚未完成其64次计划，也不证明跨草稿或全模型SOTA。

[HTML与图表](report.html) · [完整收据审计](audit.json) · [逐方法CSV](metrics.csv) · [终态备份回读](b8-backup.json)。终态精简包475284bytes，SHA `ef54ad221a4267b4ada71b0f85e662944e36616384b9fbbd6ab2cfa1e8298726`，由服务器上传共享存储后GET回读一致。

剩余55次使用同一188c396源码、候选计划字节和GPU7，按B64/B32/B16/B4/B2/B1顺序排入真实工作；不重跑已完成B8。根目录`/root/gs/huginn-middle12-remaining55-188c396`，驱动PID3269974。2026-12-04 18:16北京时间实测该进程存活并在B64运行。见[剩余队列绑定](remaining-launch.json)、[已完成B8依赖](remaining-dependency-receipt.json)、[CPU复用依据](remaining-cpu-validation-reuse.json)及[启动备份回读](remaining-launch-backup.json)。该时间快照不是后续完成证明；各档只在实际终态审计后加入曲线。

24项本地干净快照和新端CPU检查通过：低负载的全物理Lane/提交/工作与前一N16策略保持一致，中活跃阶段与静态N12原语一致，高活跃阶段与原N3规则一致；跨8/4两门槛的真实请求流仍逐token匹配完整target，预算与后缀开关确实切换。

依据是[原B8 slot0宽度单因素](../20261204-huginn-width-factor/report.html)：静态N12达到168.398 token/s，N16为145.775、N8为151.393，同轮CopyLoop130.860。那是一组观察过输入的机制实验；本次是新的动态策略完整九组确认。两者独立保存，不拼接成成绩。

GPU6仍运行前一`load_single16_copy8_quiet_metadata`的独立B32/B64有限队列，参数和源码不变，不能将其结果算作本候选已测。旧N16候选的B4/B8共18次以及旧N3候选完整64次也继续独立保存。只在本候选自己的完整结果上判断扩展。

[执行绑定](launch.json) · [输入与旧成本预检](preflight.json) · [24项CPU检查](cpu-validation.log) · [精简启动包](launch-evidence.tar.gz) · [服务器GET回读](launch-backup.json)。启动包305776bytes，源代码和原输入均已推送main。物理GPU7一次只运行此有限真实工作；总并发最多两卡。


## B64完整终态

同一188c396候选、候选计划和GPU7的原B64九组已于2026-12-04 18:58北京时间全部完成，99臂逐token匹配AR，无OOM或中断重复。Forest为494.001 token/s，同轮最强WaveFront为483.736，领先2.12%，相对AR为1.742×。这只是本次单遍九组汇总，不提供重复测量方差，也不能代替全档位或跨草稿结论。

截至B64终态时，本候选验收B8/B64共18/64次、198计时臂；B32正在原队列继续执行，剩余46次，不重新测量已完成档位。见[实际B64收据](b64.json.gz)、[原始终态](b64-terminal.json)、[队列推进快照](remaining-after-b64.json)与[服务器直传GET回读](b64-backup.json)。曲线只连接本候选自己的实测点，不混入前一候选的独立B32/B64结果。


## B32完整终态

同一188c396候选、计划与GPU7的原B32九组已于2026-12-04 19:32北京时间全部完成，99臂逐token匹配AR，无OOM、中断或重复。Forest372.357 token/s，同轮最强双草稿LoopSpec355.112，领先4.86%，相对AR2.649×。本候选现验收B8/B32/B64共27/64次、297计时臂；B16正在原驱动继续，剩余37次。B32显式借用原B64活跃数成本表、跨卡成本及估计点按实际收据记录，没有新校准。

[B32压缩收据](b32.json.gz) · [原始终态](b32-terminal.json) · [推进到B16的快照](remaining-after-b32.json) · [服务器GET回读](b32-backup.json)。本段最新覆盖替代前文各轮的中间状态；未测档位不填0×。

## B16与B4完整终态

同一源码、候选计划和GPU7的B16/B4原九组均已完成，各99臂逐token匹配AR，无OOM、中断或重复。B16为203.594 token/s，比双草稿LoopSpec202.682高0.45%；该差距接近单遍计时噪声，不能称为稳定领先。B4为79.898 token/s，比同轮最强CopyLoop高13.59%。B16/B4分别见对应压缩收据、binding、原始terminal和服务器GET回读凭证。

当前验收B4/B8/B16/B32/B64共45/64次、495计时臂，五档均出现观察领先，B2/B1剩余19次继续原队列。完整64次及全模型目标仍未完成。新候选的独立面板另行冻结在[独立64次队列](../20261204-huginn-middle12-independent64/README.md)，不能将前一候选的独立高batch成绩拼接进本曲线。


## B2完整终态

同一188c396源码、候选计划和GPU7的B2原九组于2026-12-04 20:41北京时间全部结束，99臂逐token匹配AR，无OOM、中断或重复。Forest40.523 token/s，同轮最强CopyLoop35.557，领先13.97%，相对AR4.732×。现验收六档54/64次、594臂，B1原十次继续执行；这不是完整面板或全模型SOTA。

[B2压缩收据](b2.json.gz) · [原始终态](b2-terminal.json) · [原队列推进到B1](remaining-after-b2.json) · [服务器GET回读](b2-backup.json)。该档精简备份329197bytes，SHA `1e1108676a270936fe2e9fef029e624e93242b25998a6c562f203f76f93a5508`。最新覆盖替代上文的中间进度，不改变已完成各档成绩。
