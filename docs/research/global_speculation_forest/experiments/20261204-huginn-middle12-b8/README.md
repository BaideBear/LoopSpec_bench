# 统一活跃负载N16/N12/N3：完整B8九组确认

已实际启动GPU7，PID3258117，根目录`/root/gs/huginn-middle12-b8-188c396`，源码188c396。单一候选`load_single16_middle12_copy8_quiet_metadata`：活跃数≤4为N16/Q4、5..8为N12/Q4、>8为N3/Q0，单分支R8/R16/R24；同一个ForestController随真实活跃数切换，不按样本ID或答案切换。

使用原冻结历史B8九组、原请求顺序与token，九个baseline+候选+共享全深度SGLang AR，每组每臂一次，共99计时臂。输出128、warmup4排除、同卡同arena、统一空闲槽位；沿用原PackLoop成本并标记跨卡UUID近似，不做新校准或HF AR。当前仅有启动证据，不能宣称本档已完成或SOTA。

24项本地干净快照和新端CPU检查通过：低负载的全物理Lane/提交/工作与前一N16策略保持一致，中活跃阶段与静态N12原语一致，高活跃阶段与原N3规则一致；跨8/4两门槛的真实请求流仍逐token匹配完整target，预算与后缀开关确实切换。

依据是[原B8 slot0宽度单因素](../20261204-huginn-width-factor/report.html)：静态N12达到168.398 token/s，N16为145.775、N8为151.393，同轮CopyLoop130.860。那是一组观察过输入的机制实验；本次是新的动态策略完整九组确认。两者独立保存，不拼接成成绩。

GPU6仍运行前一`load_single16_copy8_quiet_metadata`的独立B32/B64有限队列，参数和源码不变，不能将其结果算作本候选已测。旧N16候选的B4/B8共18次以及旧N3候选完整64次也继续独立保存。只在本候选自己的完整结果上判断扩展。

[执行绑定](launch.json) · [输入与旧成本预检](preflight.json) · [24项CPU检查](cpu-validation.log) · [精简启动包](launch-evidence.tar.gz) · [服务器GET回读](launch-backup.json)。启动包305776bytes，源代码和原输入均已推送main。物理GPU7一次只运行此有限真实工作；总并发最多两卡。
