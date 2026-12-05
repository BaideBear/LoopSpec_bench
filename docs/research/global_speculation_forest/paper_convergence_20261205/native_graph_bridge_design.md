# 统一原生图执行底座：兼容边界与下一步

这是下一轮实现设计，不是已经完成的性能优化。当前正式64和coda-only冻结队列不变。
2026-12-05的[真实GPU加载证据](../experiments/20261205-mfh-native-load-probe/README.md)
只证明本环境能构造原生Huginn模型、共同初始化bank和LoopAhead角色CUDA Graph。
尚未证明该图执行器可以直接替换本框架的多请求executor，也没有由此得到速度成绩。

## 为什么不能直接打开开关

当前`SGLangRecurrentDecode.__init__`明确拒绝已有decode graph runner，
`_forward`通过`runner.forward(batch)`传递临时hidden/injected。
原生`RecurrentCudaGraphRunner.execute_exact`则要求提前上传角色payload、
精确图宽度、持久state bank地址以及图内KV分配/请求映射。
两者仅有role名称相似，存储所有权和调度合同不同。

| 接口 | 当前统一底座 | 已验证可加载的原生图底座 | 必须解决的边界 |
| --- | --- | --- | --- |
| hidden/injected | 逻辑slot的tensor/view，逐轮stack | STATE_INPUT/STATE_OUTPUT索引持久bank，图内gather/scatter | 输出view复用不能覆盖另一存活节点；回收需按真实Retain执行 |
| recurrent/coda KV | 自有固定arena，每循环深度、读出bank显式路由 | 图内decode slot ring和映射复制 | 一个slot只能有一个allocator所有者，不能重复分配或提前回收 |
| 物理容量 | Huginn role compact：pre/core/post每层容量不同 | 原生默认统一pool及单请求branch容量 | 高batch不能直接按默认单请求容量运行；不以换小batch掩盖容量失败 |
| 图形状 | 当前eager桥接，无图bucket | 精确(role, width)，拒绝未捕获宽度 | 宽度是内部lane数，不能解释成外部batch；fallback要显式计数 |
| coda上下文 | separate/shared是明确算法因子 | 作者q1只读committed FINAL overlay | 不得把作者overlay默认打开后静默改变原baseline |
| 特殊执行 | LoopCache cyclic；PackLoop原生EXTEND | ordinary role graph；作者专用树图 | 分别做能力适配；不能宣称所有方法自动获得全部图优化 |

原生加载探针显示的64个bucket属于内部图初始化；原生server配置仍是单外部请求。
不能把它写成“已经有B64 shared serving”。真正B64独立请求的现有证据来自当前eager兼容面板。

## 拟实现边界

保留现有`Request/Prefill/Lane/Retention`与所有算法planner。
新增独立、可显式选择的graph executor/bridge，优先复用原生角色图的模型与buffer机制，
不把MFH的树接纳、prefix overlay、候选缓存策略带进原baseline。
原生MFH资格检查继续保留作者profile，两个用途分开记录。

1. **先分离初始化与图构造。** 共同FP32设备bank必须在图捕获前绑定。
   当前backport的`_bench_state_bank`与原生的`initial_hidden_by_position`不是同一个字段；
   不能在捕获后替换后者，也不能只设置前者便认为图读到了共同bank。
2. **明确两个地址空间。** hidden state索引与KV token地址分别管理。
   state容量覆盖所有合法存活lane，不能只等于某个图的最大width。
   使用现有arena的容量证明，不能把单请求N/D推导直接推广到B64。
3. **由一个所有者管理KV。** 第一版保留统一arena的分配/释放，
   为图提供显式write地址和已验证的causal read路径。
   不同时使用作者decode slot ring。若复用其payload代码，必须替换对应allocator前导，
   不能通过重置ring游标伪造相同地址。
4. **角色图只执行已确认的行。** 精确宽度优先；未覆盖宽度使用声明过的eager fallback并计数。
   padding需要独立的无效state、KV写入和attention证明，不能先补dummy后假定不会污染。
5. **算法上下文开关仍由请求合同决定。** 原生q1 FINAL overlay与我们的多深度coda bank共享
   分别关闭/显式路由；不以导入作者profile来决定原AR、LoopSpec等基线的浅层上下文。
6. **完整graph支持不是验收前提的替代。** cyclic/EXTEND路径若仍fallback，
   报告实际覆盖比例和原因，同一个公共优化能力对所有兼容方法开放。

接口核查来源均为固定源码：
`bench/recurrent/sglang_compat.py`、
`sglang_huginn.py`、`sglang_compact_kv.py`、
`third_party/loopahead/loopahead/engine/cuda_graph.py`、
`batch_pool.py`、`request_mapping.py`与`q1_final_prefix.py`。

## 实验与归因

先做无计时的真实GPU同前缀operator/state审计：
T32、初始化bank、每role KV、Retain/rollback与跨请求slot复用保持相同；
随后做固定候选的eager/graph执行因素对照。
数值差异和KV/算法差异分别记录，不能仅凭输出一致就宣称完全等价。
有图fallback时不能把整轮标成full CUDA Graph。

通过资格检查后才建立新的冻结执行源和原64次面板；
旧成功结果和当前coda-only面板继续归档，不能将新旧底座各取最快点拼成一条曲线。
每臂每组一次计时，图/模型初始化和统一warmup4排除，不增加用户取消的成本校准。
所有适配、host staging、bank拷贝和fallback开销进入inclusive wall time。

若有净收益，论文将其列为**执行系统因素**，
与coda上下文机制、候选/循环进度策略、跨请求分配分别消融。
若没有净收益，就保留资格和负结果，不由“支持CUDA Graph”推导SOTA。
