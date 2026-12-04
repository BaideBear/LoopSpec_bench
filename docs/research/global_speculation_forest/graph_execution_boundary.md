# SGLang图执行的接入位置与实际限制

当前统一底座是eager ModelRunner。`load_recurrent_runner`显式关闭CUDA Graph；
`SGLangRecurrentDecode`拒绝已有decode graph runner，NativePackLoop适配器也要求eager。
因此公共metadata连续执行减少CPU staging，但不等于CUDA Graph已经启用。
它使用SGLang模型模块、Triton attention、原生KV池及确定性算子，而非自动继承全部服务端优化。

核对的LoopSpec固定版本为41aa710ed7c9ce908cffa03597be5d1df19d7b56。
其`loopspec/cuda_graph.py`已实现按role与精确内部lane数捕获：
共享graph输入、persistent hidden/injected bank，以及pre/recurrent/post独立shape key。
metadata包含request、sequence length、position、token、parent request、mapping copy length、state input/output。
原生图会根据这些metadata在图内分配新KV、复制parent mapping，并生成attention metadata。
它是可以复用的实现依据，但不兼容直接将当前disable_cuda_graph改成False。

本底座目前将物理KV一次租下，再按逻辑slot和循环深度安排读写；原生图内allocator并不知道这套所有权。
未经适配同时使用会形成两套分配和映射。新路径应保留统一scheduler的租约，
将指定的物理write地址与完整路径送入graph-owned缓冲，并复用SGLang的图内attention metadata建立方式。
不把分配责任交给原单请求timeline，也不让不同请求共享hidden或prefix KV。

persistent state bank要由节点生命周期管理，不能把图静态输出view保存为节点永久hidden：
下一次replay会覆盖相同输出地址。当前eager前沿缓存和tensor bank的CPU/GPU证据不能代替这项验证。
需要在图内写回稳定节点槽位，或在replay后明确复制到拥有独立生命周期的状态。

动态前沿还需要预先声明捕获形状。只捕获已知精确宽度可以避免padding语义变化，
但图数量可能很大；若引入bucket padding，dummy行必须各有合法且不冲突的物理write slot，
并验证目标读出、实际KV路径和padding不改变任何有效请求的结果。
未知形状回退eager需记录，不能把计时中的图编译/捕获隐藏掉。

读出选择可以单独考虑图捕获，但target argmax、采样、compare gain、Top-2具有不同工作需求。
不能为不需要Top-2的LoopCache M1无条件加入完整softmax，再声称公共优化公平。
native EXTEND与cyclic indexed路径也需独立接入，不能只优化Forest后复用旧基线成绩。
PackLoop的CUDA pass timer与近似成本来源仍须记录实际图路径，不把旧成本声明为重新测得的graph成本。

现有Ouro Nsight诊断的kernel-active占比约20%，且有大量launch API开销。
它支持检查图执行的价值，但profile存在注入开销，不能推断生产路径有80%的可消除等待，
更不能由此预测几倍提速。需用同输入、同卡、同算法的eager/graph独立配对验证。

目前尚未实现新的graph执行器，也没有graph速度结果。实施顺序仍是完成当前正式64组，
取得完整读出算子的基线NCU、正阈值与steady_rows开发证据，再决定下一项可归因的优化。
任何图路径都要同时向适用的共有AR及对手开放，并保留未接入的实际范围。
