# MFH原生模型／图加载资格检查

GPU7继续正式64批测试。此有限检查仅在允许的第二张GPU6空闲时执行，
读取已准备的原生MFH源码和已有Huginn权重，构造原论文profile的模型及CUDA Graph，
核对T32与共同位置初始化bank。检查不生成请求、不计时、不产生速度成绩，
不占用原64次采样配额，不替换排队的GPU7原生B1资格检查。

目的：提前暴露Torch/SGLang/原生图执行接口的兼容问题，避免等正式面板完成才开始排错。
源helper仍为原先准备的061b91d checkout及未修改的上游d0b01f7；
探针脚本本身及实际命令另行记录hash和提交。
第二张卡从policy锁下取得，若已有进程则拒绝启动；结束立即释放。

每次尝试只做一次setup，原始traceback、OOM／KV拒绝／进程信号全部归档；
失败不会隐式重复。是否加载通过，以实际terminal/result收据为准。

## 实际结果

2026-12-05北京时间21:46:34–21:48:56，GPU6完成模型和原生图加载，退出码0。
T32、一次共同初始化bank绑定、`loopahead.engine.cuda_graph.RecurrentCudaGraphRunner`
均通过检查；生成请求0、计时执行0。GPU6已释放，policy的temporary工作PID已清除。
这只证明模型/图构造兼容，不能替代尚在GPU7队列中的输出正确性和速度资格检查。

首次CPU控制器在任何GPU工作前触发helper checkout的输出路径保护；
失败日志、原launch/queue保留为`first-cpu-*`。修复后使用只允许该探针自身目录的writer，
增加了压缩/普通收据回读及路径逃逸拒绝测试。实际GPU setup只执行了一次；
当前probe源为c991309，helper仍为061b91d，上游212个受检文件不改。

原始归档已由服务器持久存储GET校验，并由GitHub main提交cf0df5d保存；
线上blob、archive成员hash与GPU释放证据见`online-verification.json`及`release-check.json`。
图捕获日志中的64个shape桶是初始化工作，不是64个外部推理样本。

并行主机资源影响没有量化。根据时间区间和收据mtime的保守5秒边界，
B2 slot0部分臂可能与GPU6 setup重叠；整组在正式报告标记，不删除、不重跑。
逐臂清单与估计方法见`co-run-disclosure.json`，不能将该差异归因为kernel精度。
