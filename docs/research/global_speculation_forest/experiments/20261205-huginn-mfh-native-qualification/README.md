# MFH/LoopAhead原实现：Huginn有限资格检查

本目录补强论文的强相关工作对照；不替换正在运行的protected64面板，
不把原实现的单请求模式叫作共享batch移植。
源码固定为`whucs21Mzy/loopahead@d0b01f7386d3b1856845f5ab41798783db2c27cf`，
登记为`third_party/loopahead`子模块；完整212文件摘要见
`configs/mfh_upstream_source.json`，可同时验证代码归档部署。

## 先完成的CPU工作

1. 原生profile与论文override分开记录。Huginn profile为T32、q1/q2=4/12、
   N8/D6/reserve2，论文override为N12/D8/reserve4、breadth4。
   内部树启动warmup仍为32输出token；它与测试前排除的warmup4不是同一个设置。
2. 检查FINAL-yield门控、周期probe及已提交coda前缀的实际配置，
   保留原源码和其native CUDA Graph执行路径。
3. 查明初始化差异：原生可选位置bank在CPU上以embedding dtype采样，
   当前共同底座在目标设备上FP32采样、缩放后转BF16。
   CPU/GPU随机流和采样dtype均影响bank，不能称为kernel精度漂移。
4. 唯一目标适配通过构造器hook在模型图捕获前安装已有`bench.huginn_state.state_bank`
   的原配方，context=2048、seed=20261125；上游源码保持干净。
   此模式是“原生MFH算法+共同目标初始化适配”，不声称逐字节复现作者原运行环境。
5. Cython缺失时，只在本机把原pyx翻译为C++源码；将源码传到集群编译，
   不传环境、模型或本机二进制，不修改现有venv。

## 后续GPU资格检查的冻结合同

必须等当前正式64面板全部结束，并确认其GPU进程退出、政策锁已释放，才可启动。
只使用GPU7一个有限进程，复用已存在的Huginn权重；最多运行一个开发组：
原independent B1 slot0、128输出、ignore-EOS、warmup4排除，每臂计时一次。
该组已经被观察过，不称盲测；不增加独立成本校准。

调用上游`generate_loopahead`及其原runner/graph，不重写其树和FINAL逻辑。
沿用作者native profile的0.82内存比例，保留完整effective environment和paper override。
这与共同面板的0.94物理arena不同，因此保存速度仅用于外部实现资格，
不能直接作为共同底座SOTA点，也不能作为batch>1的速度。

输出只与本轮同GPU7共同SGLang AR的B1已封存收据比较，不运行HF AR。
记录输出IDs/digest、初始bank摘要、源码、模型manifest、GPU UUID、实际profile、
生成设置、包含prefill的墙钟、工作统计、内存峰值及失败阶段/原始信号。
若输出不同，保留为未分类差异；只有之后同前缀的target/logit/状态证据支持时，
才能归为允许的kernel漂移。先不自动重跑失败或不匹配的资格组。

当前新增实现：

- `bench/recurrent/mfh_native.py`：原源码身份、作者profile、共同初始化和生成设置转发。
- `scripts/run_mfh_native_qualifier.py`：输入预检、正式面板完成门槛、一次native资格执行。
- `tests/test_mfh_native_qualification.py`：使用真实上游PreExecutor类的CPU初始化合同，
  原/论文profile区别、构造器恢复和参数转发。

后续封存收据已经记录GPU尝试：模型与graph加载通过，但warmup4构造executor失败，
错误为 `computed q1 reuse requires greedy trees and existing ordinary q1 readouts`。
实际计时和输出资格没有完成，失败不是CUDA OOM。旧记录完整保留。
H800的新显式兼容变体见[后续资格协议](../20261206-huginn-mfh-native-h800/README.md)，
不把修改配置后的结果称为原作者配置。原生单请求资格仍不能代替共享batch强对照。

## 已完成准备与实际队列

2026-12-05 20:31北京时间，在独立源码目录完成原生C++扩展编译。
环境版本与作者依赖一致：Torch2.11.0、SGLang0.5.14、Transformers5.8.1。
作者7项FINAL admission测试、我们的7项native资格测试和2项原生automaton场景通过；
冻结independent B1 slot0输入预检通过，CUDA未初始化、GPU执行数为0。
只传源码并在集群编译，未安装或替换现有运行环境。

`preparation.json`、`prepare.log`、`input-only.json.gz`记录实际结果；
`cpu-preparation-backup.json`记录2,221,692字节证据包及PUT/GET一致的SHA。
其中包含原生成C++、上游源码和集群编译产物；本地与Git只保留小型收据、日志和复现代码。

`driver_native.py`已经作为CPU等待进程排在正式面板之后。
它要求主面板64组全部通过、原控制器退出、政策租约释放、GPU7无计算进程，
然后才启动一次native B1，保持作者native profile、原图执行和共同target初始化适配。
等待进程及其独立归档进程见`queue.json`。2项门控回归测试另外验证了
未完成、退出中、失败以及不足64组时均不启动GPU。

本资格组的成功/不匹配/失败均封存为一个单独外部资格组，并进入逐组归档及GitHub发布；
不会计入正式面板64组，也不会作为共享batch SOTA速度点。

作者Huginn profile启用的committed FINAL-prefix coda机制保留，
不能把该对照移除这项机制后再声称我们独占这一思想。
它和本地多读出coda共享的细节、target验证边界分别见
[coda贡献单独归因](../../paper_convergence_20261205/coda_prefix_contribution.md)。
