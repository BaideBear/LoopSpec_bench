# Raven-Llama元数据资格检查

2026-12-05后续检查通过作者仓库的blob页面读取了config和README，
见[所选字段与来源](observed-metadata.json)；不是对文件原始字节或权重的哈希验证。
仓库页面可见revision为`a5f6f126e9d9302445346844f1d7d29d111a06eb`。
作者声明apache-2.0；README说明模型属于retrofitted recurrence，代码基于Huginn。

已核实架构为RavenForCausalLM / huginn_raven，
prelude/core/coda为4/6/4，默认32次循环，hidden2048、32个query heads、8个KV heads、head_dim64。
config的torch_dtype为float32；这不证明实际测速应该或已经使用某种dtype。

集群经已配置代理对公开API/config的两个小文件请求均超时，
[原始网络诊断](cluster-network-receipt.txt)保留。没有下载权重、运行远程建模代码或启动GPU推理。
页面自动生成的SGLang调用示例不作为当前SGLang版本已经支持该模型的证据。
下一关仍是获取可固定revision的权重/config、验证身份与实现stage/KV适配。
