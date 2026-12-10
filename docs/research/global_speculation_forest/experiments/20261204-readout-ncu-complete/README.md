# 完整读出算子的实际NCU证据

源码e0aef46；GPU6临时独占，总占用不超过两卡。复用typed baseline的0.43479ms事件计时和相同代码、设备、尺寸，未重新测速。

修复NCU包装器：导入报告不传采集参数。launch上限128，实际完整采到23个kernel；capture只覆盖一次算子，随机输入与预热排除。显式选择basic指标集，因此前full采集超时，baseline和后续候选须沿用相同指标集。

实际报告导入成功，解析36个归类指标，`degraded=false`。其中存在gather、FP32转换、完整softmax及通用Top-k的多轮计数/扫描。缺失的DRAM字节、stall等指标保持unknown；不能据此宣称达到roofline或推断全部端到端差距。

未生成候选，尚未声称加速。下一步通过严格open-iteration后，研究融合选行、完整分母、Top-2，最终收益必须在固定64批端到端中确认。

实际NCU二进制完整包4515672bytes，SHA256 `15d4a1a9b64660f6c591c4e167323ffc38d488449610a5883523accaee3314a3`，共享存储PUT/GET回读一致，见[backup](backup.json)。这里只保留紧凑日志与机器可读指标。
