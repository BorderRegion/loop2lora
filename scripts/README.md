# 源码入口

从对应实验的复盘可以找到实际执行的命令、输入路径和模型版本。下表列出主要结果用到的实现，按编号查找其他实验可以使用完整索引。[实验索引](../experiments/README.md) · [证据与复现](../evidence/README.md)

| 要读的代码 | 入口 | 对应实验 |
|---|---|---|
| Huginn 轨迹采集、低秩拟合和原生解码计时 | [采集](capture.py) · [拟合与比较](evaluate.py) · [解码计时](decode.py) | [E001](../experiments/001-orbit/review.md) · [E002](../experiments/002-decode/review.md) |
| Ouro 长提示的 KV 布局、预填与多请求驻留 | [稀疏缓存](resident_requests.py) · [四位打包缓存](packed_residents.py) | [E102](../experiments/102-final-prompt-state/review.md) · [E109](../experiments/109-chunked-third-build/review.md) |
| 自由生成中的提前验证、回滚与参考输出 | [同组提前启动](early_wake.py) · [多臂完整验证](verify_wake.py) · [批宽分歧复算](native_margin.py) | [E145](../experiments/145-early-wake/review.md) · [E146](../experiments/146-verified-longer/review.md) · [E147](../experiments/147-native-margin/review.md) |
| 按输入变化选列、补读低位权重 | [逐列更新](progressive_column_refresh.py) · [打包解码](packed_column_decode.py) | [E172](../experiments/172-progressive-column-refresh/review.md) · [E176](../experiments/176-separated-column-state/review.md) |
| 深轮选词的来源与赔率上界 | [注意力和前馈干预](residual_transport_eval.py) · [分支观测](branch_sensor_probe.py) · [证书核验](branch_sensor_certificate.py) | [E203](../experiments/203-residual-transport/review.md) · [E206](../experiments/206-branch-sensor/review.md) |
| ElasticLoop 的服务基线与分槽决策 | [原生请求生成与交付时间](elastic_slo_native.py) · [逐拍分槽](elastic_slot_allocation.py) | [E207](../experiments/207-elastic-core-slots/review.md) · [E229](../experiments/229-live-slot-decisions/review.md) |
| 活跃历史的容量估算与 Huginn 预填缓存 | [原速到达与时限](elastic_history_deadlines.py) · [历史换入与续写所需工作](elastic_history_debt.py) · [预填缓存所有权](elastic_huginn_cache.py) | [E232](../experiments/232-active-history-capacity/review.md) · [E233](../experiments/233-huginn-prefill-storage/review.md) |

要从一个脚本反查当时的运行说明，在仓库根目录用文件名搜索复盘。例如，下面的命令会找到使用 `verify_wake.py` 的 E146。

```bash
git grep -l -F 'verify_wake.py' -- 'experiments/*/review.md'
```
