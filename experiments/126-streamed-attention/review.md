# 单层读取明显加快，难书完整解码只快 6.2%，两种聚合均超过逐词误差线

冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，单卡 MTT S4000。实算三轮提示后，以两份 BF16 和第三份四位残差服务四轮解码，每轮保留独立生成后缀。每头读取 4,096 个选定的过去词及必备首尾。固定物理地址选择、已付的预填和后续注意力处理，只比较如何从缓存取 K/V 及求加权和。PG-19 测试书 6941 的提示长 32,704 个词，使用真实续文和与 E106 相同的词元指纹。Torch 2.11.0.post1，Triton 3.2.0，Transformers 版本见整请求首行。[预案](protocol.md) · [数据身份](../../evidence/076/books.json) · [整请求记录](../../evidence/126/warmed.jsonl)

| 聚合方式 | BF16 来源，单层 ms | 四位来源，单层 ms | 整词 ms | 相对原实现吞吐 | 最大逐词 KL |
|---|---:|---:|---:|---:|---:|
| 先收集再计算，原实现 | 0.395 | 0.493 | 128.11 | 1.000× | 0 |
| 先收集再用原生 SDPA | 0.664 | 0.748 | — | — | — |
| 分开读取 K/V，保留全长 BF16 概率 | 0.233 | 0.361 | 128.64 | 0.996× | 0.00606 |
| 一次读取 K/V，各块在线归一化 | 0.154 | 0.278 | 120.63 | 1.062× | 0.00773 |

单层为三个交替地址集、16 头、每头 4,134 行、每种来源及实现 24 次设备样本的中位数。正常及尖锐查询中，两遍读与在线的最差相对 RMS 分别为 0.000392 和 0.003073，原生 SDPA 为 0.02593。对已收集、连续的输入执行原注意力，耗时 0.244/0.245 ms。用各来源单层差乘实际访问次数，在线预计单请求 1.206×，逐请求处理注意力的三并发预计 1.378×。这些估算触发了单书评估。完整解码有目录、权重计算、形状与缓存争用等其它成本，单层计时未兑现同等的整词收益。[原始设备事件](../../evidence/126/micro.jsonl) · [输入与汇总哈希](../../evidence/126/summary.json)

首次按五步预热，在线第一遍第 16 步为 1.462 秒，重复同一形状后为约 0.119 秒。完整覆盖 24 个形状预热后，用原实现、在线、两遍、两遍、在线、原实现的顺序计时。表中整词为每臂两次各 24 步的总墙钟时间除以 48。原实现复现了 E106 对应词的首选和真实词分数。两个新实现均在 24/24 个固定位置选中相同词，平均 KL 分别为 0.001033、0.001439，真实词平均 NLL 增量为 −0.00654、+0.00396。这些 KL 都相对于同一压缩缓存的原聚合器。使用完整四轮提示的教师是另一个比较对象。[首次计时及逐词向量](../../evidence/126/request.jsonl) · [全形状预热后的明细](../../evidence/126/warmed.jsonl) · [教师质量](../106-packed-third/review.md)

单请求未达到 1.15×，两个实现亦均超过了逐词 KL ≤0.002 的门槛。结束这两个固定内核的调参，三并发真实加速及长自由生成未测。微基准进程 32.09 秒，两个单书进程合计 96.35 秒。公开工作已支持定制块稀疏读取以及量化循环 KV 的实际服务，本次结果用于确定本卡上强执行基线的代价。[FlashInfer](https://arxiv.org/abs/2501.01005) · [LoopVQ](https://arxiv.org/abs/2611.05304)

在有固定模型与书籍的远端项目根复现，输出路径需尚不存在。

~~~sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
timeout 110s /usr/bin/python -u scripts/streamed_kv_micro.py evidence/107/summary.json evidence/109/summary.json evidence/112/bounds.json evidence/126/micro.jsonl
timeout 150s /usr/bin/python -u scripts/streamed_request.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/106/packed.jsonl evidence/126/micro.jsonl evidence/126/request.jsonl
timeout 105s /usr/bin/python -u scripts/streamed_request.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/106/packed.jsonl evidence/126/micro.jsonl evidence/126/warmed.jsonl --precision-check
python3 scripts/streamed_request_report.py evidence/126/micro.jsonl evidence/126/request.jsonl evidence/126/warmed.jsonl
~~~
