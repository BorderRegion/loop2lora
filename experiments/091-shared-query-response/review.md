# 共用同一份晚轮历史时，复用第三轮摘要有效，沿查询轨迹外推未过线

冻结 Ouro-1.4B，版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16。PG-19 测试书 3754 的前缀与 E089 相同。四轮计算中的第三、四轮读取同一份不可变的 32,703 词提示 KV，最后一个材料词及其后的追加词按轮独立。每个比较固定教师查询、历史键值和 24 个原模型输出投影。下表是第四轮投影输出的平方误差之和除以相应教师能量，不含后面层的误差传播。[文本与四个问题的位置](../../evidence/089/questions.json) · [逐层原始观测](../../evidence/091/resumed.jsonl)

| 第四轮对历史的处理 | 29 个自然接续位置 | 四个问题的作答位置 |
|---|---:|---:|
| 只读 1,024 个远词 | 0.02871 | 0.06903 |
| 只读 4,096 个远词 | 0.00957 | 0.02619 |
| 精读 1,024，遗漏区域沿用第三轮统计 | 0.00217 | 0.01026 |
| 精读 1,024，遗漏区域用 2q₃−q₂ 的响应 | 0.02422 | 0.04230 |
| 精读 1,024，在三个已取的响应间插值 | 0.00197 | 0.00926 |
| 预知 q₄ 在前三轮查询平面上的投影，在该坐标准确读取遗漏区 | 0.00177 | 0.00878 |

所有选块都来自第一轮查询、八词 K 质心和强制首尾区。第三轮的摘要同时保留遗漏区的条件 V 均值，以及其相对已选不可变区的 log 分区比。第四轮用自己的实际查询计算已选区与全部活后缀。相对普通 4,096 个远词，直接沿用摘要降低局部误差 77.34% 和 60.84%。三点插值相对直接沿用只再降 9.35% 和 9.68%，首书已经低于两项都至少 15% 的投入线。实际查询变化在所测二维平面的能量比例为 10.45% 和 7.54%；即便事后给出该平面的准确远区响应，作答位置也只比直接复用改善 14.35%。停止这组查询外推和插值的调参。直接复用在一本书上达到局部预算，仍缺独立复验、闭环输出和物理时延。[预案](protocol.md) · [误差与地址并集复算](../../evidence/091/summary.json)

单个查询精读约 3.20% 的不可变历史，但对一次给定的 29 词，实际每头地址并集平均达 13.99%（自然段）或 14.60%（问题）。按四次读取权重、前三轮全读、保留第一轮目录、每个不同地址只搬一次计算，相对四次全读的有效载荷比为单词 1.194×、整块 1.166–1.167×。这一账目给第三轮额外查询计算、摘要及临时激活零成本。实验本身为诊断分配了两份相同历史，在第四轮用同一历史重算各查询统计；没有测出该方案的端到端提速。

没有活后缀时，直接沿用摘要等价于保留上轮遗漏区的加权贡献，并按上轮所选概率重标定当前选区输出，与 Re-ttention 的统计校正相同。跨轮复用缓存以及以查询预测固定前缀的注意输出与 log 分区也有先例。可单独检验的差别在于经过一个已付的晚轮读取，同时取得另一轮可用的响应；本次外推结果尚不足以支持这项增量。[Re-ttention 附录 A.3](https://openreview.net/pdf/106856da88decbaaf770621f71550ed936a5bfad.pdf) · [KV Replay](https://arxiv.org/abs/2611.19446) · [Nectar](https://arxiv.org/abs/2605.09778)

首次 FP32 长点积在第三个样本触发“给准确 q₄ 必须还原教师”的数值核查，保留前两条完整观测。重启后将值乘积分为 128 键一组，CPU 对 513 键、非整块尾部与 FP64 直接参考核对，比较方法和 1e−9 相对平方误差阈值保持一致。准确摘要的汇总相对平方误差为 1.22e−10 / 1.97e−11。首次按 43 秒首书、50 秒总量保守计费；恢复后首书累计 74.33 秒，超过 62 秒按预案不启动第二本，总记账 84.52 秒，限额 135 秒。首次中断组合的原始输出和恢复后的输出均已保留。[首次输出](../../evidence/091/interrupted.jsonl)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/shared_query_response.py assets/ouro scratch/pg19-089 evidence/089/books.json evidence/089/questions.json --check
# 第一条卡命令复现数值中断，输出路径须为空。
timeout 135s /usr/bin/python -u scripts/shared_query_response.py assets/ouro scratch/pg19-089 evidence/089/books.json evidence/089/questions.json /tmp/091-first.jsonl --single-reduction
timeout 85s /usr/bin/python -u scripts/shared_query_response.py assets/ouro scratch/pg19-089 evidence/089/books.json evidence/089/questions.json /tmp/091-resumed.jsonl --recover evidence/091/interrupted.jsonl
python3 scripts/shared_query_response_report.py evidence/091/resumed.jsonl evidence/089/questions.json evidence/046/bounds.json
```
