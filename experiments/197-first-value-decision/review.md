# 第五轮首层的真实历史值使分布更接近八轮，PG-19 的首选命中少了六处

第五轮第一个注意力层是一个值得先测的位置。每个历史词走完第四轮后，已能用它的状态和 Prelude 算出这里的真实 V。若固定采用整份真实 V 都无法跨域过线，便结束这一位置的廉价投影开发。启动前按 E194 的 1.15 倍等质量逻辑矩阵读取目标设门槛，并给予本词两轮计算和历史值来源零额外费用。Wiki 三项通过，PG-19 的 KL 和原文 NLL 通过，首选命中差 11 处。[预案](protocol.md) · [预算与强对照](../194-predictive-depth-budget/review.md)

四个对照共同执行第五、六轮的当前词计算并使用本路径输出层的因果历史。所有严格过去的 K 都取自第四轮。表中真 V 取自同一前缀的正常四轮合并、再走两轮原四位 Core 的轨迹。每轮有四个物理层，共八处。首选命中指与原 BF16 八轮在相同前缀上选中同一词。

| 给严格过去使用的 V | Wiki KL | PG-19 KL | 八轮首选命中，Wiki /384，PG /512 | 原文 NLL，Wiki / PG |
|---|---:|---:|---:|---:|
| 八处都用第四轮旧值 | 0.15202 | 0.19056 | 326 / 391 | 3.41434 / 3.30081 |
| 只给第五轮首层真值 | 0.14765 | 0.18366 | 325 / 385 | 3.41305 / 3.29952 |
| 其余七处作为一组给真值 | 0.12845 | 0.14607 | 327 / 393 | 3.41892 / 3.28260 |
| 八处都给真值 | 0.12496 | 0.14324 | 329 / 397 | 3.41878 / 3.29022 |
| 零费用门槛 | ≤0.16264 | ≤0.18500 | ≥320 / ≥396 | ≤3.53674 / ≤3.45801 |

以全旧为起点，单给首层保住了八处都给真值所得 KL 改善的 16.15% / 14.58%。首层减全旧的 KL 差按文档配对重抽样，95% 区间分别为 [−0.00611, −0.00274] 和 [−0.00921, −0.00444]。首层与其余七处合用时，KL 改善比两组单独改善之和少 0.00087 / 0.00406。此处只做了组间干预，七处内部的贡献分配仍未知。[四格对照与配对区间](../../evidence/197/summary.json)

逐处对照解释了固定采用首层真值为何未过线。与全旧相比，Wiki 改对 2 处、改错 3 处，PG 改对 5 处、改错 11 处。对两条实测轨迹的输出逐词看教师择优，最多命中 328 / 396 处。先取命中、同为命中或同为未中时取更低 KL，可以同时得到 KL 0.14551 / 0.17999 和原文 NLL 3.40918 / 3.29510。这项离线选择恰好达到 PG 的零费用整数命中门槛。若另收 64 MB/词，已有门槛为 398，超过这两个已测输出合起来的 396。真的在线路由还会改变后续缓存。其他训练出的读出也可能给出不同的词。[逐词输出](../../evidence/197/positions.npz) · [有价门槛](../194-predictive-depth-budget/review.md)

据预案，关闭第五轮首层固定真值的投影实现和其余七处的逐层筛选。两轮当前词计算仍需额外 1.855 GB/词的逻辑矩阵读取，此实验只衡量信号的作用。它复用了多次研究的 16 篇 Wiki、8 本 PG-19 的 896 个固定文本位置，不能由此估计新文本上的生成质量或部署延迟。

模型为 Huginn-0125，修订 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`。四轮起点为 E024 合并后量化、E180 已选输入增益。WikiText-2 raw 修订 `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 清单 SHA-256 以 `df092833f5f1` 开头，完整数据、适配器及逐文 token 哈希见采集记录。MTT S4000 耗时 28.01 秒，活跃显存峰值 17.102 GB。通过注入、归一化、单独 V 投影重算首层值，24 篇上与正常首层值的相对误差均为零。全旧和全真 V 对 E195 的逐词 KL、原文 NLL、首选均完全复现。[采集清单](../../evidence/197/capture.jsonl) · [E195 的相同端点](../195-continuation-history/review.md)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 65 /usr/bin/python -u scripts/first_value_decision.py ../looped-rope-quant/assets evidence/024/lora.pt evidence/196/capture.jsonl scratch/future-step-196 evidence/195/capture.jsonl evidence/195/positions.npz experiments/197-first-value-decision/protocol.md evidence/197
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 20 /tmp/attention-reader-venv/bin/python scripts/first_value_report.py evidence/197/capture.jsonl evidence/197/positions.npz evidence/192/positions.npz evidence/194/summary.json experiments/197-first-value-decision/protocol.md > evidence/197/summary.json
~~~
