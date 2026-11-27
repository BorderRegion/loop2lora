# 给八个候选各一次真实前文读取，未改善四轮输出

四轮的前八个候选各用自己的原生首层注意力查询最多 16 个已知前文词。训练 40 篇 Wiki，每篇 64 处；在 16 篇 Wiki 和 8 本 PG-19 的 3,584 个给定历史位置上检查所有策略。模型每处的目标是复现八轮的完整词表分布。[协议与费用](protocol.md) · [文档指纹及原始首层读数](../../evidence/179/capture.jsonl) · [逐词候选与修正](../../evidence/179/positions.npz)

| 向前八候选提供的信息 | Wiki 教师 KL | PG-19 教师 KL |
|---|---:|---:|
| 原生四轮 | 0.38320 | 0.41568 |
| 四轮分数与排名 | 0.38294 | 0.41602 |
| 另加候选自身 Q/K/V 特征 | 0.38220 | 0.41830 |
| 读取另一篇等长前文 | 0.38518 | 0.42350 |
| 读取真实前文 | 0.38559 | 0.42630 |
| 由教师精确指定这八个词的概率并保持尾部内相对比例 | 0.20619 | 0.22460 |
| 原生五轮 | 0.22285 | 0.24345 |

真实前文方案在 Wiki 的原文 NLL 为 3.86942，PG 为 3.68479，普通四轮为 3.86917 / 3.67045。与教师首选一致的词数从 1,073 / 1,319 变成 1,056 / 1,305。同一浅轮分差 0.125 下，真实前文预测首选维持的 AUC 为 0.439 / 0.478，错配前文为 0.459 / 0.529。正则读出在训练上的目标变好，已测的首层方向与特征在测试上没有提供所需的候选区别。预计算词表方向表占 2.768 GB；计入浅轮后每词理想读取约 16.953 GB，现场算这些行约 17.176 GB。真实方案相对已测普通策略的等 KL 读取比为 0.99996 / 0.99996；即使固定八词，若能直接获得准确概率则为 1.224 / 1.225。结束这个重打分器。[系数及全词表独立核查](../../evidence/179/summary.json)

用原生序列头部 15 个位置验证查询读出，三组首文档的相对误差最多 0.00169。输出矩阵移到打分方向一端后的点积，用 FP32 直接矩阵积核查，相对两向量范数乘积的误差最多 0.000051。E022 在并列的第八名使用设备 top-k，导致旧先知逐篇 KL 最大相差 0.00424。另在 896 处直接改写全部 65,536 个 logits，重新归一化，复核本文的真实策略和先知。最大 KL 差 0.00000753，真实策略首选差 0。64 篇卡上 30.01 秒，活跃峰值 8.115 GB。CPU 拟合 10.11 秒，三个较大读出用完 100 次迭代，最大绝对梯度 0.000342。这项结果限于所列特征、窗口和读出。

Huginn 固定为 bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw 为 b08601e04326c79dfdd32d625aee71d232d685c3，Wiki train 文件 SHA256 为 e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7，PG-19 清单为 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56。短期大特征留远端，小型证据含 64 个原始特征文件的哈希与校准后的逐处预测。

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 140 /usr/bin/python -u scripts/hypothetical_token_read.py ../looped-rope-quant/assets scratch/wikitext-train-b08601e.parquet ../looped-rope-quant/pg19.json evidence/114/margins.jsonl experiments/179-hypothetical-token-read/protocol.md scratch/hypothetical-179 evidence/179/capture.jsonl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -k 3 120 /usr/bin/python -u scripts/hypothetical_token_report.py evidence/179/capture.jsonl scratch/hypothetical-179 evidence/172/summary.json evidence/022/shortlist.jsonl evidence/140/capture.jsonl scratch/sparse-scores-140 experiments/179-hypothetical-token-read/protocol.md evidence/179/positions.npz evidence/179/fit.npz > evidence/179/summary.json
~~~
