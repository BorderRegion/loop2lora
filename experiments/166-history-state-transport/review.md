# 浅层地址能挑出有用的历史，欧氏重构的收益仍然较小

冻结 Huginn，将每个旧词原生第四轮状态与自身校准入口的差存一行 BF16。当前词用最后一层 Prelude 的 55 个头读取严格过去的这些行，按训练所得的 55 个系数组合，再运行完整末四轮和 Coda。校准用 16 篇 Wiki 训练文章，评估是独立的 8 篇 Wiki 测试文章及 8 本 PG-19，每处完整保留真实严格过去和自己的当前 K/V。[预案、公式和资源](protocol.md) · [逐词证据](../../evidence/166/transport.jsonl)

| 四轮前给当前词的入口 | Wiki 全词表 KL | PG 全词表 KL | 等 KL 稠密矩阵读取比，Wiki / PG |
|---|---:|---:|---:|
| 原始末四轮 | 0.12293 | 0.08661 | 1.000 / 1.000 |
| 只用自身校准 | 0.12813 | 0.09336 | 1.000 / 1.000 |
| 上一词八轮状态热启动 | 0.15568 | 0.10377 | 1.000 / 1.000 |
| 均匀读历史残差 | 0.11971 | 0.08505 | 1.010 / 1.007 |
| 倒排历史值并重训相同系数 | 0.12082 | 0.08798 | 1.006 / 1.000 |
| 真实浅层注意力地址 | 0.10835 | 0.07919 | 1.045 / 1.034 |
| 岭回归重建浅层坐标后转运深层残差 | 0.11266 | 0.08417 | 1.032 / 1.011 |
| 教师给出历史空间内最近的入口 | 0.09149 | 0.06888 | 1.097 / 1.081 |
| 普通末五轮 | 0.06058 | 0.04423 | — |

真实地址比倒排平均少 0.01246 / 0.00879 KL，按八篇文本配对自举的 95% 区间为 [0.00893, 0.01587] / [0.00598, 0.01201]。普通策略共用同一个深度配比，同时匹配两域的 KL、真实词 NLL 和八轮首选，真实地址的矩阵比仅 1.06313×；加入同价历史对照后为 1.03708×。历史欧氏子空间平均解释了 22.75% / 23.29% 的入口残差能量。这个最小二乘结论没有给最终词表 KL 定界。结束当前隐藏状态拟合和内核投入，把同一历史空间交给 E167 检查输出敏感性。[汇总、语料曲线、参数价格和区间](../../evidence/166/summary.json) · [目标导向对照](../167-output-sensitive-history/review.md)

5280 维 BF16 残差每个源 10,560 B，64 词窗平均逻辑源读取 332,640 B，另有写入、注意力融合及补完历史的代价。表中价格只计稠密参数。自身校准器 1,087,680 B，55 个 FP32 系数 220 B。固定真实过去的原生八轮完整复现，普通末四原始逐词结果一致。训练 FP32 Gram 计算出现一次 BLAS 浮点标志；独立重建的直接 FP64 抽列差为 9.62e-8，落盘参数的两个正规方程抽样相对差为 8.54e-5 / 4.23e-5。[原始校准参数](../../evidence/166/weights.npz) · [独立复核](../../evidence/167/summary.json)

模型 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 清单 SHA-256 `df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56`。训练、测试、代码、协议及逐词 ID 由原始行和 E163 锁定。MTT S4000，Torch 2.11.0.post1，Transformers 4.57.3，24.41 秒含加载、校准、教师与全部对照。[原始文档和种子](../../evidence/163/trajectory.jsonl)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3 145 /usr/bin/python -u scripts/history_state_transport.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/163/trajectory.jsonl experiments/166-history-state-transport/protocol.md evidence/166/weights.npz evidence/166/transport.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/history_state_report.py evidence/166/transport.jsonl evidence/166/weights.npz evidence/163/trajectory.jsonl evidence/163/outcomes.json experiments/166-history-state-transport/protocol.md scripts/history_state_transport.py > evidence/166/summary.json
~~~
