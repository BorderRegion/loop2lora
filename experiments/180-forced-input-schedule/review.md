# 提早加强输入有可重复的作用，四标量的等质量收益很小

Huginn 每次循环接收同一个 Prelude 输出。用同一份冻结模型和同一起始状态，把输入逐轮乘以四个系数。12 篇 Wiki 训练文章拟合中心差分和完整词表 Fisher，另 8 篇按真实 KL 选择步长。原生和已有普通合并 LoRA 分别拟合。在 16 篇 Wiki 与 8 本 PG-19 上，每个方案从头计算自己整段的因果注意力和全部原生非线性。五个已有基线在所有文档的 KL、原文 NLL、首选一致率复现 E025，最大绝对差 0.00000096。[协议与数学动机](protocol.md) · [校准梯度、Fisher、系数及逐篇原始记录](../../evidence/180/run.jsonl)

| 固定四轮执行方式 | Wiki 教师 KL | PG-19 教师 KL | Wiki 原文 NLL | PG-19 原文 NLL |
|---|---:|---:|---:|---:|
| 原生四轮 | 0.38320 | 0.41568 | 3.86917 | 3.67045 |
| 原生加四个时序系数 | 0.36793 | 0.40151 | 3.85353 | 3.65527 |
| 已有合并 LoRA | 0.26885 | 0.31310 | 3.62572 | 3.54957 |
| 合并后统一增强输入 | 0.26324 | 0.30789 | 3.61928 | 3.54511 |
| 合并后两个系数构成平滑时序 | 0.26067 | 0.30543 | 3.61371 | 3.54256 |
| 合并后四个独立系数 | 0.25467 | 0.30082 | 3.61158 | 3.53880 |
| 合并后同四个系数倒序 | 0.29558 | 0.34465 | 3.66967 | 3.58379 |
| 原生五轮 | 0.22285 | 0.24345 | 3.70283 | 3.51265 |

合并 LoRA 上选到的四个系数依次为 1.398、1.107、1.080、1.079。按原序时，全部 24 篇的 KL 都比未缩放和倒序好。与两个系数的平滑时序相比，Wiki 的 15/16 篇改善，PG 的 8/8 篇改善，逐篇重抽样的平均改善为 0.00600 [0.00419, 0.00781] / 0.00462 [0.00326, 0.00585]。逐处检查，Wiki 把 28 个首选改回教师、把 9 个原本相同的改走；PG 对应 30 和 29。PG 的分布变化可复现，首选净增只有一处。[逐词教师损失、标签和实际选择](../../evidence/180/positions.npz)

四轮和八轮的逻辑矩阵读取分别为 16.953 / 30.051 GB/词。若四轮能完全重现八轮并只加四次输入缩放，对这两个固定深度的理想比为 1.773 倍。实测四系数的 KL 若只对普通深度和已有 LoRA 定价，为 1.036 / 1.026 倍。让对照也使用单系数、平滑时序和不同原生深度按请求混合，降到 1.016 / 1.010 倍。要在同样费用下到 1.15 倍，KL 需到 0.20556 / 0.23717。即使给教师看答案逐词挑本次所有实测四轮方案，给它免费路由，对固定控制也至多 1.125 / 1.111 倍；给对方四轮控制同样的免费选路则为 1.043 / 1.033 倍。范围仅覆盖测过的时序，矩阵字节与真实解码延迟分开。[费用、可实现选择和菜单上界](../../evidence/180/summary.json)

事后对训练点的无正则二次模型解析求最优，共用系数、平滑时序、四个自由系数分别可降合并基线 KL 约 0.01177、0.01727、0.01975。最后增加两个时间自由度只扩大了 0.00249 的局部可达改善；这是拟合点的二次模型估计。原生底座的相应值为 0.02890、0.03550、0.03943。真实跨语料检验已经完成，停止针对这个输入方向增加步长或继续搜系数。所有测试沿用已反复分析的 E025 面板，未获得新增实付速度证据。

模型 bb6621b65e90b6a4b9b29ef88dc83866d450470c，普通 LoRA SHA256 为 0ca9d3a0022f5328c1a3b5460a5f5f730e5ec749e31cafeb8365c0702b30e4d8，WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 清单 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56。S4000 进程含加载 58.12 秒，活跃峰值 11.048 GB。逐词表 0.43 MiB。

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 180 /usr/bin/python -u scripts/forced_input_schedule.py ../looped-rope-quant/assets scratch/wikitext-train-b08601e.parquet ../looped-rope-quant/pg19.json evidence/114/margins.jsonl evidence/025/text.jsonl evidence/024/lora.pt experiments/180-forced-input-schedule/protocol.md evidence/180
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 90 /tmp/attention-reader-venv/bin/python scripts/forced_input_report.py evidence/180/run.jsonl evidence/180/positions.npz evidence/172/summary.json experiments/180-forced-input-schedule/protocol.md > evidence/180/summary.json
~~~
