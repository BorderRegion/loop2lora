# 反号初态能改变个别词，四到八轮的分差误差主要留在两路共同部分

在同一因果前缀上用标准初态 $+z$、反号 $-z$、独立新初态和零初态分别运行。Prelude 共享，每路使用自己的循环状态和历史。单路 BF16 八轮作主教师，合并四位四轮为廉价起点。对照强度包括相同费用的独立双路和无需第二路的零初态。1,664 处原始单路与合批的 $+z$ 在卡上首选完全相同，两者四/八轮的实算质量差均为零。独立初态与原初态的余弦绝对值逐篇不超过 0.00548，推理阶段的额外噪声为零。[事前界与对照](protocol.md) · [状态、实际费用与版本指纹](../../evidence/190/capture.jsonl)

| 给定相同的 384 / 512 个前缀 | Wiki 教师首选命中 | PG-19 教师首选命中 | Wiki / PG 教师 KL |
|---|---:|---:|---:|
| 合并四位四轮，原初态 | 293 | 348 | 0.2681 / 0.3282 |
| 四位四轮，零初态 | 299 | 348 | 0.2648 / 0.3305 |
| 两个独立四轮初态的分数均值 | 292 | 347 | 0.2628 / 0.3250 |
| 正负四轮初态的分数均值 | 294 | 352 | 0.2612 / 0.3230 |
| 正负四轮在独立验证集选固定混合系数 | 294 | 349 | 0.2660 / 0.3262 |
| 连两路系数也准每处看教师再选，贪心可达上界 | 307 | 372 | — |

令 $L=L_++b(L_+-L_-)$，$-1\le b\le0$。768 个独立验证位置精确选出 $b=-71/1240$。测试域各自看答案再选一个全域常数，最高也只有 297 / 354。逐处完整词表的可行系数区间已保留紧约束词并处理词号平局。在两路完全共用矩阵读取、额外 KV 与计算免费时，逐处理想收益对强控制仍至多 1.078 / 1.082 倍，目标为 315 / 389 处。实际固定混合为 0.988 / 0.989 倍。第二路若真实运行会多用 380,160 字节/历史词的循环与输出段 KV，长度 128 约 48.66 MB，长度 32,768 约 12.46 GB。结束对偶混合的训练和计时。[紧约束词与平局规则](../../evidence/190/witnesses.jsonl) · [两种教师、真实文本与成本](../../evidence/190/summary.json)

同一四轮前两名的分差，在两种初态符号下分别比较四到八轮的误差。平方误差均值可精确分成两项，分别来自正负共有部分和换号部分。原始 BF16 四到八轮，换号部分占 7.29% / 7.08%；合并量化四轮到原始八轮，占 4.81% / 4.44%。因此在这个已测候选对和幅度下，对消奇响应能处理的误差有限。此比例是分差平方的分解，不能当作首选翻转比例。[逐词分差和符号分解](../../evidence/190/positions.npz)

另在同一批结果上区分教师本身受初态影响的位置。两个独立八轮教师在 358/384 和 474/512 处选同一词。浅轮相对原教师错的 91 / 164 处中，有 75 / 142 处是两位教师一致、浅轮仍错，9 / 11 处是独立教师选回浅轮，7 / 11 处是三种选择都不同。只看前缀、不知教师初态时，若每个前缀的教师词分布为 $p$，独立教师的总体一致率 $A=\mathbb E\sum p_i^2$，不知种子的最优命中率满足 $A\le\mathbb E\max_i p_i\le\sqrt A$。文件给的是两次随机运行的代入估计及按文档的重抽样区间。与教师共用初态的真实浅层方法不受这一种信息限制。[配对分歧及种子条件](../../evidence/190/stability.json)

冻结 Huginn bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 输入清单 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56。S4000 含加载 43.40 秒，显存峰值 13.979 GB，远端可重建末态共 246.11 MB。CPU 八线程完整词表回放和区间计算 48.60 秒，RSS 峰值 3.193 GB。两个测试语料此前已多次用于机制筛查。

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 110 /usr/bin/python -u scripts/antithetic_loop_capture.py ../looped-rope-quant/assets scratch/wikitext-train-b08601e.parquet ../looped-rope-quant/pg19.json evidence/024/lora.pt evidence/185/capture.jsonl evidence/183/metrics.npz scratch/folded-gate-185 experiments/190-antithetic-loop-starts/protocol.md scratch/antithetic-starts-190 evidence/190/capture.jsonl
MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 timeout -k 3 195 /usr/bin/python -u scripts/antithetic_loop_report.py ../looped-rope-quant/assets/huginn evidence/190/capture.jsonl evidence/183/metrics.npz evidence/183/summary.json evidence/189/summary.json scratch/antithetic-starts-190 experiments/190-antithetic-loop-starts/protocol.md evidence/190/witnesses.jsonl evidence/190/positions.npz > evidence/190/summary.json
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/seed_stable_choices.py evidence/190/positions.npz evidence/190/summary.json > evidence/190/stability.json
~~~
