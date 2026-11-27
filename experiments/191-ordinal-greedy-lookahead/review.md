# 一位后续循环给出部分正确的顺序，逐词自由翻转方向让随机排序也能选中很多词

在普通四位四轮上，给每次观察单独设任意单调校准，最高与最低加分相差不超过 1.7。以候选相对浅轮首选的读数变化为方向。对浅轮排名第 $r$ 的可反超词，它能在正向校准后排第一，当且仅当它的读数严格高于前面全部 $r-1$ 项；反向则须严格低于这些项。有并列时按浅层分数与词号排序。达到最大分差的单一阈值已经能实现此上界。每个前缀可反超的候选数中位是 3 / 4 个。72 个小词表上枚举有中间档位的全部单调函数，两种符号和真实文档首处另外做了 864 次完整词表直接改分核对。[实验定义](protocol.md) · [逐处真实采用和可达性](../../evidence/191/positions.npz)

| 四轮后使用的真实观测 | 直接输出的八轮命中，Wiki / PG | 在另一域选固定阈值后 | 逐处给正向最佳阈值 | 逐处给最佳方向和阈值 |
|---|---:|---:|---:|---:|
| 第四轮为锚点，再走两步一位 | 278 / 334 | 263 / 323 | 314 / 412 | 331 / 440 |
| 同样锚点，再走四步一位 | 275 / 344 | 264 / 329 | 316 / 412 | 333 / 441 |
| 两步一位直接绝对乘法 | 96 / 146 | 264 / 320 | 300 / 381 | 332 / 437 |
| 两步普通四位的真实后续信号 | 314 / 392 | 286 / 363 | 339 / 452 | 342 / 456 |
| 四步普通四位的真实后续信号 | 347 / 461 | 297 / 394 | 350 / 463 | 352 / 465 |

起点为 264/384、320/512。两步锚定一位从另一域学阈值后，改对 8 / 12 处、改坏 9 / 9 处，实际等命中矩阵比为 0.847 / 0.841。直接输出这个探针也输给同价的普通方法。即使固定一个全域方向和阈值并在各自测试域看答案再选，也仅 266 / 332 处。逐词给方向/阈值则看似能对固定控制达到 1.224 / 1.277 倍。这些数字的教师权限不同。[实际阈值、完整强控制和先知费用](../../evidence/191/summary.json)

看到一次随机置换已接近真实上界后，对随机权限作了追加归因。若读数是独立连续随机数，目标在浅轮可反超候选里的排名为 $r\ge2$，固定正方向时它成为严格新高的概率恰为 $1/r$。若允许教师逐处任意选方向，就有 $2/r$ 的概率是新高或新低。**对第二名，后一个概率等于一。** 浅轮首选总能保留。保留每处观测的具体并列结构时，按不放回抽样的超几何概率对全部置换精确取期望。用三个小型多重集合枚举全排列，各候选名次的误差为零。[追加问题与精确随机对照](random-order.md) · [逐词实际新高与随机概率](../../evidence/191/random.npz)

两步锚定一位，在正向且阈值由教师给出时，真顺序可达 314 / 412 处，同并列置换期望 296.99 / 375.41 处。开放方向后，真顺序可达 331 / 440，同并列置换已达 330.22 / 430.90；完全免费的无并列随机顺序则为 334.05 / 436.86。让这个随机四轮基座取得同等教师权限、再与普通可部署对照取成本前沿，两步锚定一位正向与任意方向的实际信息上界，分别为 **1.054 / 1.102** 和 **0.913 / 0.977** 倍。正向存在超过随机的信号，但都不够在两域获得 1.15 倍。两步真实四位正向为 1.118 / 1.154；直接读出该六轮分布也必须纳入对照。结束给该一位观察调贪心单调阈值或方向的搜索。[同权限前沿与全部观测](../../evidence/191/random.json)

输入为冻结的 Huginn bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 清单 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56。已有快照的文档和词表 SHA 均验证。两个单线程 CPU 进程各 5.81、5.09 秒，峰值 281.63、285.11 MB，零卡时。结论是这个固定前缀面板、1.7 幅度与测过的单调读出族的上界，运行时不具有逐词教师信息。

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -k 3 90 /usr/bin/python -u scripts/ordinal_greedy_lookahead.py evidence/183/capture.jsonl evidence/183/metrics.npz evidence/183/summary.json evidence/189/summary.json scratch/quantized-direction-183 scratch/sparse-scores-140 experiments/191-ordinal-greedy-lookahead/protocol.md evidence/191/positions.npz > evidence/191/summary.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -k 3 45 /usr/bin/python -u scripts/record_order_control.py evidence/191/summary.json evidence/191/positions.npz evidence/183/capture.jsonl evidence/183/metrics.npz evidence/183/summary.json evidence/189/summary.json scratch/quantized-direction-183 scratch/sparse-scores-140 experiments/191-ordinal-greedy-lookahead/random-order.md evidence/191/random.npz > evidence/191/random.json
~~~
