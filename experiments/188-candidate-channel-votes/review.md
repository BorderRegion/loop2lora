# 拆开末端点积仍未判出哪些挑战者值得采用

沿用合并 LoRA、四位 Core、四轮时序的真实终端状态。将每个候选的 5,280 维词表行点积分成 55 个 96 维部分，消去浅轮总分和同名单公共分量后，在 7,680 个 Wiki 训练位置用一次函数及完整二次型判别八轮首选。给浅轮前八名各自的动作和尾部共同动作相同固定增益 1.7。7,302 个训练标签可达。独立 768 处以净命中选保留原首选的阈值。二次型、一次型、只看分数各得 547 个验证命中，基座为 546，等参数候选错配为 548。[预案](protocol.md) · [全部固定系数及归一化](../../evidence/188/weights.npz)

| 政策 | Wiki，384 处命中 | PG-19，512 处命中 | Wiki / PG 给教师免费逐处决定是否采用其最佳挑战者 |
|---|---:|---:|---:|
| 合并四位四轮基座 | 293 | 348 | — |
| 名次和浅轮分数 | 288 | 351 | 335 / 417 |
| 通道块的一次函数 | 293 | 348 | 335 / 421 |
| 通道块的二次函数 | 293 | 348 | 333 / 410 |
| 相同二次函数，候选错配后重训 | 294 | 347 | 332 / 412 |
| 给每处任意可达动作 | 370 | 484 | — |

相对于普通位宽深度、合并方法、E186 固定读出和当前其他对照，要保住 1.15 倍等命中逻辑读取比，两域分别需至少 311、389 个命中。二次读出在此 896 处一次也没有改选。完整 3,584 处上该政策为 1,128 / 1,396 个命中。即使给预测器事后取舍的权限，其挑战者也不优于简单的名次/分数预测。停止给此组末端通道特征调核。深轮标签用于教师模仿，文档固定且经过多轮筛查。[逐词候选和采用决定](../../evidence/188/positions.npz) · [强对照、拟合收敛和文档配对](../../evidence/188/summary.json)

九条 BF16 词表行共 95,040 字节，另计终端向量和小型系数，为完整方法合计收取 128 KiB/词。此处只核对逻辑流量。最初按整篇同时计算词表概率，写出了 26.28 MB 可重建特征，但进程 RSS 超过注册的 4 GiB，此次没有形成有效采集报告。改成 32 个位置一批并限制内存分配区后，实际 16.79 秒，峰值 3.193 GB；解算 1.32 秒，峰值 1.493 GB，零卡时。独立双精度点积与块之和最大差 $1.91\times10^{-6}$。3,584 个测试位置中，CPU 与卡上基座首选相差一处，教师首选也相差一处；测试标签统一取卡上原记录。对照价使用卡上结果。[数据身份、差异与采集指纹](../../evidence/188/capture.json)

冻结 Huginn bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 清单 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56。下列为有效的采集和解算命令。

~~~sh
MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 timeout -k 3 160 /usr/bin/python -u scripts/candidate_channel_capture.py ../looped-rope-quant/assets/huginn scratch/folded-gate-185 evidence/185/capture.jsonl evidence/185/positions.npz evidence/185/summary.json evidence/186/summary.json experiments/188-candidate-channel-votes/protocol.md scratch/channel-signals-188/fields32.npz > evidence/188/capture.json
MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 timeout -k 3 170 /usr/bin/python -u scripts/candidate_channel_policy.py evidence/188/capture.json scratch/channel-signals-188/fields32.npz evidence/183/summary.json evidence/183/metrics.npz evidence/185/summary.json evidence/186/summary.json experiments/188-candidate-channel-votes/protocol.md evidence/188/positions.npz evidence/188/weights.npz > evidence/188/summary.json
~~~
