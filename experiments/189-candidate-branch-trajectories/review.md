# 真实支路对候选的四轮投影能提出备选，采用的顺序不够准确

在 E185 原有的合并四位四轮轨迹上，逐次保留四个物理层各自的注意力和 FFN 写入，一共 32 个向量。每个候选沿自己的词表行对所有写入取内积，每一维在九个代表间去均值。均值、仅末轮、任意打乱每处的四轮顺序、前三轮替换为上一词实际写入、候选错配等都独立重训。所有 132 篇的原始四轮末状态逐元素复原，测试的 3,584 个基座、教师首选与原卡完全相同。独立双精度重算各篇一个位置所有正确与前词投影，最大绝对差 $8.43\times10^{-6}$。[事前控制与费用](protocol.md) · [采集与版本](../../evidence/189/capture.json)

| 教师首选命中 | Wiki，384 处 | PG-19，512 处 |
|---|---:|---:|
| 合并四位四轮 | 293 | 348 |
| 仅末轮八项 / 四轮均值 | 293 / 293 | 348 / 348 |
| 真实顺序的线性读出 / 二次读出 | 293 / 291 | 348 / 350 |
| 时间乱序 / 前三轮换为上一词 / 候选错配的二次读出 | 293 / 293 / 291 | 348 / 345 / 339 |
| 对真实二次读出的分差在本域任选一个方向和最优阈值 | 293 | 352 |
| 对真实二次读出的提名，逐处按教师决定接受与否 | 333 | 418 |
| 永远提名合资格的浅轮第二名，给同一逐处取舍权 | 335 | 417 |

真实二次读出在 Wiki 改对 1 处、改坏 3 处，在 PG 改对 12 处、改坏 10 处。完整 3,584 处是改对 16 / 44，改坏 21 / 37。原文首选在匹配面板由 151 / 180 变为 150 / 180。控制中包括普通部署深度和位宽、合并 LoRA、原有末端读出及同信息错配，同等命中矩阵比为 0.992 / 0.992。单域最优单阈值免费读取教师后仍距 311 / 389 的目标有 18 / 37 处。逐处理想取舍达到的命中与直接提名第二名相近。结束对这 32 条投影的一、二阶读取、接受阈值及内核搜索。[逐处实时动作和最佳挑战者](../../evidence/189/positions.npz) · [每篇结果和阈值上界](../../evidence/189/summary.json)

完整读者收取 0.80 MB/词，含当前词 32 向量的写回和读取 675,840 字节、九条词表行 95,040 字节。观察只用已经执行的支路，未分配额外历史 KV。未启动实卡吞吐测试。S4000 重放含加载 32.38 秒，活跃峰值 14.449 GB；CPU 八线程解算 1.89 秒，RSS 峰值 1.470 GB。冻结 Huginn bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 清单 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56；真实文本与训练、验证分区均沿用 E185。每种读者的确定性系数可复算。[解算结果](../../evidence/189/weights.npz)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 110 /usr/bin/python -u scripts/candidate_branch_capture.py ../looped-rope-quant/assets scratch/wikitext-train-b08601e.parquet ../looped-rope-quant/pg19.json evidence/024/lora.pt evidence/185/capture.jsonl evidence/185/positions.npz scratch/folded-gate-185 experiments/189-candidate-branch-trajectories/protocol.md scratch/candidate-branches-189/fields.npz > evidence/189/capture.json
MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 timeout -k 3 90 /usr/bin/python -u scripts/candidate_branch_policy.py evidence/189/capture.json scratch/candidate-branches-189/fields.npz evidence/183/summary.json evidence/183/metrics.npz evidence/185/summary.json evidence/186/summary.json evidence/188/summary.json experiments/189-candidate-branch-trajectories/protocol.md evidence/189/positions.npz evidence/189/weights.npz > evidence/189/summary.json
~~~
