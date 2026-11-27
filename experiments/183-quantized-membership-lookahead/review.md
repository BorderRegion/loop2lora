# 普通四位推理收紧了词表分组的预算，一位后续循环没有取得足够准确的方向

E187 对相同的跨域固定增益重新选择整词表最优成员，严格语料的额外预算变为 192.56 MB/词。下文 116.61 MB 的结果使用先前自由幅度得到的组员。[候选数与固定增益下的精确最优分组](../187-shortlist-membership/review.md)

E181 的 BF16 四轮起点已读取 16.953 GB/词。同一 896 处，普通四位八轮只读 11.273 GB，到原始 BF16 八轮的 KL 为 0.03735 / 0.02746。加入普通两、三、四位的各个深度、普通合并再量化，旧 BF16 事后理想两组的等 KL 矩阵比由 1.435 / 1.420 降到 0.592 / 0.566；旧固定幅度是 0.546 / 0.525。原先 1.791 / 2.343 GB 的额外预算只适用于原报告的 BF16 控制。[前置估算与控制](protocol.md) · [实际每种位宽、深度和文本上的逐词结果](../../evidence/183/metrics.npz)

| 当前模型与观测 | Wiki 教师 KL | PG-19 教师 KL |
|---|---:|---:|
| 普通四位四轮 | 0.40043 | 0.44173 |
| 合并 LoRA 再量化四轮，E180 时序 | 0.2680 | 0.3282 |
| 普通三位八轮 | 0.13307 | 0.11648 |
| 普通四位六轮 | 0.14913 | 0.15837 |
| 普通四位八轮 | 0.03735 | 0.02746 |
| 从四位四轮用理想组员和理想增益 | 0.10529 | 0.12528 |
| 同样理想成员，固定另一语料的幅度 | 0.16127 | 0.17467 |
| 四位四轮后两步一位绝对乘，直接读出 | 2.1228 | 2.0123 |
| 同样两步，以四轮实际矩阵输入和输出为锚点 | 0.30737 | 0.35315 |
| 锚定两步方向，给每处理想二分阈值和增益 | 0.23762 | 0.27800 |
| 锚定两步，按终点自行选组并用跨域倍率 | 0.33229 | 0.37801 |
| 锚定两步，用跨域连续倍率而不分组 | 0.30478 | 0.35089 |

四位起点下理想成员和固定幅度的等 KL 逻辑读取比是 1.205 / 1.168 倍。要求保住 1.15 倍时，额外预算只有 **0.362 / 0.117 GB/词**。若每处连增益都让教师任选，预算为 1.069 / 0.718 GB。普通四位六轮相对四轮的真实方向即使给理想二分阈值和增益，KL 也是 0.16048 / 0.18068；直接输出同一个六轮分布更好。该面板共有 384 / 512 个真实前缀。[全部校准倍率、强对照和费用](../../evidence/183/summary.json)

在 16 个物理矩阵上，以第四轮真实结果为基点计算 $W_4x_4+S(x-x_4)$，每个 128 元素组只保留符号和 FP16 平均绝对值。按已存 BF16 解码值，首末组均独立复算，零位移在 16 个矩阵逐元素还原。锚定四个后续循环，直接 KL 为 0.29281 / 0.33416；同一方向的最佳二分为 0.23109 / 0.27105。两个新增循环每词要读约 0.67 GB，其中每一位循环的矩阵 334.249 MB。另需独立驻留 222.735 MB 符号和尺度，锚点临时输入输出 768,000 字节/词，每一额外循环增加 84,480 字节/历史词的 BF16 KV。理想合批的首、末 Coda 在两域首篇与独立读出逐项一致，额外 Coda KV 为 42,240 字节/历史词。真实双步方向连逐处理想二分按最有利共享读出计也只有 0.972 / 0.963 倍，停止二分与一位内核。[逐组实际码和尺度、种子与校验](../../evidence/183/capture.jsonl) · [所有分数校正的逐词证据](../../evidence/183/tilts.npz)

冻结 Huginn bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 清单 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56。S4000 上用展开的 BF16 权重模拟量化数值，含准备共 52.99 秒，活跃峰值 26.72 GB。CPU 单线程 103.64 秒，独立完整词表复核 KL/NLL 最大差 0.00001634。矩阵读量估计不含实际解包和全部内核时延。

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 195 /usr/bin/python -u scripts/quantized_membership_capture.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/114/margins.jsonl evidence/140/capture.jsonl scratch/sparse-scores-140 evidence/180/summary.json evidence/024/lora.pt experiments/183-quantized-membership-lookahead/protocol.md scratch/quantized-direction-183 evidence/183
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -k 3 180 /usr/bin/python -u scripts/quantized_membership_report.py evidence/183/capture.jsonl evidence/183/metrics.npz scratch/quantized-direction-183 scratch/sparse-scores-140 evidence/180/positions.npz evidence/180/summary.json evidence/172/summary.json evidence/117/summary.json evidence/181/summary.json evidence/181/membership.json experiments/183-quantized-membership-lookahead/protocol.md evidence/183/tilts.npz > evidence/183/summary.json
~~~
