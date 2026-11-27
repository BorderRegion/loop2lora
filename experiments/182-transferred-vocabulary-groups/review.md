# 最佳异域词表分组具有部分共性，免费选择也未过等质量门槛

每个源前缀保留 E181 的理想上调成员名单，每个词一位。Wiki 的 384 处从 512 个 PG-19 名单中选择，PG 的 512 处从 384 个 Wiki 名单中选择。逐处从 BF16 完整词表重建源名单，核对 896 份位图的词数以及浅、深两种概率质量。源库占 4.194 / 3.146 MB。另用一个固定的随机词号置换处理整个字典，保留组规模和组间交集。[实验条件](protocol.md) · [逐词实际选择、源编号、增益及输出](../../evidence/182/positions.jsonl)

| 允许的信息 | Wiki 教师 KL | PG-19 教师 KL |
|---|---:|---:|
| 当前前缀的理想成员和增益，E181 | 0.09775 | 0.12060 |
| 事后遍历真实异域字典，成员表任选、增益任意 | 0.20426 | 0.25551 |
| 同等先知遍历整个置换字典 | 0.22473 | 0.27888 |
| 事后任选真实源，增益固定为另一语料校准值 | 0.24486 | 0.29338 |
| 当前和源的四轮前 32 个候选最相似，增益仍由教师指定 | 0.33752 | 0.38017 |
| 同样的真实最近源，使用跨域固定增益 | 0.59366 | 0.59885 |
| 原生四轮 | 0.36691 | 0.42084 |

所有位置与至少一个源共享浅轮候选。按前 32 个浅轮词的归一化平方根概率选最近源，真实文本 NLL 为 3.9744 / 3.7964，低费用的路由没有兑现理想成员收益。准许每处自由查看完整八轮后选出最佳源和任意增益，再免费提供所有比较和位图，896 处相对 E180 全部固定控制的等质量矩阵比上限为 1.1164 / 1.1145 倍。若给置换字典也相同的先知，真实源的额外比值为 1.0702 / 1.0615 倍。实词对应有信号；这组异域字典尚不足以跨过 1.15 倍。停止为这些固定位图训练更贵的选择器。该有限字典的上界未约束依据目标上下文重新生成成员的办法。[两套先知费用和检查](../../evidence/182/summary.json)

模型和数据与 E181 相同，Huginn bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 输入清单 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56。四线程远端 CPU 22.62 秒，活跃内存峰值 462.68 MB，零卡时。对所选成员独立直接求和，最大 KL 改善差 $9.36\times10^{-15}$。全部字典的校准来源均属于另一语料，测试面板长期用于机制筛查。

~~~sh
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3 180 /usr/bin/python -u scripts/transferred_vocabulary_groups.py evidence/140/capture.jsonl scratch/sparse-scores-140 evidence/181/positions.jsonl evidence/181/summary.json evidence/181/membership.json evidence/180/summary.json evidence/180/positions.npz experiments/182-transferred-vocabulary-groups/protocol.md evidence/182/positions.jsonl > evidence/182/summary.json
~~~
