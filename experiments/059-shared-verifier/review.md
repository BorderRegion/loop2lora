# 多读末轮历史的草稿和普通两轮草稿高度重合

Ouro-1.4B 冻结版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16。从两本 PG-19 的 32,704 词原生前缀和下一枚给定的书内 token 开始，各自由生成 63 词。验证目标是首轮选 4,096 远词、随后复用的四轮模型。两本的每个实际生成位置，用普通宽四轮单独重放的全词表对数概率和本次带额外分支的目标输出逐元素完全一致。各书四个自然原文位置也复现 E043 宽四轮和 E047 宽两轮的首选词及 NLL。[原书](../../evidence/034/books.json) · [生成轨迹、草稿和逐头交集](../../evidence/059/trace.jsonl)

| 草稿 | 两书首选命中，分母各 63 | 发生错猜后的两书重启次数 | 双词拍额外读免费、计入重启多读时，相对普通 12 的字节比 |
|---|---:|---:|---:|
| 原生第 1、2 轮 | 58 / 48 | 5 / 15 | 1.000× / 1.000× |
| 第 1 轮直接接第 4 轮 | 59 / 50 | 4 / 13 | 1.005× / 1.004× |
| 取两个草稿中首选领先幅度更大的 | 57 / 53 | 6 / 10 | 0.979× / 1.042× |
| 每词事后取能命中的一路 | 61 / 53 | 2 / 10 | 1.033× / 1.042× |

基准调度的一拍由当前词的两次循环及上一词的两次验证组成，循环权重只载入两次。计入开头、错猜及结尾，普通 12 相对顺序宽四轮的逻辑字节比为 1.454×/1.297×。额外分支少数命中确实提供了新信息，分别单独补中 3 词和 5 词。再给事后择优免费免去所有额外计算与访存，增量也只有 **1.038×/1.057×**。这直接排除了本面板上这两个草稿的 15% 改进目标。

相邻真实生成词同层同头的读取集合分别复用 72.84%/72.20% 的当前槽位。正确输入按这个交集消除重复传输，猜错时按全重叠至零重叠给范围，理想选择相对普通 12 为 1.007–1.010× / 1.011–1.023×。这些是等有效带宽、可理想共读的有效载荷，真实墙钟仍未经测量。临时深行的 FLOPs、调度与实际访存合并只会给此方案增加工作。样本限于两个贪心段，对随机采样及其他长度不作推断。按预案关闭该分支，整次串行诊断 77.08 秒，限额 130 秒。[预案](protocol.md) · [字节复算](../../evidence/059/summary.json)

跨词验证本身已有直接先例。WaveFront 和 LoopSpec 把不同循环深度的 token 合批；LoopCache 进一步处理多轮 KV 流量。这里额外检验了“当前 h1 读上一词验证所用的末轮 KV”能单独贡献多少。[WaveFront](https://arxiv.org/abs/2609.23033) · [LoopSpec](https://arxiv.org/abs/2609.17184) · [LoopCache](https://arxiv.org/abs/2611.24301)

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/shared_verifier.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/043/coupled.jsonl evidence/047/core.jsonl scratch/prefix-snapshots evidence/059/trace.jsonl
python3 scripts/shared_verifier_report.py evidence/059/trace.jsonl evidence/046/bounds.json
```
