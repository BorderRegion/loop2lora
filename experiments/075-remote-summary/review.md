# 首轮的偏差未能校正后轮无排名的全远区汇总

Ouro-1.4B 固定 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16。用 E065 的两个 32,704 词提示和每层 32 个相同查询。局部准确读不变。远区包含全部因果远词，以每 256 词的质心或固定 64 个正随机特征表示。两种方法都直接估计远区的 log 分区和与条件加权 V，表内误差以真实加性注意力输出的平方和归一化。[固定书籍](../../evidence/055/books.json) · [逐层逐查询原始结果](../../evidence/075/summary_read.jsonl)

| 远区方法 | 第二轮，两书 | 第三轮，两书 |
|---|---:|---:|
| 只做局部读 | 0.08888 / 0.07153 | 0.06333 / 0.05570 |
| 直接使用分组 K/V 质心 | **0.07255 / 0.05347** | **0.04787 / 0.03831** |
| 质心加首轮全输出偏差 | 0.25076 / 0.24579 | 0.36878 / 0.36950 |
| 质心加首轮远区 log 分区偏差和条件均值偏差 | 0.19126 / 0.19299 | 0.33127 / 0.34217 |
| 随机特征直接估计 | 0.09118 / 0.07261 | 0.06276 / 0.05334 |
| 随机特征加同样两项偏差 | 0.29570 / 0.28942 | 0.40029 / 0.42887 |
| E066 首轮真实逐查询排名，后续普通稀疏重算 | 0.00929 / 0.00842 | 0.01042 / 0.00944 |

普通质心比只做局部读稳定地好，但离参考精度仍较远。在第二轮给质心校正提供当轮准确远区内容、只估计总质量，误差降至 0.04370/0.03555；只给当前准确质量、估计内容，为 0.08880/0.08014。简便的两种全远区汇总未能保留昂贵排名上的跨轮校正效果。按预案关闭两种汇总的参数和内核搜索。不把这项证据外推到其他可学习的核或有选择的远词处理。[预案](protocol.md) · [完整复算](../../evidence/075/results.json) · [排名基准](../../evidence/066/summary.json)

CPU 上用显式因果随机特征矩阵验证了前缀分区和与加权 V；两本所有已测原生输出能量与独立记录一致。GPU 程序 42.49 秒，限额 155 秒。低秩与稀疏注意力结合、用控制变量近似 softmax、以及将 Ouro 转换为线性混合模型均已有先例。本项差异仅为检验冻结模型的真实首轮误差能否迁移。[Scatterbrain](https://papers.neurips.cc/paper/2021/hash/9185f3ec501c674c7c788464a36e7fb3-Abstract.html) · [EVA](https://arxiv.org/abs/2302.04542) · [LT2](https://arxiv.org/abs/2605.20670)

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/remote_summary.py assets/ouro scratch/pg19-055 evidence/055/books.json evidence/063/transport.jsonl evidence/075/summary_read.jsonl
python3 scripts/remote_summary_report.py evidence/075/summary_read.jsonl evidence/065/partitions.jsonl evidence/066/summary.json
```
