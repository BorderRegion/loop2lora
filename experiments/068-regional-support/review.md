# 分区内选择取消全局排名，便宜的质心仍损失跨轮质量

冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16，沿用两书各 32,704 词、32 个查询、24 个物理层及首轮固定支撑。每 128 个远词单独选一个八词块，和 E066 逐查询全局排名逐行等读数。查询与每个八词 K 质心实际做 BF16 点积，与给定真实首轮八词 log 分区和的诊断分别测量；两类目录都只用一次首轮信息。四位局部地址理论上合计 795,893,760 字节，约 0.74 GiB。[输入版本](../../evidence/055/books.json) · [逐位置原始平方误差](../../evidence/068/regional.jsonl)

| 选块与处理 | 第二轮平方误差比，两书 | 第三轮平方误差比，两书 |
|---|---:|---:|
| E066 全局逐查询排名，普通稀疏 | 0.00929 / 0.00842 | 0.01042 / 0.00944 |
| 区内真实分数，普通稀疏 | 0.02892 / 0.02270 | 0.02562 / 0.02156 |
| 区内真实分数，补远区质量及均值 | 0.02030 / 0.01460 | 0.01934 / 0.01541 |
| 区内质心，普通稀疏 | 0.03431 / 0.03065 | 0.02868 / 0.02585 |
| 区内质心，补远区质量及均值 | 0.03096 / 0.02236 | 0.02872 / 0.02270 |

真实区内最优加校正，相对同支撑最强对照在四项中减少 24.5%–35.7% 的误差，但首本第二轮误差仍为全局普通稀疏的 2.185 倍，超过预设 2 倍。廉价质心加校正在四项均超过对应的两倍线，首本第三轮与普通稀疏相当。保留每区固定一个代表的质量及时间路线关闭，未搜索区宽。过程耗时 47.44 秒，硬限 100 秒。[预案](protocol.md) · [全量复算](../../evidence/068/summary.json)

免全局排序、分层剔除无关词、分层采样及补偿遗漏概率质量已有先例。这里验证的是第一轮同一物理层的统计量能否随当前远词样本迁移，以及质量优势能否保留到实付得起的选择方式。[Top-Theta](https://arxiv.org/abs/2502.08363) · [InfiniteHiP](https://arxiv.org/abs/2502.08910) · [Stratified Sparse Attention](https://arxiv.org/abs/2610.28441)

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/regional_support.py assets/ouro scratch/pg19-055 evidence/055/books.json evidence/063/transport.jsonl evidence/068/regional.jsonl
python3 scripts/regional_support_report.py evidence/068/regional.jsonl evidence/066/anchor.jsonl evidence/066/summary.json evidence/065/summary.json
```
