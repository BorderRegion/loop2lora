# 两本前缀都选中物理层 20，后段方向差异优势保留

Ouro-1.4B，冻结版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`。只在 CPU 上打开两份已有的 32,704 词原生四轮 PG-19 缓存。对每个物理相位，用同一历史位置的跨轮 K/V 余弦距离除以错配位置的距离，K、V 各占一半。在早段 512 个位置选择 p，在迟段 256 个位置冻结该选择。p 为中间栈内执行第二轮历史的层数，其余层使用第三轮历史。[预案](protocol.md) · [原始位置及各头、各位置分组的距离](../../evidence/052/cut.jsonl)

| 迟段归一化距离 | 书一 | 书二 |
|---|---:|---:|
| p=0，整轮按 134 执行 | 0.29146 | 0.30044 |
| p=24，整轮按 124 执行 | 0.09889 | 0.12381 |
| p=12，固定中点 | 0.14235 | 0.14769 |
| p=20，早段选中的最小内部距离 | 0.07442 | 0.08620 |
| p=1，早段距离最大的内部位置 | 0.26467 | 0.25913 |

早段 p=20 相对较小边界的比例为 0.710/0.776，迟段为 0.753/0.696，四次都低于 0.8，触发 E053 的相同层数解码对照。两本均选择同一 p，尚未观察到按请求选 p 的额外价值。此前 E051 已见第一本 p=24 的最终 KL 高于 p=0，几何分数对这两个边界的排序与真实末端质量相反。CPU 用时 2.23 秒，未用 GPU。[复算摘要](../../evidence/052/summary.json) · [实际解码预案](../053-cycle-decode/protocol.md)

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/cycle_cut.py assets/ouro scratch/prefix-snapshots evidence/045/queries.json evidence/052/cut.jsonl
python3 scripts/cycle_cut_report.py evidence/052/cut.jsonl
```
