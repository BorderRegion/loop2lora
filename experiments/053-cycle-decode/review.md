# 前缀选中的第 20 层没有改善同成本的真实解码

Ouro-1.4B，版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16。每书从原生 32,704 词预填开始追加 63 个真实词，每臂都有自己的后续 K/V。首词的 72 个写入地址逐一核查，书一的两个纯边界逐词复现 E051。每臂固定三次物理栈和首轮选出的 4,096 远词。p 表示中间栈前 p 层使用第二轮的缓存，余下使用第三轮的缓存。[数据版本](../../evidence/034/books.json) · [完整逐词记录及写入地址](../../evidence/053/decode.jsonl)

| p | 书一 ms/token | 书一教师 KL | 书一真实词 NLL 增量 |
|---|---:|---:|---:|
| 0，整轮 134 | 93.89 | **0.04172** | −0.0098 |
| 24，整轮 124 | 93.88 | 0.05462 | −0.0244 |
| 20，前缀选择 | 93.81 | 0.05015 | −0.0241 |
| 12，固定中点 | 93.85 | 0.04858 | −0.0206 |
| 1，前缀距离最大的内部位置 | 93.76 | 0.04181 | −0.0075 |

p=20 的 KL 比 p=0 高 20.2%，也高于固定中点。关闭按这项 K/V 距离选跨越位置的方案。第二本只执行预先指定的 134 对照，93.86 ms/token、KL 0.04503、NLL 增量 +0.1478。相对在同书按第 1、2、3 轮顺序运行的三轮，134 的 KL 分别低 26.8%/12.2%。实测相对普通宽四轮为 1.310/1.306×，两份 KL 均超过 0.02，第二本也超过 NLL 增量 0.05。几何度量和真实词分布给出不同排序。五臂首本占 72.49 秒，第二本一臂占 29.93 秒，整次 105.33 秒，低于 150 秒硬限。[按书汇总](../../evidence/053/summary.json)

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/cycle_decode.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/047/core.jsonl evidence/051/verified.jsonl evidence/052/summary.json scratch/prefix-snapshots evidence/053/decode.jsonl
python3 scripts/cycle_decode_report.py evidence/053/decode.jsonl evidence/047/core.jsonl evidence/051/verified.jsonl evidence/043/coupled.jsonl evidence/052/summary.json
```
