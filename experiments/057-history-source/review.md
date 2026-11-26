# 32K 的 134 在完整读取、准确历史时可以达到 KL 0.02，两种实际近似都会耗掉这部分余量

Ouro-1.4B 冻结版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16。两本 PG-19 各 63 个真实追加词。当前词统一做真实第 1、3、4 轮，所有路径共用同一完整四轮预填。准确历史臂在每条路径开始时恢复一次教师的追加缓存，然后按逆位置执行独立查询。每个当前词之前的内容都保持教师版本。每个当前词照常使用自己刚算出的 K/V。原生完整四轮及普通自写 134 都复现既有逐词记录。[原书版本](../../evidence/034/books.json) · [逐词实验数据](../../evidence/057/source.jsonl)

| 134 的读取与历史 | 两书教师 KL | 两书真实词 NLL 增量 | 可部署路径 ms/token |
|---|---:|---:|---:|
| 全读，历史取自完整教师 | 0.01171 / 0.01606 | −0.0336 / +0.0477 | — |
| 4,096 远词，历史取自完整教师 | 0.02641 / 0.02836 | −0.0257 / +0.0845 | — |
| 全读，历史由 134 自己写 | 0.02402 / 0.02231 | −0.0056 / +0.0624 | 142.80 / 142.80 |
| 4,096 远词，历史由 134 自己写 | 0.04172 / 0.04503 | −0.0098 / +0.1478 | 93.98 / 93.98 |

在准确历史上改为稀疏读取，KL 增量为 0.01470/0.01230。在完整读取下改为候选自己写历史，则增加 0.01231/0.00625。两项同时改变还多出 0.00300/0.01042。四个条件在相同位置测量，这些差异不需要借用跨长度或跨语料的比较。第二本的交互尤其明显。在稀疏条件下把全部历史免费修成教师值，仍达不到预设质量。两书均触发定位稀疏选择的预案。

真实全读 134 较完整四轮快 1.331× 左右，但比普通四轮宽选块慢。使用教师的历史成本没有计入特权臂，表中省略此类延迟。整次 123.93 秒，低于 165 秒上限。两书几何、核查与分项复算均可复现。[按书汇总](../../evidence/057/summary.json)

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/history_source.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/047/core.jsonl evidence/053/decode.jsonl scratch/prefix-snapshots evidence/057/source.jsonl
python3 scripts/history_source_report.py evidence/057/source.jsonl evidence/047/core.jsonl evidence/053/decode.jsonl evidence/043/coupled.jsonl
```
