# 同样的行和因果词对预算，按八层重排未改善提示内选行

两个新开发段分别取自 PG-19 的 30754、42655 号书。冻结 Ouro-1.4B，使用 S4000 BF16、32,704 词提示及后续 64 个真实词。所有臂重算最后一个提示词，再使用相同的首轮选 4,096 远词的四轮解码器。主指标取后 63 个位置。所有选行臂免费取得入选行的准确第三轮 K/V，因而测试地址本身能带来的价值。真实跨段转入新行还需要可取得的隐藏状态。每个物理层均更新 8,192 行，两个文本各层的因果词对分别精确为 221,184,000 和 223,494,144。[冻结权重](../../evidence/028/model.json) · [数据对象和哈希](../../evidence/084/books.json) · [逐词分数、每层段的地址与评分](../../evidence/084/reads.jsonl)

| 历史构建或选行依据 | 教师 KL，30754 / 42655 | 真实词 NLL 增量，30754 / 42655 |
|---|---:|---:|
| 全部两轮 | 0.04343 / 0.02558 | −0.0072 / +0.0117 |
| 全部三轮 | 0.01105 / 0.00387 | +0.0100 / +0.0016 |
| 第二轮可见查询，一组地址贯穿 24 层 | 0.01209 / 0.00760 | +0.0050 / +0.0088 |
| 同样查询，每八层选地址 | 0.01305 / 0.00775 | −0.0003 / +0.0058 |
| 预知未来教师查询，一组地址 | 0.01254 / 0.00658 | +0.0058 / +0.0051 |
| 同样未来查询，每八层选地址 | 0.01239 / 0.00627 | +0.0111 / +0.0030 |

两本使用提示内信号时，分段 KL 比各自的全局规则高 7.96% / 1.87%。给未来查询后，分段相对同信号全局规则只降 1.15% / 4.77%。在 128 个地址中，使用可见查询的相邻段分别共享 109/113 和 116/116 个块。每次对带约束的分数优化，选中必留首尾以外的总注意质量至少为其对偶上界的 99.81%。上界约束注意质量，不约束输出 KL。书一的固定地址本已接近普通三轮；两书均较容易，过去失利的 6941 全程隔离。

依预案结束三个八层段按注意质量重新选址，不为这组动作写跨段恢复算子。此结论不限制其他信息度量，也没有测量新路径的速度。全部实测 161.58 秒，首本 84.88 秒，预算 225 秒。真实检索仍需要独立的可干预任务。[预案](protocol.md) · [等成本与逐书核验](../../evidence/084/summary.json)

```sh
python3 scripts/fetch_independent_books.py evidence/022/shortlist.jsonl scratch/pg19-084 evidence/084/books.json --exclude-panel evidence/034/books.json --exclude-panel evidence/055/books.json --exclude-panel evidence/076/books.json --min-bytes 500000 --seed 84001 --count 2
/usr/bin/python scripts/matched_blocks.py
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 timeout 225s /usr/bin/python -u scripts/depth_refresh.py assets/ouro scratch/pg19-084 evidence/084/books.json evidence/028/model.json evidence/084/reads.jsonl
python3 scripts/depth_refresh_report.py evidence/084/reads.jsonl evidence/084/books.json evidence/028/model.json
```
