# 封存引文中，全历史读能反转三题，宽稀疏读能反转两题

冻结 Ouro-1.4B、S4000 BF16，PG-19 45313 号书的同一 32,704 词材料。E045 已在用卡前选定这组原文和干扰词。第二个版本将前两对问题所问位置的下一词对调，只改 2,315、11,407、13,920、26,643 四处，词频及四段 12 词引文完全相同。每个问题都真实逐词追加至完整四轮材料缓存，全历史及宽稀疏读在未改的材料上均复现了 E045 的四个二选一结果。对数优势最大差分别为 0.031/0.344 nat。[原问题与词 ID](../../evidence/045/queries.json) · [材料指纹](../../evidence/087/questions.json) · [原书版本](../../evidence/034/books.json)

| 题号 | 全历史，原文 / 交换后正确相对干扰词的对数优势 | 首轮选 4,096 远词，原文 / 交换后 |
|---|---:|---:|
| 0-0-0 | +2.938 / +4.563 | +7.000 / +5.313 |
| 0-0-1 | +3.438 / −1.750 | +3.813 / −1.250 |
| 0-1-0 | +14.219 / **+4.438** | +11.125 / **−0.125** |
| 0-1-1 | +8.813 / +4.500 | +4.563 / +2.563 |

同一道题两个版本均答对才计入反转。全历史成功 3/4，宽读成功 2/4，共同成功两题，低于预定的三题门槛。自由首词正确分别是 4/8、5/8。没有执行浅预填。题 0-1-0 在准确预填完全一致时损失了区分真实词和干扰词的能力；这里改变的是问题词链上的读历史方式。观察到的失败还未定位到哪个读取位置。对照耗时 79.71 秒，全部运行 81.91 秒，预算 235 秒。[逐题概率与基线核验](../../evidence/087/answers.jsonl) · [复算](../../evidence/087/summary.json) · [预案](protocol.md)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/swapped_quotes.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/045/queries.json evidence/045/verified.jsonl evidence/087/questions.json --prepare
timeout 235s /usr/bin/python -u scripts/swapped_quotes.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/045/queries.json evidence/045/verified.jsonl evidence/087/questions.json evidence/087/answers.jsonl
python3 scripts/swapped_quotes_report.py evidence/087/answers.jsonl evidence/045/queries.json evidence/045/verified.jsonl
```
