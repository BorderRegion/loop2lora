# 只交换 32K 材料中的两个口令，完整四轮也未稳定随文本改变答案

首本为 PG-19 5396 号书，同一冻结 Ouro-1.4B 与 32,704 词材料。第 4,109 与 20,494 号的红、蓝两个词对换，是两个版本的全部差异。提问发生在提示完成后，直接题问两个柜子的口令，另两题用包裹名称间接找柜子。每份提示都真实执行完整四轮，两种解码分别读全历史或首轮选定的 4,096 个远词，均运行四轮。首个问题在其他问题之后重放，两种读法逐元素输出差均为零。[模型版本](../../evidence/028/model.json) · [原书哈希](../../evidence/085/books.json) · [上卡前冻结的问题、词表 ID 与两处编辑](../../evidence/085/questions.json)

| 读历史方式 | 直接题双向反转 / 2 | 直接题自由首词 / 4 | 直接题正确相对干扰词的平均对数优势 | 两跳题双向反转 / 2 |
|---|---:|---:|---:|---:|
| 全历史 | 0 / 2 | 2 / 4 | +0.125 nat | 0 / 2 |
| 4,096 个远词 | 0 / 2 | 2 / 4 | +0.141 nat | 0 / 2 |

完整读在两道直接题、两个材料版本上四次都自由输出 red。只算 2/4 正确会掩盖答案对交换不敏感。此项没有得到可用于判断两轮、三轮或固定刷新优劣的阳性教师。依预案不测浅提示并停止第二本，计 81.54 秒，硬限 340 秒。这是特定材料和无示例口令问法的结果。E045 在匹配和错配原书之间观测到了引文续词的读出差别，两者任务不同。更适合的正面对照是复用原先封存的原文引文与提问，把被检索的原词也作对称交换。[逐题概率、名次与自由输出](../../evidence/085/answers.jsonl) · [核验](../../evidence/085/summary.json) · [预案](protocol.md)

```sh
python3 scripts/fetch_independent_books.py evidence/022/shortlist.jsonl scratch/pg19-085 evidence/085/books.json --exclude-panel evidence/034/books.json --exclude-panel evidence/055/books.json --exclude-panel evidence/076/books.json --exclude-panel evidence/084/books.json --min-bytes 500000 --seed 85001 --count 2
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/paired_retrieval.py assets/ouro scratch/pg19-085 evidence/085/books.json evidence/028/model.json evidence/085/questions.json --prepare
timeout 340s /usr/bin/python -u scripts/paired_retrieval.py assets/ouro scratch/pg19-085 evidence/085/books.json evidence/028/model.json evidence/085/questions.json evidence/085/answers.jsonl
python3 scripts/paired_retrieval_report.py evidence/085/answers.jsonl evidence/085/questions.json
```
