# 末词全读在独立材料挽回两题，已知整块问题的显式全读更快

冻结 Ouro-1.4B，S4000 BF16。两本 PG-19 原书未出现在之前的 27 个书号中。每本有八道唯一的 12 词引文题，两个材料版本只交换八个续词，维持词频和全部问题。一个问题由完整的 17 词指令加 12 词引文构成，一次紧凑前向，材料缓存可复用。各臂使用相同的四轮权重和准确的四份材料 KV。三种稀疏策略都用批量首轮选址及显式掩码，本实现仍通过稠密矩阵乘法计算被掩掉的部分。[原书对象哈希](../../evidence/089/books.json) · [冻结问题与材料指纹](../../evidence/089/questions.json) · [模型版本](../../evidence/028/model.json) · [逐题输出与时间](../../evidence/089/answers.jsonl)

| 问题的读取方式 | 两版本都能正确反转，3754 / 32761，各八题 | 保住完整教师的反转，各七题 | 平均教师 KL | 一条完整问题的中位秒 |
|---|---:|---:|---:|---:|
| 整块显式全读 | 7 / 7 | 7 / 7 | 0 / 0 | 0.423 / 0.423 |
| 全部词宽读，每头 4,096 个远词 | 6 / 5 | 6 / 4 | 0.579 / 1.956 | 0.648 / 0.648 |
| 只有末词全读 | 6 / 7 | 6 / 6 | 0.408 / 1.417 | 0.648 / 0.648 |
| 只有倒数第二词全读 | 6 / 5 | 6 / 4 | 0.496 / 1.694 | 0.648 / 0.648 |

普通宽读保住 10/14 个完整教师成功例，末词全读保住 12/14，两个新增成功例均来自第二本。倒数第二词全读保留 10/14。相对普通宽读，末词全读的两个文本 KL 均降低，仍未达到保持 90% 教师反转的门槛。全词表首选正确在 16 次回答中分别为全读 12/14、宽读 10/9、末词 11/10。逐字复制是此任务的直接基线；所测作用是冻结模型怎样响应相同文本的变化。

在这些真实入口上，一整条已到达问题可共读材料。此处末词方案相对显式全读速度比为 0.652×。末词仍在各层轮读取全部历史，因此若普通全读能将历史只搬运一次，换前面词的掩码并不会减少每层轮必须覆盖的历史地址。时延包含问题前向与输出，独立的 32K 材料构建约 14.1 秒，首次热身为 23.5 秒；稀疏目录热身后约 21 ms。更快的物理稀疏执行必须另行证明其费用，不能把逐词串行代替整块作为优势。

分块与逐词的首题 KL，两书宽读为 0.00163/0.00912，末词规则为 0.00044/0.00379。分区融合全读在首书首题相对普通 BF16 全读的 KL 达 0.232，按预案保留显式全读为该实验基线。两本材料正反版本全部完成，实测 160.90 秒，硬限 265 秒。[预案](protocol.md) · [两书判断与计时复算](../../evidence/089/summary.json)

```sh
python3 scripts/fetch_independent_books.py evidence/022/shortlist.jsonl scratch/pg19-089 evidence/089/books.json --exclude-panel evidence/034/books.json --exclude-panel evidence/055/books.json --exclude-panel evidence/076/books.json --exclude-panel evidence/084/books.json --exclude-panel evidence/085/books.json --min-bytes 500000 --seed 89001 --count 2
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/packed_decisions.py assets/ouro scratch/pg19-089 evidence/089/books.json evidence/028/model.json evidence/089/questions.json --prepare
timeout 265s /usr/bin/python -u scripts/packed_decisions.py assets/ouro scratch/pg19-089 evidence/089/books.json evidence/028/model.json evidence/089/questions.json evidence/089/answers.jsonl
python3 scripts/packed_decisions_report.py evidence/089/answers.jsonl evidence/089/questions.json evidence/089/books.json
```
