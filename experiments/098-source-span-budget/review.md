# 九本书的自然续写中，四词匹配覆盖 12.5%，即使命中计算免费也只快 1.143×

九本 PG-19 原书，各取同一固定 Ouro 分词器的 32,704 词提示和随后的 512 个自然目标，合计 4,608 次。只允许引用提示内已完整出现且后继词已知的位置，未把正在预测的一次出现算作来源。两本 E089 提示指纹均复现。这里核算只在匹配位置改变执行的单词路径，按原时延逐词相同计；不含预填、检索、读写和校正开销。[逐位置来源计数和后继命中](../../evidence/098/spans.jsonl) · [每书及合并统计](../../evidence/098/summary.json)

| 须连续相同的词数 | 覆盖位置 | 命中位置时延降至一半的全程比 | 命中位置全免费的全程比 | 直接取最常见后继，命中位置上的真实词正确率 |
|---:|---:|---:|---:|---:|
| 2 | 58.0% | 1.409× | 2.383× | 28.6% |
| 3 | 28.3% | 1.165× | 1.395× | 32.1% |
| 4 | 12.5% | 1.067× | 1.143× | 38.9% |
| 6 | 3.34% | 1.017× | 1.035× | 55.8% |
| 8 | 1.39% | 1.007× | 1.014× | 70.3% |
| 12 | 0.59% | 1.003× | 1.006× | 81.5% |

四词条件实际只覆盖 576 处，各书从 4.30% 到 21.68%。九本逐一计算，全部达不到命中免费时的 1.30×。双词覆盖更广，来源数中位为 7，只有 19.3% 的命中位置只有一个来源。给出全部可能后继、预知如何挑选，也只有 48.8% 的双词匹配包含自然目标。后继正确率测量直接复制，无法证明某个位置的深隐藏状态可迁移。停止以精确长片段触发低秩位移复用的单词加速实验。带批量验证的多词检索有不同的计时方式，已有 Prompt Lookup、REST 和 SuffixDecoding。[Prompt Lookup](https://github.com/apoorvumang/prompt-lookup-decoding) · [REST](https://aclanthology.org/2024.naacl-long.88/) · [SuffixDecoding](https://arxiv.org/abs/2411.04975)

全程 CPU 2.96 秒，未加载模型。输入版本见 [E076](../../evidence/076/books.json)、[E084](../../evidence/084/books.json)、[E085](../../evidence/085/books.json)、[E089](../../evidence/089/books.json)。在小样本逐位置核对不同候选数、最常见后继的最近平票、全部候选及忽略当前位置的规则。[预案](protocol.md)

```sh
PYTHONPATH=scratch/ouro-hf TOKENIZERS_PARALLELISM=false timeout 60s /usr/bin/python -u scripts/source_span_budget.py run . evidence/098/spans.jsonl
python3 scripts/source_span_budget.py report evidence/098/spans.jsonl
```
