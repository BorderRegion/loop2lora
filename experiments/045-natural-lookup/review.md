# 换书显著降低原生模型的引文命中，三轮已能利用远文

每本 4 对、每对 2 题。输入保留 32,704 个真实历史 token，附加同一段 17 token 指令和原书一处唯一的 12 token 引文。正确词和干扰词均未给模型。16 题在模型执行前已固定，查询文件 SHA256 为 `11beedb5b2bdfe1270fa39c1eb2c1836b54ee7ba1512d87a4e1778d8e56c252c`。原答案距查询约 6,000 至 31,000 个位置。模型与 PG-19 版本沿用 E037。

| 完整执行 | 正确上下文二选一；整对 | 全词表首选，正确 / 换书 | 配对上下文对正确词的平均 logit 差增益 |
|---|---|---|---:|
| 四轮，书一问题 | 8/8；4/4 | 6/8 / 0/8 | +7.945 |
| 四轮，书二问题 | 8/8；4/4 | 6/8 / 3/8 | +6.246 |
| 三轮，书一问题 | 8/8；4/4 | 6/8 / 0/8 | +8.053 |
| 三轮，书二问题 | 8/8；4/4 | 6/8 / 3/8 | +6.203 |

在换错书时，完整四轮仍二选一答对 7/8 和 8/8，单报这个指标会掩盖信息来源。正确书上的自由首词和正确词 NLL 比换书好得多，但这批题无法区分原生三轮和四轮的必要性。

在完成的书一缓存上，首轮固定 4,096 和每轮重选 4,096 两者，面对书一的 8 道匹配查询均二选一 8/8、完整 4/4 对、全词表首选 7/8。面对书二的 8 道错配查询，分别为二选一 8/8、7/8，自由首词均 3/8。书一缓存上的稀疏面板计 94.45 秒，超过 85 秒预案，停止第二个稀疏缓存面板。因此缺少同一道题在两本书上的稀疏配对增益；不能以首本 7/8 宣称两书保真或优于教师。

三 token 前向与逐词路径的最大 KL，原生为 0.00410、首轮选块 0.00300，变化第三词均不影响前两个输出。逐轮重选的分块执行为 0.00580，超出 0.005，采纳标准单词执行。复用完全相同的指令后，跨 15 题再回放第一题的完整末词 log 概率逐元素相同。此前作业保守计为 90 秒，总计 147.88 秒，低于 320 秒。不把查询分块时间当作单词延迟。

公开任务参考 [RULER](https://github.com/NVIDIA/RULER)。此次为两本相同原书上新固定的单跳引文。关于多跳、独立书籍、长自由生成和独立稀疏预填的证据仍空缺。[题目与指纹](../../evidence/045/queries.json) · [逐题原始分数](../../evidence/045/verified.jsonl) · [复算](../../evidence/045/summary.json)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
/usr/bin/python -u scripts/lookup_questions.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/037/natural.jsonl evidence/045/queries.json
/usr/bin/python -u scripts/natural_lookup.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/045/queries.json scratch/prefix-snapshots evidence/045/verified.jsonl --resume evidence/045/initial.jsonl
python3 scripts/lookup_report.py evidence/045/verified.jsonl evidence/045/queries.json
```

从头执行时省略 `--resume`，输出使用新文件名，逐轮重选自动采用单词路径。初次被拒绝的计算未写入逐轮重选的题目分数。
