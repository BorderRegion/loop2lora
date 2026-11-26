# 共享选项前缀后，题干从八轮降为四轮的算术空间约 1.40×

用 E016 的原 tokenizer 和模板重建 ARC-Challenge 全部 1,172 题、4,687 个选项。对同题内同一因果前缀只计一次，共需 57,194 个输入节点，其中题干 36,742 个、题干后分支 20,452 个。为评分需要完整词表的节点共 21,624 个。69 道题的所有选项都只含一个词元，所有选项完全在题干末行评分。若每个选项分别计算题干，共需 170,557 个非填充输入节点。分别用集合和前缀树统计，逐题一致。[原始长度、指纹及分词版本](../../evidence/135/prefixes.jsonl) · [事前定义](protocol.md)

对真正要输出词表的行支付完整 LM head；最后一个 Coda 块在未评分的题干行只需要 K/V。这个精确的矩阵执行账本给普通完整八轮 1.670 PFLOP，四轮 0.921 PFLOP。仅把题干行从八轮减到四轮、保留全部分支八轮，在替代历史完全免费的条件下为 1.189 PFLOP，最多 **1.405×**。仅把分支从八轮减到四轮为 1.402 PFLOP，最多 **1.191×**。若未评分位置也执行完整 Coda，两个比值为 1.397 / 1.188。区分题干末行很重要，保留该行完整深度相对全题干四轮要多付 1,172 个节点各四轮。[完整算术和最优选题列表](../../evidence/135/summary.json)

E134 的半数分差规则答对 384 题。按实际节点及二次读出收费后，相对普通八轮的矩阵运算比为 1.221×。以同一总运算量随机选择需要继续的题，期望答对 375.56 题，分差门只多 8.44 题。四分之一规则为 1.453×，答对 359 题，等运算随机期望 350.89 题。路由选择的题目平均有更重的计算，等题数比较略高估分差的收益。若能预知真值，只继续 161 道可纠正题中最便宜的 94 道，就能达到八轮总正确数 419；即使在这些题付两次输出的费用，算术比也有 1.724×。逐题复现八轮选项必须继续 349 道，付两次输出后为 1.421×。[分差与真实纠正](../134-arc-corrections/review.md)

以上按每个矩阵参数每个输入行两次浮点运算计算。同题前缀共享已有直接实现，不主张其为新方法。此账本排除了注意力打分、逐元素算子、缓存、读写及填充。E016 当时以普通选项批处理运行，实际单卡速度须单独测量。下一项有余量的能力对照是分别改变题干历史和答题位置的循环深度，特别核对最后一个题干位置是否保留精确读出。单纯继续调浅轮分差没有依据。[已有的共同前缀推理](https://flashinfer.ai/2024/02/02/cascade-inference.html) · [分析程序](../../scripts/arc_shared_prefix_work.py)

全程 CPU。分词与两种前缀核对用时 0.79 秒，账本复算 0.04 秒，硬限分别为 35 和 15 秒。BF16 Huginn 版本 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，ARC 数据版本 `210d026faf9955653af8916fad021475a3f00453`。核对原 parquet、逐题 ID、正确选项、选项数及文本字符长。所需原始模型、tokenizer、数据与 E016 相同。

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout 35s /usr/bin/python scripts/arc_shared_prefix_work.py extract ../looped-rope-quant/assets/huginn scratch/arc-challenge-210d026.parquet evidence/016/arc.jsonl evidence/135/prefixes.jsonl
timeout 15s python3 scripts/arc_shared_prefix_work.py report evidence/135/prefixes.jsonl evidence/134/questions.jsonl evidence/117/summary.json evidence/002/bounds.json evidence/016/arc.jsonl > evidence/135/summary.json
~~~
