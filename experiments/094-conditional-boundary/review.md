# 两次真实 Core 加知道教师分布的 32 维控制，在自然续词有效，四道双向引文题保留三道

冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16。E089 两本各 32,704 词的 PG-19 原书上，按序输入十个自然续词，每条候选用自己的追加 KV。另取每书一道完整教师能分辨而宽读未保住的题和一道两者都能的题，各评原文和交换版。问题的前 28 词由各自的原生路径写入，只给末词校正。每个材料从完整预填顺手采 2,048 个 h1、h3。固定 32 维取两者真实位移的未中心化主成分，局部 32 维用当前 h1 选出的近邻位移构成。坐标只借当前词的完整教师分布优化，不回传未来词标签。每次采用的解均回到普通 KV 更新路径核查。所有卡上程序、目标、题号、学习率及停线见预案。[题目和原文指纹](../../evidence/089/questions.json) · [逐词记录、拟合曲线和坐标](../../evidence/094/controls.jsonl) · [预案](protocol.md)

| 执行方式 | 自然词 KL，3754 / 32761 | 作答位置 KL，3754 / 32761 | 双向答对题数，各两题 |
|---|---:|---:|---:|
| 原生第 1、2 轮 | 0.3412 / 0.2237 | 3.0908 / 4.7098 | 1 / 1 |
| 原生第 1、4 轮 | 0.0858 / 0.0504 | 2.9225 / 2.2024 | 0 / 1 |
| 原生第 1、3、4 轮 | 0.0269 / 0.0227 | 1.2425 / 2.3302 | 1 / 1 |
| 第 1、4 轮，固定方向优化坐标 | 0.0213 / 0.0155 | **0.4777 / 0.6402** | 1 / 2 |
| 第 1、4 轮，局部方向优化坐标 | **0.0183 / 0.0151** | 0.6576 / 0.9091 | 1 / 2 |

相对原生 14，局部方向挽回自然词 KL 约 79% / 70%。其真实词 NLL 相对教师仍高 0.0500 / 0.0954。相对同秩固定基底，局部库的自然 KL 仅低 14.1% / 2.6%，而作答 KL 高 37.7% / 42.0%。在各自已写的过去上，直接把真实的 h3−h1 正交投到局部基底，KL 为 0.1038 / 0.1111；复制最近邻位移为 0.2989 / 1.3628。实际下一词分布所需的坐标与普通隐状态重建有明显差别。固定和局部均未通过两书的全部条件，结束这一对坐标预测器的训练分支。拟合只运行 12 次更新，最后四个额外候选在作答位置仍有约 0.08–0.15 的平均 KL 改善，这组数字是已找到的解。[复算明细](../../evidence/094/summary.json)

3754 的交换题 0-1-0，完整 BF16 教师对正确词仅领先 0.0625。原生 14 的优势为 −7.72，换成完整教师 h3、继续用 14 的前面问题历史和宽选块，仍是 −4.125。固定与局部拟合分别为 −1.4375 / −5.0。另一书的难题 1-0-0，教师领先 5.5625，原生 14 为 −2.3125，两个拟合恢复到 +4.156 / +2.094。前一例需要明确终端读取、前面问题词历史和数值口径各自的作用。后一例说明存在可改变答案的低维方向，实际推理没有教师分布给它选坐标。

本次 181.50 秒，单卡硬限 245 秒。采样方向依赖完整四轮预填，所有比较都包括相同的提示。离线求坐标成本未算成部署时间。低秩激活控制、在表示空间寻找近邻、用线性变换跳过 Transformer 层均有先例，下一步的价值取决于冻结循环模型实际可见的历史信息能否产生正确修正。[表示控制](https://nlp.stanford.edu/~wuzhengx/steer/index.html) · [kNN-LM](https://arxiv.org/abs/1911.00172) · [Jump to Conclusions](https://aclanthology.org/2024.lrec-main.840/)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/conditional_boundary.py assets/ouro scratch/pg19-089 evidence/089/books.json evidence/089/questions.json evidence/089/answers.jsonl --check
timeout 245s /usr/bin/python -u scripts/conditional_boundary.py assets/ouro scratch/pg19-089 evidence/089/books.json evidence/089/questions.json evidence/089/answers.jsonl evidence/094/controls.jsonl
python3 scripts/conditional_boundary_report.py evidence/094/controls.jsonl evidence/089/questions.json evidence/089/answers.jsonl
```
