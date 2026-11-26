# 远区每八词深化一词，普通按头回归好于传递块末词的深浅变化

Ouro-1.4B 冻结版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16，沿用 E064 两段 32,704 词提示及 64 个真实后续词。近期与最前 16 词合计 8,176 个位置，远处 3,066 个不重叠八词块各取末词，总计 11,242 个位置获得准确二、三轮 K/V。第四轮使用第三份提示历史，各后续词自己的四份状态独立生成。下表为后 63 词相对宽四轮教师的平均 KL 和真实词 NLL 增量。[模型](../../evidence/028/model.json) · [固定书籍](../../evidence/055/books.json) · [原始记录](../../evidence/071/blocks.jsonl)

| 提示方法 | KL，两书 | NLL 增量，两书 |
|---|---:|---:|
| 普通三轮完整提示 | 0.00934 / 0.00902 | −0.0074 / +0.0003 |
| 同样 11,242 行给开头与最近位置 | 0.09434 / — | +0.0930 / — |
| 每八词保留一个远区真实代表，其余删除 | 0.07849 / 0.02478 | +0.0830 / −0.0106 |
| 每个真实代表按八词计权 | 0.10086 / — | +0.1491 / — |
| 提供每个块的真实深 K/V 均值，按八词计权 | 0.11268 / 0.02834 | +0.0674 / −0.0029 |
| 同一位置的浅 K/V 直接做头内仿射回归 | **0.07217 / 0.01974** | +0.0566 / −0.0015 |
| 深代表加按头缩放的浅层词间差 | 0.10899 / 0.03329 | +0.0130 / −0.0008 |
| 深代表加矩阵预测的浅层词间差 | 0.14676 / — | −0.0159 / — |

按头仿射在第二本达到当前线，第一本仍远于 KL 0.02。把整个块化为真实深质心也没有胜过直接保留代表，块内对具体词的选择影响后续输出。这一结果适用于此处分组和解码读取。矩阵差分在首本的真实词 NLL 较好，但整体分布偏离大，未进入第二本。关闭空间相邻代表加头内位移的重建及秩搜索。所有四、三轮对照逐词 NLL 与 E064 相等。耗时 169.13 秒，硬限 280 秒。[预案](protocol.md) · [复算](../../evidence/071/summary.json)

按词数补质量和循环视觉模型的训练后词合并已有先例。这里的普通计数读出及质心对照不能单独支撑新颖性。[ToMe](https://arxiv.org/html/2210.09461) · [MergeOver](https://arxiv.org/abs/2608.13141) · [SelKV](https://arxiv.org/abs/2607.16213)

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/block_history.py assets/ouro scratch/pg19-055 evidence/055/books.json evidence/064/request.jsonl evidence/071/blocks.jsonl
python3 scripts/block_history_report.py evidence/071/blocks.jsonl evidence/064/request.jsonl
```
