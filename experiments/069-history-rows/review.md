# 给部分提示词准确深层 KV，其余共用首轮时，后续分布仍相距很远

Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16。PG-19 两段 32,704 词提示，各评 64 个真实后续词。每个入选八词块给出准确的第二、第三轮成对 K/V，第四轮复用第三面；所有剩余位置在深轮继续读首轮 K/V。每个新词照常运行宽四轮解码。表中结果取后 63 个预测，两个普通或特权选择均含固定的前 16 和末 256 词。真实深层缓存由完整原生教师生成，实验用来检验混合历史本身，未测可部署的选择性预填时间。[模型](../../evidence/028/model.json) · [书籍版本](../../evidence/055/books.json) · [初次逐词和入选地址](../../evidence/069/rows.jsonl)

| 深提示策略 | 初次教师 KL，两书 | 真实词 NLL 增量，两书 | 覆盖教师远区注意力质量，两书 |
|---|---:|---:|---:|
| 普通一轮 | 1.17976 / — | +0.9852 / — | — |
| 普通两轮 | 0.06604 / 0.03642 | +0.0814 / +0.0547 | — |
| 普通三轮 | 0.00936 / 0.00893 | +0.0015 / +0.0060 | — |
| 四分之一近期 | 0.58035 / 0.61197 | +0.3233 / +0.5373 | 64.2% / 63.5% |
| 四分之一等间距 | 0.80666 / — | +0.5670 / — | 25.3% / — |
| 四分之一，首轮提示尾查询挑选 | 0.64757 / — | +0.3730 / — | 61.4% / — |
| 四分之一，看后续 63 词的真深层注意力挑选 | 0.65967 / 0.59369 | +0.3972 / +0.5393 | 74.7% / 72.1% |
| 二分之一近期 | 0.62112 / 0.57926 | +0.3856 / +0.5128 | 81.8% / 78.2% |

分母只包括可以自由选择的远词区域，排除已固定的首尾。特权选择在这些区域内覆盖更多注意力，但不能由此保证输出分布接近。普通两轮的误差比给半数位置两份准确深缓存还小得多。停止给其余位置直接读首轮的构造。由于真实教师的注意力质量不衡量浅 K 换入后能否吸走额外概率，这组数据还不能区分外侧 K 的路由偏移与外侧 V 的表示误差。选择一部分提示词继续计算已有 SpecPrefill 与 FastKV 等相关工作。[SpecPrefill](https://proceedings.mlr.press/v267/liu25g.html) · [FastKV](https://aclanthology.org/2026.findings-acl.1610/)

初次为全部臂在重算提示末词之前建立首轮八词块质心目录，与 E064 的顺序不同。修复后在首本复核全部 24 层，23 层的最后一个提示块发生变化，其余块完全相同。修复后的普通四轮和三轮在 64 处的首选、真实词 NLL 以及平均 KL 与 E064 全部一致。近期四分之一的 KL 从 0.58035 修正为 **0.57576**，NLL 增量从 +0.3233 修正为 **+0.3167**；同目录的三轮为 **0.00934**。书二和其他选择保留初次目录的记录，两书各自所有候选都与同目录四轮教师作比较。源代码默认已修正，命令中的开关才会复现初次运行。初次 181.49 秒，定向复核 51.66 秒，总共 233.15 秒，低于 245 秒累计限额。[预案](protocol.md) · [复核计划](recovery.md) · [修复后的逐词结果](../../evidence/069/checked.jsonl) · [合并复算](../../evidence/069/summary.json)

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/history_rows.py assets/ouro scratch/pg19-055 evidence/055/books.json evidence/064/request.jsonl evidence/069/rows.jsonl --directory-before-replay
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/history_rows_check.py assets/ouro scratch/pg19-055 evidence/055/books.json evidence/069/rows.jsonl evidence/064/request.jsonl evidence/069/checked.jsonl
python3 scripts/history_rows_report.py evidence/069/rows.jsonl evidence/064/request.jsonl evidence/069/checked.jsonl
```
