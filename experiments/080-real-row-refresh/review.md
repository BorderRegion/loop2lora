# 四分之一的真实刷新保留续词分布，分散的活动段拖慢第三轮

冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16，每书 32,704 词冷提示和 64 个真实预测。先跑两轮，直接从第二轮提示查询为 64 词块评分，选择与 E079 完全相同的 8,192 行。第三轮只有这些行推进隐藏状态；每层通过真实因果注意力从新活动 K/V 和仍为第二轮的其他 K/V 读取。未来生成词继续完整四轮。提示的第三份历史现以稠密 BF16 物化，实测常驻 18.01 GiB。[各书版本](../../evidence/055/books.json) · [原生部分记录](../../evidence/080/requests.jsonl) · [主要比较的逐词与分项实测](../../evidence/080/requests-resumed.jsonl)

| 请求方案 | 秒，55871 / 6412 | 教师 KL，55871 / 6412 | NLL 增量，55871 / 6412 |
|---|---:|---:|---:|
| 原生四轮 | 22.074 / 21.683 | 0 / 0 | 0 / 0 |
| 普通三轮 | 18.470 / 18.484 | 0.00934 / 0.00902 | −0.0074 / +0.0003 |
| 普通两轮 | 15.097 / 15.044 | 0.06561 / 0.03683 | +0.0779 / +0.0502 |
| 近期两段实算 | 16.307 / 未完成 | 0.02759 / — | +0.0033 / — |
| 普通注意质量选行实算 | **17.636 / 17.232** | **0.01961 / 0.01148** | **+0.0176 / −0.0016** |

把准确入选行的诊断改为真实构造后，注意质量方案的 KL 仅从 0.01907/0.01098 升至 0.01961/0.01148，两书仍过质量线。相对普通三轮实测为 1.047/1.073×，相对原生四轮为 1.252/1.258×。要达到既定的双速度线，还须省 0.846/0.553 秒。单独选行的设备工作为 10.28/10.34 ms，实际 28/22 段的第三轮用时 2.614/2.224 秒。首书相同实算行数但只有两个连续段的近期策略只花 1.321 秒，尽管它的因果词对数更大。布置连续段会同时改变矩阵形状、访存和调用次数；当前计时未逐项分解这些影响。[复算](../../evidence/080/summary.json)

设备原生融合核对不等长 Q/K 的默认因果对齐未通过显式掩码核对。采用段内因果和更早前缀无掩码两次融合注意力，以 logsumexp 归并。随机显式对照相对误差 0.00205，峰值绝对差 0.00798，512 词全部活动时 24 层第三面 K/V 最大差为零。三种深度对照与 E064 逐词核对通过。

首个进程在近期索引的整数 topk 报 muDNN 工作区错误。近期集合现由地址直接生成，两种选择均核对原索引。第一次恢复的读器要求完整文件，发生于分配设备前。之后保留三个完成的原对照，另恢复书一全词表教师并核对 64 项 NLL。按预案修订保守计入 82+5 秒，剩余 158 秒用尽时两书主比较及深度对照都已保存，缺书二近期臂。表中的该格保持空缺。完整请求各计时一次，两书均为开发文本。[预案与恢复限额](protocol.md) · [进程退出与缺项](../../evidence/080/execution.json)

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 timeout 245s /usr/bin/python -u scripts/real_row_refresh.py assets/ouro scratch/pg19-055 evidence/055/books.json evidence/064/request.jsonl evidence/079/refresh.jsonl evidence/080/requests.jsonl
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 timeout 158s /usr/bin/python -u scripts/real_row_refresh.py assets/ouro scratch/pg19-055 evidence/055/books.json evidence/064/request.jsonl evidence/079/refresh.jsonl evidence/080/requests-resumed.jsonl --partial evidence/080/requests.jsonl --charged-s 87
python3 scripts/real_row_refresh_report.py evidence/080/requests-resumed.jsonl evidence/064/request.jsonl evidence/079/refresh.jsonl --execution evidence/080/execution.json
```
