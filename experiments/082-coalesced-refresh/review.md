# 按固定间隙合并执行，两本开发书的整请求达到预定速度与质量

冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16。两本 32,704 词提示，各有 64 个真实续词位置。第三轮的 8,192 个活动位置在每臂独立从第二轮计算，逐一核对相同。提前于组的历史使用矩形注意力，组内用补齐查询的因果注意力，并对真查询做分区归一化。输入投影、实际推进的隐藏状态和 FFN 仍只在所选行执行。各臂从词 ID 开始计完整冷请求。[权重版本](../../evidence/028/model.json) · [书籍版本](../../evidence/055/books.json) · [原始逐词、活动位置与时间](../../evidence/082/groups.jsonl)

| 执行第三轮的方式 | 段组数，两书 | 第三轮稀疏阶段秒，两书 | 整请求秒，两书 | 对四轮提示的教师 KL，两书 |
|---|---:|---:|---:|---:|
| 原生四轮提示 | — | — | 22.601 / 21.712 | 0 / 0 |
| 普通三轮提示 | — | — | 18.475 / 18.492 | 0.00934 / 0.00902 |
| 每个连续段独立计算 | 28 / 22 | 2.614 / 2.226 | 17.638 / 17.239 | 0.01961 / 0.01148 |
| 合并 ≤512 词的间隙 | 9 / 6 | 1.538 / 1.368 | **16.541 / 16.386** | **0.01941 / 0.01135** |
| 预计收益最大者先合并 | 4 / 3 | 1.407 / 1.372 | 16.415 / 16.390 | 0.01926 / 0.01181 |

固定规则相对同地址逐段路径为 1.066/1.052×，相对普通三轮为 1.117/1.129×，相对四轮为 1.366/1.325×。真实词 NLL 增量分别为 +0.0122/−0.0066。与逐段路径直接比较，后 63 词 KL 为 0.000586/0.000435，首选词吻合 63/63、62/63。显式掩码小例子的相对误差为 0.00206。跨层 BF16 运算会有舍入差异。请求各计时一次，使用同一首轮选择 4,096 远词的四轮解码器。常驻 KV 均为 18.01 GiB，框架峰值约 21.22 GiB。[核对与复算](../../evidence/082/summary.json)

贪心相对固定间隙在书一额外快 0.77%，在书二慢 0.03%。按预案结束分组算法搜索，固定 512 词规则去独立长书验证。当前证明了特定布局下的执行收益，选行和通用块稀疏内核均有先例，尚需跨实现对照才能定位可发表的增量。GPU 作业 196.04 秒，硬限 230 秒。[预案](protocol.md) · [FlashLoop](https://arxiv.org/html/2609.29812v2) · [FlashInfer](https://arxiv.org/abs/2501.01005)

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/coalesced_refresh.py assets/ouro scratch/pg19-055 evidence/055/books.json evidence/064/request.jsonl evidence/079/refresh.jsonl evidence/080/summary.json evidence/081/plans.json evidence/082/groups.jsonl
python3 scripts/coalesced_refresh_report.py evidence/082/groups.jsonl evidence/080/requests-resumed.jsonl evidence/079/refresh.jsonl evidence/081/plans.json
```
