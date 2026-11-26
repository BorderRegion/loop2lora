# 三本新长书均支持三轮提示，单次补算第三轮历史只剩约 1.65–1.76 秒

冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16。排除之前三个面板的 20 个 PG-19 书号，从至少 500,000 字节的其他官方测试书中按预定种子抽三本。每本给定 32,704 词，输出 64 个位置，后 63 词评价相对原生四轮提示的教师 KL 和实际下一词 NLL。三个深度都从词 ID 构建，目录、后续四轮解码与地址布局沿用 E064。测量顺序在三书轮换。[对象版本和哈希](../../evidence/076/books.json) · [逐词及分项时延](../../evidence/076/request.jsonl)

| 书号 | 四轮 / 三轮 / 两轮整请求秒 | 三轮 KL / NLL 增量 | 两轮 KL / NLL 增量 | 三轮相对四轮加速 |
|---|---:|---:|---:|---:|
| 6941 | 22.654 / 18.483 / 15.039 | 0.01437 / −0.0483 | 0.18453 / −0.0087 | 1.226× |
| 28988 | 21.709 / 18.484 / 15.047 | 0.00510 / −0.0115 | 0.02788 / −0.0093 | 1.174× |
| 55339 | 21.719 / 18.497 / 15.053 | 0.00949 / −0.0101 | 0.03906 / −0.0152 | 1.174× |

三轮提示在三书上均通过 KL ≤0.02、NLL 增量 ≤0.05 两条线；原有两本开发书也通过。三轮提示把常驻 KV 从 24.00 减至 18.01 GiB，给生成词保留分轮的追加地址。以后 56 步中位数替换首几步的计时，三轮相对四轮依次为 1.201×、1.174×、1.174×。三本两轮提示真实词 NLL 都略低于原生四轮，但三个完整词表分布均超过 KL 线。每本只有一段，当前验证覆盖接续词分布与同卡时延，独立检索及自由生成能力仍需验证。[预案](protocol.md) · [复算](../../evidence/076/summary.json)

以实际两轮请求为起点，再加一个能恢复质量的算子。若同时要求比四轮快 30%、比三轮快 10%，总时限是两者分别除以 1.3 和 1.1 后取小值。三本对新算子的总余额分别为 1.764、1.653、1.654 秒，含额外传输、计算与调度。维持当前两轮请求的所有其他工作、额外操作完全免费，相对三轮的条件加速上限为 1.228–1.229×。要过 KL 0.02，三本的两轮误差须相对下降 89.2%、28.3%、48.8%。这是对这次真实请求的预算和质量要求；改变第一、二轮或解码器会改变这些数值。全程 181.55 秒，硬限 235 秒。

```sh
python3 scripts/fetch_independent_books.py evidence/022/shortlist.jsonl scratch/pg19-076 evidence/076/books.json --exclude-panel evidence/034/books.json --exclude-panel evidence/055/books.json --min-bytes 500000 --seed 76001 --count 3
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/heldout_prompt_depth.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/028/model.json evidence/076/request.jsonl
python3 scripts/heldout_prompt_depth_report.py evidence/076/request.jsonl evidence/076/books.json evidence/022/shortlist.jsonl evidence/064/request.jsonl --exclusions evidence/034/books.json evidence/055/books.json
```
