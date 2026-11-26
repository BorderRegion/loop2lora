# 6941 的主要缺口在未选行；即使不动未选行，准确的双深度读出也能接近质量线

在同一组 8,192 个地址上分别获取真实部分第三轮和稠密教师历史。预填最后一个位置及后续位置在每一臂上重算。以 32,704 词提示、64 个自然后续词中的后 63 个位置比较全词表前向 KL。Ouro-1.4B 为冻结版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16。两书均已用于固定方法复测。[模型](../../evidence/028/model.json) · [图书指纹](../../evidence/076/books.json) · [逐位置观察与输入](../../evidence/104/fidelity.jsonl)

| 第三、四轮所读的提示历史 | 6941 KL / 真实词 NLL 增量 | 28988 KL / 真实词 NLL 增量 |
|---|---:|---:|
| 已选行实算第三轮，未选行第二轮，两个深度共用 | 0.03490 / −0.0414 | 0.00907 / −0.0025 |
| 仅把已选行第三轮改成稠密教师，两深度共用 | 0.03206 / −0.0399 | 0.00907 / −0.0073 |
| 保持已选行实算，仅给未选行准确第三轮，两深度共用 | **0.01603 / −0.0480** | **0.00578 / −0.0075** |
| 所有位置均为准确第三轮，两深度共用 | 0.01437 / −0.0483 | 0.00510 / −0.0115 |
| 未选行仍为第二轮，已选行分别给准确第三、四轮 | **0.01960 / +0.0080** | **0.00536 / +0.0054** |

从真实稀疏基线出发，只恢复 24,512 个未选位置的第三轮，分别消除了距完整第三轮 KL 差的 **91.9% 和 82.8%**。如果先修已选行，再修未选行，两书 KL 分别再降 0.01770 和 0.00396。两项干预的交互为 +0.00117、−0.00068，不能给两种来源分摊一个与替换顺序无关的固定误差百分比。[复算](../../evidence/104/summary.json)

只准更改已选地址时，6941 准确第三轮只降 0.00283；再让第四轮在同一位置读准确第四轮，额外降 0.01246，距 KL 0.02 尚余 0.00040。28988 同方向，额外降 0.00371。首本符合预写的复核门槛，依序完成第二本。两本的全四轮、原生三轮及真实部分更新均复现 E083。整次诊断 154.99 秒，硬限 200 秒。教师替换使用额外工作区，实验没有测量新推理器的部署速度。[预案](protocol.md) · [全部逐词校验](../../scripts/refresh_fidelity_report.py)

对难书有两个可区分的方向。一是让昂贵的第三轮信息作用到当前复用旧值的位置；二是只在已选行恢复不同深度各自所需的读出。后一路必须先在真实部分第三轮误差仍存在时检验，不能把同时给两个准确深度的结果归给第四轮单独修正。

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/refresh_fidelity.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/083/requests.jsonl --check
timeout 200s /usr/bin/python -u scripts/refresh_fidelity.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/083/requests.jsonl evidence/104/fidelity.jsonl
python3 scripts/refresh_fidelity_report.py evidence/104/fidelity.jsonl evidence/083/requests.jsonl
```
