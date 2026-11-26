# 相同自然缓存的完整四轮由 329.11 降至 190.20 ms，较快基线下稀疏速度为 1.53×

第一本 E037 原书、相同四轮预填、相同 32 个逐词追加。每臂计时去掉前七个词。分头有效切片与固定宽度读取使用相同张量。固定宽度中，尚未写入的部分在 softmax 前被掩码；预留 V 初始为零。所有位置、三种执行策略的两种布局之间，观测到的最大教师 KL 都为 0，首选词全相同，切片路径也逐词复现了 E037 的指标。

| 执行 | 有效切片 ms | 完整连续头行 ms | 布局比 | 相对较快完整四轮 |
|---|---:|---:|---:|---:|
| 四轮全读 | 329.11 | 190.20 | 1.73× | 1.00× |
| 三轮全读 | 247.18 | 142.99 | 1.73× | 1.33× |
| 四轮，只在首轮全读、后续选块 | 158.98 | 124.18 | 1.28× | 1.53× |

宽支撑的 32 个位置平均教师 KL 为 0.0602，三轮全读为 0.0306。完整四轮对选块的实测比从切片布局的 2.07× 改为 1.53×，输入分布与预测保真度没有随布局改变。决定后续可用的恢复预算为 `190.204/1.3−124.179=22.13` ms/token；要保住 1.5× 只余 2.62 ms/token。上述时间是一张 S4000、一本书、一次预填后的 25 个同步测量中位数。固定执行形状是已有工程做法，本结果给出研究所需的强对照。

完整作业 125.68 秒，硬限 185 秒。原始逐词质量和计时在 `evidence/038/`，模型和数据同 E037。

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/cache_layout.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/037/natural.jsonl evidence/038/layout.jsonl
python3 scripts/cache_layout_report.py evidence/038/layout.jsonl evidence/037/natural.jsonl
```
