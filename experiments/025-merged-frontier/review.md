# 常规四轮适配在同域超过五轮，跨到书籍时次序反转

全部 17 个适配矩阵已离线合并到进程内原生 BF16 线性层。WikiText-2 独立 test，原生四、五轮与合并四轮的真实词 NLL 为 3.86917、3.70283、3.62572。适配相对五轮低 0.07711，逐文 95% 区间 [−0.12832,−0.02830]。在八本 PG-19 书上分别为 3.67045、3.51265、3.54956，适配反而高 0.03692，配对区间 [+0.00765,+0.06581]。它在两组都好过原生四轮，但跨语料的五轮等质量门槛没有通过。到八轮教师的 KL，合并四轮为 0.26885/0.31310，原生五轮为 0.22285/0.24345。

两组结果方向相反，按协议结束；没有追加 ARC 或解码时延作业。这项对照说明 WikiText 域内真实词似然可能把单域校准的好处误认为普适的额外循环能力。两次还原原权重后，检查样本的全词表分数差为零，所有原生逐文数值复现 E022。单卡用时 21.48 秒。原始结果、配对复算以及模型与数据指纹在 `evidence/025/`。

```sh
PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/merged_frontier.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json scratch/arc-challenge-210d026.parquet evidence/022/shortlist.jsonl evidence/024/lora.pt evidence/025
python3 scripts/report.py evidence/025/text.jsonl --reference native5 --corpus pg19
```
