# 首轮能控制轨迹，但一次读入的策略没有追上多跑一轮

256 篇不同的 WikiText-2 训练文章、24,576 个位置训练，16 篇已有开发文章共 1,536 个位置配对评估。固定第三个 epoch，八轮教师 KL 越低越好。原生 4、5、6 轮为 0.40482、0.23314、0.11916。四轮常量控制为 0.34116，首轮一次预测并保持为 0.34896，每轮重读状态为 0.31292，普通可合并线性 LoRA 为 0.31659。首轮策略的开发 KL 三个 epoch 依次为 0.3435、0.3447、0.3490。它未达到预先写下的五轮 KL 的 1.10 倍门槛 0.25645，逐轮非线性对照相对普通 LoRA 的差也只有 0.00367。

下一词 NLL 给出另一面。逐轮非线性、普通 LoRA、原生五轮分别为 3.6719、3.6767、3.6763，教师首选词一致率分别为 68.0%、68.5%、72.0%。与标签平均对数似然相近能够同时伴随不同的预测分布。基于已有开发集的一项分数不能声明任务等价。停止此方案的秩、宽度搜索和专用内核。

首次校准的零控制逐元素重现原生四轮。完整作业 289.35 秒，上限 900 秒。原始逐文结果、逐 epoch 曲线、所选训练文章及四种适配权重保存在 `evidence/020/`。冻结模型为 Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，训练分片 SHA256 在原始首行。

```sh
PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/causal_control.py ../looped-rope-quant/assets scratch/e001 evidence/001/panel.jsonl scratch/wikitext-train-b08601e.parquet scratch/control020-training.pt evidence/019/bases.pt evidence/020
python3 scripts/report.py evidence/020/control.jsonl --reference native4
```
