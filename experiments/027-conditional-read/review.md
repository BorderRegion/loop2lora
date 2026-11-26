# 一次读的条件重选可以精确实现，但可见反馈远弱于可达空间

同 E026 的实际查询、四层原 Wₒ，统计四轮到八轮输出平方变化的加权解释率。WikiText 上静态、查询及当前词、第一次读的反馈、真的第二次查询依次为 7.76%、7.29%、10.56%、9.05%。PG-19 上依次为 5.09%、1.54%、4.99%、−0.54%。反馈相对同规格查询对照只增约 3.3/3.4 个百分点，远未达到两种语料均解释 35% 且领先 10 个百分点的预设门槛。终止该读出的全模型蒸馏与融合内核。

若在学习好的八组中使用知道教师的逐头系数，已经可以找到解释 53.26%/53.72% 的可行组合。E026 允许按每个历史词自由选权重的可行解为 73.16%/80.28%。因此在同一指标上既有分组造成的表示损失，又有从可见数据选组的更大落差。一次累计组质量和值的充分统计量，再依据真实首读选组，与直接第二次重扫得到的最大相对 RMS 差为 2.01e−7，最大绝对差 2.63e−6。没有实测融合带宽或宣称这项代数性质能带来端到端收益。

共 256 篇独立训练文章，每篇 16 个训练查询，每个物理层四个 epoch，冻结 Huginn 与数据版本同 E020。远端 76.34 秒，卡时上限 360 秒。逐组误差、训练曲线、训练后读出参数和汇总见 `evidence/027/`。

```sh
PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/conditional_read.py ../looped-rope-quant/assets scratch/e001 scratch/control020-training.pt evidence/020/train_panel.json evidence/026/hull.jsonl ../looped-rope-quant/pg19.json evidence/027
```
