# 当前词确有可控制空间，同词供体的控制无法直接搬运

16 篇开发文章各随机取四个位置。固定全部历史为原生四轮，只干预某个当前词。64 个位置上，以八轮教师为参照，原生四、五、六轮 KL 为 0.34148、0.19507、0.11031。根据当前预测位置自己的教师分布求 32 个控制坐标，得到 0.11673，覆盖四至六轮差距的 97.2%。与六轮的配对 KL 差为 +0.00642，文章自助区间约 [−0.0229, +0.0319]。零控制与原生吻合，改动预测位置以后的表示，对当前完整预测的最大差均为零。可达性在固定历史上仍存在。教师坐标需要在线不可得的信息。

从 256 篇训练文章的 24,576 个位置按输入选取供体，56/64 个能找到完全相同的 token ID，64 个供体位置互异。按首轮状态余弦选取后直接移植控制，KL 达到 0.56302。错配供体为 0.61193，配对差的区间跨零；E020 已训练的首轮网络只干预当前词为 0.33452。相对于四轮，直接移植使 KL 增加 0.22154，95% 文章配对区间为 [+0.10497, +0.37375]。关闭按词和早期状态最近邻直接转移控制的分支。这里的单供体不代表所有可学习的条件分布，四个位置也不能代表整篇生成。

远程用时 136.99 秒，上限 300 秒，Huginn 和两个 WikiText 分区与 E020 相同。记录含每个供体及位置、每个对照的逐词结果、自助汇总与最终坐标，见 `evidence/021/`。

```sh
PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/control_transfer.py ../looped-rope-quant/assets scratch/e001 evidence/001/panel.jsonl scratch/control020-training.pt evidence/019/bases.pt evidence/020 evidence/021
python3 scripts/report.py evidence/021/transfer.jsonl --reference native4
```
