# 当轮门值确可给出局部弯曲，候选读出未拿到一个真实循环的决策收益

16 篇开发文本，1,536 个位置。原生四、五、六轮的八轮教师首选词一致率分别为 63.41%、72.01%、79.04%。仅以候选分数训练的读出为 63.67%，添加原生二、三轮 Coda 的 logits 后为 63.48%。四层 FFN 的输出与一阶差分得到 63.54%，加入冻结 FFN 沿实际输入位移的二阶差分后仍为 63.54%，逐文章配对差为 0.00 个百分点，自助 95% 区间约 [−0.65,+0.65] 个百分点。包含较昂贵 Coda 轨迹的组合为 63.28%。二阶臂修正了 21 个原本错误的位置，也破坏了 19 个原本正确的位置；多跑一轮则修正 198 个、破坏 66 个。停止此候选输出投影和内核开发。

程序的原生四轮状态逐元素吻合。用真正把外推输入交给完整冻结 FFN 的独立计算核对，四个物理层二阶输出的相对 RMS 差为 1.7%–2.9%，包含 BF16 各自的舍入路径。首轮审计还发现 topk 对并列值取出的第一项和全词表 argmax 在 28 个位置不同。主结果按词表 ID 较小者优先处理所有并列，包括第 32 名边界，并核对原生四轮的改动计数为零。第一次原始结果亦保留供核查。两次作业合计约 95 秒，上限 300 秒。

训练固定 Huginn 与 WikiText-2 原始版本，256 篇 train，与 E020 相同。设定、逐文章指标、每个位置的各臂选词、教师与真实标签、六个 epoch 训练曲线和五个小读出见 `evidence/023/`。运行命令如下。

```sh
PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/gate_curvature.py ../looped-rope-quant/assets scratch/e001 evidence/001/panel.jsonl scratch/control020-training.pt evidence/020/train_panel.json evidence/023-canonical
python3 scripts/report.py evidence/023-canonical/ranking.jsonl --reference native4
```
