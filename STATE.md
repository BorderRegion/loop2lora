# 当前状态

目标是找到相对已知工作有实质增量、且有真实单卡收益的循环模型优化，最终用论文呈现。已建立 BorderRegion/loop2lora 私库。远程为单张 MTT S4000 48 GiB，MUSA 5.2，系统 Python 含 torch 2.11.0.post1。Huginn 固定发布 bb6621b65e90b6a4b9b29ef88dc83866d450470c；复用 WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3。远程独立工作目录为 /root/autodl-tmp/loop2lora，公共只读资产位于相邻 looped-rope-quant/assets。运行用 /usr/bin/python，PYTHONPATH 加相邻 hf4（Transformers 4.57.3）。

[E001](experiments/001-orbit/review.md) 的固定共享 rank-64 回归不及直接八轮，欧氏投影诊断的 KL 恢复也只有 8%。[E002](experiments/002-decode/review.md) 原生相符的连续 KV 路径上，128/512 token 前缀实测 16→8 的延迟比均约 1.86 倍。[E003](experiments/003-return/review.md) 的三种终端回写均未过筛查。[E004](experiments/004-ffn/review.md) 局部差分比普通缩宽权重好，但远输给原生 11 轮。[E005](experiments/005-initial/review.md) 孤立词型表有害。[E006](experiments/006-prefix/review.md) 深前缀有用，额外同篇拟合只有约 1.6% 的 KL 恢复。[E007](experiments/007-planes/protocol.md) 用同预算强基线测试 K/V 深度是否需要不同的对齐。全部候选尚未达到可写论文的证据标准。
