# 当前状态

目标是找到相对已知工作有实质增量、且有真实单卡收益的循环模型优化，最终用论文呈现。已建立 BorderRegion/loop2lora 私库。远程为单张 MTT S4000 48 GiB，MUSA 5.2，系统 Python 含 torch 2.11.0.post1。Huginn 固定发布 bb6621b65e90b6a4b9b29ef88dc83866d450470c；复用 WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3。远程独立工作目录为 /root/autodl-tmp/loop2lora，公共只读资产位于相邻 looped-rope-quant/assets。运行用 /usr/bin/python，PYTHONPATH 加相邻 hf4（Transformers 4.57.3）。

[E001](experiments/001-orbit/review.md) 的固定共享 rank-64 回归不及直接八轮。[E002](experiments/002-decode/review.md) 实测 16→8 解码机会约 1.86×。[E003](experiments/003-return/review.md) 终端回写未过筛。[E004](experiments/004-ffn/review.md) 局部差分远输给原生 11 轮。[E005](experiments/005-initial/review.md) 孤立词型表有害。[E006](experiments/006-prefix/review.md) 额外同篇回归只有约 1.6% KL 恢复。[E007](experiments/007-planes/review.md) 原生浅前缀 KL 0.1246，真实深前缀晚/晚为 0.0563。[E008](experiments/008-cache-write/review.md) 只用浅前缀时，统一末面为 0.080883，头内回归没有可靠增量。[E009](experiments/009-residual/review.md) 逐词局部残差外推和半径校正未达到原生十轮。文章级筛查已重复使用同一验证面板。独立语料、任务质量及自由生成仍待发现正向候选后验证。

[E010](experiments/010-weight-span/review.md) 保留真实非线性与全部 KV，四个锚点读量化权重残差。单纯保留锚点乘积明显好于直接跳过，但不及固定三位。两份两位码的参照本身损失大。[E011](experiments/011-precision-switch/review.md) 将四位和两位分开读取，普通通道缩放降低四位质量。E012 改用已验证的未缩放码，并和 10 次真实四位以及 13 次真实三位对比，加裁决后执行的独立 PG-19 书籍面板。模型量化的运行时间至此都只是数值模拟。
