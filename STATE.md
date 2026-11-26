# 当前状态

目标是找到相对已知工作有实质增量、且有真实单卡收益的循环模型优化，最终用论文呈现。已建立 BorderRegion/loop2lora 私库。远程为单张 MTT S4000 48 GiB，MUSA 5.2，系统 Python 含 torch 2.11.0.post1。Huginn 固定发布 bb6621b65e90b6a4b9b29ef88dc83866d450470c；复用 WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3。远程独立工作目录为 /root/autodl-tmp/loop2lora，公共只读资产位于相邻 looped-rope-quant/assets。运行用 /usr/bin/python，PYTHONPATH 加相邻 hf4（Transformers 4.57.3）。

[E001](experiments/001-orbit/review.md) 的固定共享 rank-64 回归不及直接八轮。[E002](experiments/002-decode/review.md) 实测 16→8 解码机会约 1.86×。[E003](experiments/003-return/review.md) 终端回写未过筛。[E004](experiments/004-ffn/review.md) 局部差分远输给原生 11 轮。[E005](experiments/005-initial/review.md) 孤立词型表有害。[E006](experiments/006-prefix/review.md) 额外同篇回归只有约 1.6% KL 恢复。[E007](experiments/007-planes/review.md) 原生浅前缀 KL 0.1246，真实深前缀晚/晚为 0.0563。[E008](experiments/008-cache-write/review.md) 只用浅前缀时，统一末面为 0.080883，头内回归没有可靠增量。[E009](experiments/009-residual/review.md) 逐词局部残差外推和半径校正未达到原生十轮。文章级筛查已重复使用同一验证面板。独立语料、任务质量及自由生成仍待发现正向候选后验证。

[E010](experiments/010-weight-span/review.md) 保留真实非线性与全部 KV，四个锚点读量化权重残差。单纯保留锚点乘积明显好于直接跳过，但不及固定三位。[E011](experiments/011-precision-switch/review.md) 的通道缩放降低四位质量。[E012](experiments/012-unscaled/review.md) 的强四位锚点加两位变化量在 PG-19 复现了对固定三位和四位十轮的精度优势。[E013](experiments/013-frontier/review.md) 补齐位宽与深度对照后，普通四位十一轮在两组文本上都有相当的精度，权重字节差仅约 1.1%。32 轮方案也在更便宜的普通模型后面。该系列在数值筛查止步，未开发内核。

[E014](experiments/014-readout/review.md) 把锚点后注意力变化分成路由与值的贡献。已知真实未来输入时，加法分解可解释 90.7% 的输出变化；给真实查询、固定 K/V 的一阶展开为 27.3%。[E015](experiments/015-causal-readout/review.md) 用真实可得历史只能解释 10.2%，简单前缀均值达到同样数值。这种历史方向外推到此停止。

[E016](experiments/016-arc-depth/review.md) 已完成 ARC-Challenge 全部 1,172 题的原生任务基线。4、8、16、32 轮归一化正确率依次为 27.73%、35.75%、37.63%、37.97%。早中期更适合验证真正改变答案的代理。题集不用于校准。[E017](experiments/017-folded-history/review.md) 验证了一种机制，固定锚点路由，把同一历史词多个模拟轮的低维值按列合并，一次读取历史并显式折入自注意力项；保留多跳传播。CPU 与逐轮参考误差 2.22×10⁻¹⁶。尚待用冻结 Huginn 数据检验真实代理，比对固定上下文与相同预算的原生真轮。等质量墙钟加速仍未获得。
