# 已查先例

2026-11-26 按冻结主干、跨多轮直接替代、上下文/KV 依赖、等实付 Core 预算四项比对。以下记录查证到的交集，后续随实际有效机制继续查重。

| 工作 | 已覆盖的机制及本实验的对照 |
|---|---|
| [Huginn](https://arxiv.org/abs/2502.05171) | 直接降低深度、跨轮缓存复用、收敛早退均已有。原生等实付深度必须比较。 |
| [LoopFold](https://arxiv.org/html/2610.35556v1) | 已有基于早期差分的预测、共享线性映射与跨深度并行，联合训练后仍执行并行 Core。一次外推或线性预测本身已有先例。 |
| [LoopFormer](https://arxiv.org/abs/2602.11451) | 用步长调制与一致性训练构造不同深度轨迹。 |
| [Late Entry](https://arxiv.org/abs/2611.24576) | 跳过早轮、深历史 KV 和补全验证。全深度教师前缀和自己生成的锚点前缀要分开。 |
| [WISE](https://arxiv.org/abs/2609.27373) · [LLA](https://arxiv.org/abs/2607.15456) | 稀疏支撑复用及跨轮 KV 低秩压缩。两者仍计算后续注意力。 |
| [TaylorSeer](https://arxiv.org/abs/2503.06923) | 扩散模型已利用有限差分预测未来特征，时间外推应作为对照。 |
| [Rethinking at Fixed Points](https://arxiv.org/abs/2610.06833) | 终端 KV 分享、用蒸馏学生预填已有。 |
| [TAPS](https://arxiv.org/abs/2609.36653) | 已在 Huginn/Ouro 按更新中的持续进展与波动调整步长，并测试固定步长。全 Core 上只改一个松弛系数已被覆盖。 |
| [ICC](https://arxiv.org/abs/2505.05829) · [Chipmunk](https://arxiv.org/abs/2506.03275) | 扩散模型已有锚点输出加低价当前修正、通道感知权重 SVD，以及利用当前变化选取稀疏列更新。不能把锚点差分恒等式或部分神经元刷新作为新发明。 |
| [FLAP](https://arxiv.org/abs/2312.11983) · [SparseGPT](https://arxiv.org/abs/2301.00774) | 结构化神经元删除、输出补偿、按校准数据重构删减后的权重已有先例。E004 设置同宽、同样本普通绝对激活回归对照。 |
| [SkipBERT](https://aclanthology.org/2022.acl-long.503/) · [Huginn 原生热启动](https://huggingface.co/tomg-group-umd/huginn-0125) | 离线预计算局部词组浅层状态与在线以上一个词的末状态热启动已有。E005 检验不同前缀的词型对齐和真实 prelude 条件下的状态误差。 |
| [CLaSp](https://aclanthology.org/2025.acl-long.1525/) | 已使用特定上下文完整验证阶段的隐藏状态动态优化跳层草拟路径。E006 需区分每请求路径选择、深前缀本身与用预填配对状态拟合跨轮变化的额外贡献。 |
| [RIPE](https://arxiv.org/abs/2610.34436) · [KV error](https://arxiv.org/abs/2610.41825) · [Feedback Transformer](https://arxiv.org/abs/2002.09402) | 跨轮缓存面替代、分别评价 K/V 扰动、低层读取以往位置的深层表示均有先例。E007 比较冻结模型在相同短解码预算下的键和值深度配对，须优于既有深前缀同轮配对。 |
| [KV Prediction](https://arxiv.org/abs/2410.08391) · [River-LLM](https://aclanthology.org/2026.acl-long.1746/) | 已有小模型预测大模型提示 KV、早退后生成缺失 KV。LLA 接受全部循环后压缩。E008 的候选只取同一冻结模型已执行的浅轮，词提交时由头内深度响应合成历史用缓存；不能以“预测 KV”本身主张创新。 |
| [Hard to Remove, Cheap to Replace](https://openreview.net/forum?id=AMWKs1d4Je) | 已公开冻结通用 LLM、用紧凑代理替换敏感层的同期投稿。检索页和论坛编号已核对，原文受站点访问限制；仅凭低秩替代不能主张新颖性。 |
| [Loop Behind 作者发布](https://huggingface.co/blog/XijieGong/loop-behind-rethinking-where-extra-loops-pay-off-i) · [WaveFront](https://arxiv.org/abs/2609.23033) · [LoopCache](https://arxiv.org/abs/2611.24301) | 浅读出后延迟完成历史词循环、跨位置批处理与按循环验证已有。不能把深前缀有效或时间轴重排本身作为贡献。 |
| [Trajectory GPTQ](https://arxiv.org/abs/2609.30820) · [LoopQuant](https://arxiv.org/abs/2610.16368) | 冻结循环模型的低比特权重、跨轮校准、注入算子敏感性及按轮分配激活精度已有。 |
| [Ditto](https://arxiv.org/abs/2501.11211) · [ICC](https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_Accelerating_Diffusion_Transformer_via_Increment-Calibrated_Caching_with_Channel-Aware_Singular_Value_Decomposition_CVPR_2025_paper.pdf) · [CacheQuant](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_CacheQuant_Comprehensively_Accelerated_Diffusion_Models_CVPR_2025_paper.pdf) | 利用步间增量、用低价算子计算输入差分和联合缓存量化已有。下一步要单独验证当前词收集的权重残差乘积能否在多个输入方向上复用，并与单锚点加差分和相同位宽对照。 |
| [A Tilted Bowl Is Not a Slippery Slope](https://arxiv.org/abs/2609.39277) · [LoopSkim](https://arxiv.org/abs/2611.19896) | 先低精度迭代再用高精度末轮修正、基于共享 Gumbel 的跨深度抽样验证已有。不能单独作为新机制。 |
| [Architectures and KV Replay](https://arxiv.org/abs/2611.19446) | 作者已训练带周期性注意力锚点的循环混合架构，也研究不同轮次读取同一组 KV。冻结模型里每次重用 K/V 的当前查询响应及其可折叠近似需额外检验。 |
| [Fast Transformers with Clustered Attention](https://arxiv.org/abs/2007.04825) · [WISE](https://arxiv.org/abs/2609.27373) | 复用近邻查询的注意力、早期选出支撑后继续重算其中的权重均已有。E017 测的是同一锚点路由一次汇集历史词多个模拟深度的低维值。单独的线性注意力或固定路由不构成新颖性。 |
| [MoDr](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8a81180649011d1690e05c68bfeaa57c-Abstract-Conference.html) · [LoopFold](https://arxiv.org/html/2610.35556v1) | Huginn 上 LoRA 分支与可学习路由已有；预测后并行跑真 Core 并用刚得到的结果校正也已有。E019 检验只生成一次、输入每个后续真实非线性的低维控制，与一次注入、终端和普通内部适配比较。 |
| [Looped Transformers under the Jacobian Lens](https://arxiv.org/abs/2609.01924) | 已在 Ouro 和 Huginn 用跨轮干预研究可写入的概念以及作用的轮数。E019–021 的特定问题是恢复被省略的深度在自然文本上的下一词分布，以及从线上可得信息预测这项干预的能力。仅展示干预影响输出已有先例。 |
| [What Sets the Serving Speed of Looped Language Models?](https://arxiv.org/abs/2611.05150) · [Continuous Depth Batching](https://arxiv.org/abs/2608.09444) | 原始模型的调度、缓存与算子开销，以及固定前后端限制端到端加速已有实测。E002 数值是本卡本实现的机会估算；若有质量合格的候选，应在同等后端下计时。 |
| [Revisiting the Architectures like Pointer Networks](https://aclanthology.org/2023.findings-acl.805/) · [DeLTa](https://aclanthology.org/2025.uncertainlp-main.26/) | 词表候选分区、逐词重打分和从若干层预测 logits 轨迹均已有先例。E022 先量化冻结循环模型的额外深度在候选相对顺序、候选总质量和尾部相对概率上分别贡献多少。 |
| [FFN Key-Value Memories](https://arxiv.org/abs/2012.14913) · [TaylorSeer](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_From_Reusing_to_Forecasting_Accelerating_Diffusion_Models_with_TaylorSeers_ICCV_2025_paper.pdf) | 分解 FFN 对候选词的贡献以及在重复模型特征上作差分外推均已有。E023–024 用第三、四轮真实上投影构造同一冻结 SwiGLU 在外推输入上的二阶差分，同候选的普通外推或同物理层的一阶信号必须作对照。 |
| [ResidualQuant](https://arxiv.org/abs/2610.10381) · [ZipFusion](https://arxiv.org/abs/2610.33719) · [AnchorKV](https://arxiv.org/abs/2611.00117) | 跨轮低位残差、无损解压与注意力融合、从隐藏锚点无损重算 KV 均已有。相邻 looped-rope-quant 仓库另有跨轮 INT4 精确码流的实测，此处不重新开展同一条缓存编码路线。 |
| [Normalized Attention Without Probability Cage](https://arxiv.org/abs/2005.09561) · [End-To-End Memory Networks](https://arxiv.org/abs/1503.08895) | softmax 注意力的值凸包限制、多跳条件读内存都是已知机制。E026 允许每个因果查询、每个头自行重选旧值权重，以冻结 Wₒ 的输出距离给将来每轮注意力的恢复比例设上下界。 |
| [LoopKV](https://arxiv.org/abs/2611.04137) · [LoopVQ](https://arxiv.org/abs/2611.05304) · [Looped CED](https://arxiv.org/abs/2611.13378) | Ouro 上按层及轮次分配精度或共享 KV、沿循环轴联合矢量量化，已有真实长文服务测量。训练非对称编码器/解码器并隔离产生全局 KV 的循环也已有。E028 的短文凸包测量只回答冻结旧 V 的表示上限；任何长文方案都需要对比已压缩的执行路径。 |
| [On Identifiability in Transformers](https://arxiv.org/abs/1908.04211) · [StreamingLLM](https://arxiv.org/abs/2309.17453) | 不同注意力系数能给出相同输出、保留初始位置可稳定流式注意力，这两点已有研究。E030 对同一冻结循环模型保持真实目标、每个查询的可用词数和位置一致，更换来源文档，以分开具体历史值与共享几何自由度对跨轮重构的贡献。 |
| [WISE](https://arxiv.org/abs/2609.27373) · [ResKV](https://arxiv.org/abs/2607.29591) · [MagicPIG](https://arxiv.org/abs/2410.16179) | 已有早轮找块、晚轮真实重算块内路由，重建被省略的 softmax 分子/分母，以及重要性采样注意力。E032 实验的额外信息仅为当前查询在同一物理层上次全读的遗漏质量和值。E033 直接以成对历史样本观测两轮的 K/V 变化，须对比普通重要性采样、没有动态修正的锚点补偿和块级保留。 |
| [Efficient Attention via Control Variates](https://arxiv.org/abs/2302.04542) | 已用控制变量解释和改进随机特征注意力。控制变量这一思想已有先例。E033/034 检验的是冻结循环模型同一物理层的两次实际访问，在同一批真实历史词上作配对估计，并利用已精确读过的上轮远端均值。其额外作用必须超过只更新远端质量的方案。 |
| [LazyLLM](https://arxiv.org/abs/2407.14057) · [FlashLoop](https://arxiv.org/abs/2609.29812) · [WISE](https://arxiv.org/abs/2609.27373) | LazyLLM 随生成步选择哪些历史词要计算，FlashLoop 跨循环按状态变化稀疏更新，WISE 从早轮取得后续块支撑。E036 仅问给定一个具体稀疏图和末端输出时，反向追踪结构依赖能省掉多少必要算术，与常规执行同一张图比较。 |
| [Quest](https://proceedings.mlr.press/v235/tang24l.html) · [TokenSelect](https://aclanthology.org/2025.emnlp-main.1079/) · [Transformers KV cache](https://huggingface.co/docs/transformers/v4.55.4/kv_cache) | 按当前查询选择缓存页、利用相邻查询相似性复用所选位置、以预留的固定形状执行均有先例。E037/038 量化简单基线在真实循环模型上不同寻址和布局的质量、时延差别。仅重复跨词选块或固定形状无法作为新贡献。 |
| [DuoAttention](https://arxiv.org/abs/2410.10819) · [RazorAttention](https://arxiv.org/abs/2407.15891) · [WISE](https://arxiv.org/abs/2609.27373) | 用少数检索头保留全历史，以及用多轮发现工作集都已有。E041 在自然 Ouro 长前缀上把相同的 24 次晚轮全读给不同物理层或整个第二轮，同时以普通加宽选块为对照。静态分配本身不能用作独创性结论。 |
| [Prism Attention](https://arxiv.org/abs/2610.22985) · [LatentIndex](https://arxiv.org/abs/2610.04635) · [Reuse Transformers](https://arxiv.org/abs/2110.06821) | 跨层复用并细化候选、共享连续索引表示再由每层选择、复用多个注意力头的已有得分均有先例。若做跨循环索引，必须指出循环结构提供了哪些可独立验证的新信息。 |
| [COBS](https://arxiv.org/abs/2607.09052) · [Lost in a Few Heads](https://arxiv.org/abs/2611.21917) · [Multipole Attention](https://arxiv.org/abs/2506.13059) · [SparQ](https://arxiv.org/abs/2312.04985) | 当前真实块质量、其累积量近似、按校准输出梯度找盲头，以及少量精读配合其余聚类或平均贡献均有先例。E042 在权重共享、逐词真实解码的 96 个层轮位置比较与这些机制相关的基本对照；不把普通块索引或均值补偿作为创新。 |
| [Sparse Transformer](https://arxiv.org/abs/1904.10509) · [BigBird](https://arxiv.org/abs/2007.14062) · [MagicPIG](https://arxiv.org/abs/2410.16179) | 结构化稀疏连接、随机连接与经概率修正的注意力抽样已有。E043 保持初次排名、首轮样本、每轮抽样边际和读取数，单独检验冻结模型四次访问之间的互补性；对固定场的未归一化求和恒等式不等于保留真实整模型轨迹。 |
| [RULER](https://github.com/NVIDIA/RULER) | 长上下文检索、追踪变量和聚合已有公开任务。E045 用同一道自然引文分别匹配和错配原书，以确认答案是否依赖上下文；这 16 题不能替代标准多跳评估。 |
| [What Matters in Transformers?](https://arxiv.org/abs/2406.15786) · [Attention Is All You Need But You Don’t Need All Of It For Inference](https://arxiv.org/abs/2407.15516) | 在冻结模型中分别跳过注意力和 FFN 子层已有。E047 带真实四轮预填、以同宽低成本三轮解码为对照，检验两次中间 FFN 的置零或原输出复用是否值得在 32K 循环解码上进一步投入。 |
| [Late Entry](https://arxiv.org/html/2611.24576v1) · [LoopFold](https://arxiv.org/abs/2610.35556) · [KV Replay](https://arxiv.org/abs/2611.19446) | 深历史令较少的当前词迭代仍有效，以及预测后并行运行原循环，均有先例。E049 对同一起始状态实际执行不同历史深度的响应并对可达词表分布设凸界；简单读末轮缓存不作为新颖性依据。 |
| [Jump to Conclusions](https://arxiv.org/abs/2303.09435) · [ShortGPT](https://aclanthology.org/2025.findings-acl.1035/) | 跨层仿射短接和按状态相似度删层已有。E050/051 用请求自己的已付前缀训练配对边界，由实际末轮消费；要把拟合的作用与晚历史本身、仅改变三个真实循环的深度地址分开。 |
| [The Unreasonable Ineffectiveness of the Deeper Layers](https://arxiv.org/abs/2403.17887) · [A Mechanistic Analysis of Looped Reasoning Language Models](https://arxiv.org/abs/2604.11791) | 按层间相似度寻找可省的连续深度，以及研究循环内不同物理层的轨迹均已有。E052/053 检验以本请求已写出的跨轮信息挑选跳过 24 层的位置，与显式整轮边界和等成本中点相比，下一词分布能否受益。 |
| [Loop Behind 作者技术报告，2026-11-24](https://huggingface.co/blog/XijieGong/loop-behind-rethinking-where-extra-loops-pay-off-i) | 在 Dory/Huginn 上已直接把当前词深度与历史 KV 深度解耦，把后续轮改为随新词并行执行。作者在 Ouro-1.4B Base 上观察到两种模型家族的效果有别。读深历史、跨词延后计算本身均已有先例；E049/051 在长篇 Ouro 上的分解适合作对照。 |
| [SkipDecode](https://arxiv.org/abs/2307.02628) | 令逐词深度单调以避免补算历史 KV 已有。E054 将可读性落实到循环深度和物理层的具体地址集合，对非连续的三轮路径与常规早退路径共同计算冻结逐词表上可达的质量、时间界。单调性本身已有先例。 |
| [How to Loop Your Transformer](https://arxiv.org/abs/2610.40325) · [Reusing Attention](https://arxiv.org/abs/2110.06821) | 独立循环注意力或 MLP 的训练布局、跨层复用注意力权重均有先例。E055 冻结已训练 Ouro，复用当前词已计算的首轮注意力输出残差，考察保留两轮完整 FFN 是否足以恢复最终输出。 |
| [Depth-Attention](https://arxiv.org/abs/2606.05014) · [Looped Latent Attention](https://arxiv.org/abs/2607.15456) | 在历史词写入时做深度方向的值混合、把跨轮 K/V 轨迹编码为低维表示均已有。E056 在新查询到达后比较每个历史词的两份表示，专门比较独立的路由/值混合与额外的同词联合变化。不能仅以沿深度混合本身主张创新。 |
| [WaveFront](https://arxiv.org/abs/2609.23033) · [LoopSpec](https://arxiv.org/abs/2609.17184) · [LoopCache](https://arxiv.org/abs/2611.24301) | 跨词、跨循环合批草稿与验证，使用多个深度的预测，以及令同时更新的词分享循环 KV 工作集均有先例。E059 只测当前词的 h1 能否利用与上一词验证同拍的末轮读取显著超越普通两轮草稿。 |
| [KV Prediction](https://arxiv.org/abs/2410.08391) · [Rethinking at Fixed Points](https://arxiv.org/abs/2610.06833) · [CacheBlend](https://arxiv.org/abs/2405.16444) · [ProphetKV](https://arxiv.org/abs/2602.02579) | 学生构建提示缓存、固定点循环模型的蒸馏预填、选择性重算已有 KV 以及基于查询选择恢复位置均有先例。E060/061 计算的是冻结 Ouro 强基线上的整请求物理预算；普通融合注意力和延迟分项本身不构成新算法。 |
| [SwiftKV](https://aclanthology.org/2025.emnlp-main.1306/) | SingleInputKV 让多个晚层从一个浅层状态写提示 KV，结合模型蒸馏及 AcrossKV。E063 的对照使用单一冻结早层输入。待检验的增量是在循环模型中取上轮同一物理层的状态，并用同位置真实跨轮位移来校正；还须优于直接多算几层。 |
| [DiTFastAttn](https://proceedings.nips.cc/paper_files/paper/2024/hash/0267925e3c276e79189251585b4100bf-Abstract-Conference.html) · [Re-ttention](https://openreview.net/pdf?id=GMvRmyunw4) · [DELTA](https://aclanthology.org/2026.findings-acl.558/) · [Lean Attention](https://www.microsoft.com/en-us/research/uploads/prod/2024/05/Lean_Attention___arxiv_version.pdf) | 缓存全注意力与稀疏注意力的输出差、共享归一化比例与遗漏贡献、跨层沿用支撑，以及分区注意力的精确归并均有先例。E065 测旧远区的质量和均值能否随已读远区共同变化；候选必须与前两种残差校正在完全相同的支撑和稠密锚点上直接比较。 |
| [Top-Theta](https://arxiv.org/abs/2502.08363) · [InfiniteHiP](https://arxiv.org/abs/2502.08910) · [Stratified Sparse Attention](https://arxiv.org/abs/2610.28441) | 校准阈值规避整行 topk、分层剪枝、确定性检索与补偿抽样已有。E068 用读数相等的首轮局部块目录，对照同支撑下的普通注意力与跨轮校正。 |
| [SpecPrefill](https://proceedings.mlr.press/v267/liu25g.html) · [FastKV](https://aclanthology.org/2026.findings-acl.1610/) | 草稿模型选取重要提示词、浅层保留全部词再让重要词向深层传播均已有。E069 对未入选历史仍保留同位置真实第一面，在入选处赋予成对准确的二至三轮历史，测混合缓存对后续四轮解码的作用。若进一步考虑丢弃未入选词，必须有相同保留率的普通剪枝对照。 |
| [ToMe](https://arxiv.org/html/2210.09461) · [MergeOver](https://arxiv.org/abs/2608.13141) · [SelKV](https://arxiv.org/abs/2607.16213) | 合并词并按词数计权、在循环权重共享视觉模型中保持合并布局、以及给合并 KV 作概率补偿均已有。E071 比较同一组真实深位置、直接按头回归和从同组实测代表恢复其余词的跨轮变化。 |
| [KVCOMM](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1a074a28c3a6f2056562d00649ae6416-Abstract-Conference.html) · [AlignPred](https://arxiv.org/abs/2610.17970) | 跨前缀按相似锚点插值 KV 偏移、按词与头或层做对齐预测均有先例。E072 对同一循环模型按较早的已深化词估计未深化词的深层回归残差，与相同边界上的普通回归比较。 |
| [DuoAttention](https://arxiv.org/abs/2410.10819) · [FlashLoop](https://arxiv.org/abs/2609.29812) · [WISE](https://arxiv.org/abs/2609.27373) | 按头区分完整读和流式窗口、按循环变化选活动词、复用稀疏键集合已有。E073/074 用上一轮或首轮的远区实测输出损失给后续查询选择全读或局部读，连续块未达继续线。 |
| [EVA](https://arxiv.org/abs/2302.04542) · [Scatterbrain](https://papers.neurips.cc/paper/2021/hash/9185f3ec501c674c7c788464a36e7fb3-Abstract.html) · [LT2](https://arxiv.org/abs/2605.20670) | 基于控制变量的全局注意力近似、稀疏与低秩分解及循环模型线性混合已有。E075 只检验首轮真实远区分区和与条件内容是否能校正后轮廉价汇总。 |
| [KQ-SVD](https://arxiv.org/abs/2512.05916) · [Looped Latent Attention](https://arxiv.org/abs/2607.15456) | 利用查询和键的乘积选择低秩方向、将已生成的多轮 K/V 编码为低维坐标已有先例。后续若检验两轮生成第三轮历史，关键增量须是避免形成昂贵的真实深状态，同时达到两轮实际请求上方有限预算内的输出质量。 |
| [RidgeFill](https://arxiv.org/abs/2611.09709) · [SPEED](https://arxiv.org/abs/2605.06105) | 冻结模型后用离线岭回归从分界层预测各晚层输入、用原 K/V 投影填充，以及只对解码词保留全深度可见性，分别已有直接先例。预测第三轮历史应与单边界回归、普通截断、现有历史共用及独立检索比较。 |
| [LowRAM](https://arxiv.org/abs/2611.07025) | 每头用 K 预测 V 并保存难预测位置的残差，另对跨层 K 做低秩压缩。头内拟合和低秩存储已有先例。此处待验的增量是用已算循环生成便宜且与后续读出相符的跨轮增量。 |
| [DropKV](https://arxiv.org/abs/2610.22130) · [FlashLoop 附录 D](https://arxiv.org/html/2609.29812v2) | 按删除单项的注意力输出扰动评分，以及按上一轮归一化隐藏状态变化挑选实算词，都有直接先例。E079 用两个已算循环，把当前块替换成较浅 K/V 并重新归一化，检验这种变化能否预测哪些行值得真正深化。对照包括相同查询的块删除扰动、注意质量及 FlashLoop 的行评分。 |
| [FlashInfer](https://arxiv.org/abs/2501.01005) · [FlexAttention](https://arxiv.org/abs/2412.05496) · [ContiguousKV](https://arxiv.org/abs/2601.13631) | 通用块稀疏/变长注意力内核规划，以及让连续块选择与 I/O 粒度匹配已有先例。E080/081 固定循环预填的实际刷新行，考察用现有稠密融合算子时，分散查询、矩形前缀和补齐的因果三角怎样影响同一模型的整请求。 |
| [LoopDuet，§2–3](https://arxiv.org/html/2611.07211v1) · [FlashLoop，附录 D](https://arxiv.org/html/2609.29812v2) · [FastKV](https://aclanthology.org/2026.findings-acl.1610/) | LoopDuet 已实现浅预填、完整末提示词与解码，并给出按物理层继承最后计算 KV 的定义。FlashLoop 已对 Ouro 后两轮稀疏更新、让未更新词复用原 KV，仅为活动词存放新内容。FastKV 研究浅层所有词参与、入选词继续向深层传播。E084 单独检验在相同因果词对与行数约束下，更换每八层的刷新地址能保留多少额外的续词分布。 |

本机 `loop-decode-lab`（3e187c8）研究 TaH2 早交付与调度，`looped-rope-quant`（b460b32）研究 Huginn 的量化缓存。此处复用已下载的公开资产。目前尚无可主张的新颖性结论。
