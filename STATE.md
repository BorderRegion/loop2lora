# 当前研究状态

目标是找到相对已知工作有实质增量、能在单卡实测的循环模型优化。已定位有任务价值的深度区间和可用延迟预算，试过的低秩代理尚未取得等质量墙钟加速。暂未写论文。

## 最影响下一步的三项结果

* 单请求 BF16 解码，16→8 真实 Core 从约 135/140 ms 降至 72/75 ms，对应 128/512 长度。16→4 零代理开销的拟合机会为 3.25–3.28×；8→4 则为 1.75–1.76×，要保住 1.5× 只剩 6.88–7.36 ms/token 给代理和调度。循环矩阵一次约 3.27 GB，512 长度的循环 KV 一次逻辑读取约 43 MB。[单卡基线](experiments/002-decode/review.md)
* 完整 ARC-Challenge 测试集 1,172 题，4/8/16/32 轮归一化正确率为 27.73%/35.75%/37.63%/37.97%。早中期有明确的任务能力差；选择题成绩尚不能外推到自由生成。[任务基线](experiments/016-arc-depth/review.md)
* Ouro 的真实 32K 单词解码，校正缓存布局后完整四轮、原生三轮和四轮单锚点 512 远词分别 190.20/142.99/124.18 ms。选块有 1.53× 实测速度，跨两书的教师 KL 0.0573/0.0742，未到 0.02 门槛。要保住 1.3× 还有 22.13 ms/token 用于恢复质量；1.5× 只余 2.62 ms。固定预分配仍占约 24 GiB。[真长文质量](experiments/037-natural-decode/review.md) · [缓存布局](experiments/038-cache-layout/review.md)

[E019](experiments/019-control/review.md) 用八轮教师逐词优化 32 个坐标。原生四轮/六轮 KL 0.4035/0.1122，末端校正 0.1142，第二轮前注入一次 0.0831，同一控制在后三轮持续注入为 0.0726。坐标来自整篇教师损失。[E020](experiments/020-causal-control/review.md) 用独立训练分区的 24,576 个位置学习从可见状态预测控制。开发集上首轮一次控制 0.3490，原生四轮 0.4048，原生五轮 0.2331；逐轮非线性 0.3129，普通可合并 LoRA 0.3166。停止该策略的搜索。[E021](experiments/021-control-transfer/review.md) 在 64 个独立预测位置固定历史，只用当前教师求理想坐标，KL 0.1167，原生六轮 0.1103。用早期状态找训练供体后直接移植，KL 0.5630，高于原生四轮 0.3415。已关掉该查表方案。

[E022](experiments/022-shortlist-bound/review.md) 在 WikiText 官方 test、PG-19 上，四轮 top 32 覆盖 98.63%/98.98% 的八轮首选词，但即使赋予它们精确教师概率，剩余 KL 仍有 0.1378/0.1424，原生六轮是 0.1188/0.1296。关闭只改这 32 个候选以恢复六轮分布的路线。[E023](experiments/023-gate-curvature/review.md) 将四个真实 FFN 的局部二阶门响应投影到同一候选，开发首选词一致率 63.54%，与只用一阶信号持平，原生五轮为 72.01%。已核查 BF16 同分处理，停止该候选读出。

[E024](experiments/024-internal-gates/review.md) 补齐可合并的全 Core 秩八 LoRA，开发 KL 为 0.26871，相同训练预算下再加一阶/二阶门校正为 0.26860/0.26894。内部二阶分支关闭。[E025](experiments/025-merged-frontier/review.md) 将常规 LoRA 真正合并，对独立 WikiText 的真实词 NLL 优于原生五轮 0.077，跨到 PG-19 却落后 0.037，未触发 ARC 与计时。

[E026](experiments/026-value-hull/review.md) 测出只保留第四轮 V、任意因果重路由能恢复的真实第八轮注意力变化。WikiText 的可行解/上限为 73.16%/79.23%，PG-19 为 80.28%/86.73%。[E027](experiments/027-conditional-read/review.md) 的一次读充分统计量与显式二次重读在实际数据上吻合，但每头只用本头查询及首读预测反馈，解释率仅 10.56%/4.99%。同八组看教师选择系数可以达到 53.26%/53.72%。停止该局部反馈的内核和调参。

[E028](experiments/028-ouro-frontier/review.md) 在 Ouro-1.4B 的八个预选物理层，第二轮 V 任意重选得到四轮注意力变化的 83.61%–89.10%（WikiText）和 86.87%–93.25%（PG-19），四轮真实路由只到 44.06%/42.50%。二轮到四轮真实词 NLL 分别从 4.029 降到 3.304、3.277 降到 2.871。单请求 BF16 的每轮权重/KV 交点在 12,544 个位置，32K 时四轮缓存占 24 GiB，恰好减半历史实际读取的逻辑字节机会约 1.56×。固定发布权重只在远端 `assets/ouro`，Ouro 独立用 Transformers 4.55.0。

[E029](experiments/029-deferred-feedback/review.md) 冻结 Huginn 学到的八组，完整第四轮末状态补充选组得到 9.87%/3.91%，低于原局部反馈 10.56%/4.99%。即使读第八轮末状态，同宽预测器也只达 11.25%/5.47%，不再为此读出调参。

[E030](experiments/030-history-identity/review.md) 把 Ouro 中间轮旧 V 换成外篇同位置的 V，同时保留本篇首词和当前词。第 6、15、18 个物理层上，完整本篇历史的最优解释率比两个外篇控制中更强者至少高逾 20 个百分点，两个语料均成立；第 0 层同一优势至多 4.6 点。聚合后未达到两语料均高 15 点的预设门槛。不要用共享字典拟合得好或首层结果推断整个模型都可省去历史。

[E031](experiments/031-ouro-decode/review.md) 在两种后端中按较快的完整臂比较，Ouro 四轮历史减半的受控实测为 1.002×（512）、1.232×（16K）、1.373×（32K）。32K 的 192.38→140.11 ms，若要保住 1.3×，额外机制只余 7.87 ms/token；只跑两轮为 96.76 ms。长前缀使用已知可合并的重复数据，未取得自然文本等质量加速。强压缩也是现有基线；32K 从 0.5 位 KV 有效载荷再减半，在 BF16 权重账本只余 1.038×。[字节复算](evidence/028/bytes.json)

[E032](experiments/032-layer-history/review.md) 在各臂读槽相同的自然文本上，用 E030 的排名给层 6/15/18 加完整读、从 0/3/23 减完整读，导致两组教师 KL 相对均匀安排恶化 26.7%/35.7%，停止这套调度。仅把均匀相邻锚点的遗漏质量和值补回，在 WikiText 降 KL 43.1%，PG-19 只降 4.0%，未过跨语料门槛。

[E033](experiments/033-paired-history/review.md) 八个远端配对样本的固定差分在探索面板把普通采样 KL 从 0.06589/0.05058 降到 0.03274/0.02488。[E034](experiments/034-independent-read/review.md) 用 16 篇新文本找到更强的只校正远端质量对照，KL 0.0282/0.0431，固定差分为 0.0472/0.0526。8 对交换检索中所有方法的无约束首词均为 16/16。按预案不为固定 V 差分或拟合系数开发内核。

[E035](experiments/035-scan-frontier/review.md) 在同一 1,024 词面板，双全读加 256 个远词 KL 0.0058/0.0053，单全读加 512 个为 0.0045/0.0043，单全读加 256 词并作质量补偿为 0.1084/0.1168。32K 流量估计与 1,024 词质量必须分开。[E036](experiments/036-prefill-dependencies/review.md) 两本真实 32K 书上，只求一个末词时每头 512 个远词的反向依赖在两层内已覆盖全篇。精确按图删行的整次预填算术比为 1.01409/1.01422×，停止该内核。

[E037](experiments/037-natural-decode/review.md) 两本 32K 原书各追加 63 词，所有方法共用同一真实四轮预填。动态选 512 个远词 KL 0.0573/0.0742，等宽窗口 0.0984/0.3702，原生三轮 0.0341/0.0278。动态选块比普通窗口好，却没有通过 KL 0.02。[E038](experiments/038-cache-layout/review.md) 同一书两种布局的 32 个位置 KL 全为零，完整四轮 329.11→190.20 ms，选块 158.98→124.18 ms。

[E039](experiments/039-token-budget/review.md) 当完整四轮时延除以 1.3，稀疏臂 63 词允许 21 个转完整。事先知道教师 KL 的择词在冻结预测表上得到 0.01128/0.01859，第二本至少需精准挑中 20 个。1.5× 下两本即使最优也不过门槛。[E040](experiments/040-visible-risk/protocol.md) 检验首轮已见的遗漏注意力质量能否在线选中这些位置。

## 已复盘的分支

| 分支 | 证据和决定 |
|---|---|
| 全局轨迹外推、终端修正 | 固定 rank-64、终端代理、逐通道真实残差外推均没有打赢相同预算的直接推理。[E001](experiments/001-orbit/review.md) · [E003](experiments/003-return/review.md) · [E009](experiments/009-residual/review.md) |
| 部分非线性、热启动 | 局部差分拟合比普通回归有效，但远输给相似权重预算的原生十一轮。孤立词型状态无优势。[E004](experiments/004-ffn/review.md) · [E005](experiments/005-initial/review.md) |
| 前缀与缓存 | 深前缀有收益，其中晚 V 较重要。额外同篇回归只恢复约 1.6% KL；用浅轮线性拟合深缓存没有超过简单末面复用。[E006](experiments/006-prefix/review.md) · [E007](experiments/007-planes/review.md) · [E008](experiments/008-cache-write/review.md) |
| 权重精度与跨轮增量 | 对状态变化读低位权重，在八本 PG-19 书上也胜过固定三位。四位十一轮却达到相当质量，权重读只差约 1.1%。发布深度 32 轮处也有更便宜的普通基线。[E010](experiments/010-weight-span/review.md) · [E011](experiments/011-precision-switch/review.md) · [E012](experiments/012-unscaled/review.md) · [E013](experiments/013-frontier/review.md) |
| 跨词信息 | 给定未来路由和值，加法分解可解释 90.7% 的注意力输出变化。实际可得历史只能解释约 10.2%，等宽的普通前缀均值同样达到 10.2%。[E014](experiments/014-readout/review.md) · [E015](experiments/015-causal-readout/review.md) |
| 固定路由的多步折叠 | 固定路由并保留各模拟轮的低维值可一次读历史。代数核查通过，真实冻结 Huginn 上四次 Core 加四步传播 KL 0.48088，原生四轮 0.40482，六轮 0.11916。关闭该线性代理。[E017](experiments/017-folded-history/review.md) · [E018](experiments/018-graph-fold/review.md) |

## 接续环境与证据

私库 BorderRegion/loop2lora。远程目录 /root/autodl-tmp/loop2lora，S4000 48 GiB GDDR6，MUSA 5.2，系统 /usr/bin/python，torch 2.11.0.post1。Transformers 4.57.3 使用相邻只读的 looped-rope-quant/hf4。公开 Huginn 固定 bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw 固定 b08601e04326c79dfdd32d625aee71d232d685c3，ARC-Challenge 固定 210d026faf9955653af8916fad021475a3f00453。默认语言建模筛查用 32 篇校准、16 篇按文章分开的开发文本。已有多轮选择复用同一开发集，跨语料与任务结论按具体实验判断。已有研究边界见 [PRIOR.md](PRIOR.md)。
