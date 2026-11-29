# 实验索引

233 项实验按原编号排列，每项均有复盘和同号证据。232 项有单独的实验协议，E046 的计算假设随成本账本保存。表中标题反映该项实验当时的判断。项目收口时的结论以及后续强对照见阶段记录。[阶段记录](../STATE.md) · [证据与复现](../evidence/README.md) · [仓库首页](../README.md)

| 编号 | 研究主题 |
|---|---|
| E001–E027 | [Huginn 的轨迹拟合、输出校正与深度基线](#e001-e027) |
| E028–E053 | [Ouro 的跨轮历史、远词检索与单请求解码](#e028-e053) |
| E054–E076 | [长上下文的因果读取、预填和成本上界](#e054-e076) |
| E077–E112 | [32K 提示的局部刷新、检索质量与显存驻留](#e077-e112) |
| E113–E144 | [深轮候选、前馈写入与 ARC 选择题](#e113-e144) |
| E145–E161 | [提前验证、自由生成与候选词的启动时机](#e145-e161) |
| E162–E176 | [词表读出成本与按列补读低位权重](#e162-e176) |
| E177–E192 | [浅轮分差、低位观测与稳定首选词](#e177-e192) |
| E193–E206 | [局部动力学、闭式折叠与分支赔率上界](#e193-e206) |
| E207–E221 | [多请求混排、到达时钟与草稿来源](#e207-e221) |
| E222–E233 | [守约人数的归因、历史 KV 与显存边界](#e222-e233) |

<a id="single-request"></a>

## 第一阶段　单请求与冻结权重近似（E001–E206）

这一阶段检验用早期状态、低位权重或部分历史替代深轮的可行性，并记录独立的单卡解码、任务质量和 KV 容量对照。[E206 阶段复盘](206-branch-sensor/review.md)

<a id="e001-e027"></a>

### E001–E027　Huginn 的轨迹拟合、输出校正与深度基线

| 编号 | 实验复盘 | 协议 | 证据 |
|---|---|---|---|
| E001 | [全局低秩拟合与直接执行八轮的比较](001-orbit/review.md) | [协议](001-orbit/protocol.md) | [数据](../evidence/001/) |
| E002 | [单请求的可用延迟空间](002-decode/review.md) | [协议](002-decode/protocol.md) | [数据](../evidence/002/) |
| E003 | [终端回写未过筛查](003-return/review.md) | [协议](003-return/protocol.md) | [数据](../evidence/003/) |
| E004 | [局部回归大幅改善，等成本模型仍远好于它](004-ffn/review.md) | [协议](004-ffn/protocol.md) | [数据](../evidence/004/) |
| E005 | [词型不足以解释真实进入状态](005-initial/review.md) | [协议](005-initial/protocol.md) | [数据](../evidence/005/) |
| E006 | [深前缀和回归的贡献不同](006-prefix/review.md) | [协议](006-prefix/protocol.md) | [数据](../evidence/006/) |
| E007 | [深前缀有明显空间，单独更换 K 的深度几乎没有增量](007-planes/review.md) | [协议](007-planes/protocol.md) | [数据](../evidence/007/) |
| E008 | [浅末轮的单面复用已经解释深度混合的收益](008-cache-write/review.md) | [协议](008-cache-write/protocol.md) | [数据](../evidence/008/) |
| E009 | [相邻两轮在固定通道块中的可预测量太小](009-residual/review.md) | [协议](009-residual/protocol.md) | [数据](../evidence/009/) |
| E010 | [主要收益来自保留上一次残差乘积，瓶颈在两份码字的表示](010-weight-span/review.md) | [协议](010-weight-span/protocol.md) | [数据](../evidence/010/) |
| E011 | [通道重缩放拖累了强基线](011-precision-switch/review.md) | [协议](011-precision-switch/protocol.md) | [数据](../evidence/011/) |
| E012 | [强四位锚点上的差分在独立书籍上复现，需扣除少循环的竞争](012-unscaled/review.md) | [协议](012-unscaled/protocol.md) | [数据](../evidence/012/) |
| E013 | [加入四位十一轮后，十六轮方案的系统空间消失](013-frontier/review.md) | [协议](013-frontier/protocol.md) | [数据](../evidence/013/) |
| E014 | [固定查询读出丢失了可分解的两部分变化](014-readout/review.md) | [协议](014-readout/protocol.md) | [数据](../evidence/014/) |
| E015 | [仅凭过去轨迹未达到可部署信号门槛](015-causal-readout/review.md) | [协议](015-causal-readout/protocol.md) | [数据](../evidence/015/) |
| E016 | [ARC-Challenge 的明显能力增量在第四到第八轮](016-arc-depth/review.md) | [协议](016-arc-depth/protocol.md) | [数据](../evidence/016/) |
| E017 | [固定路由、更新低维值时，精确的因果折叠仍然成立](017-folded-history/review.md) | [协议](017-folded-history/protocol.md) | [数据](../evidence/017/) |
| E018 | [能折叠的跨词状态没有恢复这四轮的模型能力](018-graph-fold/review.md) | [协议](018-graph-fold/protocol.md) | [数据](../evidence/018/) |
| E019 | [真实非线性把同一组低维坐标带到了有用的方向](019-control/review.md) | [协议](019-control/protocol.md) | [数据](../evidence/019/) |
| E020 | [首轮能控制轨迹，但一次读入的策略没有追上多跑一轮](020-causal-control/review.md) | [协议](020-causal-control/protocol.md) | [数据](../evidence/020/) |
| E021 | [当前词确有可控制空间，同词供体的控制无法直接搬运](021-control-transfer/review.md) | [协议](021-control-transfer/protocol.md) | [数据](../evidence/021/) |
| E022 | [四轮已经提名绝大多数教师首选词，尾部仍足以决定能否赶上六轮](022-shortlist-bound/review.md) | [协议](022-shortlist-bound/protocol.md) | [数据](../evidence/022/) |
| E023 | [当轮门值确可给出局部弯曲，候选读出未拿到一个真实循环的决策收益](023-gate-curvature/review.md) | [协议](023-gate-curvature/protocol.md) | [数据](../evidence/023/) |
| E024 | [常规全 Core LoRA 已解释这一批四轮适配的收益](024-internal-gates/review.md) | [协议](024-internal-gates/protocol.md) | [数据](../evidence/024/) |
| E025 | [常规四轮适配在同域超过五轮，跨到书籍时次序反转](025-merged-frontier/review.md) | [协议](025-merged-frontier/protocol.md) | [数据](../evidence/025/) |
| E026 | [旧 V 能表示远多于教师原路由找出的变化，仍有可量化的不可达部分](026-value-hull/review.md) | [协议](026-value-hull/protocol.md) | [数据](../evidence/026/) |
| E027 | [一次读的条件重选可以精确实现，但可见反馈远弱于可达空间](027-conditional-read/review.md) | [协议](027-conditional-read/protocol.md) | [数据](../evidence/027/) |

<a id="e028-e053"></a>

### E028–E053　Ouro 的跨轮历史、远词检索与单请求解码

| 编号 | 实验复盘 | 协议 | 证据 |
|---|---|---|---|
| E028 | [Ouro 的两轮旧 V 有较大可达空间，两轮到四轮也有真实预测收益](028-ouro-frontier/review.md) | [协议](028-ouro-frontier/protocol.md) | [数据](../evidence/028/) |
| E029 | [推迟到第四轮末选历史组，没有带来可用增量](029-deferred-feedback/review.md) | [协议](029-deferred-feedback/protocol.md) | [数据](../evidence/029/) |
| E030 | [文档身份在中间层有可认证的作用，首层的凸包余量多半也可由外篇提供](030-history-identity/review.md) | [协议](030-history-identity/protocol.md) | [数据](../evidence/030/) |
| E031 | [同样减半历史读取，512 长度省 0.20 ms，32K 省 52.27 ms](031-ouro-decode/review.md) | [协议](031-ouro-decode/protocol.md) | [数据](../evidence/031/) |
| E032 | [对显式历史的依赖不能直接决定多给哪一层一次完整读取](032-layer-history/review.md) | [协议](032-layer-history/protocol.md) | [数据](../evidence/032/) |
| E033 | [同批样本的跨轮校正约减半教师 KL，拟合系数的独立收益很小](033-paired-history/review.md) | [协议](033-paired-history/protocol.md) | [数据](../evidence/033/) |
| E034 | [新文本中只更新远端质量更好，反事实检索的所有对照均满分](034-independent-read/review.md) | [协议](034-independent-read/protocol.md) | [数据](../evidence/034/) |
| E035 | [廉价加宽普通支撑反超质量补偿，少一整次全读后补偿退化](035-scan-frontier/review.md) | [协议](035-scan-frontier/protocol.md) | [数据](../evidence/035/) |
| E036 | [两本 32K 原文上，求一个末词的依赖在两个宽支撑层后已覆盖整篇](036-prefill-dependencies/review.md) | [协议](036-prefill-dependencies/protocol.md) | [数据](../evidence/036/) |
| E037 | [真实 32K 解码中，早轮选出的 512 个远词优于等宽窗口，两本都未取得目标质量](037-natural-decode/review.md) | [协议](037-natural-decode/protocol.md) | [数据](../evidence/037/) |
| E038 | [相同自然缓存的完整四轮由 329.11 降至 190.20 ms，较快基线下稀疏速度为 1.53×](038-cache-layout/review.md) | [协议](038-cache-layout/protocol.md) | [数据](../evidence/038/) |
| E039 | [1.3× 下完美择词在表内能达标，1.5× 连完美择词也不够](039-token-budget/review.md) | [协议](039-token-budget/protocol.md) | [数据](../evidence/039/) |
| E040 | [首轮能直接看到的遗漏概率，未能选中真正需要完整历史的词](040-visible-risk/review.md) | [协议](040-visible-risk/protocol.md) | [数据](../evidence/040/) |
| E041 | [普通加宽比在任一组物理层额外全读更快，预测也更接近教师](041-real-read-sites/review.md) | [协议](041-real-read-sites/protocol.md) | [数据](../evidence/041/) |
| E042 | [当前真实 top-512 没有挽回质量，补回块均值在两本上进一步恶化](042-current-blocks/review.md) | [协议](042-current-blocks/protocol.md) | [数据](../evidence/042/) |
| E043 | [相同抽样边际下，四轮互补没有稳定降低预测误差](043-complementary-reads/review.md) | [协议](043-complementary-reads/protocol.md) | [数据](../evidence/043/) |
| E044 | [解释约四分之三的后轮块分数，仍不如把本头初选范围加宽一倍](044-routing-span/review.md) | [协议](044-routing-span/protocol.md) | [数据](../evidence/044/) |
| E045 | [换书显著降低原生模型的引文命中，三轮已能利用远文](045-natural-lookup/review.md) | [协议](045-natural-lookup/protocol.md) | [数据](../evidence/045/) |
| E046 | [从 123 ms 的实测基线出发，哪些改动还有足够的字节收益](046-working-set-bounds/review.md) | 计算口径见复盘 | [成本账本](../evidence/046/bounds.json) |
| E047 | [三轮宽选块已实测 94 ms，两次 FFN 配四轮注意力在首本更慢且质量更差](047-core-depth/review.md) | [协议](047-core-depth/protocol.md) | [数据](../evidence/047/) |
| E048 | [只从已测路径逐词选择，第一本的 1.3× 预算即使看教师也不够](048-depth-routing-bound/review.md) | [协议](048-depth-routing-bound/protocol.md) | [数据](../evidence/048/) |
| E049 | [同一个状态读深层历史可降低误差，三路响应的仿射组合仍输给三轮](049-history-probes/review.md) | [协议](049-history-probes/protocol.md) | [数据](../evidence/049/) |
| E050 | [同书拟合能消掉约 42% 的边界状态误差，首轮内部特征没有胜过端点](050-prefix-transport/review.md) | [协议](050-prefix-transport/protocol.md) | [数据](../evidence/050/) |
| E051 | [预测的边界状态更接近教师，实际第四轮的下一词预测却变差](051-transport-decode/review.md) | [协议](051-transport-decode/protocol.md) | [数据](../evidence/051/) |
| E052 | [两本前缀都选中物理层 20，后段方向差异优势保留](052-cycle-cut/review.md) | [协议](052-cycle-cut/protocol.md) | [数据](../evidence/052/) |
| E053 | [前缀选中的第 20 层没有改善同成本的真实解码](053-cycle-decode/review.md) | [协议](053-cycle-decode/protocol.md) | [数据](../evidence/053/) |

<a id="e054-e076"></a>

### E054–E076　长上下文的因果读取、预填和成本上界

| 编号 | 实验复盘 | 协议 | 证据 |
|---|---|---|---|
| E054 | [计入缺失 KV 后，已有整词路径在匹配宽四轮 KL 时的额外速度上限约为 1.04–1.06×](054-cache-routing-bound/review.md) | [协议](054-cache-routing-bound/protocol.md) | [数据](../evidence/054/) |
| E055 | [首轮的 24 个注意力残差不足以给两轮真实 FFN 提供有效的中间输入](055-attention-drives/review.md) | [协议](055-attention-drives/protocol.md) | [数据](../evidence/055/) |
| E056 | [对齐的深浅 KV 差分经过输出端训练，留出篇章仍更适合直接 14](056-cross-depth-read/review.md) | [协议](056-cross-depth-read/protocol.md) | [数据](../evidence/056/) |
| E057 | [32K 的 134 在完整读取、准确历史时可以达到 KL 0.02，两种实际近似都会耗掉这部分余量](057-history-source/review.md) | [协议](057-history-source/protocol.md) | [数据](../evidence/057/) |
| E058 | [同样读 4,096 个远词，更精确的选择能追回大部分稀疏 KL 损失](058-mass-ceiling/review.md) | [协议](058-mass-ceiling/protocol.md) | [数据](../evidence/058/) |
| E059 | [多读末轮历史的草稿和普通两轮草稿高度重合](059-shared-verifier/review.md) | [协议](059-shared-verifier/protocol.md) | [数据](../evidence/059/) |
| E060 | [32K 冷提示、64 个输出的整请求，预填比后续解码更耗时](060-request-budget/review.md) | [协议](060-request-budget/protocol.md) | [数据](../evidence/060/) |
| E061 | [只动后三轮注意力聚合，整请求 1.3× 留给替代计算的时间不足半秒](061-prefill-phases/review.md) | [协议](061-prefill-phases/protocol.md) | [数据](../evidence/061/) |
| E062 | [一份成对的第三轮提示 KV 比单独给回准确深 K 或深 V 更有用](062-prompt-kv/review.md) | [协议](062-prompt-kv/protocol.md) | [数据](../evidence/062/) |
| E063 | [第三轮成对 KV 的作用跨两本新书复现，六层边界的位移不足以恢复后半轮](063-prompt-transport/review.md) | [协议](063-prompt-transport/protocol.md) | [数据](../evidence/063/) |
| E064 | [从零构建提示并计时，普通连续层胜过复用上一轮残差](064-recurrent-prefill/review.md) | [协议](064-recurrent-prefill/protocol.md) | [数据](../evidence/064/) |
| E065 | [同样的远词读取数下，前轮选块与远词均值的变化共同降低局部误差](065-attention-partitions/review.md) | [协议](065-attention-partitions/protocol.md) | [数据](../evidence/065/) |
| E066 | [首轮逐查询目录能跨越两轮，便宜的共享目录在首本超过误差线](066-anchor-partitions/review.md) | [协议](066-anchor-partitions/protocol.md) | [数据](../evidence/066/) |
| E067 | [32K 提示的独立逐查询排名超出预算，单独 topk 也已超支](067-ranking-budget/review.md) | [协议](067-ranking-budget/protocol.md) | [数据](../evidence/067/) |
| E068 | [分区内选择取消全局排名，便宜的质心仍损失跨轮质量](068-regional-support/review.md) | [协议](068-regional-support/protocol.md) | [数据](../evidence/068/) |
| E069 | [给部分提示词准确深层 KV，其余共用首轮时，后续分布仍相距很远](069-history-rows/review.md) | [协议](069-history-rows/protocol.md) | [数据](../evidence/069/) |
| E070 | [浅历史吸走了过多注意力，单独修正概率或返回内容仍有明显缺口](070-unrefined-history/review.md) | [协议](070-unrefined-history/protocol.md) | [数据](../evidence/070/) |
| E071 | [远区每八词深化一词，普通按头回归好于传递块末词的深浅变化](071-block-history/review.md) | [协议](071-block-history/protocol.md) | [数据](../evidence/071/) |
| E072 | [更深的完整边界改善普通预测，相似词的实测残差未带来稳定增益](072-boundary-history/review.md) | [协议](072-boundary-history/protocol.md) | [数据](../evidence/072/) |
| E073 | [相同远词对数下，前轮的实际局部损失能改进下一轮的完整读取分配](073-query-budget/review.md) | [协议](073-query-budget/protocol.md) | [数据](../evidence/073/) |
| E074 | [连续查询块上，首轮信号有效，便宜的两词探针没有保留这项收益](074-query-tiles/review.md) | [协议](074-query-tiles/protocol.md) | [数据](../evidence/074/) |
| E075 | [首轮的偏差未能校正后轮无排名的全远区汇总](075-remote-summary/review.md) | [协议](075-remote-summary/protocol.md) | [数据](../evidence/075/) |
| E076 | [三本新长书均支持三轮提示，单次补算第三轮历史只剩约 1.65–1.76 秒](076-fresh-prompt-depth/review.md) | [协议](076-fresh-prompt-depth/protocol.md) | [数据](../evidence/076/) |

<a id="e077-e112"></a>

### E077–E112　32K 提示的局部刷新、检索质量与显存驻留

| 编号 | 实验复盘 | 协议 | 证据 |
|---|---|---|---|
| E077 | [第三轮差分的查询加权方向能保留续词分布](077-observable-history/review.md) | [协议](077-observable-history/protocol.md) | [数据](../evidence/077/) |
| E078 | [跨书方向足够，浅层线性预测的系数未保留后续分布](078-transferred-history/review.md) | [协议](078-transferred-history/protocol.md) | [数据](../evidence/078/) |
| E079 | [给四分之一行准确第三面，普通注意质量选行已达到两书质量线](079-block-replacement/review.md) | [协议](079-block-replacement/protocol.md) | [数据](../evidence/079/) |
| E080 | [四分之一的真实刷新保留续词分布，分散的活动段拖慢第三轮](080-real-row-refresh/review.md) | [协议](080-real-row-refresh/protocol.md) | [数据](../evidence/080/) |
| E081 | [固定同一组活动行，简单贪心与动态规划得到相同分组](081-refresh-interval-bound/review.md) | [协议](081-refresh-interval-bound/protocol.md) | [数据](../evidence/081/) |
| E082 | [按固定间隙合并执行，两本开发书的整请求达到预定速度与质量](082-coalesced-refresh/review.md) | [协议](082-coalesced-refresh/protocol.md) | [数据](../evidence/082/) |
| E083 | [三本独立长书复现执行收益，两本通过质量线，一本仍缺深层历史](083-independent-refresh/review.md) | [协议](083-independent-refresh/protocol.md) | [数据](../evidence/083/) |
| E084 | [同样的行和因果词对预算，按八层重排未改善提示内选行](084-depth-refresh/review.md) | [协议](084-depth-refresh/protocol.md) | [数据](../evidence/084/) |
| E085 | [只交换 32K 材料中的两个口令，完整四轮也未稳定随文本改变答案](085-paired-retrieval/review.md) | [协议](085-paired-retrieval/protocol.md) | [数据](../evidence/085/) |
| E086 | [同一个 32K 材料，输出越长，只改预填的收益越小](086-output-horizon/review.md) | [协议](086-output-horizon/protocol.md) | [数据](../evidence/086/) |
| E087 | [封存引文中，全历史读能反转三题，宽稀疏读能反转两题](087-swapped-quotes/review.md) | [协议](087-swapped-quotes/protocol.md) | [数据](../evidence/087/) |
| E088 | [宽稀疏读丢掉的一个反转可由末词全读恢复，固定真实出处仍不足](088-terminal-read/review.md) | [协议](088-terminal-read/protocol.md) | [数据](../evidence/088/) |
| E089 | [末词全读在独立材料挽回两题，已知整块问题的显式全读更快](089-independent-decisions/review.md) | [协议](089-independent-decisions/protocol.md) | [数据](../evidence/089/) |
| E090 | [相同 Q/K/V 的分区计算准确，个别问题在四轮模型中对舍入敏感](090-packed-numerics/review.md) | [协议](090-packed-numerics/protocol.md) | [数据](../evidence/090/) |
| E091 | [共用同一份晚轮历史时，复用第三轮摘要有效，沿查询轨迹外推未过线](091-shared-query-response/review.md) | [协议](091-shared-query-response/protocol.md) | [数据](../evidence/091/) |
| E092 | [四轮已各读 4,096 个远词时，仅去掉一次晚轮远读的理想字节比最多为 1.062×](092-decode-headroom/review.md) | [协议](092-decode-headroom/protocol.md) | [数据](../evidence/092/) |
| E093 | [把相邻词的浅轮与深轮放进同一次矩阵调用，实付 97 / 111 ms，第二本在第 22 词分歧](093-paired-verification/review.md) | [协议](093-paired-verification/protocol.md) | [数据](../evidence/093/) |
| E094 | [两次真实 Core 加知道教师分布的 32 维控制，在自然续词有效，四道双向引文题保留三道](094-conditional-boundary/review.md) | [协议](094-conditional-boundary/protocol.md) | [数据](../evidence/094/) |
| E095 | [问题末词只恢复长距离读取，保住 11/14 题，整块执行慢于普通密集四轮](095-decision-history/review.md) | [协议](095-decision-history/protocol.md) | [数据](../evidence/095/) |
| E096 | [相同 32K 提示首次作答，查询阶段即使免费也只快 1.030×](096-query-budget/review.md) | [协议](096-query-budget/protocol.md) | [数据](../evidence/096/) |
| E097 | [首轮选中地址的深浅读出差随书变化，跨书选路退化为统一深度](097-address-depth-risk/review.md) | [协议](097-address-depth-risk/protocol.md) | [数据](../evidence/097/) |
| E098 | [九本书的自然续写中，四词匹配覆盖 12.5%，即使命中计算免费也只快 1.143×](098-source-span-budget/review.md) | [协议](098-source-span-budget/protocol.md) | [数据](../evidence/098/) |
| E099 | [只存真正更新的第三轮行，持久 KV 少 4.49 GiB，192 个作答位置完整词表逐项相同](099-refresh-storage/review.md) | [协议](099-refresh-storage/protocol.md) | [数据](../evidence/099/) |
| E100 | [双 32K 请求实测 11.03 词/秒，第三份紧凑缓存构建受瞬时显存限制](100-resident-requests/review.md) | [协议](100-resident-requests/protocol.md) | [数据](../evidence/100/) |
| E101 | [推迟两份目录实际腾出 0.75 GiB，第三份提示随后仍遇到 128 MiB 工作分配失败](101-deferred-directory/review.md) | [协议](101-deferred-directory/protocol.md) | [数据](../evidence/101/) |
| E102 | [48 GiB 单卡真实驻留三个独立 32K 请求，暖解码合计吞吐提高 19.97%](102-final-prompt-state/review.md) | [协议](102-final-prompt-state/protocol.md) | [数据](../evidence/102/) |
| E103 | [真实刷新同样 8,192 行，按提示中观测到的读取量选行优于按状态变化选行](103-paid-row-selection/review.md) | [协议](103-paid-row-selection/protocol.md) | [数据](../evidence/103/) |
| E104 | [6941 的主要缺口在未选行；即使不动未选行，准确的双深度读出也能接近质量线](104-refresh-fidelity/review.md) | [协议](104-refresh-fidelity/protocol.md) | [数据](../evidence/104/) |
| E105 | [真实部分第三轮保留时，即使同地址获得准确第四轮，难书 KL 仍为 0.02058](105-paid-third-fourth/review.md) | [协议](105-paid-third-fourth/protocol.md) | [数据](../evidence/105/) |
| E106 | [13.614 GiB 的全覆盖四位第三轮在三书均过质量线，逐算子解包仍很慢](106-packed-third/review.md) | [协议](106-packed-third/protocol.md) | [数据](../evidence/106/) |
| E107 | [同一份四位缓存，融合读出把难书解码从 390.35 降到 127.83 ms/词](107-fused-packed-read/review.md) | [协议](107-fused-packed-read/protocol.md) | [数据](../evidence/107/) |
| E108 | [两份全覆盖四位请求成功，第三份稠密构建在第三轮后段耗尽工作空间](108-packed-residents/review.md) | [协议](108-packed-residents/protocol.md) | [数据](../evidence/108/) |
| E109 | [三份全覆盖四位请求实际驻留，暖吞吐比同为三轮预填的普通 BF16 双请求高 14.29%](109-chunked-third-build/review.md) | [协议](109-chunked-third-build/protocol.md) | [数据](../evidence/109/) |
| E110 | [两份 BF16 历史已把 32K 并发封在三篇，只省预填的机会也随输出长度很快下降](110-matched-headroom/review.md) | [协议](110-matched-headroom/protocol.md) | [数据](../evidence/110/) |
| E111 | [真实第三轮能恢复质量，前缀里学到的 64 个残差方向仍不够](111-anchor-trajectory-codes/review.md) | [协议](111-anchor-trajectory-codes/protocol.md) | [数据](../evidence/111/) |
| E112 | [避免一次重复收集的空间有限，大收益须涉及四次读出或三份 FFN 矩阵](112-repeated-read-budget/review.md) | [协议](112-repeated-read-budget/protocol.md) | [数据](../evidence/112/) |

<a id="e113-e144"></a>

### E113–E144　深轮候选、前馈写入与 ARC 选择题

| 编号 | 实验复盘 | 协议 | 证据 |
|---|---|---|---|
| E113 | [同样更新四分之一 FFN，逐个选真实变化接近原生 15 轮，连续 32 个一组则失败](113-ffn-group-innovation/review.md) | [协议](113-ffn-group-innovation/protocol.md) | [数据](../evidence/113/) |
| E114 | [浅轮几乎总能提名深轮首选，直接拉开候选分差却把更多对的位置改错](114-candidate-margins/review.md) | [协议](114-candidate-margins/protocol.md) | [数据](../evidence/114/) |
| E115 | [64 个参照点的高斯核成本可控，但对提高候选选择的一致率无增益](115-competition-kernel/review.md) | [协议](115-competition-kernel/protocol.md) | [数据](../evidence/115/) |
| E116 | [第五轮重新读第四轮 KV、再算本轮 FFN，有实质收益；直接复用 FFN 丢掉大部分分布改进](116-fifth-loop-evidence/review.md) | [协议](116-fifth-loop-evidence/protocol.md) | [数据](../evidence/116/) |
| E117 | [有限候选上的分差可以逐项求证，当前门槛下先算完整浅层输出会增加读取量](117-paired-decisions/review.md) | [协议](117-paired-decisions/protocol.md) | [数据](../evidence/117/) |
| E118 | [候选分差能挑出值得更新的单神经元，连续 32 个一组时质量大幅下降](118-directed-groups/review.md) | [协议](118-directed-groups/protocol.md) | [数据](../evidence/118/) |
| E119 | [只凭已有门值和权重行内积选取四分之一神经元，两个语料均通过单轮筛查](119-observable-neurons/review.md) | [协议](119-observable-neurons/protocol.md) | [数据](../evidence/119/) |
| E120 | [独立文本上单轮选对的神经元，连续部分更新后只达到约十一轮的质量](120-cached-neuron-age/review.md) | [协议](120-cached-neuron-age/protocol.md) | [数据](../evidence/120/) |
| E121 | [预算内的 64 个当前方向有信息，同价直接多更新一批神经元的 KL 更低](121-current-directions/review.md) | [协议](121-current-directions/protocol.md) | [数据](../evidence/121/) |
| E122 | [在相同质量的理想原生深度选择之上，现有稀疏路径只再省 2.9%–4.0% 矩阵字节](122-native-mixture-bound/review.md) | [协议](122-native-mixture-bound/protocol.md) | [数据](../evidence/122/) |
| E123 | [一根分数方向能抵达部分深轮选择，真实第五轮的 385 次修正中有 145 次抵达不了](123-logit-direction/review.md) | [协议](123-logit-direction/protocol.md) | [数据](../evidence/123/) |
| E124 | [即使知道正确步长，八个额外常数也不足以在书籍上追平六轮](124-step-coverage/review.md) | [协议](124-step-coverage/protocol.md) | [数据](../evidence/124/) |
| E125 | [新查询使 86 处重新可达，旧查询为 93 处，倒置历史值也为 86 处](125-query-direction/review.md) | [协议](125-query-direction/protocol.md) | [数据](../evidence/125/) |
| E126 | [单层读取明显加快，难书完整解码只快 6.2%，两种聚合均超过逐词误差线](126-streamed-attention/review.md) | [协议](126-streamed-attention/protocol.md) | [数据](../evidence/126/) |
| E127 | [最近两次位移有同词特征，但真实未来在其中的投影几乎没有缩小输出差异](127-temporal-recurrence/review.md) | [协议](127-temporal-recurrence/protocol.md) | [数据](../evidence/127/) |
| E128 | [当前层提供了分差方向信息，单层读取没有恢复一个完整循环](128-block-evidence/review.md) | [协议](128-block-evidence/protocol.md) | [数据](../evidence/128/) |
| E129 | [同样的字节分散到四层，保住的第五轮改善增至五成以上，等质量字节空间仍低于 7%](129-distributed-refresh/review.md) | [协议](129-distributed-refresh/protocol.md) | [数据](../evidence/129/) |
| E130 | [新历史值比新历史键带来更大改善，等价稀疏写入仍未达到 15%](130-fresh-history/review.md) | [协议](130-fresh-history/protocol.md) | [数据](../evidence/130/) |
| E131 | [四轮起步的成本已限制五轮质量目标，按篇选择也未救回这组读法](131-request-choice/review.md) | [协议](131-request-choice/protocol.md) | [数据](../evidence/131/) |
| E132 | [新 V 的收益主要来自严格过去的位置，错配内容大幅削弱效果](132-causal-value-source/review.md) | [协议](132-causal-value-source/protocol.md) | [数据](../evidence/132/) |
| E133 | [五轮结束时的值投影能获得部分深轮信息，完整深 V 对这个读者仍不够](133-endpoint-value-write/review.md) | [协议](133-endpoint-value-write/protocol.md) | [数据](../evidence/133/) |
| E134 | [浅轮分差更能预测换答案，较难区分改对和改错](134-arc-corrections/review.md) | [协议](134-arc-corrections/protocol.md) | [数据](../evidence/134/) |
| E135 | [共享选项前缀后，题干从八轮降为四轮的算术空间约 1.40×](135-arc-shared-prefix/review.md) | [协议](135-arc-shared-prefix/protocol.md) | [数据](../evidence/135/) |
| E136 | [完整保留题干最后一个位置比补写浅轮预测的 V 更影响选项结果](136-arc-question-history/review.md) | [协议](136-arc-question-history/protocol.md) | [数据](../evidence/136/) |
| E137 | [同轮的历史贡献大致可加，沿用上轮的贡献损失明显](137-source-margin-response/review.md) | [协议](137-source-margin-response/protocol.md) | [数据](../evidence/137/) |
| E138 | [三个相同的一步响应有时需要不同的八轮修正](138-observation-collisions/review.md) | [协议](138-observation-collisions/protocol.md) | [数据](../evidence/138/) |
| E139 | [已揭晓的历史错词提供少量方向信息，获赠最优系数也未赶上五轮](139-observed-successors/review.md) | [协议](139-observed-successors/protocol.md) | [数据](../evidence/139/) |
| E140 | [自由选择的 32 个词足以跨过六轮的分布质量，浅轮前 32 的主要损失在分数估计](140-any-sparse-scores/review.md) | [协议](140-any-sparse-scores/protocol.md) | [数据](../evidence/140/) |
| E141 | [已知哪个词在前文被预测过，仍难以算出它的深轮分数](141-candidate-history-read/review.md) | [协议](141-candidate-history-read/protocol.md) | [数据](../evidence/141/) |
| E142 | [已完成的前词有可迁移的响应，当前词 FFN 仍决定主要误差](142-delayed-secants/review.md) | [协议](142-delayed-secants/protocol.md) | [数据](../evidence/142/) |
| E143 | [全宽门能利用当前操作点，预算内的输入与输出投影各自损失明显](143-gate-transport/review.md) | [协议](143-gate-transport/protocol.md) | [数据](../evidence/143/) |
| E144 | [按实际达到的质量配平后，保留真实门值的路线最多还有 1.057 倍矩阵字节空间](144-matched-response-cost/review.md) | [协议](144-matched-response-cost/protocol.md) | [数据](../evidence/144/) |

<a id="e145-e161"></a>

### E145–E161　提前验证、自由生成与候选词的启动时机

| 编号 | 实验复盘 | 协议 | 证据 |
|---|---|---|---|
| E145 | [同时开始深读与原生验证，128 词的小面板通过初筛](145-early-wake/review.md) | [协议](145-early-wake/protocol.md) | [数据](../evidence/145/) |
| E146 | [独立的 256 词，给对照相同历史后为 1.142 倍，低于 1.15 倍预设门槛](146-verified-longer/review.md) | [协议](146-verified-longer/protocol.md) | [数据](../evidence/146/) |
| E147 | [两处首分歧都成了 BF16 同分，回算当前十六轮只修复一处](147-native-margin/review.md) | [协议](147-native-margin/protocol.md) | [数据](../evidence/147/) |
| E148 | [真实的 32 个深轮概率能帮助名单外的词，上一次变化的读出输给原生四轮](148-vocabulary-observations/review.md) | [协议](148-vocabulary-observations/protocol.md) | [数据](../evidence/148/) |
| E149 | [让输出层主动测量两个浅轮位移，最佳分数组合仍落后原生五轮](149-readout-perturbations/review.md) | [协议](149-readout-perturbations/protocol.md) | [数据](../evidence/149/) |
| E150 | [四轮前 32 词即使拿到准确分数，一次单词验证的理想收益也只有 1.116× 和 1.129×](150-sampling-overlap/review.md) | [协议](150-sampling-overlap/protocol.md) | [数据](../evidence/150/) |
| E151 | [真中点单独给当前词已能达到六轮 KL，浅轮的双边响应没有做到](151-midpoint-response/review.md) | [协议](151-midpoint-response/protocol.md) | [数据](../evidence/151/) |
| E152 | [一份深中点约有一半收益来自后继词，每四词购买一份仍未达到等质预算](152-deep-source-rows/review.md) | [协议](152-deep-source-rows/protocol.md) | [数据](../evidence/152/) |
| E153 | [把旧词补齐以后，哪些预测仍来得及改善](153-prefix-replay/review.md) | [协议](153-prefix-replay/protocol.md) | [数据](../evidence/153/) |
| E154 | [两种历史读数的组合增益很小，保留开头两轮再读末三轮值得与直接晚入比较](154-depth-bank-readouts/review.md) | [协议](154-depth-bank-readouts/protocol.md) | [数据](../evidence/154/) |
| E155 | [保留前两轮的收益在普通六轮对照上复现，直接晚入在同样五次扫描下更好](155-middle-entry/review.md) | [协议](155-middle-entry/protocol.md) | [数据](../evidence/155/) |
| E156 | [早轮的上下文从两条路径进入，词型查表只能恢复很少的输出质量](156-lexical-entry/review.md) | [协议](156-lexical-entry/protocol.md) | [数据](../evidence/156/) |
| E157 | [早轮历史有用，直接换到第一次晚轮读取却不合适](157-first-pass-history/review.md) | [协议](157-first-pass-history/protocol.md) | [数据](../evidence/157/) |
| E158 | [两个上下文共用的最佳分数能精确求解，从别处取到这组分数仍然很难](158-shared-log-odds/review.md) | [协议](158-shared-log-odds/protocol.md) | [数据](../evidence/158/) |
| E159 | [浅轮风险确实能排序，完整读出后的补算价格限制了收益](159-selective-completion/review.md) | [协议](159-selective-completion/protocol.md) | [数据](../evidence/159/) |
| E160 | [六条原生贪心轨迹上，二词验证块的结束位置已经较容易预测](160-successor-preparation/review.md) | [协议](160-successor-preparation/protocol.md) | [数据](../evidence/160/) |
| E161 | [循环入口的读数能否从历史候选中选出值得预备的下一词](161-prelude-shortlist/review.md) | [协议](161-prelude-shortlist/protocol.md) | [数据](../evidence/161/) |

<a id="e162-e176"></a>

### E162–E176　词表读出成本与按列补读低位权重

| 编号 | 实验复盘 | 协议 | 证据 |
|---|---|---|---|
| E162 | [32 次有价值的正确改选才能在六条轨迹上达到 1.15 倍的组数目标](162-cost-of-corrections/review.md) | [协议](162-cost-of-corrections/protocol.md) | [数据](../evidence/162/) |
| E163 | [已付的注意力和 FFN 子层分差没有预测出足够的晚轮换位](163-coda-margin-dynamics/review.md) | [协议](163-coda-margin-dynamics/protocol.md) | [数据](../evidence/163/) |
| E164 | [即使每处都能读教师并任取实系数，PG-19 的锚点读数仍差 0.00119 nat](164-unbounded-margin-observations/review.md) | [协议](164-unbounded-margin-observations/protocol.md) | [数据](../evidence/164/) |
| E165 | [同一末端多给一个真实入口，主要收益在这一次计算本身](165-suffix-response-price/review.md) | [协议](165-suffix-response-price/protocol.md) | [数据](../evidence/165/) |
| E166 | [浅层地址能挑出有用的历史，欧氏重构的收益仍然较小](166-history-state-transport/review.md) | [协议](166-history-state-transport/protocol.md) | [数据](../evidence/166/) |
| E167 | [同一历史空间，按输出选方向能越过成本门槛](167-output-sensitive-history/review.md) | [协议](167-output-sensitive-history/protocol.md) | [数据](../evidence/167/) |
| E168 | [可见读数上的高秩核没有读出教师方向](168-causal-adjoint-kernel/review.md) | [协议](168-causal-adjoint-kernel/protocol.md) | [数据](../evidence/168/) |
| E169 | [末段 MLP 能决定反超，单独执行它却恶化全词表](169-causal-entry-sublayers/review.md) | [协议](169-causal-entry-sublayers/protocol.md) | [数据](../evidence/169/) |
| E170 | [同扫得到门和值，仍缺配套的当前输入](170-shared-gate-response/review.md) | [协议](170-shared-gate-response/protocol.md) | [数据](../evidence/170/) |
| E171 | [四位码的时间平均能严格恢复，闭环推理仍输给普通三位](171-complementary-weight-planes/review.md) | [协议](171-complementary-weight-planes/protocol.md) | [数据](../evidence/171/) |
| E172 | [对确实变化的列补读细位，十六轮通过两域成本门槛](172-progressive-column-refresh/review.md) | [协议](172-progressive-column-refresh/protocol.md) | [数据](../evidence/172/) |
| E173 | [单流真实解码比普通打包四位慢 2.53 倍](173-packed-column-decode/review.md) | [协议](173-packed-column-decode/protocol.md) | [数据](../evidence/173/) |
| E174 | [十二轮原生已达到候选 KL，十六轮加速取决于其余路径](174-column-runtime-budget/review.md) | [协议](174-column-runtime-budget/protocol.md) | [数据](../evidence/174/) |
| E175 | [列和积和均正确，误差集中在最终向量写回](175-masked-column-arithmetic/review.md) | [协议](175-masked-column-arithmetic/protocol.md) | [数据](../evidence/175/) |
| E176 | [双缓冲修复了写回偏差，单卡约一秒一词](176-separated-column-state/review.md) | [协议](176-separated-column-state/protocol.md) | [数据](../evidence/176/) |

<a id="e177-e192"></a>

### E177–E192　浅轮分差、低位观测与稳定首选词

| 编号 | 实验复盘 | 协议 | 证据 |
|---|---|---|---|
| E177 | [同一浅轮分差不足以判断深轮会选哪一个词](177-gap-only-certificate/review.md) | [协议](177-gap-only-certificate/protocol.md) | [数据](../evidence/177/) |
| E178 | [固定浅轮前两名后，过去的分差运动只在部分文本上有效](178-signed-gap-trajectory/review.md) | [协议](178-signed-gap-trajectory/protocol.md) | [数据](../evidence/178/) |
| E179 | [给八个候选各一次真实前文读取，未改善四轮输出](179-hypothetical-token-read/review.md) | [协议](179-hypothetical-token-read/protocol.md) | [数据](../evidence/179/) |
| E180 | [提早加强输入有可重复的作用，四标量的等质量收益很小](180-forced-input-schedule/review.md) | [协议](180-forced-input-schedule/protocol.md) | [数据](../evidence/180/) |
| E181 | [两组之间的一次分数调整可消去七成四至八轮的输出 KL](181-binary-vocabulary-fold/review.md) | [协议](181-binary-vocabulary-fold/protocol.md) | [数据](../evidence/181/) |
| E182 | [最佳异域词表分组具有部分共性，免费选择也未过等质量门槛](182-transferred-vocabulary-groups/review.md) | [协议](182-transferred-vocabulary-groups/protocol.md) | [数据](../evidence/182/) |
| E183 | [普通四位推理收紧了词表分组的预算，一位后续循环没有取得足够准确的方向](183-quantized-membership-lookahead/review.md) | [协议](183-quantized-membership-lookahead/protocol.md) | [数据](../evidence/183/) |
| E184 | [任意单调函数也无法用一位方向换回读取成本](184-ordered-lookahead-calibration/review.md) | [协议](184-ordered-lookahead-calibration/protocol.md) | [数据](../evidence/184/) |
| E185 | [允许满输出秩后，四次已付门激活仍未给出可用的固定方向](185-folded-gate-readout/review.md) | [协议](185-folded-gate-readout/protocol.md) | [数据](../evidence/185/) |
| E186 | [校正幅度有小的非零最优值，四轮门激活的方向没有跨域成本优势](186-terminal-direction-scaling/review.md) | [协议](186-terminal-direction-scaling/protocol.md) | [数据](../evidence/186/) |
| E187 | [八个候选已覆盖绝大多数可纠正的首选，复现整张词表需要更多信息](187-shortlist-membership/review.md) | [协议](187-shortlist-membership/protocol.md) | [数据](../evidence/187/) |
| E188 | [拆开末端点积仍未判出哪些挑战者值得采用](188-candidate-channel-votes/review.md) | [协议](188-candidate-channel-votes/protocol.md) | [数据](../evidence/188/) |
| E189 | [真实支路对候选的四轮投影能提出备选，采用的顺序不够准确](189-candidate-branch-trajectories/review.md) | [协议](189-candidate-branch-trajectories/protocol.md) | [数据](../evidence/189/) |
| E190 | [反号初态能改变个别词，四到八轮的分差误差主要留在两路共同部分](190-antithetic-loop-starts/review.md) | [协议](190-antithetic-loop-starts/protocol.md) | [数据](../evidence/190/) |
| E191 | [一位后续循环给出部分正确的顺序，逐词自由翻转方向让随机排序也能选中很多词](191-ordinal-greedy-lookahead/review.md) | [协议](191-ordinal-greedy-lookahead/protocol.md) | [数据](../evidence/191/) |
| E192 | [稳定分歧多在现成的几个候选之间，继续循环可以改回](192-stable-depth-decisions/review.md) | [协议](192-stable-depth-decisions/protocol.md) | [数据](../evidence/192/) |

<a id="e193-e206"></a>

### E193–E206　局部动力学、闭式折叠与分支赔率上界

| 编号 | 实验复盘 | 协议 | 证据 |
|---|---|---|---|
| E193 | [从合并四轮切回原循环，确实修正一部分稳定错误](193-continuable-coarse-step/review.md) | [协议](193-continuable-coarse-step/protocol.md) | [数据](../evidence/193/) |
| E194 | [一轮完整四位仍然太贵，单个当前时移又很快失去预测力](194-predictive-depth-budget/review.md) | [协议](194-predictive-depth-budget/protocol.md) | [数据](../evidence/194/) |
| E195 | [两个真的延续步骤需要当前状态，也需要过去词更新的内容](195-continuation-history/review.md) | [协议](195-continuation-history/protocol.md) | [数据](../evidence/195/) |
| E196 | [用真实后续循环训练替代两轮的模块，四种配置都选回了分组回归](196-future-trained-step/review.md) | [协议](196-future-trained-step/protocol.md) | [数据](../evidence/196/) |
| E197 | [第五轮首层的真实历史值使分布更接近八轮，PG-19 的首选命中少了六处](197-first-value-decision/review.md) | [协议](197-first-value-decision/protocol.md) | [数据](../evidence/197/) |
| E198 | [复用分组点积能重建第五轮约九成输入能量，八轮的选词却落后于普通六轮](198-block-product-reuse/review.md) | [协议](198-block-product-reuse/protocol.md) | [数据](../evidence/198/) |
| E199 | [追平普通八轮的三项质量时，即使预知答案，PG-19 也最多只能让两个位置走廉价路径](199-block-fallback-bound/review.md) | [协议](199-block-fallback-bound/protocol.md) | [数据](../evidence/199/) |
| E200 | [把同一词的跨轮变化写到前一个地址，补回的八轮选词很少](200-conservative-value-transfer/review.md) | [协议](200-conservative-value-transfer/protocol.md) | [数据](../evidence/200/) |
| E201 | [完整局部导数找回了 49/57 个较远的候选，同时可测的一条方向只保住 18 个](201-anchor-jacobian-fold/review.md) | [协议](201-anchor-jacobian-fold/protocol.md) | [数据](../evidence/201/) |
| E202 | [两个真实锚点只找回了 181 个深轮修正中的 13 个](202-reversible-depth-coordinates/review.md) | [协议](202-reversible-depth-coordinates/protocol.md) | [数据](../evidence/202/) |
| E203 | [第六轮的 82 个真实修正里，81 个教师词在第五轮已排入前八](203-residual-transport/review.md) | [协议](203-residual-transport/protocol.md) | [数据](../evidence/203/) |
| E204 | [同一批通道，看见了多少真正改变选词的信息](204-anchored-sampled-core/review.md) | [协议](204-anchored-sampled-core/protocol.md) | [数据](../evidence/204/) |
| E205 | [早两轮的选词方向能说明多少](205-branch-odds/review.md) | [协议](205-branch-odds/protocol.md) | [数据](../evidence/205/) |
| E206 | [知道哪里值得改，还差一个带方向的读数](206-branch-sensor/review.md) | [协议](206-branch-sensor/protocol.md) | [数据](../evidence/206/) |

<a id="multi-request"></a>

## 第二阶段　ElasticLoop 多请求精确服务（E207–E233）

Gate 0 固定请求的模型深度与原生数值参照，在相同的草稿、内核和时限下比较多请求策略。[首次实验协议](207-elastic-core-slots/protocol.md) · [最终设备账本](../evidence/233/device-time.json)

<a id="e207-e221"></a>

### E207–E221　多请求混排、到达时钟与草稿来源

| 编号 | 实验复盘 | 协议 | 证据 |
|---|---|---|---|
| E207 | [已验证的边界与剩余实验](207-elastic-core-slots/review.md) | [协议](207-elastic-core-slots/protocol.md) | [数据](../evidence/207/) |
| E208 | [真实共享前缀在深请求到达之前值多少钱](208-prefix-depth-promotion/review.md) | [协议](208-prefix-depth-promotion/protocol.md) | [数据](../evidence/208/) |
| E209 | [真实完成时刻下的 16 词前缀升深](209-fine-prefix-clock/review.md) | [协议](209-fine-prefix-clock/protocol.md) | [数据](../evidence/209/) |
| E210 | [提议全对时能合批加速，实付草拟与交付时限各有门槛](210-external-block-verification/review.md) | [协议](210-external-block-verification/protocol.md) | [数据](../evidence/210/) |
| E211 | [普通单行排队达到整块验证的双请求人数界](211-atomic-verifier-deadlines/review.md) | [协议](211-atomic-verifier-deadlines/protocol.md) | [数据](../evidence/211/) |
| E212 | [原生双请求解码变快了多少，图能复用几次](212-native-serving-gap/review.md) | [协议](212-native-serving-gap/protocol.md) | [数据](../evidence/212/) |
| E213 | [短上下文双请求中，PackLoop 何时会改变派发](213-eoq-serving/review.md) | [协议](213-eoq-serving/protocol.md) | [数据](../evidence/213/) |
| E214 | [第一轮之前删掉错误复制，能救回哪次交付](214-preissue-copy-clock/review.md) | [协议](214-preissue-copy-clock/protocol.md) | [数据](../evidence/214/) |
| E215 | [两条开流请求何时值得为一个浅轮读出付费](215-paid-frontier-read/review.md) | [协议](215-paid-frontier-read/protocol.md) | [数据](../evidence/215/) |
| E216 | [原生输出能遮住整条新请求，新增达标人数仍取决于首词](216-buffered-ingress/review.md) | [协议](216-buffered-ingress/protocol.md) | [数据](../evidence/216/) |
| E217 | [同一段真实到达里，提前取得一个正确输入值几条请求](217-arrival-frontiers/review.md) | [协议](217-arrival-frontiers/protocol.md) | [数据](../evidence/217/) |
| E218 | [提前猜中后继，能多交付一条请求吗](218-entry-sources/review.md) | [协议](218-entry-sources/protocol.md) | [数据](../evidence/218/) |
| E219 | [公开多词草稿、共享 Core 和能按时完成的请求](219-shared-draft-pass/review.md) | [协议](219-shared-draft-pass/protocol.md) | [数据](../evidence/219/) |
| E220 | [快速草拟能救回第四条请求，普通调度也能取得这项收益](220-draft-target-prices/review.md) | [协议](220-draft-target-prices/protocol.md) | [数据](../evidence/220/) |
| E221 | [普通调度和理想混排都能交付三条，第四条取决于何时知道草稿首错](221-paid-source-selection/review.md) | [协议](221-paid-source-selection/protocol.md) | [数据](../evidence/221/) |

<a id="e222-e233"></a>

### E222–E233　守约人数的归因、历史 KV 与显存边界

| 编号 | 实验复盘 | 协议 | 证据 |
|---|---|---|---|
| E222 | [把混排的省时和重排后多守住的客户分开算](222-full-arrival-reservations/review.md) | [协议](222-full-arrival-reservations/protocol.md) | [数据](../evidence/222/) |
| E223 | [一个两词就结束的请求改变了整窗的第四个名额](223-native-stopping/review.md) | [协议](223-native-stopping/protocol.md) | [数据](../evidence/223/) |
| E224 | [普通合批在第六位到达后仍有 443 毫秒可以改派](224-sixth-arrival/review.md) | [协议](224-sixth-arrival/protocol.md) | [数据](../evidence/224/) |
| E225 | [同一七位请求中，第七位需要什么草稿才可能守约](225-matched-cohort-prices/review.md) | [协议](225-matched-cohort-prices/protocol.md) | [数据](../evidence/225/) |
| E226 | [两个跨请求混排能赶上三条前缀，普通验证便宜 0.32% 即可赶上](226-early-draft-inputs/review.md) | [协议](226-early-draft-inputs/protocol.md) | [数据](../evidence/226/) |
| E227 | [两位先到的客户同时需要服务，排除了两份理想混排日历](227-seven-client-work/review.md) | [协议](227-seven-client-work/protocol.md) | [数据](../evidence/227/) |
| E228 | [实际派发中有 733 次提前算对的真轮，已确认输入的历史欠账为零](228-historical-kv-ownership/review.md) | [协议](228-historical-kv-ownership/protocol.md) | [数据](../evidence/228/) |
| E229 | [三客户分差抢占首次改变派发时，三人的第一个词间隔均已超时](229-live-slot-decisions/review.md) | [协议](229-live-slot-decisions/protocol.md) | [数据](../evidence/229/) |
| E230 | [八轮请求必须在前四个位置至少猜中一次新的后继](230-seven-prefill-barriers/review.md) | [协议](230-seven-prefill-barriers/protocol.md) | [数据](../evidence/230/) |
| E231 | [提示深轮能给同一请求的响应争取多少时间](231-prefill-response-start/review.md) | [协议](231-prefill-response-start/protocol.md) | [数据](../evidence/231/) |
| E232 | [历史 KV 超出显存时，还能否改善按期交付](232-active-history-capacity/review.md) | [协议](232-active-history-capacity/protocol.md) | [数据](../evidence/232/) |
| E233 | [Huginn 的预填 KV 可少持有 60% 的底层存储](233-huginn-prefill-storage/review.md) | [协议](233-huginn-prefill-storage/protocol.md) | [数据](../evidence/233/) |
