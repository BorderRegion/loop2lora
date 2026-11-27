# 已付的注意力和 FFN 子层分差没有预测出足够的晚轮换位

先用 E158 的全词表分数检验经济空间。2,048 个给定前缀上，固定连续末四轮的前 32 词，将它们的概率及总质量修至教师，其余词保持原有相对概率。WikiText / PG-19 全词表 KL 由 0.15858 / 0.12262 降至 0.04970 / 0.04236，和原生深度及校准晚入的下包络相比，零额外代价的等 KL 读取上限为 1.46808× / 1.45707×，通过采集门槛。前八的对应值为 1.28296× / 1.28859×。这里过去缓存来自七轮。下面的独立测试使用原生八轮过去。[逐词名单外条件误差](../../evidence/163/ceiling.json)

冻结 Huginn，在 16 篇独立 WikiText train、1,024 处拟合，另取 8 篇 WikiText test 和同一八本 PG-19 的不同位置各 512 处。每词只选一次前 32。坐标是每个候选对整个名单外的对数赔率，以及同一次 Coda 中两个注意力、两个 FFN 前后在该词方向上的分数增量。四个增量均减去同位置名单均值。子层和归一化的效果都进入了读数。一步仿射回归可用同一 6 阶增广矩阵的四次幂得到终点预测。原生前四轮后按真实顺序观测第五至八轮。连续末四轮这组通过逐次提前入口构造四至八次计算的输出序列，历史固定在正确的物理深度。这一组的转移沿计算预算定义。[事前门槛和两种序列](protocol.md) · [原始读数](../../evidence/163/observations.npz)

| 读法 | WikiText 教师 KL | PG-19 教师 KL | 八轮首选命中，Wiki / PG，每域 512 词 |
|---|---:|---:|---:|
| 原生前四轮 | 0.50775 | 0.40811 | 313 / 332 |
| 在原生前四轮读数上折叠四步 | 0.52943 | 0.42129 | 317 / 328 |
| 连续末四轮 | 0.12293 | 0.08661 | 415 / 420 |
| 在末四轮读数上折叠四步 | 0.12423 | 0.08803 | 411 / 419 |
| 同一末四轮读数直接拟合八轮全词表 KL | 0.12221 | 0.08687 | 409 / 420 |
| 候选间轮换四个子层读数后重训 | 0.12300 | 0.08660 | 411 / 417 |
| 连续末五轮 | 0.06058 | 0.04423 | 443 / 445 |
| 末四轮前 32 直接给正确的八轮概率 | 0.03539 | 0.03165 | 512 / 512 |

在末四轮浅层前二之间，八轮真实换位 71 / 66 次。折叠纠正了 0 / 6 次，同时引入 6 / 5 次错误翻转。直接拟合终点纠正 1 / 7 次，引入 10 / 6 次错误翻转。对 65,536 词的 KL、原文 NLL 和八轮首选同时配平两个语料，以普通深度、连续晚入、五扫的秩 32 入口及同预算浅分数校准为对照，折叠为 1.00398×，直接读出为 1.00222×。停止这组共享系数、拟合长度和内核搜索。[各候选读法和价格](../../evidence/163/outcomes.json)

再给每处独立选系数的权限。对数赔率可加上截距、自身和四个子层增量的线性组合，每个系数在 $[-8,8]$，实际所有已拟合方法的系数都在其中。固定名单外条件分布，全词表 KL 分成恒定的名单外条件误差及 33 类凸优化。最小值用真实可行系数和梯度支撑平面夹住，最差逐词上下界差为 $3.7\times10^{-6}$ nat。物理读数允许逐词预知系数时，两个域末四轮最小 KL 为 0.06810 / 0.05488，等 KL 矩阵比至多 1.16982× / 1.14459×。相同自由度下轮换候选读数分别是 1.15065× / 1.13668×。原生前四轮这组即使给逐词系数也被已有的四扫连续晚入压过。盒外系数和其它观测尚不在此界内。

训练和验证只使用给定文本的因果前缀，未运行自生成调度。强晚入对照与新方法均在小批带宽模型下享用与当前扫描合批补历史的条件。新方法按每词额外 32 行 BF16 输出矩阵合计 337,920 字节计费，另需暂存少量中间残差并做点积。矩阵成本和真实墙钟分别计量。模型版本 bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw 版本 b08601e04326c79dfdd32d625aee71d232d685c3。PG-19 每本取固定清单相对 960–1024；词号、种子及文件 SHA-256 已保存。八轮私有当前行复原原生八轮所有分数。抽查历史替换的双精度相对误差最大 $1.17\times10^{-6}$，候选点积绝对误差最大 $4.12\times10^{-5}$。S4000 含加载实际 37.64 秒，限时 150 秒。本地主体估计与凸优化 2.84 秒。[版本、逐位置普通对照及核验](../../evidence/163/trajectory.jsonl)

动态模态分解、用残差支路解释 logit、跨循环对比分数、连续晚入均有先例。本次差别在相同锚点费用、固定候选方向和独立文本上的可组合性检验。[DMD](https://arxiv.org/abs/1312.0041) · [Logit Prisms](https://neuralblog.github.io/logit-prisms/index.pdf) · [LoopCD](https://arxiv.org/abs/2610.02185) · [Late Entry](https://arxiv.org/html/2611.24576v1)

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 60 /usr/bin/python -u scripts/shortlist_tail_ceiling.py scratch/shared-log-odds-158.npy evidence/158/manifest.json evidence/159/frontier.json evidence/156/summary.json experiments/163-coda-margin-dynamics/protocol.md > evidence/163/ceiling.json
PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 150 /usr/bin/python -u scripts/coda_margin_capture.py ../looped-rope-quant/assets scratch/wikitext-train-b08601e.parquet ../looped-rope-quant/pg19.json evidence/158/manifest.json evidence/163/ceiling.json evidence/156/summary.json evidence/156/weights.npz experiments/163-coda-margin-dynamics/protocol.md evidence/163/observations.npz evidence/163/trajectory.jsonl
OPENBLAS_NUM_THREADS=1 timeout 120 /tmp/attention-reader-venv/bin/python scripts/coda_margin_dynamics.py evidence/163/observations.npz evidence/163/trajectory.jsonl evidence/156/summary.json experiments/163-coda-margin-dynamics/protocol.md > evidence/163/outcomes.json
~~~
