# 两种历史读数的组合增益很小，保留开头两轮再读末三轮值得与直接晚入比较

Huginn 冻权，当前词先算真第二轮，下一词到达时让上一词由此补完至第七轮。当前词仍只扫描五次权重，第 $s$ 次可读到第 $s+2$ 轮的前词真 KV。各读法使用同一模型、初态和七轮 Coda 历史。无论当前输出选哪一条路，存给以后的都是同一份对齐的原生历史。两个 24 词窗口用真正的单请求顺序实现：每个物理层一次矩阵调用容纳上一词和四种当前输入；先写上一词，再让当前查询读取。每段 23 个补完的上一词与原生七轮输出的 KL 全为零，四个当前分支在两段共 192 个预测位置的首选全与批量机制测量吻合。自然行宽的当前词 KL 最大差 0.01982。此处使用给定词，Prelude 和随机初态与参照一致。[预案](protocol.md) · [单行写回与不同地址的实际同批实现](../../scripts/depth_bank_readouts.py)

| 五次权重扫描的当前路径，相对八轮教师 KL | WikiText，256 处 | PG-19，256 处 |
|---|---:|---:|
| 读 1、2、3、4、5 轮过去 | 0.21153 | 0.17907 |
| 读 1、2、3、5、7 轮过去 | 0.14504 | 0.12927 |
| 第四轮中点接到第六轮中点，最后读七轮 | 0.15087 | 0.13631 |
| **读 1、2、5、6、7 轮过去** | **0.11142** | **0.10155** |
| 校准选中的双路及系数 | 0.11131 | 0.10187 |
| 六种配对和连续系数都由逐词教师选择 | 0.08711 | 0.07786 |
| 普通原生六轮 | 0.12829 | 0.11425 |

独立 16 篇 WikiText train 共 256 个位置，为每个分支拟合一个温度。单路选中 1、2、5、6、7，双路选中它与 1、2、3、4、5 的组合，系数 1.04233，权重几乎全落在前者。双路对温度校准的最佳单路只少 0.00011 / 多 0.00032 KL。与两域三项质量都可达的原生深度混合比，双路与最佳单路的理想矩阵字节比分别达 1.25446× / 1.25163×。将已能实现的单路和 E153 的普通同步、定时补齐也给比较方，双路空间只有 **1.00872×**。单路还要维持七轮完整缓存，并将前词的五轮算术加到当前扫描中，不能由字节比推得墙钟。校准与测试原始输出均已保留。[校准与逐词结果](../../evidence/154/readouts.jsonl) · [成本、首选和 NLL](../../evidence/154/summary.json)

对两份已缩放的词表分数 $x,y$，沿 $x+a(y-x)$ 的 KL 关于 $a$ 的导数为模型与教师对分差的期望之差，二阶导为分差的方差。因此在 $[-4,5]$ 上二分梯度即可界定全局最优。逐位置允许自由选择六对中最好的一个，其精度界限包含固定温度、有限系数和完整词表。每个测试过的 FP64 独立重算与 FP32 端点相差小于 $4.0\times10^{-7}$ nat，定价另外放宽 $2\times10^{-6}$。给足教师，对可达的单路和原生混合，在已测平均 KL 上也至多 1.10598× / 1.11331×；该教师所选输出按两域三项质量配平为 1.12359×。结束这个双路输出组合的调参和内核。四个分支第一词的完整分数完全相同，说明实际差异在有历史后出现。

另外用 E151 的 3,584 个原前缀给每个词全部正确的后续历史，在固定中点跳跃或花额外两轮求真当前词间自由选择。所有选择独立，每笔同价，按教师 KL 降幅排序即为精确预算上界，加入随机混合时检查原生质量转折。相对普通原生的上限 1.16357× / 1.16812×，让对照也可选固定五扫描深历史后，降至 1.12931× / 1.11824×。这解释了只依赖当前词是否深化的空间。[原前缀选择界和双路上界](../../scripts/depth_bank_report.py)

单路 1、2、5、6、7 比六轮在这八个文本的 KL、真实词 NLL 和首选命中均好。最接近的已有研究已直接用末 $K$ 轮查询逐深度前史，并在训练后的 Huginn 上做跨词回填。保留两个最早真轮再进入深历史要和相同五次扫描的连续末五轮、同预算的一次早轮及四次晚轮、同样有机会修正入口的既有做法比较。不能将跨词补算和读深历史作为新贡献。[Late Entry 原作](https://arxiv.org/html/2611.24576v1) · [Loop Behind](https://huggingface.co/blog/XijieGong/loop-behind-rethinking-where-extra-loops-pay-off-i)

Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，测试、训练 Parquet、PG-19 与各窗的指纹在首行及文档行。单 S4000，Torch 2.11.0.post1，Transformers 4.57.3，主体 27.42 秒，原始文件 680 KiB。中点跳跃的 512 处首选及逐词 KL 都与 E151 完全相同。

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 timeout -k 4 180 /usr/bin/python -u scripts/depth_bank_readouts.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json scratch/wikitext-train-b08601e.parquet evidence/152/sources.jsonl evidence/151/calibration.json experiments/154-depth-bank-readouts/protocol.md evidence/154/readouts.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/depth_bank_report.py evidence experiments/154-depth-bank-readouts/protocol.md > evidence/154/summary.json
~~~
