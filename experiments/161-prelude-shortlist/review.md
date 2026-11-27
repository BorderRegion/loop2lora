# 循环入口的读数能否从历史候选中选出值得预备的下一词

在六个独立请求上重新执行冻结 Huginn 八轮贪心，逐处复现 E160 的 288 个输出。每处用已知后缀、WikiText 训练集二元词频、同词最近已经完成的八轮候选，构造最多 16 项的名单。对生成部分只取至少落后三处的旧读出。假定将候选随父词一同做两层 Prelude，再按父词 Prelude 表示只让一个候选进入昂贵的 Core。采集取得了真实前缀上的父词表示、真实目标和实际输出矩阵行的分数。多分支 Prelude、跨块并行与权重读取时间留在逻辑重放中。[事前对照和资源](protocol.md) · [原始逐词读数](../../evidence/161/shortlists.jsonl)

| 八轮下一词命中，分母每域 96 词 | WikiText | PG-19 | 算术 | 合计 |
|---|---:|---:|---:|---:|
| 后缀复制 | 27 | 31 | 10 | 68 |
| 训练词频首选 | 16 | 19 | 6 | 41 |
| 同词旧八轮首选 | 26 | 26 | 12 | 64 |
| 三个来源名次合并，取一个 / 两个 | 37 / 46 | 31 / 41 | 14 / 14 | 82 / 101 |
| Prelude 直接点积 / 逐通道校准 / 加秩 32 校准 | 5 / 6 / 9 | 7 / 11 / 11 | 3 / 4 / 6 | 15 / 21 / 26 |
| 秩 32 分数加来源对数分数，取一个 | 12 | 25 | 8 | 45 |
| 整个名单覆盖 | 68 | 60 | 37 | 165 |

以四次 Core 权重扫描为一组，核算每个请求的起始准备、每个验证块和未备好下一真实词的补算。来源固定排序加概率分配在六个请求总计 255 组，直接保留两个来源候选用 257 组，事前的秩 32 加来源排序用 277 组。若要相对直接保留两个达到 1.15×，新方法每组耗时至多为其 0.807 倍，同时还要负担额外候选的 Prelude 工作。已关闭该读出和树执行器的开发。若逐处预知 16 词里该选谁、又免费备好下一起点，所需组数下界为 196，先对不相交的相邻词求最大匹配，再以独立贪心复核。[逐块重放和对照](../../evidence/161/retention.json)

### 哪一部分可以由数学排除

给同一套已测分数加一个逐处可变系数。设候选的来源对数分数为 $b_w$，秩 32 读数为 $s_w$。要让 $w$ 胜出，所有其他词 $v$ 都须满足 $a(s_w-s_v)\ge b_v-b_w$，平分时较小词 ID 优先。以实际二进制浮点分数对应的有理数解这些半区间，并以可行点复算首选。对全部可行词和两个结束位置分配法做最短路，每一块按真实后继收费。每篇开头另收一组，每块确认一词或两词。每篇前三处另以穷举核验。[分析设定](direction.md) · [可行词、最优路径和证据](../../evidence/161/direction.json)

| 四扫组数 | WikiText | PG-19 | 算术 | 六请求同一对照 |
|---|---:|---:|---:|---:|
| 最好的固定一词或两词来源对照 | 78 | 81 | 94 | 255 |
| 逐处预知最佳非负系数和分配法 | 76 | 78 | 92 | 246 |
| 逐处预知任意正负系数和分配法 | 75 | 75 | 90 | 240 |
| 在同一名单任取一个词和分配法 | 65 | 67 | 75 | 207 |

分域与合计各自使用在其范围内最好的固定普通策略，所以第一行分域值不直接相加。当前排序方向把正确后继列为可达首选的上限为 97 处（非负）或 109 处（任意符号），整份名单含有 165 处。在真实轨迹、两个可选分配法和同组时间条件下，分别有 255/246 = 1.037×、255/240 = 1.063×、255/207 = 1.232× 的上界。因而继续调同一个方向的幅度无法达到 1.15×。全名单结果给候选间确有不同信息的读法留下可检验的空间。六条短轨迹、八轮贪心、四个后继准备名额和忽略额外行时间都是此结论的条件。

### 复现与数值核查

Huginn 版本 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw 版本 `b08601e04326c79dfdd32d625aee71d232d685c3`。词频来自训练文件的 2,552,751 个分词，校准只用预定的 16 篇训练文、1,536 个位置。两个 WikiText 测试提示、两个 PG-19 提示和两个算术提示的 token、随机种子及书单哈希与 [E160](../160-successor-preparation/review.md) 对齐。S4000 采集含校准用 49.85 秒，限时 120 秒。秩 32 校准器的实际 FP16 系数共 718,080 字节。拟合时底层矩阵乘发出数值警告，独立 FP64 抽查 Gram 相对误差为 $1.11\times10^{-7}$，落盘系数在抽查列的正规方程相对残差为 $1.55\times10^{-4}$，六篇首处候选点积与双精度之差最大为 $1.61\times10^{-6}$。方向分析用 CPU 0.41 秒。[落盘系数](../../evidence/161/lens.npz) · [采集](../../scripts/prelude_shortlist.py) · [普通对照](../../scripts/prelude_shortlist_report.py) · [区间与动态规划](../../scripts/prelude_direction.py)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 4 120 /usr/bin/python -u scripts/prelude_shortlist.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json scratch/wikitext-train-b08601e.parquet evidence/160/positions.jsonl evidence/155/entries.jsonl experiments/161-prelude-shortlist/protocol.md evidence/161/lens.npz evidence/161/shortlists.jsonl
OPENBLAS_NUM_THREADS=1 timeout 45 /tmp/attention-reader-venv/bin/python scripts/prelude_shortlist_report.py evidence/161/shortlists.jsonl evidence/160/positions.jsonl experiments/161-prelude-shortlist/protocol.md evidence/161/lens.npz evidence/160/groups.json > evidence/161/retention.json
OPENBLAS_NUM_THREADS=1 timeout 45 /tmp/attention-reader-venv/bin/python scripts/prelude_direction.py evidence/161/shortlists.jsonl evidence/160/positions.jsonl evidence/161/retention.json experiments/161-prelude-shortlist/direction.md > evidence/161/direction.json
~~~
