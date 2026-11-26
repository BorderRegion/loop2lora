# 六条原生贪心轨迹上，二词验证块的结束位置已经较容易预测

冻结 Huginn 原生八轮，两个新 WikiText 段、两个 PG-19 段和两道新算术提示，每个真实自由生成 48 词。独立的单行持久 KV 贪心从头复算了全部 288 个验证词。读严格过去原生八轮 K/V 的连续末四轮 5–8 从标准初态进入，在这组真实前缀上，前 1、2、4、8 候选依次覆盖 242、274、284、287 个八轮首选。原生前四轮候选对应为 192、232、261、275。E156/159 的给定文本使用末四轮 4–7 和七轮历史，两个面板的条件不同。[每处真实提议、概率和版本](../../evidence/160/positions.jsonl)

在 180 个位置能从已见前缀复制后继，68 次正好是原生八轮下一词。一个根词及提前猜的后继若都备好原生前四轮，就可以共读后四轮验证。对已给出的猜测、相同的原生历史，设 B 为实际验证块数，M 为相邻块间未备好正确起点次数。每个独立请求付一组开头准备，故组数精确为 B+1+M。各组按四轮权重扫描，所有新增行按免费算。下表由真实生成的词逐步回放，包含末块和未命中。

| 四扫组数，越低越好 | WikiText 96 词 | PG-19 96 词 | 算术 96 词 | 总计 |
|---|---:|---:|---:|---:|
| 普通最多八词的后缀复制块，先准备再验证 | 138 | 132 | 172 | 442 |
| 单词流水，准备四个后继 | 98 | 98 | 102 | 298 |
| 二词块只准备概率较大的结束位置 | 86 | 84 | 98 | 268 |
| 两个结束位置各给两份 | 85 | 81 | 97 | **263** |
| 随后缀词概率分四份，两端各留一份 | 86 | 81 | 98 | 265 |
| 每一块都提前知道结束位置与下一输入 | 83 | 77 | 91 | 251 |

预定分配对同预算的单结束位置方法总组数比 1.01132×，三个域分别 1.00000× / 1.03704× / 1.00000×。即使所有验证块的后继都准备正确，相对已有各给两份，组数提升至多 263/251 = **1.04781×**，各域 1.02410× / 1.05195× / 1.06593×。停止该名额选择器及专用内核。这个界固定了每块内部的后缀猜测；改变能在一块内确认的词数会改变 B。Saguaro 已明确定义按验证停止位置、纠正词缓存下一份草稿。仅预判多个结束位置无法作为新颖性主张。[逐块事件与时间单位](../../evidence/160/groups.json) · [Saguaro](https://arxiv.org/abs/2603.03251)

实际 GPU 运行产生并复核了单行原生轨迹以及两种提议分布。未执行的分支、后继缓存预付及组数收益均为逻辑重放，不是实测加速。提示、词 ID 和初态种子已保存，模型 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 两段为既有原书各自位置 864–959。S4000 采集和独立解码共 75.46 秒。[事前门槛](protocol.md) · [采集](../../scripts/successor_preparation.py) · [独立后缀及组数复核](../../scripts/successor_schedule.py)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 timeout -k 4 145 /usr/bin/python -u scripts/successor_preparation.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/155/entries.jsonl experiments/160-successor-preparation/protocol.md evidence/160/positions.jsonl
OPENBLAS_NUM_THREADS=1 timeout 45 /tmp/attention-reader-venv/bin/python scripts/successor_schedule.py evidence/160/positions.jsonl experiments/160-successor-preparation/protocol.md evidence/155/entries.jsonl > evidence/160/groups.json
~~~
