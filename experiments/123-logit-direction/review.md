# 一根分数方向能抵达部分深轮选择，真实第五轮的 385 次修正中有 145 次抵达不了

冻结 Huginn BF16，在 E114 的相同 3,584 个给定文本位置重新读取第三、四轮的完整 65,536 词分数。每个位置的原生四、五、六、八轮首选都逐项复现。沿 $\ell_4+a(\ell_4-\ell_3)$ 给每个位置任意正负步长。下表的分母是该语料全部位置，目标是第八轮首选。[事前方案](protocol.md) · [原始读出指纹与版本](../../evidence/123/capture.jsonl) · [汇总](../../evidence/123/summary.json)

| 选择方式 | WikiText-2，1,536 处 | PG-19，2,048 处 |
|---|---:|---:|
| 原生四轮 | 1,073（69.86%） | 1,319（64.40%） |
| 同语料最优的一个固定步长 | 1,075（69.99%） | 1,327（64.79%） |
| 逐位置看答案，只允许向前走 | 1,171（76.24%） | 1,487（72.61%） |
| 逐位置看答案，允许前进与后退 | 1,280（83.33%） | 1,623（79.25%） |
| 原生五轮 | 1,149（74.80%） | 1,460（71.29%） |
| 原生六轮 | 1,247（81.18%） | 1,616（78.91%） |

对教师选的词 $y$ 和任一竞争词 $j$，写 $d=\ell_4-\ell_3$。能选中 $y$ 的步长须满足 $(d_j-d_y)a\le \ell_{4,y}-\ell_{4,j}$。若 $j<y$ 则需严格不等，以复现 PyTorch 在并列时选最小 ID 的规则。全词表半直线的交集给出完整可行区间，包括空集和单点。平行线可以独自排除目标。保留最严的上、下界竞争词和原始 BF16 数值，浮点除法只筛出候选极值，相同舍入结果的分数用精确有理数比较。在每个位置对 $a=-1,0,1,4$ 独立重算完整词表检查。[全部位置的端点与见证词](../../evidence/123/witnesses.jsonl) · [求解与复算程序](../../scripts/logit_direction.py)

PG-19 第 47581 号书，窗口从词索引 2993 开始，窗口内预测位置 168。原文下一个词元是句号。四轮选分号，五轮选句号，六轮选逗号，八轮选回句号。第三、四轮时，句号的分数分别是 14.75、15.9375，逗号为 15、16.125，分号为 15.125、16.5。在这条直线上，句号要赢逗号必须 $a>3$（相等时逗号 ID 更小），要赢分号必须 $a\le-3$。第五轮能作出的选择在整条直线上都没有解。该例说明了一个具体矛盾。全部资料分别记录胜负和不可达位置。[原文词元、各深度首选](../../evidence/114/margins.jsonl) · [可行区间](../../evidence/123/witnesses.jsonl)

真实第五轮把四轮的错误首选改为八轮首选，Wiki 为 142 次、PG-19 为 243 次。其中分别有 48、97 次不存在上述任意实数步长。两语料中，每个位置都允许看见答案时，可超六轮的总余量分别为 33、7 个。所有位置同用一个步长，精确最优覆盖点分别取 $-1/19$、$1/34$。把两语料的系数交换，命中数为 1,070、1,312，均低于各自零步长。两次最优的步长通过扫描所有区间端点和相邻开区间得到。[逐语料和分差分层](../../evidence/123/summary.json)

本项测量只比较给定历史上的首选。LoopCD 已研究跨轮对比、隐状态做对比及任务成绩，以上结果仅给出这一个无筛词线性读出的模仿上限。全部矩阵分别读一次时，BF16 前段、每个 Core、末段加词表头为 1.581、3.274、2.274 GB。若实际各做完整第三与第四轮读出，即便步长免费，相对六轮的逻辑矩阵字节比为 1.222，相对八轮为 1.563。若保留两次读出，又要求矩阵读取量不超过六轮的 1/1.20，留给额外观测的权重读取只有 358.42 MB。此次没有测这种路径的实际时延、生成质量或量化权重。[LoopCD](https://arxiv.org/abs/2610.02185) · [Core 字节](../../evidence/002/bounds.json) · [输出段字节](../../evidence/117/summary.json)

采集 21.08 秒，实际暂存 939,566,456 字节。CPU 提取区间 10.16 秒。对 100 组有理数小词表穷举了 3,118 个区间代表点和端点，同时对 100 组带重复样本复核共同步长的最优值。模型固定为 bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw 为 b08601e04326c79dfdd32d625aee71d232d685c3，八本 PG-19 的窗口哈希见采集记录。采集使用单卡 S4000、PyTorch 2.11.0.post1、Transformers 4.57.3。CPU 首次启动在读分数前遇到 Python 3.10 语法不兼容，改为兼容的元组索引和流式哈希后复算，复用了已采集的分数。[采集程序](../../scripts/logit_direction_capture.py) · [模型与数据记录](../../evidence/123/capture.jsonl)

给定历史、零额外破坏的条件下，PG-19 要匹配六轮需找出 304 个可修正位置中的至少 297 个。用 E124 的区间动态规划检查有几个离散步长足够，再决定是否值得学习选择器。[步长覆盖](../124-step-coverage/review.md)

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
mkdir -p evidence/123
timeout 120s /usr/bin/python -u scripts/logit_direction_capture.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/114/margins.jsonl scratch/logit-direction-123 evidence/123/capture.jsonl
/usr/bin/python scripts/logit_direction.py check
OMP_NUM_THREADS=2 timeout 180s /usr/bin/python scripts/logit_direction.py extract evidence/123/capture.jsonl evidence/114/margins.jsonl scratch/logit-direction-123 evidence/123/witnesses.jsonl
python3 scripts/logit_direction.py report evidence/123/capture.jsonl evidence/114/margins.jsonl evidence/123/witnesses.jsonl
~~~
