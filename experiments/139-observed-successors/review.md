# 已揭晓的历史错词提供少量方向信息，获赠最优系数也未赶上五轮

对每个自然前缀，把严格过去的实际下一词同原生四轮当时的预测相比。记输出矩阵为 $W$。过去位置 $s$ 给出的软纠正 $W_{y_s}-q_s^\top W$ 是当时那个实际词的对数似然对浅轮词表头输入的梯度。当前查询用第四轮输出端最后一次注意力的各头平均概率读取这些梯度。普通正向词向量、扣除先前首选的硬反馈、均匀读取、过去源次序倒置和免费供应每个前词真实深浅输出状态差都用同一组文本。当前及未来的实际词都不能进入读出。[设计和资源上限](protocol.md) · [逐位置分布、最优系数与证书](../../evidence/139/successors.jsonl)

| 比较八轮完整词表，KL 越低越好 | WikiText，1,536 处 | PG-19，2,048 处 |
|---|---:|---:|
| 原生四轮 | 0.38320 | 0.41568 |
| 正向历史词向量，每处可选理想系数 | 0.34536 | 0.37802 |
| 扣除浅轮预测的完整期望向量，同样给理想系数 | 0.34461 | 0.37696 |
| 将同一纠正改为均匀读取 | 0.34165 | 0.37083 |
| 获赠各前词的真实八减四轮输出状态差，按同一路由读一次 | 0.29914 | 0.31649 |
| 任意修正过去出现过的真实词和浅轮首选词 | 0.28457 | 0.27119 |
| 在上述任意修正之外，再加软反馈的理想系数 | **0.26055** | **0.25229** |
| 原生五轮 | **0.22285** | **0.24345** |
| 原生六轮 | 0.11875 | 0.12963 |

两种优势可以一起放开。设 $S$ 是允许改变任意分数的历史词，$d$ 为当前汇总历史给出的整个词表方向。在 $S$ 内把每个概率都设为真实八轮的值，补集乘回正确总质量，则剩余最优化为 $p(\bar S)\min_a D_\mathrm{KL}(p_{\bar S}\Vert\operatorname{softmax}(\ell_{4,\bar S}+a d_{\bar S}))$，条件分布已分别归一化。该式关于 $a$ 凸，对任意正负系数求出使导数过零的区间。Wiki / PG 联合表示超过五轮的 KL 差为 +0.03770 [+0.02656,+0.04991] / +0.00885 [−0.00741,+0.02426]。给精确历史词分数后，另加方向只得到 0.02402 / 0.01890 KL 改善。两项均未触发训练门槛。[配对区间、词集与物理成本](../../evidence/139/summary.json)

只准改历史真实词或浅首选时，平均每处可独立改 52.8 / 118.5 个词。把每个前词的浅轮前八也准许任意改，集合扩大到 196.1 / 421.2 个，最低 KL 为 0.23107 / 0.20630。单独给当前八个候选真值即可达 0.20619 / 0.22460。同分按较小 ID 取，和 E022 原生 top-k 并列截断的逐篇 KL 最大差 0.00424 / 0.00184。词表位置与可取得的分数都比笼统计算词个数更具体。分布保真与贪心命中也须分别计数。以精确历史词分数加理想系数，在这两组前缀与八轮首选一致 1,287 / 1,692 次，原生六轮为 1,247 / 1,616。两种词表指标的高低次序会改变。该理想端点读取了当前教师答案。[早期固定候选结果](../022-shortlist-bound/review.md)

工程上，完整梯度写入要对一份词表加权求和，词表矩阵为 692.06 MB BF16，另需 3.46 亿次乘加/源词。若真实生成输出已经做过纠正，另获取原浅轮分布也须计价。按每源保留 5,280 维 BF16 向量、每次读取一遍，128、512、32,768 个源分别对应 1.35、5.41、346.03 MB，另有读取路由和最后的输出变换。理想系数和任意修正集合均免去了这些费用。该一个方向到此停止。已有的神经缓存、梯度式动态评估和快速权重均可利用前文，本结果衡量的是它们启发的这些具体表示对冻结循环教师的可达性。[连续缓存](https://arxiv.org/abs/1612.04426) · [动态评估](https://proceedings.mlr.press/v80/krause18a.html) · [快速权重](https://aclanthology.org/2022.emnlp-main.661/)

BF16 Huginn 版本 bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw 版本 b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 为 E114 八个固定窗口。S4000、Torch 2.11.0.post1、Transformers 4.57.3。主体 33.40 秒，硬限 180 秒。所有原生控制逐词核对。两语料各选一个位置独立用 FP64 逐前词与词表计算梯度，通道最大绝对差为 $1.3\times10^{-7}$，投影词表最大差 $8.1\times10^{-9}$。明确给真实八减四的 logit 差时求解残差 KL 低于 $3.3\times10^{-7}$。单向或联合的导数区间误差项全体最大 $3.1\times10^{-9}$，该值不含浮点舍入。主体逐位置文件 4,030,118 字节。[执行程序](../../scripts/observed_successors.py) · [复算程序](../../scripts/observed_successors_report.py)

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout 40s /usr/bin/python scripts/observed_successors.py --check
OMP_NUM_THREADS=6 timeout --kill-after=2 180s /usr/bin/python -u scripts/observed_successors.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/132/sources.jsonl evidence/114/margins.jsonl evidence/139/successors.jsonl
timeout 40s python3 scripts/observed_successors_report.py evidence/139/successors.jsonl evidence/132/sources.jsonl evidence/022/shortlist.jsonl > evidence/139/summary.json
~~~
