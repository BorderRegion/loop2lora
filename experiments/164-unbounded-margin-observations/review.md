# 即使每处都能读教师并任取实系数，PG-19 的锚点读数仍差 0.00119 nat

给定冻结 Huginn 连续末四轮的前 32 词、同一份原生八轮历史和已付的四个 Coda 子层读数，让每处能提前看教师，自己选择一组任意有限实系数。在同一位置，对各候选使用这些共同系数。训练集大小、控制器形式、系数正负或极值均不限制此最优值。结果沿用 [E163 的独立 1,024 个测试位置](../163-coda-margin-dynamics/review.md)，每域 512 处。

| 可用的真实坐标，均另含名单共同截距 | 最小 KL，Wiki / PG | 对普通深度、连续晚入及校准的等 KL 读取比上限，Wiki / PG |
|---|---:|---:|
| 浅层对数赔率 | 0.10057 / 0.07383 | 1.0693× / 1.0583× |
| 加两个注意力子层的增量 | 0.08368 / 0.06096 | 1.1216× / 1.1169× |
| 加两个 FFN 子层的增量 | 0.07874 / 0.06114 | 1.1369× / 1.1161× |
| 四个子层都加 | 0.06810 / 0.05488 | **1.1698× / 1.1446×** |
| 四个子层都加，候选间轮换读数 | 0.07429 / 0.05662 | 1.1507× / 1.1367× |

若要达到 1.15× 的同 KL 读取比，用这些读数时两个域分别需要 KL 至多 0.07450、0.05370。Wiki 的可达解好过该线 0.00640，PG 的全局下界仍高 0.00119。读数与对应候选正确对齐有信息，但 PG 的差距对任意逐词系数成立。两语料都过线是事前条件，故关闭这套共享候选方向的动态系数预测。单个候选可得到各自的新信息时，这个结论的前提会改变。这里按域只配平 KL，并按矩阵读取定价；E163 另报两个域三项指标共同配平的实际拟合结果。[全部数值和版本](../../evidence/164/bounds.json)

### 为什么下界能覆盖所有实系数

共同截距可自由匹配整个名单的概率总量。设 $p$ 是八轮在名单内的条件分布，$X$ 的每一行是一个候选的已有分数及子层读数。余下的估计是 $q_\theta=\mathrm{softmax}(X\theta)$。给出分布 $r$ 满足 $\sum r=1$、$r\ge0$、$X^\top r=X^\top p$，对任意 $\theta$ 都有

$$
D_{\rm KL}(p\Vert q_\theta)=H(r)-H(p)+D_{\rm KL}(r\Vert q_\theta).
$$

于是熵差给所有读法下界，一个具体的 $\theta$ 给上界。乘八轮的名单质量，加上固定的名单外条件误差就得到全词表的区间。代码按真实落盘的 FP16 / FP32 坐标和概率构造有理数矩约束，把非枢轴分量固定为已存的 binary64，精确解其余至多六个分量，逐条验证所有矩、正性和归一化。5,120 组构造都可直接使用，无须向教师收缩。用 42 位十进制抽验熵，再核算上下界差确实等于证人本身的 KL。约束可行性为精确算术；全词表误差继承 E163 的浮点采集精度，以下界区间只描述给定读数和概率。逐处优化上下界差均低于 $4.1\times10^{-11}$ nat。[逐位置证人](../../evidence/164/moments.npz) · [无需求解的验证入口](../../scripts/unbounded_margin_observations.py)

模型 bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 的书、位置和词 ID 见 [E163 采集记录](../../evidence/163/trajectory.jsonl)。单线程 CPU 求解 9.72 秒，仅读证人重新验证 4.50 秒，报告逐字节相同。证人文件 1,390,647 字节。指数族的矩匹配和熵对偶已有成熟理论，这里用来回答冻结执行路径的条件上限。[事前条件](protocol.md) · [Csiszár 的 I 投影](https://web.mit.edu/course/6/6.291/www/handouts/csiszar_Idiv.pdf)

~~~sh
OPENBLAS_NUM_THREADS=1 timeout 120 /tmp/attention-reader-venv/bin/python scripts/unbounded_margin_observations.py evidence/163/trajectory.jsonl evidence/163/observations.npz evidence/163/outcomes.json experiments/164-unbounded-margin-observations/protocol.md evidence/164/moments.npz > evidence/164/bounds.json
OPENBLAS_NUM_THREADS=1 timeout 120 /tmp/attention-reader-venv/bin/python scripts/unbounded_margin_observations.py evidence/163/trajectory.jsonl evidence/163/observations.npz evidence/163/outcomes.json experiments/164-unbounded-margin-observations/protocol.md evidence/164/moments.npz --verify | cmp - evidence/164/bounds.json
~~~
