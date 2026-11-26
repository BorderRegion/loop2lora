# 真中点单独给当前词已能达到六轮 KL，浅轮的双边响应没有做到

冻结 Huginn，在相同的 3,584 个给定前缀上，从三轮末状态发起第四轮的前两个物理层。中央轨迹两侧分别加减半个上轮状态差，三条轨迹同批，各自持有自己的因果历史。用中心状态、上两次中点位移以及非线性的奇偶响应估计第六轮中点。之后真实执行剩余两个物理层、一轮完整 Core 和 Coda，随输入产生新的 K/V。算术账本相当于五次 Core 扫描。真实方向与随机翻转通道符号的同宽对照各买两条额外前半轨迹。[预案](protocol.md) · [逐词分数与干预](../../evidence/151/outcomes.jsonl) · [文档配对与等质量费用](../../evidence/151/summary.json)

| 输出，相对八轮的 KL，越低越好 | WikiText，1,536 处 | PG-19，2,048 处 |
|---|---:|---:|
| 普通五轮 | 0.22285 | 0.24345 |
| 中点只用现有状态和已有位移拟合 | 0.22560 | 0.25386 |
| 再读真实方向的双边响应 | 0.22396 | 0.25434 |
| 同宽度的翻转方向 | 0.22492 | 0.25417 |
| 相同真实读数延迟到轮末才校正 | 0.22401 | 0.24836 |
| 给真实剩余位移在同一 64 维输出空间内的投影 | 0.19753 | 0.23193 |
| 普通六轮 | 0.11875 | 0.12963 |
| **真实六轮中点只给当前词，后续层严格过去用五轮** | **0.09624** | **0.12491** |
| **只把后续层的严格过去换成真七轮历史** | **0.14807** | **0.14668** |
| 当前中点和后续历史同时正确，原生七轮 | 0.03931 | 0.04436 |

单独给当前词真实六轮中点时，后续使用浅历史的八个注意力层包括两个后半层、最后一整轮和两个 Coda 层。生成该真中点本身仍曾读取完整的原生前史。其八轮首选命中为 1,272/1,536 和 1,627/2,048，原生六轮为 1,247 和 1,616。真实词 NLL 为 3.5898 / 3.4184，原生六轮 3.6004 / 3.4094，书籍上略高。单给深历史也有改善。以五轮为起点，当前词独自产生的 KL 降幅为 0.12661 / 0.11853，深历史独自产生 0.07478 / 0.09677，同时提供为 0.18354 / 0.19909。两部分重叠，不能直接相加。

真正可算的中点读数比无扰动在 WikiText 降了 0.00164，在 PG-19 却多 0.00048；相对同宽错配的差也跨零。真实词 NLL 为 3.6858 / 3.5138，首选命中 1,142 / 1,451。给正确的投影坐标是欧氏重建对照，仍落后六轮，其数值不能作为所有任务导向坐标的最优 KL。两列扰动并未通过两域各 0.015 nat 的门槛，结束这项状态拟合与内核投入。单纯并行预测再在线性读出时补偿已有 LoopFold。这里比较在原生非线性计算和历史写入之前交付测量与延后交付的因果差别。[LoopFold](https://arxiv.org/html/2610.35556v1) · [整段端点扰动](../149-readout-perturbations/review.md)

普通五轮及实付 FP32 读出参数合计 20.236 GB/词，三轨前半的额外历史读取在 512 词处约 43.25 MB。普通五、六轮在请求间共用一组深度概率，约 16.66% 请求跑六轮就能同时达到两域六项已测指标，20.773 GB。相对于这一可行基线，矩阵字节比最多 1.02655×。允许普通四轮合并 LoRA 后，19.050 GB 已足够，低于试验臂费用。真实墙钟未测。[等质原生与合并 LoRA 对照](../144-matched-response-cost/review.md)

原生五、七轮从同一切点接到末端的完整词表逐元素复现。三轨的中央状态在所有位置与原生完全相同，两种过去交换的首词也相同。两域显式前缀核对最大注意力修正相对误差为 $1.89\times10^{-7}$，含 BF16 原生舍入的最大输出相对差 0.00339。校准 48 篇独立 WikiText train 共 4,608 处。每个通道拟合线性系数，剩余跨通道响应在校准目标的 64 维空间里用全输入岭回归。拟合中 BLAS 发出一次浮点警告，全部系数核实为有限数。FP64 独立按 4,608 个样本直接计算抽查的原始正规方程，四臂相对残差均小于 $9.4\times10^{-7}$。[拟合与权重指纹](../../evidence/151/fit.json) · [独立双精度核查](../../evidence/151/verification.json)

模型版本与 16 篇 WikiText test、八本 PG-19 的内容摘要存于原始首行。Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`。S4000 校准与测试 24.46、35.07 秒，CPU 拟合 15.57 秒。校准数组 437,945,472 字节，实际拟合权重与数组在远端留存。[校准清单与原始数组 SHA256](../../evidence/151/calibration.json)

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 timeout -k 4 90 /usr/bin/python scripts/midpoint_response.py ../looped-rope-quant/assets scratch/wikitext-train-b08601e.parquet evidence/020/train_panel.json evidence/132/sources.jsonl experiments/151-midpoint-response/protocol.md scratch/midpoint-response-151 evidence/151/calibration.json
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 4 200 /usr/bin/python scripts/midpoint_response_fit.py evidence/151/calibration.json scratch/midpoint-response-151 scratch/midpoint-weights-151.npz evidence/151/fit.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 timeout -k 4 150 /usr/bin/python scripts/midpoint_response_eval.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/132/sources.jsonl experiments/151-midpoint-response/protocol.md evidence/151/calibration.json evidence/151/fit.json scratch/midpoint-weights-151.npz evidence/151/outcomes.jsonl
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 timeout -k 3 75 /usr/bin/python scripts/midpoint_response_audit.py evidence/151/calibration.json evidence/151/fit.json scratch/midpoint-response-151 scratch/midpoint-weights-151.npz > evidence/151/verification.json
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/midpoint_response_report.py evidence > evidence/151/summary.json
~~~
