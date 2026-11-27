# 两个真实锚点只找回了 181 个深轮修正中的 13 个

在 Huginn-0125 的原权重四位路径上，第五轮仍有 217 处选词与两次独立的 BF16 八轮教师都不同。原四位 Core 真正再算三轮，能在其中 181 处选回教师词。只给模型本词的 Prelude 和真实第四、五轮，学习全宽可逆坐标与可复合的运动矩阵，能找回 13 处。给每个预测距离分别学习一个自由矩阵，能找回 15 处。这里按同一批词计交集，位置并未按两条近似方法的输出筛选。[逐位置证据](../../evidence/202/positions.npz) · [全部修回、损坏及交集](../../evidence/202/summary.json)

| 执行路径 | Wiki 全词表 KL | Wiki 首选 / 384 | PG-19 全词表 KL | PG-19 首选 / 512 | 找回真实八轮的 181 个修正 |
|---|---:|---:|---:|---:|---:|
| 普通五轮 | 0.24667 | 285 | 0.27377 | 354 | 0 |
| 五轮后闭式折叠三步 | 0.24831 | 286 | 0.27537 | 359 | 13 |
| 同输入、同推理费用的自由端点 | 0.24932 | 285 | 0.28045 | 359 | 15 |
| 普通六轮 | 0.14913 | 314 | 0.15837 | 392 | 82 |
| 真实第六轮之后折叠两步 | 0.14940 | 308 | 0.15722 | 392 | 86 |
| 普通八轮 | 0.03735 | 347 | 0.02746 | 461 | 181 |

表中 KL 与首选均对原 BF16 八轮计算。按两次教师一致的位置计，折叠三步在 Wiki 修对 3 处、改坏 2 处，在 PG 修对 12 处、改坏 8 处。把所有 3,584 个留出位置都计入，折叠相对普通五轮的 KL 差为 +0.00023 / +0.00096，按文章重采样的 95% 区间分别为 [−0.00304, 0.00390] 和 [−0.00085, 0.00363]。换用上一词经等模缩放的位移，两个区间内也难以区分真假位移的 KL。真实第六轮给出的收益远大于随后附加的两步预测。[配对区间、直接端点和错配对照](../../evidence/202/summary.json)

## 可折叠的等式与可预测的运动

已知两个真实状态时，如果本词潜坐标满足 z′=zA+b，则 b=z₅−z₄A。一次乘法即可求出 z₅+(z₅−z₄)(A+A²+A³)。选定模型的双精度展开与闭式的相对差低于 1.6×10⁻¹⁵，部署精度计算对三步位移的差小于 0.29%。第六、七、八轮分别与普通四位真实分布比较，在 Wiki 上折叠追回 4.79%、0.49%、−0.11% 的五轮 KL 差距，在 PG 上追回 3.11%、−0.36%、−0.83%。三步时两域的隐态均方误差也高于直接保留第五轮。[模型和公式](../../scripts/reversible_depth.py) · [三个步长的结果](../../evidence/202/summary.json)

可逆坐标保留全部 5,280 个通道，训练共享四层条件加法耦合。选模以独立的 12 篇 Wiki 到原四位八轮的 KL 为准。原坐标 ridge 初值为 0.25149。闭式模型的六次训练记录为 0.25313、0.25601、0.25858、0.26329、0.27638、0.27469，最后选回恒等坐标和初始 ridge。三个自由端点在第一轮达到 0.24937，两个测试域在相同价格下均未过线。主法已选模型可以把两次坐标变换全部省去，按原坐标 ridge 的较低费用计算也达不到目标。本结果约束这次坐标族、目标、训练数据和校准预算。[训练、选模和检查点哈希](../../evidence/202/fit.jsonl)

另用现有隐态在 CPU 上求了一个精确的方向上界。设 u=h₅−h₄、v=h₈−h₅，每个位置若能事先看到真实终点，可以任取实数步长 α。使 ‖v−αu‖² 最小的解为 α=⟨u,v⟩/‖u‖²。对全文词按未来位移能量加权，真实上一轮方向最多解释 Wiki 的 1.243%、PG 的 1.252%。把每个词拆成 55 个通道组，让每组各自知道最佳步长，上界也只有 2.250% / 2.262%。这是对沿指定方向外推的隐态平方误差界。输出边界可能只依赖少数方向，对真正选词能力的判断采用上表里的干预与教师命中。[逐词投影与正交残差](../../evidence/202/direction.json) · [原始能量](../../evidence/202/direction.npz)

## 费用与去留

一轮普通四位 Core 的矩阵费为 0.92730 GB/词，固定部分为 3.85499 GB/词。五轮加折叠共 8.49938 GB，普通八轮为 11.27338 GB。假定两次正向编码合批、临时状态局部复用，收费模型中同质量矩阵读量比可达 1.3264。三轮共省 12 个 Core 注意力层的历史 KV，每个历史位置 253,440 B（BF16）。共同的前导和输出各有两层，按相同 KV 宽度计，保存层数从 36 降至 24。本次质量回放用 BF16 展开四位权重执行。现实延迟另受权重打包、层级缓存、算子调度和其他流量影响。

与现有可执行对照及同价自由端点比较，主法在 Wiki / PG 的等 KL 读量比分别为 0.906 / 0.933，等首选比为 0.861 / 0.909。低于一代表已有对照用更少的逻辑读量即可达到该指标。即使让选择器在固定五轮后逐词免费查看教师，从所有已记录的四、五轮和折叠输出中任选，两个域分别最多命中 315 / 419，零附加费用时至少需 336 / 424。单独按词取最小 KL 仍为 0.21436 / 0.24558，门槛为 0.10097 / 0.10366。此上界只覆盖在各自已生成的 Coda 历史上选择已记录输出。结束对这组锚点和坐标的宽度、步长及融合内核投入。本阶段尚无同质量单卡实速。[预登记与含费用门槛](protocol.md) · [可执行对照费用和逐词上界](../../evidence/202/summary.json)

跨领域已有可逆坐标下的 Koopman 动力学、实测非线性系统的线性嵌入，以及可精确反解的加法耦合。直接相关的 LoopFold 同时训练模型、预测器和校正器，让不同深度的 Core 并行执行。本实验冻结已发布模型，用两次真实循环确定逐词外力，跳过后续 Core，并用同信息同价的自由矩阵检验共享生成算子的贡献。两种测试方案均未获得所需质量。[可逆 Koopman 坐标](https://arxiv.org/abs/2110.07786) · [线性动力学嵌入](https://arxiv.org/abs/1712.09707) · [NICE](https://arxiv.org/abs/1410.8516) · [LoopFold](https://arxiv.org/abs/2610.35556)

## 版本、工程核对和命令

Huginn-0125 修订 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw 修订 `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 清单 SHA-256 `df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56`。S4000 上使用 torch 2.11.0.post1、Transformers 4.57.3。复用 E196 的种子、Prelude、BF16 原教师特征和原文标签，独立重算原四位 Core 的第 1 至 8 轮。训练 96 篇、单独验证 12 篇、留出 16 篇 Wiki 和 8 本 PG-19。四条原生对照在 896 个匹配测试位置及 768 个验证位置的首选、KL 和 NLL 均复现，数值最大差为零。三段 9 词的随词 Coda 缓存核对中，只创建了第 −1、−2 层。三段的逐词首选与前缀一次计算全部一致，折叠状态截短前缀与全前缀对应位置逐元素一致。这些核对只覆盖给定状态的折叠和输出段，任务质量取固定真实前缀。[捕获清单](../../evidence/202/capture.jsonl) · [缓存与数值核查](../../evidence/202/eval.jsonl)

首次捕获已写完 132 个文件和全部逐文核查，在最后的汇总断言把 1,664 条参考行与只含测试的 896 比较而退出。修正断言后用 CPU 逐文件重新核对 SHA、输入标识、参考行数，补齐结束记录。最初执行源码可由核对程序按单行替换恢复并与日志哈希匹配。没有重复上卡捕获。捕获日志从创建至最后一篇写入相隔 31.17 秒，精确含加载总时长和峰值未保存，每篇均通过 26 GiB 上限。训练含加载 66.69 秒、峰值 7.79 GiB，留出评估 30.98 秒、峰值 7.32 GiB。附加方向定界只用 CPU 1.60 秒。大隐态暂存 1.27 GB，提交逐位置证据、哈希及三份校准权重约 13.2 MB。[恢复核查](../../scripts/reversible_capture_receipt.py) · [逐次训练记录](../../evidence/202/fit.jsonl)

以下为从空输出目录复现的命令。已经封存的首次捕获用 `reversible_capture_receipt.py evidence/202/capture.jsonl scratch/reversible-202 evidence/196/capture.jsonl evidence/193/positions.npz scripts/reversible_depth_capture.py 31.167687156` 做过一次 CPU 核验。修正后的完整捕获会直接写结束记录。

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
protocol=experiments/202-reversible-depth-coordinates/protocol.md
assets=../looped-rope-quant/assets
timeout 125s /usr/bin/python -u scripts/reversible_depth_capture.py "$assets" evidence/196/capture.jsonl scratch/future-step-196 evidence/193/capture.jsonl evidence/193/positions.npz "$protocol" scratch/reversible-202 evidence/202
timeout 295s /usr/bin/python -u scripts/reversible_depth_fit.py "$assets" evidence/202/capture.jsonl "$protocol" scratch/reversible-202 evidence/202/weights evidence/202
timeout 115s /usr/bin/python -u scripts/reversible_depth_eval.py "$assets" evidence/202/capture.jsonl evidence/202/fit.jsonl evidence/193/positions.npz "$protocol" scratch/reversible-202 evidence/202/weights evidence/202
OMP_NUM_THREADS=1 /usr/bin/python scripts/reversible_direction_bound.py evidence/202/capture.jsonl scratch/reversible-202 evidence/202
OPENBLAS_NUM_THREADS=1 /usr/bin/python scripts/reversible_depth_report.py evidence "$protocol"
~~~
