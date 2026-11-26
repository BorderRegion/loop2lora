# 最近两次位移有同词特征，但真实未来在其中的投影几乎没有缩小输出差异

冻结 BF16 Huginn，从每个词各自的前四轮状态拟合二阶递推。令 $d_t=h_t-h_{t-1}$，求使 $d_4\simeq\beta d_2+\alpha d_3$ 的最小二乘系数。取 $D=[d_3,d_4]$，伴随矩阵 $C=\left(\begin{smallmatrix}0&\beta\\1&\alpha\end{smallmatrix}\right)$。若该递推在未来四步成立，$h_8=h_4+D(I+C^2)(C+C^2)e_2$；精确恢复未来还需过去的系数可被识别。每个位置有自己的二维平面，可以在高维空间朝不同方向，无需全局通道低秩假设。这是从流体快照线性辨识借来的可检验条件。LoopFold 与 TAPS 已分别研究跨轮预测器与循环更新步长。[事前定义](protocol.md) · [动态模态分解](https://arxiv.org/abs/1312.0041) · [LoopFold](https://arxiv.org/abs/2610.35556) · [TAPS](https://arxiv.org/abs/2609.36653)

在同一 3,584 个固定位置上，表中 KL 均为原生八轮分布对各读法分布的全词表 KL，越小越好。所有路径都经过同一个完整的非线性 Coda，它可以因果读整段候选历史。原生四、五、六、八轮首选全部复现。[逐词选择、KL、真实词 NLL、隐状态几何与系数](../../evidence/127/recurrence.jsonl) · [核验及汇总](../../evidence/127/summary.json)

| 给同一输出段的状态 | WikiText KL | PG-19 KL | 与八轮首选相同，Wiki / PG |
|---|---:|---:|---:|
| 原生四轮 | 0.38320 | 0.41568 | 1,073 / 1,319 |
| 原生五轮 | 0.22285 | 0.24345 | 1,149 / 1,460 |
| 原生六轮 | 0.11875 | 0.12963 | 1,247 / 1,616 |
| 第四轮加四倍最后位移 | 2.79914 | 3.10953 | 352 / 457 |
| 本词已算状态拟合二阶递推，一次走四步 | 0.38027 | 0.41804 | 1,083 / 1,298 |
| 第四轮加真实未来在本词两方向的正交投影 | 0.38024 | 0.42007 | 1,077 / 1,298 |
| 用前一个词提供两方向，其余同上 | 0.38211 | 0.41528 | 1,076 / 1,312 |
| 第四轮加真实未来在本词平面外的正交分量 | **0.01835** | **0.01924** | **1,417 / 1,873** |

设 $\delta=h_8-h_4$，$P$ 是向每个词 $[d_3,d_4]$ 的正交投影。$\sum\|P\delta\|^2/\sum\|\delta\|^2$ 为 5.91% / 6.22%；换上一个词提供方向是 1.16% / 1.12%。两列数据的秩在全部位置都是 2。真实未来在两方向里有一小部分与本词相关，然而把它加回只恢复原生四到六轮 KL 改善的 1.12% / −1.54%。对称干预只加 $(I-P)\delta$，保留四到八轮 KL 改善的 95.21% / 95.37%。两个干预都借用了真实八轮，数值只诊断同词最近两个方向的作用。欧氏最优投影给不出同一平面所有词表优化坐标的质量上界。

实际可执行的二阶估计解释未来位移能量的 4.39% / 5.03%，自己的训练关系 $d_4\approx\beta d_2+\alpha d_3$ 也只解释 4.78% / 6.01%。原文下一词平均 NLL 为 3.86260 / 3.67019，原生四轮为 3.86917 / 3.67045。与原生四轮相比，它修正 34 / 40 个首选，同时损失 24 / 61 个。E123 中原生第五轮纠正且原有词表直线永远选不到的 48 / 97 个位置，这项真实可用预测只找回 0 / 3 个。两语料的可执行门槛与投影门槛均未达到，停止对该平面的系数搜索。此处未检验所有非线性坐标函数、其它物理层提供的新方向或更多历史词产生的控制。[E123 原分数证书](../../evidence/123/witnesses.jsonl) · [原生源码](https://huggingface.co/tomg-group-umd/huginn-0125/blob/bb6621b65e90b6a4b9b29ef88dc83866d450470c/raven_modeling_minimal.py)

在此前锁定的真实标点例中，原文下一词是句号。四、五、六、八轮依次选分号、句号、逗号、句号。二阶递推和真实平面投影都保留了分号，只补平面外分量则选择句号，逐词 KL 从原生四轮的 0.16638 降到 0.00263。一个有意做强的恒速外推也碰巧选中句号，但该位置 KL 达 0.64072，整段输出同样明显恶化。此例对应 PG-19 第 47581 号书从位置 2993 开始的窗口，预测位置 168。[原始标点与可达区间](../123-logit-direction/review.md) · [各读法逐词结果](../../evidence/127/recurrence.jsonl)

相对于原生六轮，四轮加零成本代理的短历史计时拟合为 1.374–1.380×，相对于八轮为 1.749–1.759×。这些上限来自历史长度 128/512 的原生时延拟合；本项未测实际推理加速。一次 S4000 采集 22.75 秒，硬限 95 秒。Huginn 固定 bb6621b65e90b6a4b9b29ef88dc83866d450470c、WikiText-2 raw 固定 b08601e04326c79dfdd32d625aee71d232d685c3、PG-19 用原八本书的锁定窗口。Torch 2.11.0.post1，Transformers 4.57.3，状态来自原生 BF16，短方程和离线投影在 CPU 上以 FP64 求解。101 个合成例核对秩退化、最小范数解、解析四步等价性与正交余量；原始数据为 2,451,043 字节。[同卡时延依据](../../evidence/002/bounds.json) · [采集及合成核对](../../scripts/temporal_recurrence.py) · [独立汇总](../../scripts/temporal_recurrence_report.py)

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
/usr/bin/python scripts/temporal_recurrence.py --check
mkdir -p evidence/127
timeout --kill-after=2 95s /usr/bin/python -u scripts/temporal_recurrence.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/114/margins.jsonl evidence/127/recurrence.jsonl
python3 scripts/temporal_recurrence_report.py evidence/127/recurrence.jsonl evidence/114/margins.jsonl evidence/123/witnesses.jsonl evidence/002/bounds.json
~~~
