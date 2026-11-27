# 同一历史空间，按输出选方向能越过成本门槛

在 E166 的 1,024 处，给教师当前入口到最终八轮分布的真实 KL，反传通过末四轮和 Coda。记当前 KL 下降方向为 $b$，过去状态残差的正交投影为 $P$。给定半径 $r=\|P(h^4-g)\|$，线性化损失在这个空间中能下降的最大值为 $r\|Pb\|$，取 $rPb/\|Pb\|$ 达到。每处把 0、1/4、1/2 或 1 倍此向量真实送入冻结模型，选 KL 最低的那一次。教学信息只用于诊断。[预案](protocol.md) · [每处梯度几何和实际前向](../../evidence/167/adjoint.jsonl)

| 教师所给入口修正 | Wiki KL | PG KL | Wiki / PG 等 KL 逻辑矩阵比 |
|---|---:|---:|---:|
| 真实第四轮误差在历史空间的欧氏投影 | 0.09149 | 0.06888 | 1.097 / 1.081 |
| 相同历史空间内的输出下降方向 | 0.05425 | 0.04477 | 1.227 / 1.191 |
| 同秩、同 Gram、通道随机翻转空间的输出下降方向 | 0.05852 | 0.04813 | 1.204 / 1.175 |
| 历史空间正交补中的输出下降方向，同半径 | 0.07549 | 0.06938 | 1.147 / 1.078 |
| 完整空间中的输出下降方向，同半径 | 0.07558 | 0.06946 | 1.147 / 1.078 |
| 单给真实第四轮误差的正交补分量，原始大小 | 0.01626 | 0.01361 | 1.491 / 1.481 |

历史空间平均含有 1.052% / 1.035% 的梯度平方范数，随机错配空间为 0.608% / 0.601%。这是局部导数，较大有限步长的效果可反序。完整空间方向在 305 / 328 处选择零步，历史方向只在 28 / 16 处选择零步，当前四档幅度并未为两种空间分别优化。真实历史比随机空间少 0.00428 / 0.00336 KL，文档配对区间为 [0.00146, 0.00796] / [0.00175, 0.00500]。随机空间同样过线，说明提前知道输出梯度这一项贡献很大。欧氏隐藏误差能量本身低估了这些向量对选词的可用性。[输出灵敏度、步长和强对照](../../evidence/167/summary.json)

真实历史方向共同匹配两域 KL、真实词 NLL 及八轮首选的理想稠密矩阵比为 1.26419×。以自身校准加四轮的 16.954 GB 为基数，即使都能复现这份教师质量，保住两域 1.15× 时新的读取费最多为 1.136 / 0.599 GB。教师梯度、真实半径和逐词选步均未收费，未实现可推理的速度提升。继续条件是用预测时可见的读数恢复这个方向，逐笔计价；真实空间和同秩错配须继续成对评估。全空间梯度或有限步前向未给出非线性 KL 的全局最优值。

原生严格过去与各分支的自身当前 K/V 固定。两域各取 1 处单独反传损失，与总梯度的该行相同，其余 63 行梯度均严格为零。投影正规方程的最大相对差 6.92e-16。E166 的自身校准、真实第四轮和欧氏投影三条读出的逐词分布指标均复现。S4000 总共 30.33 秒，含 E166 独立数值审计；模型、语料和种子沿用 E166。[版本、数据指纹和执行环境](../166-history-state-transport/review.md)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3 135 /usr/bin/python -u scripts/history_output_adjoint.py ../looped-rope-quant/assets evidence/163/trajectory.jsonl evidence/166/transport.jsonl evidence/166/weights.npz experiments/167-output-sensitive-history/protocol.md evidence/167/adjoint.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/history_adjoint_report.py evidence/167/adjoint.jsonl evidence/166/summary.json evidence/163/trajectory.jsonl experiments/167-output-sensitive-history/protocol.md scripts/history_output_adjoint.py > evidence/167/summary.json
~~~
