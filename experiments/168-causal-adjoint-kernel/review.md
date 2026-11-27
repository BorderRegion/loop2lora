# 可见读数上的高秩核没有读出教师方向

冻结 Huginn。用 12 篇 Wiki 训练文章的 768 个位置建立核字典，分别预测单位输出下降方向和当前第四轮缺失的状态残差。前者投进严格过去的深层状态空间，按训练半径中位数定尺度；后者直接回写全宽。用另外 4 篇训练文章的 256 处选共同步长。测试仍为 E166 的 8 篇 Wiki 测试文章、8 本 PG-19，各 512 处。所有实际候选只读当前 Prelude、已完成的过去，以及选购的首个注意力子层。真实八轮分布仅用于训练与评分。[预案](protocol.md) · [各个步长的逐词全词表指标和模型、数据指纹](../../evidence/168/kernel.jsonl)

| 实际或诊断政策 | Wiki KL | PG KL | 两域各自等 KL 的矩阵读取比 |
|---|---:|---:|---:|
| 已有 Prelude，核预测输出方向 | 0.12342 | 0.08979 | 0.999 / 0.999 |
| 再执行一次有上下文的首个注意力，核预测输出方向 | 0.12348 | 0.08923 | 0.979 / 0.979 |
| 同样多读一次，只让它看自己 | 0.12680 | 0.08970 | 0.979 / 0.979 |
| 真注意力后，用核直接预测第四轮状态残差 | 0.11990 | 0.08699 | 0.988 / 0.979 |
| 将真的首个注意力子层输出直接作为循环入口 | 0.11794 | 0.08526 | 0.996 / 0.987 |
| 给已有 Prelude 的方向逐词预知最佳步长 | 0.10618 | 0.07935 | 1.051 / 1.032 |
| 本实验全部实测核、步长、直接子层和普通末四任取，观测全免费 | 0.07022 | 0.05467 | 1.163 / 1.146 |

在同一批测试位置，E167 给真正的输出下降方向、半径和最优步长时为 1.227× / 1.191×。可用读数预测方向后，即使逐词再给最优步幅，九套核配置中最好的也仅为 **1.051× / 1.032×**。实际固定政策在 PG 上的最好值为 0.999×。真实首层注意力未能买到足够的额外收益。免费任选已测动作是这份有限菜单的精确最小可达 KL，PG 低于 1.15× 研究门槛；同一选择在六指标共同比价为 1.255×，二者约束不同。停止开发这组核与观测，不追加核宽、数据量或内核搜索。[校准选择、对照和逐域价格](../../evidence/168/summary.json)

每种特征的 768×5280 FP16 字典为 8,110,080 B，每种输出系数同样大。已付浅层输入的方向预测总价 16.970 GB，新测首层需 334,540,800 B 适配器及 QKV/O，增加一个特征字典后总价 17.313 GB。额外历史 KV 和误差行访问、归一化、核计算、历史补完与实际延迟均未计入矩阵比。独立 FP64 显式因果注意力相对差最大 9.04e-7，原生八轮和 E166 自身校准逐词回放一致。核拟合在 FP64 解方程、FP16 存系数，部署数值全部用于真实前向；按单个输出通道计的最大储存后方程相对误差为 9.19%（Prelude）、2.60%（真注意力）、3.21%（自身注意力）。结论针对所测精度、读数、数据量和步幅；模型保持 BF16，尚未检验量化部署的变化。

MTT S4000，46.61 秒含拟合、教师反传、输出及对照。Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`。PG-19 清单、两个 Wiki 划分、全部词号和种子由 E163 固定。训练字典及部署系数的 SHA-256 随校准行保存。[文档、版本及输入哈希](../../evidence/163/trajectory.jsonl)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3 155 /usr/bin/python -u scripts/causal_adjoint_kernel.py ../looped-rope-quant/assets evidence/163/trajectory.jsonl evidence/166/transport.jsonl evidence/167/summary.json evidence/166/weights.npz experiments/168-causal-adjoint-kernel/protocol.md evidence/168/kernel.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/causal_adjoint_report.py evidence/168/kernel.jsonl evidence/166/summary.json evidence/163/trajectory.jsonl experiments/168-causal-adjoint-kernel/protocol.md scripts/causal_adjoint_kernel.py > evidence/168/summary.json
~~~
