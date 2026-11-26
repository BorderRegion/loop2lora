# 全宽门能利用当前操作点，预算内的输入与输出投影各自损失明显

在上一阶段定位到的四个当前词 FFN 上，对同一个输入位移比较三种可支付的读法。一个允许满秩的线性映射用四位整数按行打包。第二个将同一映射限制到校准输入与输出的 128 维子空间。第三个用同一对空间和暂定第六轮已经实算过的门值，重算 17,920 个神经元各自的 SwiGLU 非线性。每个方法产生的输出都作为本路径下一物理层的输入。在训练集的 96 篇文章、9,216 个位置上定好参数后，独立用原先 16 篇测试文章、8 本书的 3,584 个真实前缀计分。[事前定义与门限](protocol.md) · [校准文章、模型及数据版本](../../evidence/143/calibration.json)

| 实际或诊断读法 | Wiki 八轮教师 KL | PG-19 八轮教师 KL | 真实词 NLL，Wiki / PG |
|---|---:|---:|---:|
| 原生五轮 | 0.22285 | 0.24345 | 3.7028 / 3.5126 |
| 暂定第六轮的分支保持固定，真第五轮输入重走残差 | 0.18087 | 0.19291 | 3.6684 / 3.4709 |
| 高精度稠密线性响应 | 0.17704 | 0.19053 | 3.6610 / 3.4659 |
| 同一稠密映射四位打包，58.54 MB | 0.17742 | 0.19063 | 3.6609 / 3.4668 |
| 投影到 128 维的线性响应 | 0.17365 | 0.18706 | 3.6602 / 3.4634 |
| **128 维进出，重算全部非线性门，65.86 MB** | **0.17081** | **0.18387** | **3.6566 / 3.4627** |
| 只压位移输入，给原生全宽下投影 | 0.16361 | 0.17647 | 3.6491 / 3.4548 |
| 用真实当前输入重算全部 FFN，只压输出 | 0.16377 | 0.17611 | 3.6499 / 3.4575 |
| 在各自的真实路径上重算四个完整 FFN | 0.13636 | 0.14980 | 3.6206 / 3.4327 |
| 拿到正确轨迹上四个实际 FFN 响应 | 0.13060 | 0.14239 | 3.6137 / 3.4183 |
| 原生六轮 | 0.11875 | 0.12963 | 3.6004 / 3.4094 |

四位打包相对高精度的 KL 损失只有 0.00038 / 0.00010。1202/1536 与 1540/2048 处，保留全部门的估计和八轮首选相同，原生六轮为 1247 / 1616。相比相同子空间的线性估计，非线性带来的 KL 改善为 0.00284 [0.00164, 0.00420] / 0.00319 [0.00205, 0.00455]。实际捕获当轮门值比用上一轮的同一估计改善 0.01914 / 0.02701。只压输入或只压输出，仍分别比完整 FFN 差约 0.026–0.027 KL。保留真实门值有作用，这组子空间对两端的变化表达不足。校准输入增量能量的秩 128 占比依层为 35.5%、32.1%、29.2%、26.8%，输出占比为 31.7%、24.8%、25.5%、50.1%。这些量按欧氏范数计。[模型与配对区间](../../evidence/143/summary.json) · [校准矩及独立系数指纹](../../evidence/143/fit.json)

补正路径自己重新做完整 FFN 后，和原生六轮仍差 0.01761 / 0.02017 KL，分别少选中 22 / 28 个八轮首选。它与直接供应正确轨迹上的 FFN 响应之间的差额来自两条路径进入物理层时的输入不同。两种预算内方法及沿自身路径算完整 FFN 都未过事前质量线，结束这个四轮起点、一次额外共读 Core 格式下的扩秩、正则和专用内核搜索。[逐位置分数、首选与真实下一词](../../evidence/143/transport.jsonl)

独立用 32 个输出方向核查了 168,960 个实际打包权重和全部 9,216 个训练位置上的高精度岭方程。保存为 FP16 后，各层选中列的最大相对方程残差为 0.000341。单精度小特征问题最初出现 $9.16\times10^{-5}$ 的正交误差，改为双精度在 160 维空间内求特征向量，沿用原样本、子空间和门限。一次 BLAS 矩阵乘法返回了浮点状态警告，程序另检查了所有矩阵元素有限、全部正规方程的相对残差低于 $8.2\times10^{-7}$，独立 FP64 复核如上。两份测试文本各选四个真实物理层，把完整原矩阵在投影位移上的 SwiGLU 变化直接重算，与小矩阵在线执行的相对误差均不超过 0.00139。原四、五、六、八轮和两种重放控制逐位置复现。两次 S4000 作业为 21.98 秒采集、30.66 秒评估，成功的四线程 CPU 拟合为 36.42 秒。临时可再生校准数据和权重共 1,071,090,960 字节，记录 SHA256。按单词逻辑矩阵字节，以原生六轮作分子，四位和门值两法为 1.1522×、1.1518×。实际质量及延迟须各自满足指标。[独立核验](../../evidence/143/verification.json) · [采集](../../scripts/gate_transport_data.py) · [四位打包与拟合](../../scripts/gate_transport_fit.py) · [实际读出](../../scripts/gate_transport.py)

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=4 timeout --kill-after=2 100s /usr/bin/python -u scripts/gate_transport_data.py ../looped-rope-quant/assets scratch/control020-training.pt evidence/020/train_panel.json evidence/142/secants.jsonl experiments/143-gate-transport/protocol.md scratch/gate-response-143 evidence/143/calibration.json
OMP_NUM_THREADS=1 timeout 45s /usr/bin/python scripts/gate_transport_fit.py --check
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout 230s /usr/bin/python -u scripts/gate_transport_fit.py evidence/143/calibration.json scratch/gate-response-143 scratch/gate-weights-143-ritz evidence/143/fit.json
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 timeout 45s /usr/bin/python scripts/gate_transport_audit.py evidence/143/calibration.json evidence/143/fit.json scratch/gate-response-143 scratch/gate-weights-143-ritz > evidence/143/verification.json
OMP_NUM_THREADS=1 timeout 45s /usr/bin/python scripts/gate_transport.py --check
OMP_NUM_THREADS=4 timeout --kill-after=2 110s /usr/bin/python -u scripts/gate_transport.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/142/secants.jsonl evidence/143/calibration.json evidence/143/fit.json experiments/143-gate-transport/protocol.md scratch/gate-weights-143-ritz evidence/143/transport.jsonl
timeout 45s python3 scripts/gate_transport_report.py evidence/143/transport.jsonl evidence/142/secants.jsonl evidence/143/calibration.json evidence/143/fit.json experiments/143-gate-transport/protocol.md evidence/142/summary.json > evidence/143/summary.json
~~~
