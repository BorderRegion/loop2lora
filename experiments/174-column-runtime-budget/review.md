# 十二轮原生已达到候选 KL，十六轮加速取决于其余路径

普通 BF16 十二轮相对原生 32 轮教师的 Wiki / PG KL 为 0.06536 / 0.04613，细位按列更新十六轮为 0.06674 / 0.05838。E172 的八段文本提供质量，E173 相同两段短提示用于实测时间。各域六次自由回灌的普通十二轮为 102.62 / 104.55 ms/词。普通四位十六轮若预先展开，使用 3,162,931,200 B 的 core 投影，实测 133.8 / 133.9 ms/词。E173 标量解包候选慢于普通十二轮 9.89 / 9.71 倍。[普通执行、轨迹校验与时间](../../evidence/174/budget.jsonl) · [联合计算](../../evidence/174/summary.json)

为十六轮的每个投影保存真实输出，再按词和深度逐处回放。每个矩阵 208 项，共 103,567,360 B；同域所有 13 个首选和三个共同输入的完整对数分布与记录者逐位相同。维持其余计算时，每词 78.11 / 84.06 ms。要让候选比普通十二轮快 15%，每词需低于 89.23 / 90.91 ms。扣除回放实耗，只留 11.13 / 6.85 ms。按物理补齐后的两个位面、逐组尺度、细列占四分之一和逐轮的列范数，在每个包每次仅经显存读取一次的理想模型下，16 次投影组读取共 8.661 GB/词。对应 778 / 1,264 GB/s；S4000 厂额定 768 GB/s。把回放和额定带宽下的读时串行相加，条件估计最高约 1.148× / 1.097×。这只是当前 Python 调度、该组短窗和串行计费的诊断。允许 CPU 提交与显存访问重叠、跨核融合或片上复用会改变两项时间，不能据此严格排除其他实现。[厂商规格](https://docs.mthreads.com/s4000/s4000-doc-online/product_specifications/)

在两个较大输出矩阵上，普通实现和打包实现给出的更新列完全一样，门值的同列误差仍达 0.01423。进入已登记的定点数值审计，关闭这一版矩阵核的性能调参。此研究用 S4000 41.85 秒，峰值 11,707,547,136 B。模型、数据版本同 E172，原始记录含各实现 SHA。[误差的定位](../175-masked-column-arithmetic/review.md)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3 120 /usr/bin/python -u scripts/column_runtime_budget.py ../looped-rope-quant/assets evidence/163/trajectory.jsonl evidence/173/decode.jsonl experiments/174-column-runtime-budget/protocol.md evidence/174/budget.jsonl
python3 scripts/column_budget_report.py evidence/173/decode.jsonl evidence/174/budget.jsonl evidence/172/summary.json > evidence/174/summary.json
~~~
