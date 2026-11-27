# 列和积和均正确，误差集中在最终向量写回

固定第一块门值投影、两个输入、同一份掩码与相同的上轮残差。首轮打包粗乘和细乘相对稠密参考分别差 0.0000072 / 0.0000094。第二轮观测四种执行：原样两次、先置零未选输入、再令所有低位也读取。四者的粗乘相对差 0.0000070，细差的分组累加经 BF16 取整后与稠密参考完全相同，最终 FP32 累加状态相对差 0.0000393。即使在同一输入重跑，输出与用实际分组结果重新组装的向量仍相差 0.0121–0.0140，偏差最大的输出行也改变。在对应的实际权重行上由 CPU 独立取码，粗权重和细残差与稠密权重分别逐值一致。[逐模式、逐行与 CPU 核对](../../evidence/175/arithmetic.jsonl)

这组对照把问题定位在负责读写同址 FP32 状态并写 BF16 输出的最后一个核。后续用独立输入、输出缓冲区检验同址更新。S4000 用时 12.09 秒，模型与上游数据 SHA 见原始记录。全部采用 E173 的定点恢复预算。

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3 150 /usr/bin/python -u scripts/column_arithmetic_probe.py ../looped-rope-quant/assets evidence/174/budget.jsonl experiments/175-masked-column-arithmetic/protocol.md evidence/175/arithmetic.jsonl
~~~
