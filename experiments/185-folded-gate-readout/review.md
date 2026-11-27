# 允许满输出秩后，四次已付门激活仍未给出可用的固定方向

E186 随后求出了验证集的连续最佳幅度，并给逐处可任意改变方向长度的方案算出上界。[连续步长与同等信息的控制](../186-terminal-direction-scaling/review.md)

一次原生下投影前有 17,920 个门激活。每个循环用独立的均衡带符号哈希把它们加到 6,144 个坐标，累加四次后只做一次 6,144→5,280 的稠密修正。当前方法不要求低维瓶颈，也不增加因果历史层。若启用，矩阵为 64.881 MB，加标准化、哈希索引、符号和累加器读写合计约 65.733 MB/词，可以装入 E183 的 117 MB 条件预算。使用冻结的 E024 合并 LoRA 四位基座和 E180 时序。普通仿射词表读出与相同哈希下四次重复最后一轮是独立训练的控制。[预案与已有方法](protocol.md) · [原始特征位置和版本](../../evidence/185/capture.jsonl)

7,680 个 Wiki 训练位置拟合完整稠密岭解，再分别做一次 65,536 词 KL 校准；768 个不重叠文章位置只选阶段和幅度。下面是验证 KL，共同基线为 0.2645。

| 完整矩阵输入 | 岭解半步 | 岭解整步 | KL 校准半步 | KL 校准整步 |
|---|---:|---:|---:|---:|
| 最终归一化的四轮状态 | 0.2729 | 0.3412 | 0.2737 | 0.3423 |
| 全用最后一轮门激活 | 0.2678 | 0.3186 | 0.2692 | 0.3269 |
| 四个循环各自的门激活 | 0.2686 | 0.3187 | 0.2707 | 0.3280 |

三个模型均选择零修正。部署可直接跳过读出，1,536 / 2,048 个测试位置与基座完全相同，至八轮的 KL 为 0.28168 / 0.31976。在与 E183 匹配的 384 / 512 处是 0.26804 / 0.32823，真实词 NLL 3.54010 / 3.45844，首选一致 293 / 348。已选策略对普通位宽与同价合并基线的额外读取收益为零。单独的训练目标、容量和语料都限定了这个结论。粗选的零步长不能排除半步以内的小收益；用已有未缩放岭矩阵和 CPU 做逐词步长核查。[逐词结果](../../evidence/185/positions.npz) · [费用与选择](../../evidence/185/summary.json)

独立 CPU 带符号散加与 MUSA 汇总最大差 $2.99\times10^{-8}$，三个正规方程残差不超过 $2.07\times10^{-6}$。从每个已存岭矩阵取出的 256×256 子矩阵均数值满秩，这项检查只给全矩阵秩的下限。所选各阶段的单独模型文件编号、SHA 和数值样本在拟合记录，185.73 MB 的三份稠密矩阵留在远端可复用缓存。相同 BF16 输出头逐文复现 E183 对照。采集含加载 47.30 秒，峰值 13.924 GB；解算及训练 27.77 秒，峰值 7.143 GB。[拟合与权重指纹](../../evidence/185/fit.jsonl)

Huginn bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 清单 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56。未据零修正启动打包和时延测量。

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 130 /usr/bin/python -u scripts/folded_gate_capture.py ../looped-rope-quant/assets scratch/wikitext-train-b08601e.parquet ../looped-rope-quant/pg19.json evidence/114/margins.jsonl evidence/183/capture.jsonl evidence/183/metrics.npz evidence/180/summary.json evidence/024/lora.pt experiments/185-folded-gate-readout/protocol.md scratch/folded-gate-185 evidence/185
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false timeout -k 3 175 /usr/bin/python -u scripts/folded_gate_fit.py ../looped-rope-quant/assets scratch/folded-gate-185 evidence/185/capture.jsonl evidence/183/metrics.npz experiments/185-folded-gate-readout/protocol.md evidence/185
OPENBLAS_NUM_THREADS=1 timeout 60 /tmp/attention-reader-venv/bin/python scripts/folded_gate_report.py evidence/185/capture.jsonl evidence/185/fit.jsonl evidence/185/positions.npz evidence/183/metrics.npz evidence/183/summary.json experiments/185-folded-gate-readout/protocol.md > evidence/185/summary.json
~~~
