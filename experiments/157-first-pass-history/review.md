# 早轮历史有用，直接换到第一次晚轮读取却不合适

冻结 Huginn，复用 E155/E156 的 2,048 个相同已知前缀。第一次实际扫描的四层可分别去读原生第 1–4 轮的严格过去，当前词的查询和自身 K/V 随自己的路径重新计算。余下三轮及输出端均相同。穷举全部 35 种非降深度地址，另实算两种四库合并。表中数字是相对八轮教师的全词表平均 KL。

| 首扫四层所读的过去 | WikiText | PG-19 |
|---|---:|---:|
| 全第 1 轮 | 0.19530 | 0.15329 |
| 全第 2 轮 | 0.18457 | 0.14326 |
| 全第 3 轮 | 0.16448 | 0.12758 |
| 全第 4 轮，普通连续末四轮 | **0.15858** | **0.12262** |
| 按层依次读 1、2、3、4 | 0.17761 | 0.14053 |
| 各深度的输出取等权平均 | 0.16711 | 0.13093 |
| 对深度和词位置联合做 softmax | 0.17073 | 0.13497 |
| 看过教师后逐位置在 37 项中选 | 0.12605 | 0.10066 |

普通连续末四轮在两域分别取得这 37 个固定方法中最低的平均 KL。预先指定的 1234 比它多 0.01903 / 0.01791，可复算的按篇配对区间为 [0.01271,0.02470] / [0.01287,0.02331]。选择 4444 时，每个位置的 KL、NLL 和被选词均与 E156 存档相同。四库合并另设只返回末库的相同实现，亦逐项复原。两域各一文、每个物理层、两种合并规则在第 0、41 个位置与显式 FP64 前缀的最大相对误差为 0.00243。[全部路径与检查](../../evidence/157/reads.jsonl)

严格过去由独立原生路径生成，因此当前选择不影响这组给定前缀上以后位置的缓存。若路由免费且可读取每一处教师分布，逐处选 KL 最小即为有限动作集在该面板的准确最优。只准 35 个单库动作，等 KL 逻辑矩阵字节比上界 1.09473× / 1.08683×。再免费加入两种四库读法，上界为 **1.09538× / 1.08746×**，均低于预案的 1.15×。普通方法可按同一组概率混合，并可用 E155/E156 的直接四/五轮及其校准。对同一个 37 项事后选择的实际 NLL、首选一并要求两域共同配平，字节比为 1.11825×。结束该地址选择器和内核。[成本及区间](../../evidence/157/summary.json)

对四库的真实增加量为每个过去位置 253,440 字节，短面板每词平均多 16,093,440 字节。约束中的单扫描投影和 FFN 矩阵读取相同，原生历史的并行补齐、设备有效带宽及实际时间另需实测。E156 的大效应发生在三轮非线性演化持续访问过去时。这次替换一次已有扫描的读取地址只覆盖其中一种实现。

模型 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 源指纹及每段上下文由 E155 固定。S4000 采集 56.98 秒。[事前对照](protocol.md) · [设备程序](../../scripts/first_pass_history.py) · [成本程序](../../scripts/first_pass_history_report.py)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 4 135 /usr/bin/python -u scripts/first_pass_history.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/155/entries.jsonl evidence/156/entries.jsonl experiments/157-first-pass-history/protocol.md evidence/157/reads.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/first_pass_history_report.py evidence/157/reads.jsonl evidence/156/entries.jsonl evidence/155/entries.jsonl evidence/156/summary.json experiments/157-first-pass-history/protocol.md > evidence/157/summary.json
~~~
