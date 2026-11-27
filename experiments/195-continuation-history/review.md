# 两个真的延续步骤需要当前状态，也需要过去词更新的内容

四轮适配状态保持不变，只把两个输出层都换成真实六轮的严格过去，Wiki 的 293 个教师命中变为 298，PG 的 348 变为 359。反过来，当前状态来自真六轮，两层输出仍使用四轮过去，可达 327 / 404，完整六轮为 333 / 415。两种干预使用同一词序；每个位置的当前 K、V 始终由自己的状态计算。六轮当前状态本身在 Core 内已经读取过深历史。若把二乘二的交互均分，两域 89.1% / 81.3% 的平均 KL 改善随这个当前状态传来。[因果干预、逐处原文 NLL 与教师一致性](../../evidence/195/positions.npz)

| 输出端均用自身历史时，两个后续 Core 可见的严格过去 | Wiki KL | PG-19 KL | 八轮教师命中，Wiki / PG |
|---|---:|---:|---:|
| 第四轮原有 K、V | 0.15202 | 0.19056 | 326 / 391 |
| 只给真延续的 K | 0.14329 | 0.17475 | 324 / 400 |
| 只给真延续的 V | 0.12496 | 0.14324 | 329 / 397 |
| 真延续的 K、V | 0.11559 | 0.12217 | 333 / 415 |

固定第四轮的 K、V，两轮照常算本词并写自己的 Coda 历史，相对四轮基座保住真两轮 KL 改善的 76.1% / 66.8%，首选净改善的 82.5% / 64.2%。即使免收两个当前 Core 的费用、只收未来小模块 64 MB，PG 也未到 KL 0.17838 与 398 个首选，Wiki 达到预定门槛。实际顺序执行这条路径能去掉两个 Core KV 写入面，每个历史词少存 168,960 B；仍需两次完整扫描并重复读取旧历史，未实测延迟。对这条具体路径结束“冻结所有新 Core 历史”的廉价替代推断。[64 MB 的事前质量门槛](../194-predictive-depth-budget/review.md)

以全旧为起点，仅给真实新 V 的 KL 改善是仅给真实新 K 的 3.10 / 2.99 倍。两者之差的 95% 文档区间为 [0.0133, 0.0233] / [0.0234, 0.0394]。但 PG 单给 V 的教师命中为 397，单给 K 为 400。在真实深轨迹上取得的 K 或 V 属于额外信息，这两条没有可执行的等价廉价写入。E130、E132 在其他预算上已有相似观察。E133 的低维预测历史值也已有实测。待辨识的量是在既有键与给定查询下，如何用廉价因果观测恢复受注意力加权的值修正，并同时提供可供后续 Core 使用的当前状态。任何新方法都应和直接更新历史 V 及同价普通低位 Core 比较。[二乘二和 K/V 的交互项](../../evidence/195/summary.json) · [已有低维值写入的对照](../133-endpoint-value-write/review.md)

一个有精确定义的校准目标来自注意力自身。固定本头当前查询、全部键及当前词的值，严格过去的 V 更新对本词注意力输出的改动恰为 $\sum_{i<t}\alpha_{ti}\Delta v_i$。这个式子允许代理直接拟合本词需要的加权量。如果本词状态还要传给下轮，则应同时检验代理生成的状态和历史在相同后续计算下的输出。仅给每个历史词预写 32 个低维值坐标并在未来聚合已有 E133 实测，不能据此主张新颖性。此处使用真实新值的测量给出了训练目标和强对照，未给出免算真实新值的算法。

24 篇旧面板，896 个固定前缀。显式同源 Core/Coda 重放对原隐态与原分数逐元素相同。两个自然端点的 KL、原文 NLL 和首选与 E193 逐词一致，160 次独立窄前缀 FP64 注意力检查最大相对输出误差 0.00350。S4000 31.72 秒，活跃显存峰值 18.350 GB。冻结模型、文本、四轮增益、适配器和逐文输入哈希均随清单归档。[原始采集清单](../../evidence/195/capture.jsonl) · [预案](protocol.md)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 90 /usr/bin/python -u scripts/continuation_history.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/024/lora.pt evidence/183/capture.jsonl evidence/193/capture.jsonl evidence/193/positions.npz scratch/sparse-scores-140 experiments/195-continuation-history/protocol.md evidence/195
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 30 /tmp/attention-reader-venv/bin/python scripts/continuation_history_report.py evidence/195/capture.jsonl evidence/195/positions.npz evidence/192/positions.npz evidence/194/summary.json experiments/195-continuation-history/protocol.md > evidence/195/summary.json
~~~
