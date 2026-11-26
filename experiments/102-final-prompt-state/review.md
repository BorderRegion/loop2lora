# 48 GiB 单卡真实驻留三个独立 32K 请求，暖解码合计吞吐提高 19.97%

冻结 Ouro-1.4B BF16，三本 E083 原书，S4000。固定深度前两轮只保留当前隐藏状态，后续仍然真实计算选中的第三轮行。与 E101 一样，未更新 KV 行共享、每轮各自追加新词，整轮连续预留，三个真实提示都建完后，为每本书分别建好 384 MiB 的选块目录。相同 512 词输入、同形状的原生融合注意力上，保留最终状态的执行与模型公开两轮前向输出逐元素相同。CPU 同时检查了每个层轮的输入、位置和跨请求读写隔离。[模型](../../evidence/028/model.json) · [文本版本](../../evidence/076/books.json) · [每阶段分配与逐次同步时延](../../evidence/102/serving.jsonl)

| 暖解码，24 步、每种批量两次 | 每步墙钟 | 实际输出词/秒 |
|---|---:|---:|
| 原布局，两本同时生成 | 181.42 ms | 11.024 |
| 紧凑布局，两本同时生成 | 182.04 ms | 10.987 |
| 紧凑布局，三本同时生成 | 226.83 ms | **13.226** |

吞吐比为 **1.1997×**。第三个请求提高权重矩阵的复用，同时增加独立的 KV 读写，步时从 181.42 ms 增到 226.83 ms。若要求这次并发变化带来至少 15% 吞吐增益，则三请求步时最多可到 236.63 ms。三份实际持久 KV 含映射共 40.573 GiB；全部目录和模型都在卡上时，分配器活跃值 44.372 GiB，建设峰值 44.667 GiB。原布局仅三份 KV 就需 54.036 GiB，驱动报告物理总容量 47.90 GiB。测量全过程没有把历史移出设备。三份压紧提示的本次建设依次用 9.80、8.83、8.74 秒，目录每份约 0.021 秒，暖吞吐单独计量。[门槛和复算](../../evidence/102/summary.json) · [预案](protocol.md)

相同双请求形状下，两布局全部 48 个位置的完整词表最大 logp 差为零。三请求相对各自独立执行，三个 24 词面板首选各 24/24 相同；逐词最大 KL 分别为 0.00241、0.00186、0.00131，真实词平均 NLL 变化 −0.0037、−0.0166、+0.0042。上述输入均按自然词给定；自由生成的长轨迹未在本次评估。当前部分刷新模型相对完整四轮的 KL 在三个 63 词面板上是 0.03490、0.00907、0.01485，第一本仍超出 0.02。整个最后状态试验 97.66 秒，限 135 秒。[单请求完整词表对照](../099-refresh-storage/review.md) · [相对完整模型的质量](../083-independent-refresh/review.md)

E100 在大块预留处失败，E101 推迟建目录后又在 128 MiB 工作分配失败。本次额外去除了固定深度推理对旧整篇状态的持有，三次全程独立材料都能建成并使用。给容量做预算应检查实际分配的时间顺序；仅以三份缓存大小相加会高估原运行时的能力。[E100](../100-resident-requests/review.md) · [E101](../101-deferred-directory/review.md)

**查重结论。** FlashLoop §4.1、§4.3 和附录明确规定，不活动的词继续读前轮 KV，只有活动词产生需保存的新内容；它还对活动处的跨轮残差量化。E099–102 对同一 BF16 近似器的精确共享、48 GiB 容量门槛和实付吞吐是独立的工程证据。只保存活动行这一机制已经公开。E079 对其状态变化排序的比较使用了准确教师行，并未运行 FlashLoop 完整系统。主张算法增量需与它在真实构建、相同资源和后续任务质量下直接比较；层轮低位存储也已有 LoopKV。单纯批量权重复用与分页也已有先例。[FlashLoop 原文 §4](https://arxiv.org/html/2609.29812v1#S4) · [LoopKV](https://arxiv.org/abs/2611.04137) · [PagedAttention](https://arxiv.org/abs/2309.06180)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/resident_requests.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/099/requests.jsonl --check
timeout 135s /usr/bin/python -u scripts/resident_requests.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/099/requests.jsonl evidence/102/serving.jsonl --defer-directory --last-state
python3 scripts/resident_requests_report.py evidence/102/serving.jsonl
```
