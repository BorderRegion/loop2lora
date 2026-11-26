# 三份全覆盖四位请求实际驻留，暖吞吐比同为三轮预填的普通 BF16 双请求高 14.29%

只对第三篇提示的第三轮 FFN 按 2,048 行计算；每个查询仍能访问全部因果前文。512 词用更小块走同一修改，三轮末状态与公开前向逐元素相同。冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000，三个不同的 PG-19 32,704 词提示，均真实完成三轮预填，再逐步用四轮解码。两种布局的单请求在 E083、E106 对三本的后 63 个自然词均满足教师 KL ≤0.02、真实词 NLL 增量 ≤0.05。[预案](protocol.md) · [数据指纹](../../evidence/076/books.json) · [原始分配、时间与对齐的 24 步](../../evidence/109/serving.jsonl)

| 暖解码布局 | 整批每步 | 合计词/秒 |
|---|---:|---:|
| 普通 BF16 完整三轮预填，两篇同时 | 181.85 ms | 10.998 |
| 四位全覆盖，两篇同时 | 189.93 ms | 10.530 |
| 四位全覆盖，三篇同时 | 238.68 ms | **12.569** |

每个批宽均预热，再取交错的两次 24 步。三篇对两篇的吞吐比 **1.14286×**；同为两篇时四位略慢。按本次双请求计时，要达到预设 15% 增益，三篇整批需在 237.20 ms 内，实际超出 1.48 ms。保留实测 14.29%，结束为跨这条细线而调参。四位三批对各书单批的首选一致数为 24/24、24/24、23/24，最大 KL 为 0.00321、0.00294、0.00256，均过原先的批处理核验。相同形状的两次运行全词表逐项一致。这里只测给定历史，不代表自由生成或任务准确率。[逐书比较和复算](../../evidence/109/summary.json)

三份提示构建各花 12.50、11.41、11.77 秒。持久 KV 共 40.843 GiB，三份目录就绪时分配器活跃 44.653 GiB；含建目录的累计峰值 44.808 GiB。先前只在四分之一位置实算第三轮的 BF16 三请求为 13.226 词/秒，其吞吐比本次四位三请求高 5.23%，但在 6941 的单书 KL 为 0.03490，对应四位为 0.01438。两组测量在同一机器上分次完成，不能把这 5.23% 算作相同质量门槛下的方法增量。耗时 117.41 秒，硬限 165 秒。[原稀疏吞吐](../102-final-prompt-state/review.md) · [四位质量](../106-packed-third/review.md) · [中间分配失败](../108-packed-residents/review.md)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/packed_residents.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/106/packed.jsonl evidence/083/requests.jsonl evidence/107/summary.json --chunk 2048 --check
timeout 165s /usr/bin/python -u scripts/packed_residents.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/106/packed.jsonl evidence/083/requests.jsonl evidence/107/summary.json evidence/109/serving.jsonl --chunk 2048
python3 scripts/packed_residents_report.py evidence/109/serving.jsonl evidence/102/summary.json
```
