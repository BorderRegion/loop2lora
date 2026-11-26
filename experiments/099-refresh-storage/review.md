# 只存真正更新的第三轮行，持久 KV 少 4.49 GiB，192 个作答位置完整词表逐项相同

32,704 词提示，接 64 个自然词，冻结 Ouro-1.4B BF16，S4000 48 GiB。相对于 E083 相同的原生两轮加部分第三轮刷新，改变的是物理布局。把第二轮的未修改 BF16 行与第 3、4 轮共用；只为第三轮实际更新的 8,192 行保存独立内容。最后提示词计入每轮自己可写的后缀，因此新增长期不可变行是 8,191 行。每个物理层在第三轮预填时临时形成自己的连续读区；不会同时产生 24 层的完整第三面。普通密集布局与新布局在三本同样的书、192 个自然位置、完整词表上最大对数概率差为零，192 个首选全部一致。包含原方法失败的 6941 号书。[原始计时、分配字节及逐词匹配](../../evidence/099/requests.jsonl) · [复算](../../evidence/099/summary.json)

| 指标 | 原部分刷新，整面存第三份 KV | 仅存更新行 |
|---|---:|---:|
| 每请求持久 KV，含新增地址表 | 18.0119 GiB | **13.5244 GiB** |
| 单请求设备分配器活跃内存峰值 | 21.2163 GiB | **17.8683 GiB** |
| 6941 号书完整请求 | 16.536 s | 16.606 s |
| 28988 号书完整请求 | 16.608 s | 16.671 s |
| 55339 号书完整请求 | 16.491 s | 16.575 s |

持久缓存减少 24.91%，整请求分配峰值减少 15.78%，三本实付时间分别增加 0.42%、0.38%、0.51%。首个词的全读重放约从 230 ms 到 246 ms；之后单词解码中位用时为 123.6–123.8 ms 和 124.1–124.3 ms。每书每种方案各一轮正式全请求计时，小于 1% 的具体差值应按这次测量理解。第三份只更新四分之一时，长提示的有效份数从 3 接近 2.25，预期缓存节省约 25%；实付数包含独立后缀与三张共享行映射表。整请求峰值还含模型、临时密集注意力和其他工作区。[预案](protocol.md) · [实现](../../scripts/refresh_storage.py)

相对完整教师的原有 KL 为 0.03490、0.00907、0.01485，第一本仍超过 0.02。存储验证回答同一个近似器能否少占显存，其输出质量由该近似器决定。预热、三组实际双臂对照和端点核验总计 146.28 秒，硬限 188 秒。物理块共享、按需复制和冻结循环模型的稀疏更新都有先例。接下来可直接检验该布局能否让第三个独立 32K 请求驻留单卡，并测在真实多请求推理时是否增加吞吐。[E083 对完整模型的比较](../083-independent-refresh/review.md) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [FlashLoop](https://arxiv.org/abs/2609.29812)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/refresh_storage.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/083/requests.jsonl --check
timeout 188s /usr/bin/python -u scripts/refresh_storage.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/083/requests.jsonl evidence/099/requests.jsonl
python3 scripts/refresh_storage_report.py evidence/099/requests.jsonl evidence/083/requests.jsonl
```
