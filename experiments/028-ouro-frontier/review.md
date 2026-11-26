# Ouro 的两轮旧 V 有较大可达空间，两轮到四轮也有真实预测收益

同八篇 WikiText、四本 PG-19 的文本按 Ouro 词表重新编码，窗口分别有 89–104、263–276 个预测位置。Ouro 原生 2/3/4 轮的真实下一词 NLL 在 WikiText 为 4.029/3.438/3.304，PG-19 为 3.277/2.903/2.871。二轮相对四轮的教师 KL 为 0.831/0.436，三轮降到 0.174/0.050。与官方 `exit_at_step` 选择固定两轮、四轮输出在两组首篇的全部 logits 逐元素相同。固定读出在发布代码中仍算完四轮，此处没有据此计时。

在预定的 8 个物理层里，只保留第二轮 V，允许每个查询、每个头任意重选历史词，以原 Wₒ 后的平方误差评价。WikiText 可解释的第四轮注意力变化位于 83.61%–89.10%，PG-19 位于 86.87%–93.25%。直接套第四轮真实路由只有 44.06%/42.50%。再加第一轮 V，可行解仅增加 1.28/0.58 个百分点。各头旧 V 的表示余量在第二个架构上复现；旧值的上下文身份和实际可预测的选路系数尚需区分。这里的区间来自可行解和对偶证书，代表所取层、所取查询的数值上下界。跨模型没有比较不同分词器的绝对 NLL。

单请求 BF16 时，每轮实数出 2,466,250,752 字节的 Core 矩阵，每个历史位置每轮 K/V 读取 196,608 字节，固定词表读出 201,326,592 字节。权重与历史 K/V 的逻辑字节交点为 12,544 个位置，在该模型公开的 65,536 位置范围内。四轮缓存随 4K/16K/32K/64K 历史长度分别占 3/12/24/48 GiB。以每个矩阵、每份历史 KV 每轮从显存读一次、词表读一次作理想带宽账本，保留四轮、恰好减半历史读量，512/16K/32K 的基线与新方案字节比分别为 1.020/1.390/1.561。在容量上只存两面、执行时仍各读四次，不能使用这组读量数字。压缩历史后应以压缩路径本身的剩余流量为分母。这里没有测量长上下文延迟、内存控制器流量或等质量加速。

官方文件清单与校验在 `evidence/028/model.json` 和 `verified-assets.txt`。Huginn 共用环境 Transformers 4.57.3 的装饰器接口与 Ouro 作者代码不兼容，首次尝试在进入首层前退出。随后隔离安装发布配置的 Transformers 4.55.0 和 tokenizers 0.21.4，先在 CPU 用两词核对官方输出，再运行 S4000；完整测量用时 37.54 秒，上限 300 秒。全部 1,536 个物理层查询都做了 CPU FP64 核证，抽样、文本与两词表标识随原始结果保存。每次循环包含 24 层；局部注意力结论只针对预选八层。

在同一 32K 账本里，固定 BF16 权重，将 KV 有效载荷按每元素 16/4/0.5 位设定，继续把历史读取减半的字节比分别是 1.561/1.242/1.038；最后一档即使删除全部剩余历史有效载荷，也只有 1.080。码本、元数据、解码开销及精度均未计入。这些数值用于判断强压缩基线下的剩余空间，各实现的实际延迟需另测。完整账本见 `evidence/028/bytes.json`。

```sh
/usr/bin/python -m pip install --no-deps --target scratch/ouro-hf transformers==4.55.0 tokenizers==0.21.4
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/ouro_frontier.py assets/ouro ../looped-rope-quant/assets/huginn evidence/028/model.json scratch/e001 ../looped-rope-quant/pg19.json evidence/026/hull.jsonl evidence/028/ouro.jsonl
python3 scripts/hull_report.py evidence/028/ouro.jsonl
python3 scripts/report.py evidence/028/ouro.jsonl --corpus wiki --reference native2
python3 scripts/report.py evidence/028/ouro.jsonl --corpus pg19 --reference native2
python3 scripts/ouro_bytes.py evidence/028/ouro.jsonl
```
