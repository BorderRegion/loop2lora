# 从合并四轮切回原循环，确实修正一部分稳定错误

冻结 Huginn。在同一份真实四轮合并状态上继续走原四位 Core 两轮，两个独立八轮初态一致的位置里，Wiki 修回 49 处、改坏 12 处，PG-19 修回 84 处、改坏 19 处。全体 896 处上的原文首选命中分别为 151→151、180→198。下表的 KL 对原 BF16 八轮，越低越好。U 为原始权重量化到四位，M 为先合并 E024、再做相同量化。除全一普通基线外，表中各路径均在物理前四轮使用 E180 的相同输入系数，之后恢复单位强度。按真实词序计算整个前缀。[全词表损失、逐处选择以及延续试验](../../evidence/193/positions.npz)

| 执行路径 | Wiki KL | PG-19 KL | 选中原八轮首选，Wiki / PG | 原文 NLL，Wiki / PG |
|---|---:|---:|---:|---:|
| 四轮 M | 0.26804 | 0.32823 | 293 / 348 | 3.5401 / 3.4584 |
| 六轮 U，全一 | 0.14913 | 0.15837 | 314 / 392 | 3.5364 / 3.3480 |
| 六轮 M | 0.13101 | 0.14376 | 316 / 410 | 3.3705 / 3.2708 |
| 两轮 U、四轮 M | 0.13872 | 0.17208 | 320 / 400 | 3.4270 / 3.3083 |
| 四轮 M、两轮 U | **0.11559** | **0.12217** | **333 / 415** | 3.4155 / 3.2598 |
| 八轮 U，全一 | 0.03735 | 0.02746 | 347 / 461 | 3.3901 / 3.2091 |

六轮的两个执行顺序读相同的矩阵次数、用相同的常驻权重。先 M 后 U 相对反序的配对 KL 差，按文档重抽样 95% 区间为 [−0.0360, −0.0097] / [−0.0606, −0.0406]。八轮时顺序优势只在 PG 仍清楚。先 M 后 U 的六轮按等 KL 的逻辑矩阵读取比为 1.025 / 1.016；按等教师首选为 1.071 / 1.006。两套四位银行需要的额外常驻容量为 0.927 GB，原生 KV 每多一轮另增 84,480 B/历史词。关闭这条固定切换规则的位置搜索。[等质量费用、强对照及区间](../../evidence/193/summary.json)

让粗状态和普通四位状态继续走完全相同的 0、1、2、4 轮，检验它们的未来读出。验证集 768 处在整数时移 {0,1,2,4} 中选中了提前 2 轮。两个测试域在全部四种延续长度上都选中提前 1 轮。以实际续两轮为例，Wiki 对普通第六、第七、第八轮的 KL 分别为 0.1069、0.0850、0.0947，PG 对应 0.0817、0.0696、0.0954。存在可测的部分提前，但校准得到的共同提前量没有跨域保持最佳。这也给原课题一个检验办法：任何声称推进若干轮的便宜状态，可以从候选状态与对应真实状态各自继续走，再比较输出。重复使用的是实际因果前缀；此次未测自由生成或跨新 token 的 KV 效果。[预测状态表示](https://proceedings.neurips.cc/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html)

冻结 Huginn、E024、WikiText 与 PG-19 的版本同 E192；测试文本、训练划分、每篇词号哈希、随机初态及软件版本随采集归档。六个历史控制的全部 896 处首选和损失复现，KL 与 NLL 的最大浮点差为 0。单张 S4000 采集 58.48 秒，峰值 17.141 GB，逐词文件 438,200 B。四位数值在 BF16 展开运算，未测打包实现的实际时延。[原始采集清单](../../evidence/193/capture.jsonl) · [预案](protocol.md)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 130 /usr/bin/python -u scripts/coarse_step_continuation.py ../looped-rope-quant/assets scratch/wikitext-train-b08601e.parquet ../looped-rope-quant/pg19.json evidence/024/lora.pt evidence/185/capture.jsonl evidence/183/metrics.npz scratch/folded-gate-185 experiments/193-continuable-coarse-step/protocol.md evidence/193
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 40 /tmp/attention-reader-venv/bin/python scripts/coarse_step_report.py evidence/193/capture.jsonl evidence/193/positions.npz evidence/192/positions.npz evidence experiments/193-continuable-coarse-step/protocol.md > evidence/193/summary.json
~~~
