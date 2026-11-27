# E207　已验证的边界与剩余实验

## 原生单行与混深算子

S4000 在 Huginn 官方单行实现上重现两个 E147 自由生成见证，第 144、52 个输入位置选出的词 ID 分别为 25276、3678。Ouro-4 两次独立预填和增量均逐位重现全词表输出以及各 192 份 K/V 张量。两套冻结权重共五个分片均已在设备主机上按发布版本的 LFS SHA256 核验。[权重清单](../../evidence/207/assets.json) · [Huginn](../../evidence/207/huginn-native.jsonl) · [Ouro](../../evidence/207/ouro-reference.jsonl)

四个 query 共享一次批量注意力调用，分别访问各自的循环历史。Huginn 取长度 145/53，Ouro 取 41/52。页收集、写入当前 KV、掩码、交换行顺序、静态图重放的输出均与相应单行输入逐元素相等。故意交换不同的 KV 页，两模型的每条活动行都改变了输出。首批 Ouro 虽有两条不同提示，均为 41 个有效 KV 位置，第二次延长提示后才验证了异长掩码。页收集有真实复制代价。例如 Huginn 四行图的中位数是 0.442 ms，单行图顺序读已经密集保存好的 KV 为 0.297 ms。两条路径的历史准备工作不同。这些是有限输入的完整算子检查。[Huginn 原始记录](../../evidence/207/huginn-native.jsonl) · [Ouro 异长对照](../../evidence/207/ouro-tiles.jsonl)

| W=4、一个真实物理层的主要投影 | Huginn 四个投影 | Ouro 七个投影 |
|---|---:|---:|
| 普通矩阵合批与单行不同的 BF16 元素 | 845 / 248960 | 68 / 86016 |
| 原生顺序图，各投影中位耗时之和 | 5.370 ms | 1.569 ms |
| 原生多流图，同口径 | 4.975 ms | 1.281 ms |
| 普通四行 GEMM 图，同口径 | 1.803 ms | 0.847 ms |

多流原生路径在这批投影上保持原始比特。上述耗时只含投影，未计整轮、KV 和服务。按半个 24 MiB L2 切输出坐标并按权重片顺序执行，Huginn 四个投影从 5.411 增到 15.004 ms，模板变化还产生了 26 个元素差。Ouro 从 1.578 增至 1.754 ms。关闭这套切片。标准 `bmm` 的两种共享权重布局也未复现原生结果。Huginn 节点追踪显示显式复制内核后进入 Tensor Core GEMM，原生单行则用 GEMV。标准转置、复制和零步幅接口结束，不做参数搜索。[权重片与内核节点](../../evidence/207/huginn-tiles.jsonl) · [Huginn 批 API](../../evidence/207/huginn-bmm.jsonl) · [Ouro 批 API](../../evidence/207/ouro-bmm.jsonl)

## 已知工作量和容量

E146 的三种排程各核对 256 次提交，每种都已经完成对应输入的 4096 个目标轮行。提前启动且用最近真 KV 的排程另外浪费了 336 个目标轮行，对角浅草拟浪费 1980 个，晚启动并用最近真 KV 的排程浪费 504 个。相同输入位置的后提交真轮欠账为零。提交前能否推迟生产仍取决于首次原生读和错误祖先；刚生成的词也有自己的下一次前向。[事件与冻结窗口](../../evidence/207/input-audit.json)

Azure 对话文件有 19366 项，原速平均 5.53 请求/秒。只用开发半段的输出预算与既有 Huginn-16 阶段成本，冻结原速及 20 倍时间拉伸。保留的两个窗口中间段分别为 10.44、13.21 请求/秒。即便各输入只计至 2048 词、免掉所有输出，在无前缀复用且达到规格书 100 BF16 TFLOPS 的模型中，原速 Huginn-16/32 的核心预填工作也需要约 2.73/5.46 张单卡的持续计算能力。这是所给长度的工作供给，尚无实付 SLO 达标率。[到达与缩放规则](../../evidence/207/input-audit.json) · [硬件规格](https://docs.mthreads.com/s4000/s4000-doc-online/product_specifications/)

42 GiB 上限中只扣确定驻留的主要权重，所有活动请求的全深 BF16 KV 均驻留时，Huginn-32 在历史 512/2048 最多能放 26/6 条请求。Ouro-8 对应最多 52/13 条。实际图池和临时张量会继续占用空间。应把已超容量的格子和吞吐交叉分别报告。[容量及前提](../../evidence/207/capacity.json)

## 复算与用量

从 `/root/autodl-tmp/loop2lora` 运行。Huginn 使用 `PYTHONPATH=../looped-rope-quant/hf4` 和 Transformers 4.57.3。Ouro 使用 `PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4` 和 Transformers 4.55.0。两者为 Torch 2.11.0.post1，torch_musa 2.11.0.post1+b431668，4 个 OMP 线程、1 个 OpenBLAS 线程。计费包含成功和失败进程的整个外部墙钟。

| 脚本和两个位置参数 | Huginn 外部秒数 | Ouro 外部秒数 |
|---|---:|---:|
| `elastic_native_probe.py`，模型名、模型目录，随后为输出 JSONL | 32.683 | 8.494 首次缓存构造失败，改用已验证的 HF DynamicCache 后 22.987 |
| `elastic_projection_tiles.py`，同参数 | 33.910 | 22.915 |
| `elastic_batched_gemv.py`，同参数 | 37.216 | 22.585 |

设备端命令中的 `MODEL` 取 `huginn` 或 `ouro`，`DIR` 取 `../looped-rope-quant/assets/huginn` 或 `assets/ouro`，`OUT` 为此前不存在的输出路径。语义实验至此累计 180.790 秒。

```sh
/usr/bin/python -u scripts/elastic_native_probe.py "$MODEL" "$DIR" "$OUT"
/usr/bin/python -u scripts/elastic_projection_tiles.py "$MODEL" "$DIR" "$OUT"
/usr/bin/python -u scripts/elastic_batched_gemv.py "$MODEL" "$DIR" "$OUT"
python3 scripts/elastic_gate_inputs.py scratch/207-inputs/AzureLLMInferenceTrace_conv.csv evidence/146/panel.jsonl /home/jiu/loooop/evidence/002/stage-real.json "$OUT"
python3 scripts/elastic_capacity.py scratch/207-inputs/AzureLLMInferenceTrace_conv.csv "$OUT"
```

## 整轮价格哨点

L=128、W=1 时，Huginn-16 的前段、Core、Coda、头和 Ouro-4 的 Core、头均逐元素复现原生阶段输出及新写 K/V。Huginn 首次捕获前段因原模型在 GPU 标量上判断 padding 而失败（22.961 秒），提前从已知输入取得相同掩码后全程通过（24.092 秒）。Ouro 首次即通过（23.634 秒）。三次计入曲线预算 70.687 秒。

四条独立 KV 历史、四个位置时，普通图在 Huginn 一轮新写 K/V 中改变 62890 个元素，在 Ouro 改变 255098 个。改用单行投影并保持批量注意力后，两模型的整轮输出和新写 KV 均复原。Huginn 的单行、普通四行和单行投影四行图中位数约为 8.00/9.33/24.50 ms，Ouro 为 22.09/24.28/43.50 ms。这些是每格 3 次的筛选数据。四个相邻位置共享 KV 的对照也在这批输入上恢复了原值。较宽路径是否在其他输入上也有计算保证、并能改善服务 SLO，仍待验证。[Huginn 整轮](../../evidence/207/huginn16-stage-ready.jsonl) · [Ouro 整轮](../../evidence/207/ouro4-stage-smoke.jsonl)

## Huginn-16 在 128 词历史上的正式批宽面板

十档 W 均已完成。共有 124 个阶段、布局与实现组合，每格各存 21 个 eager 和 21 个图重放的设备及主机配对计时。输入来自同一段真实文档，复制请求各自持有独立 KV，混装的两个真实循环深度为 4 和 16。下表取每个位置一份独立 KV 历史、无填充、含提交与同步的 Core 图重放中位数。[完整计时、输入散列和逐元素比较](../../evidence/207/huginn16-l128-curves.jsonl)

| 每拍位置数 W | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 普通投影合批（ms） | 7.98 | 8.33 | 9.37 | 10.03 | 10.70 | 11.37 | 12.72 | 14.00 | 17.94 | 20.25 |
| 原生单行投影、批量注意力（ms） | 7.98 | 13.65 | 24.46 | 46.00 | 67.56 | 89.03 | 132.08 | 175.14 | 261.28 | 347.31 |

W=1 两行是同一次原生测量。从一个位置加入第二个，普通图只增加 4.4%，却已改动 6,573 个 Core 输出元素、27,666 个新写入的 K/V 元素。在单行投影对照中，该位置增加约 71% 的 Core 耗时。按预注册的 5% 时长容限，在这一输入、布局和已测的两种实现下，单个必做行无法取得一个同时通过原生检查的廉价额外位置。每份历史放四个相邻位置时，W=64 的普通图从 20.25 降至 14.37 ms，单行投影从 347.31 降至 341.50 ms。由此可见，估价需要同时知道每拍位置数、独立 KV 行数和投影实现。

单行投影对照的 60 个组合在这段文档上的 eager 和图重放均复现整阶段输出与有效新 K/V。普通图的 60 个多行组合全部出现阶段输出差异。所有 124 个图均捕获成功。峰值保留显存 8,285,847,552 字节只含当前位置面板。一个文档上的匹配尚不能建立普适等价保证，也没有给出端到端的 ITL、TTFT、吞吐或 SLO 达标数。[原始记录](../../evidence/207/huginn16-l128-curves.jsonl)

本次完整设备进程实耗 259.502 秒。至此语义实耗 180.790 秒、曲线实耗 330.189 秒，共 510.979 秒。并发交叉与到达流实付验证尚未上卡。设备命令如下，输出 SHA256 为 `1fd0f50b9106c536b3143c5747f32f98d0ef74ee3eb2f83935bebb12a41542c1`。

```sh
env PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  /usr/bin/python -u scripts/elastic_stage_curve.py huginn ../looped-rope-quant/assets/huginn \
  evidence/207/huginn16-l128-curves.jsonl --depth 16 --lengths 128 \
  --widths 1 2 4 8 12 16 24 32 48 64 --repeats 21 --policies packed native_linear --blocks --padded
```
