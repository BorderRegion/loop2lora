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
