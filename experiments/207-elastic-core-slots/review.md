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

## 原厂广播接口与 Ouro-4 正式曲线

按形状向 muDNN 传入一份共享权重，四种向量布局/计算模式在 W=1 全部复现原生输出。W=4 均改派到 z 网格为 4 的 GEMM，四个投影依次有 132、68、377、268 个 BF16 元素异于单行。消掉显式复制后，四个投影图的中位耗时之和为 4.36–4.54 ms，单行顺序图 5.36 ms、普通 GEMM 图 1.80 ms。该接口的数值门槛失败，关闭这条路线。实耗 33.777 秒，语义分项至此共 214.567 秒。[公开接口与节点、逐行比特差及原始计时](../../evidence/207/huginn-mudnn.jsonl)

Ouro-4，L=128，十档 W 的正式曲线用时 264.209 秒。每格各有 21 次 eager 和图重放。独立 KV 历史的单行 Core 为 22.02 ms。W=4 的普通图为 24.27 ms，单行投影图为 43.45 ms。W=64 分别为 31.31、430.53 ms。普通图的 36 个多行组合全部出现输出差异，单行投影的 36 个组合在本输入上全部复现整阶段输出及有效新写 KV。[Ouro 完整曲线](../../evidence/207/ouro4-l128-curves.jsonl)

### 从已经测过的执行价格估算空间

假定各阶段串行派发、连续有 B 条同深请求就绪。普通 CDB 在每阶段可把 B 条独立历史切成已测、通过该输入检查的组，以动态规划取最便宜的组价之和。授予候选免费且全对的草稿、无回滚，以及每个阶段独立选择最省的已测模式与布局。若每请求至多四个未决位置，一次实付派发最多服务 `min(W,5B)` 个有用目标位置。按各阶段最低单位价分别乘以每个输出的必做次数，再求和。Huginn 付一次前段、R 个 Core 和一次含头 Coda，Ouro 付 R 个 Core 和一次头。所得是**给定价格表及串行执行约定下的稳态有效吞吐上界**。真实服务另有排队、预填、拒绝、EOS、内存压力和原生认证费用。新内核、阶段重叠或另一种历史长度需要重新估价。p95 和 SLO 达标率独立实测。[口径、所选格及价格敏感性](../../evidence/207/default-depth-price-bound.json)

| 并发 B | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Huginn-16 乐观倍率 | 1.315 | 1.200 | 1.114 | 1.067 | 1.042 | 1.024 |
| Ouro-4 乐观倍率 | 2.021 | 1.765 | 1.435 | 1.237 | 1.127 | 1.046 |

同一份记录另算没有在途位置上限以及普通臂价格增加 5%、候选价格降低 5% 的结果。此处的普通臂按一直有 B 条真行就绪来定价，端到端的二元开关、均分和 PackLoop 都有不同的提交时钟。不能把表中倍率代入其保留段净收益。

```sh
python3 scripts/elastic_stage_bound.py evidence/207/default-depth-price-bound.json \
  evidence/207/huginn16-l128-curves.jsonl evidence/207/ouro4-l128-curves.jsonl
```

Huginn-32 和 Ouro-8 也已完成各自真实全深前缀的 L=128、512、全部十档散行曲线。两模型的普通投影在所有多行格均改变输出，单行投影在本批输入上均复现输出和有效新 KV。设备进程分别为 299.240、225.169 秒。曲线分项至此共 1118.807 秒。[Huginn-32](../../evidence/207/huginn32-main-curves.jsonl) · [Ouro-8](../../evidence/207/ouro8-main-curves.jsonl)

## 真实到达、互异正文与单请求参照

从固定 ShareGPT 文件的 38,482 条会话中保留首轮人类消息，去除重复标识与重复正文，开发和保留两个候选池分别有 16,732、16,640 条。冻结的四个窗口共 192 条互异消息。保留段相对目标的输入长度绝对误差中位数在 Huginn / Ouro 分别为 3 / 2 词，最大为 58 / 55 词。开发段有 10 个 Azure 输入长度在预留输出后超过共同的 4096 位置上限，保留段为零。最终 192 个消息用两种后端对应的 Tokenizers 0.22.2 / 0.21.4 从原始正文分别重新分词，全数逐词 ID 散列相同。清单包含行号、原始到达时刻、两模型长度与散列、真实输出预算、深度、SLO 档、种子和采样方式。[工作负载清单](../../evidence/207/trace-prompts.json) · [Huginn 分词复核](../../evidence/207/huginn-tokenizer-audit.json) · [Ouro 分词复核](../../evidence/207/ouro-tokenizer-audit.json)

```sh
python scripts/elastic_trace_prompts.py scratch/207-inputs/sharegpt.json evidence/207/input-audit.json \
  scratch/207-inputs/huginn-tokenizer.json scratch/207-inputs/ouro-tokenizer.json \
  scratch/207-inputs/request-token-ids.json evidence/207/trace-prompts.json
python scripts/elastic_tokenizer_audit.py ouro scratch/207-inputs/sharegpt.json \
  scratch/207-inputs/ouro-tokenizer.json evidence/207/trace-prompts.json evidence/207/ouro-tokenizer-audit.json
```

选取开发段四条消息，Ouro 的第一次正式单请求生成和同种子、读出各深度的第二次生成在前四词上全部相同。四轮逐元素核查 192 份有效 K/V，八轮核查 384 份。按步恢复实际的目标采样 RNG 状态，末轮手工读出均复现官方实际采样词。初筛含进程启动为 28.208 秒。放长至最多 32 个输出时，第六条的两次八轮贪心词序出现差异，进程于 63.659 秒结束。旧断言没有记录首差位置。此前已核完的两条四轮贪心共 50 词，在真实前缀的第一轮提议中命中 39 词；两条四轮采样同随机状态提议命中 26/46。两组的第二轮分别为 43/50、33/46。不同前缀的在途草稿还会受错误祖先影响。这些是开发段条件提议数，不属于服务接受率或吞吐。[四词筛选](../../evidence/207/ouro-reference-service-smoke.jsonl) · [五条已完的长回放](../../evidence/207/ouro-reference-service-dev.jsonl)

### 同一原生单请求的预填与续写

Azure 行 2714 的 428 词输入、同一权重和种子，在同进程两次未加任何钩子的发布版 Ouro-8 贪心生成中，输出头四词相同，第五词分别为 9519 和 520。共同输入的首次 K/V 散列分歧已经出现在预填，第 44 个循环缓存层的 K（第二轮第 20 个物理层）。另外保留 logits 的运行在该处出现 18.75 对 18.75，较小词 ID 520 胜出。一次加诊断钩子的运行是 18.75 对 18.625，选 9519。相同的无钩子调用还有一次逐词和逐 KV 复现第一遍。该配置的单个默认官方运行不能为另一个独立运行给出唯一的逐位金标准。尚未定位到制造首个浮点差异的内核。[五次原生运行](../../evidence/207/ouro8-repeat-2714.jsonl)

分别在默认模式和打开 PyTorch 确定性开关时独立做三次预填。每份预填都复制出两套逐层核对相同的 KV，从该状态用官方缓存续写再走 11 个输出。六对续写均逐词相同，且每个新输入的全部 K/V 散列都相同。三份默认预填相对第一份分别有 0、296、182 个层/类别的前缀张量散列不同，第五词为 520、9519、9519。确定性开关下三份预填相对该模式第一份仍有 0、20、0 个不同的前缀张量，三次都选 9519。相同起点上的解码调度仍可直接对拍，完整服务的独立逐位承诺在此配置上已有反例。两个进程分别占用 68.053、113.238 秒。[预填与缓存续写的交叉对照](../../evidence/207/ouro8-fork-2714.jsonl)

```sh
env PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 /usr/bin/python -u scripts/elastic_ouro_repeat.py \
  assets/ouro evidence/207/trace-prompts.json scratch/207-inputs/request-token-ids.json \
  evidence/207/ouro8-fork-2714.jsonl --row 2714 --count 12 --fork-prefix
```

## 主曲线的剩余两组与散行拐点

Huginn-16、Ouro-4 补齐 L=512 的十档 W。Huginn 的 76 格和 Ouro 的 38 格各有 21 对 eager 及 21 对 graph 计时。Huginn 外部计时器在落盘 `complete` 后清理进程时返回 124，逐格核对样本数齐全，两进程分别计 162.189、123.677 秒。[Huginn 的原始计时](../../evidence/207/huginn16-l512-curves.jsonl) · [Ouro 的原始计时](../../evidence/207/ouro4-l512-curves.jsonl)

按模型、深度、历史长度、阶段、布局和执行方式分别拟合。对独立历史行的 Core 图，四种模型深度、两档 L、两种投影的 16 组都选中了仿射拟合。在 W=1 起步的 5% 时长容限内，保持本批原生值的单行投影均容不下第二个实算位置。普通 Huginn 图在 L=128 的第二个位置有余量，但其数值对拍失败。此结论覆盖这些采样宽度和实现。固定桶的填充位置、共享历史的相邻位置、其他实现及不同到达时刻需要独立计价。[全阶段拟合、原始散列与三组交错估计](../../evidence/207/main-knees.json)

```sh
python3 scripts/elastic_knees.py evidence/207/main-knees.json \
  evidence/207/huginn16-l128-curves.jsonl evidence/207/huginn16-l512-curves.jsonl \
  evidence/207/huginn32-main-curves.jsonl evidence/207/ouro4-l128-curves.jsonl \
  evidence/207/ouro4-l512-curves.jsonl evidence/207/ouro8-main-curves.jsonl
```

## 相同原生预填上的 Ouro-4 贪心服务

对开发段的真实请求分别实际完成原生预填并交付首词，再从该起点独立执行纯 CDB 和固定波前（第 1 轮出草稿，每请求最多两个未决草稿）。审计单独逐词对照官方缓存续写的全词表 logits 和全部 96 个循环层的新 K/V。两臂在下列请求及位置均通过。计时臂自己读取 logits、做决定和回滚，交付时刻计在各自的解码时钟上。每个物理层统一收集历史并写入活动行的 KV。数值敏感的浮点操作复用单行归约，图重放时消除了逐请求的 Python 注意力派发，图内仍执行各行自己的注意力。短样本中仍有因长度变化导致的图捕获。

| 并发与续写间隔数 | 两臂同量输出总毫秒，CDB / 波前 | ITL 中位毫秒，CDB / 波前 | 最长间隔毫秒，CDB / 波前 | 实算 Core 行，CDB / 波前 | 波前丢弃的已算 Core 行 |
|---|---:|---:|---:|---:|---:|
| 1，7 个 | 819.5 / 825.6 | 117.9 / 92.3 | 118.4 / 260.5 | 28 / 28 | 0 |
| 2，8 个 | 792.6 / 910.5 | 197.6 / 133.0 | 200.1 / 472.8 | 32 / 37 | 5 |
| 8，56 个 | 4790.1 / 7248.3 | 682.7 / 684.0 | 691.3 / 2396.1 | 224 / 269 | 45 |

B=8 的有效吞吐为 11.69 / 7.73 词/秒，CDB 对这一个固定波前为 1.51 倍，波前有 15 次提议遭拒。B=1 的波前保住了全部已算 Core 行，观测中位间隔缩短约 22%，最长间隔增加 142 ms。各 B 只有一个计时块。B=2 是早期功能哨点，每请求最多 5 个总输出、池按同一最大长度分配。B=1、8 改按各请求长度预留池、各最多 8 个总输出。该表没有每格 200 个有效间隔，也没有调过的最佳静态臂或到达排队时间。当前只能确认固定策略在部分负载有实付浪费。正式 p95 交叉、独立原生保证、突发 SLO 和普通调度上的净空间仍待验证。[B=1](../../evidence/207/ouro4-real-b1.jsonl) · [B=2 初筛](../../evidence/207/ouro4-real-b2-smoke.jsonl) · [B=8](../../evidence/207/ouro4-real-b8.jsonl)

```sh
env PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  /usr/bin/python -u scripts/elastic_ouro_serve.py assets/ouro evidence/207/trace-prompts.json \
  scratch/207-inputs/request-token-ids.json evidence/207/ouro4-real-b8.jsonl \
  --depth 4 --concurrency 8 --length 128 --limit 8 --window 2 --proposal-depth 1 --mode greedy --repeats 1
```

三个设备进程的外部用时按 B=1、2、8 分别为 25.854、26.596、55.438 秒。至此 24 个设备进程计 2000.286 秒。语义检查 214.567/1200 秒，阶段曲线 1404.673/1800 秒，并发与原生参照 381.046/2700 秒，真实到达流的端到端计时 0/1500 秒。48 请求窗达标数还没有实付分母，不能用阶段曲线倍率推算服务净增益。
