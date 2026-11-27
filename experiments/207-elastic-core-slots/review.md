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

## 32 个真实请求与长历史价格

Ouro-4 的 32 个独立提示长 237 至 1187 词，KV 池 19.72 GiB，峰值保留 27.15 GiB。相同的 218 个续写间隔全部通过同一实际原生预填的全词表和有效新增 KV 对拍。CDB / 双位置波前用 19.06 / 27.41 秒，分别为 11.44 / 7.95 个有效输出词/秒。固定波前拒绝 76 个提议，浪费 251 行，合计执行 1123 行；CDB 为 872 行。观测 p95 为 2730 / 7393 ms，各仅一组计时。高并发一侧的同量吞吐比在 B=8 为 1.51、B=32 为 1.44。最大并发仍可驻留，但增大并发没有使这个比值单调升高。本进程 159.450 秒，命令同上，将并发和输出名改为 32。[源时钟、工作行与峰值](../../evidence/207/ouro4-real-b32.jsonl)

L=2048 的四组正式哨点均完成，共 60 个阶段与实现组合，每格 21 对 eager 及 21 对图时间。下表为散行整轮 Core 的图重放主机中位数（毫秒）。四种模型深度在该输入上都出现普通多行与原生的输出和 KV 差异，单行投影的阶段与 KV 对拍全部通过。完整服务的驻留上限仍按全深 KV 单独计。[Huginn-16](../../evidence/207/huginn16-l2048.jsonl) · [Huginn-32](../../evidence/207/huginn32-l2048.jsonl) · [Ouro-4](../../evidence/207/ouro4-l2048.jsonl) · [Ouro-8](../../evidence/207/ouro8-l2048.jsonl)

| 模型深度 | W=1 | W=8 普通 / 单行投影 | W=32 普通 / 单行投影 | 外部用时（秒） |
|---|---:|---:|---:|---:|
| Huginn-16 | 8.83 | 16.66 / 52.57 | 40.62 / 201.26 | 58.273 |
| Huginn-32 | 8.82 | 16.66 / 52.58 | 40.62 / 201.34 | 60.700 |
| Ouro-4 | 24.03 | 30.59 / 74.53 | 45.64 / 242.61 | 43.951 |
| Ouro-8 | 23.96 | 30.60 / 74.61 | 45.66 / 242.55 | 45.357 |

命令沿用 `elastic_stage_curve.py MODEL DIR OUT --depth R --lengths 2048 --widths 1 8 32 --repeats 21 --policies packed native_linear`。曲线分项至此 1612.954/1800 秒。至低并发正式面板开始前，29 个设备进程累计 2368.017 秒。

## 给普通臂同样的拆批与打包权

按真实曲线的中位费用（取整到纳秒）列出每种图或 eager 调用提供的位置数 W 与独立历史数 M。普通臂可以分成多个调用，也可以填充。给定 a 项相互独立的必做历史和 n 个总位置，最低费用满足有限递推，每次选一种调用并从两项需求中分别扣去其 M、W，余量最低取零。以完成 a 个真位置的最低费用为基准，给额外位置任意填充和零控制费，求能将总价控制在 105% 内的最大 n。记录可行调用清单以及再多一个位置的最低价格。该界限于同长度的串行阶段价格菜单，尚未计语义未就绪、不同长度、时限和回滚。[菜单、每档见证与实际调度的根位置数](../../evidence/207/core-slack.json)

Huginn-16 在 L=128 有三个真位置时拆成 1+2 共 21.62 ms，加第四个超出 5%。Ouro-4 在同一情况下一个四位置调用 43.45 ms，第四个位置可同价使用。两模型有 1、2、4、8 个独立真位置时，在两档主长度及已测布局上额外位置均为零。将 Ouro-4 的实际已记录调度固定，在 B=8 波前的 145 个祖先尚未提交的计算行里，按 L=128 或 L=512 面板都有 143 个超过了这些拍的容限。B=32 按 L=128 有 600 个这种行，574 个超过容限。B=1、2、8 的短筛 CDB 路径在这两档价格下自始至终无额外位置。B=32 的 CDB 在部分请求早停后有 24 拍各可多放一个。此处两个“固定时钟”的结果只给既有排程定价，不能用来封住改变后续就绪时间的其他排程。

## 单请求按真实交付间隔检验静态波前

同一组 12 条开发请求，Ouro-4 贪心原生预填后各执行五种排程，独立审计与计时，按三个块轮换计时顺序。340 个间隔全部通过同一预填的原生对拍。CDB 的 p50 / p95 为 120.9 / 125.9 ms。第一轮提议，窗口 1、2、4 的 p95 分别为 186.4、272.7、277.4 ms。第二轮提议、窗口 2 为 164.7 ms，p50 为 103.6 ms，有效吞吐 9.11 词/秒，CDB 为 8.29。相对吞吐与尾延迟给出了不同的策略排序。四个配置中最好的 p95 比为 0.764，各臂同时考虑四次比较的分组重采样区间中，该臂为 0.737–0.769。该结果覆盖此实现和这些开发提示，其余晚入、打包及硬件路径均另列。

第一轮提议、双位置窗口若要过低并发门槛，p95 须在 83.91 ms 内，340 项中至多 17 项可以超过。12 个起步间隔和 76 个拒绝后的下一间隔全部超过。该臂高分差（>2）的 195 个已发提议，171 个最终接受、3 个验证拒绝、21 个随祖先被丢。低分差（≤0.5）的 126 个对应为 22、50、54。只对能走到验证的提议计算接受率会漏掉祖先代价。[压缩的原始服务、KV 参照和分差记录](../../evidence/207/ouro4-tail-b1.jsonl.gz)

设备命令为 `elastic_ouro_low.py assets/ouro evidence/207/trace-prompts.json scratch/207-inputs/request-token-ids.json evidence/207/ouro4-tail-b1.jsonl --depth 4 --concurrency 1 --groups 12 --length 512 --limit 32 --mode greedy --static 1/1 1/2 1/4 2/2`，环境同上。外部用时 501.065 秒。完成此组时语义、曲线、并发三项分别为 214.567、1612.954、1041.561 秒。

同样 12 个请求，两两合为 6 组，340 个间隔再次完整对拍。CDB p95 为 204.5 ms，四种固定波前依次为 380.9、627.8、713.5、367.3 ms。最好的 CDB/波前 p95 比为 0.557，分组重采样并校正四次比较后的区间为 0.550–0.712。该臂每秒交付 9.72 词，CDB 为 9.68。两个低并发上的这些静态策略都没有取得拟议的 1.5 倍尾延迟改善。停止为这四个固定窗口调参。该证据没有覆盖改变提议器、同行打包或其他精确内核。设备命令同 B=1，把参数改为 `--concurrency 2 --groups 6`，用时 481.807 秒。两档的完整计时块、祖先拒绝与成对区间均已留档。[双请求原始数据](../../evidence/207/ouro4-tail-b2.jsonl.gz) · [两档汇总](../../evidence/207/ouro4-tail-comparison.json)

## Huginn 的真实续写、图费用和驻留容量

Huginn-16 以同一实际原生预填为起点，用发布的单请求生成继续得到每次提交的词、整张 logits 和相应前段、Core、Coda 的所有新 K/V。B=1 的 7 次、B=8 的 32 次续写在 CDB 与第 4 轮提议、双位置窗口上都逐次对拍通过。B=1 两臂实付 1.148 / 2.293 秒，B=8 为 5.649 / 14.574 秒。B=8 中图捕获分别占 1.023 / 6.479 秒。图键含实际历史长度，最多保留 12 张，重播沿用单行原生归约，捕获可展开多次单行注意力。此实现保住了这些位置的数值，还未实现目标中的单次宽 GEMM 与每桶一次注意力。7 和 32 个间隔只作初筛。完整服务排队与跨请求乱序到达另测。[单请求](../../evidence/207/huginn16-real-b1.jsonl) · [八请求](../../evidence/207/huginn16-real-b8.jsonl)

按约定的开发集选样，在 B=32 的 Huginn-16/32 上，输入分别有 26,649 / 25,358 个位置。给不同请求所有相同词前缀免费复用，最多省 114 / 70 个 KV 位置。此时仅已知权重与实际输入的稠密 BF16 KV 就要 42.131 / 72.297 GiB，设备预算为 42 GiB。关闭这两个全驻留配置，分时准入可单列。独立用词前缀树核过两模型全部 24 组的字节计数。[每组请求与容量](../../evidence/207/cohort-capacity.json)

## 第一词时限已给出一个可核的突发负载上界

Ouro 在两个深度、四个输入长度档的 24 条开发请求全部完成。Huginn 完成 19/24 条，在第 32 轮配置、3,872 词的第 2690 号请求现场申请 484 MiB 时 OOM，当时有 31.94 GiB 活跃分配及 9.79 GiB 未用预留。保留原始失败和未完成格。CPU 计算将这两个缺测格中的每个请求直接算成功，既不排队也不付任何 FLOPs。[Ouro 原生时钟](../../evidence/207/ouro-native-slo.jsonl) · [Huginn 原生时钟和首个异常](../../evidence/207/huginn-native-slo.jsonl)

按原生稠密投影的必做工作给首词定下限。每个输入免费复用最相似请求的公共前缀，即使后者尚未到达。剩余位置只付前 R−1 轮的投影，设备按 100 BF16 TFLOPS 跑满。给任意抢占、免费解码和免费 KV。每窗 48 个请求，在原速四窗中，Huginn 的完整请求达标人数最多依次为 **36、37、39、39**。两个保留窗分别白送了 2 和 7 个缺测请求，精确有理数对偶值约为 39.582、39.698。原速这 96 个请求里，单改解码排程至多仍有 78 个能全部按时。若普通实付策略在这两窗合计已有 75 个达标，则净增益最多 78/75 = 1.04；若已有 68 个，最多 78/68 = 1.1471。这两个普通策略人数都是触发条件。20 倍拉伸后 Huginn、以及两种到达速率下的 Ouro，首词松弛均放行每窗 48 个，须补真实达标数及解码约束。以上界限限定在协议的模型、服务时限、稠密执行和缓存契约内。[Huginn 的请求与对偶价格](../../evidence/207/huginn-prefill-deadline-bound.json) · [Ouro 的请求与时限表](../../evidence/207/ouro-prefill-deadline-bound.json)

Huginn 续写使用 `elastic_huginn_serve.py ../looped-rope-quant/assets/huginn evidence/207/trace-prompts.json scratch/207-inputs/request-token-ids.json OUT --depth 16 --proposal 4 --window 2 --length 128`，两组分别追加 `--concurrency 1 --limit 8`、`--concurrency 8 --limit 5`。原生时钟使用 `elastic_slo_native.py FAMILY MODEL_DIR evidence/207/trace-prompts.json scratch/207-inputs/request-token-ids.json OUT`。CPU 上用 `elastic_slo_bound.py MANIFEST TOKEN_IDS evidence/207/capacity.json OUT NATIVE_JSONL`，Huginn 的缺测界增加 `--grant-missing`。真实组容量沿用前述 `elastic_capacity.py` 命令，追加 `--manifest MANIFEST --token-ids TOKEN_IDS`。累计 35 个设备进程用时 3,696.441 / 7,200 秒，各分项依次为语义 214.567、曲线 1,612.954、并发 1,634.712、突发 234.208 秒。[逐进程外部计时](../../evidence/207/device-time.json)

## 自然批宽改变了分槽上界

相同完整 Core、真实预填与新增 KV，普通臂现在也能用 3、5、6、7 行的自然宽度图。Huginn-16 在 L=128 的三行从旧菜单的 21.62 ms 降到 19.06 ms。Ouro-4 在 L=128 的 3 / 4 / 6 / 8 行分别为 37.06 / 43.67 / 56.93 / 69.32 ms。新菜单在两个模型、L=128 和 512、每种 1–8 个真位置上，都给出零个 5% 以内的额外位置。上一节 Ouro 的“三行免费再加一行”依赖档位设置。Ouro 在 L=128 补测 9–16 行后，1–17 个真位置全为零余量。L=512 的 W=9 格也完成 21 对计时，基准为 77.72 ms，原先按可再加三行算出的 1.281 倍空间消失；W=10 因 27 秒硬限缺测。这些是已测形状和历史长度的结论。[全部价格、缺测和可行排程](../../evidence/207/natural-core-slack.json) · [最后的原始部分记录](../../evidence/207/ouro4-nine-longer.jsonl)

固定真位置数 a，设 C(a,n) 为满足这些真行且容纳 n 个位置的最低实测阶段价格。即使每个投机行最后都有用，相对 CDB 的稳态 Core 有效工作率也至多为各个获准 n 中最大的 n C(a,a) / [a C(a,n)]。任意多拍的总工作率是各拍工作率的时间加权平均。Ouro 在 L=128、a=18 时给一行仍只有 1.013 倍，a=21 时在当前不含自然 21 行的菜单上为 1.133 倍。四分项曲线累计 1,796.099/1,800 秒。此工作率界只适用于固定占用和给定价格；完整请求临界时限另用真实服务时钟。

Ouro-4 贪心短筛已覆盖 B=1、2、4、8、16、32。CDB 有效词/秒依次为 8.54、10.09、11.12、11.69、11.77、11.44；第一轮提议、双位置窗口为 8.48、8.79、8.08、7.73、7.70、7.95。B=16 CDB 对静态波前为 1.53 倍。B=2 初筛每请求限 5 个总输出，其余限 8 个；低并发尾延迟以前述 340 间隔的配对面板判定。尚无同一配置的双向 1.5 倍交叉。[B=4](../../evidence/207/ouro4-real-b4.jsonl) · [B=16](../../evidence/207/ouro4-real-b16.jsonl)

## 独立到达时钟的达标数与阻塞区间

Huginn 的五条缺测请求按原名单在新进程补校。16 轮两条通过，32 轮三条仍触发 42 GiB 上限。各自的清理与原生生成分时记录。给 32 轮缺测格免费计成功后，原速两个开发窗和两个保留窗上界收紧为 35、35、38、38。保留窗 2、3 分别白送 1 和 5 个请求。两窗合计若普通臂达标 73 个，上界只剩 76/73 = 1.0411 倍。已实付的单槽原生服务在窗 2 为 0/48，窗 3 为 1/48；初次合跑在窗 3 碰到硬限，只补跑该窗。第二次完整交付 225 个词。两次都保留原始记录。[校准和失败](../../evidence/207/huginn-slo-recovery.jsonl) · [更新后可验的上界](../../evidence/207/huginn-recovered-prefill-bound.json) · [单窗完整交付](../../evidence/207/huginn-native-hold3.jsonl)

Ouro 的单槽原生 EDF 在两个原速保留窗分别达到 0/48、1/48。用开发数据在八个普通准入配置中选中预计服务上限 24.286 秒和 EDF。窗 2 仍会选择首请求，此后的合资格请求即使在其最后交付时立即派发也都来不及。窗 3 的实付策略将准入请求从 16108 换成 16110，完整实付 127 个词，人数仍为 1/48。Huginn 的开发选模也已归档，设备下限采用未按输出预算预筛的原生 EDF。这些单槽策略都完整服务获准请求；每一项拒绝纳入分母。[选模与开发段名单](../../evidence/207/ouro-admission-rule.json) · [逐请求和分组拒绝数](../../evidence/207/raw-open-summary.json)

三槽 CDB 真实执行了每个活动请求的必做轮，使用自然批宽、独立循环与位置索引、独立 RNG、原生预填和真实长度单行注意力。保留窗 2 和 3 各接入 3 个请求，分别完整交付 223 和 306 个词。六条续写的词、全词表 logits 和各层各轮新增 K/V 均与各自实际预填的官方续写相同。两窗整请求达标数均为零。实际接入的三条分别恰好全为四轮、全为八轮。开发哨点另有 13 拍真实混循环深度。保留窗内同时有三个活动请求的拍数为 220 和 704，排空各为 25.94 和 73.19 秒。独立数值审计在记录排空之后进行，外部卡时包含这项成本。[窗 2 原始时钟](../../evidence/207/ouro-cdb-hold2.jsonl) · [窗 3 原始时钟](../../evidence/207/ouro-cdb-hold3.jsonl) · [开发混深控制](../../evidence/207/ouro-cdb-native-smoke.jsonl)

对于这种单线程预填入口，另一条请求的首词生成开始到真实交付之间，该进程不能为在途请求交付解码词。若一个在途请求必须跨过这段阻塞且其长度大于 ITL 时限，该请求必有一个间隔超时。窗 2 的请求 14100 就跨过了 636 ms 的预填，其 ITL 限为 217 ms，另外两条首词已经迟到。窗 3 中 16108 跨过了 3,508 与 410 ms，16121 跨过 410 ms，两者的时限均为 281 ms。**固定这两窗的准入、首词时刻和哪些请求须跨过这些预填，解码即使能任意加速也至多救回 0+1 个请求。** 可行单槽普通臂已经取得 0+1。改变时序使某请求提前完成、移动或抢占预填、改变准入、以及拉伸负载均可改变该界。普通对照须共享分层预填和按期限择时的能力。[每个阻塞区间与逐项界](../../evidence/207/raw-open-summary.json) · [对应先例](../../PRIOR.md#elasticloop-prior)

## 混深注意力的数值反例与行内复制

二次幂长度桶对每层只调用一次批量注意力，使用动态行地址和末端掩码。四轮开发集三条真实提示的 CDB 及静态波前各 21 个提交在这个实现上均与官方原生后缀吻合。第二个开发组同时包含八轮贪心、四轮贪心和四轮采样，13 拍有不同循环号。请求 2693 的采样词相同，但 logits 与 KV 不同，已归档的首个异常 KV 张量是零起算第 2 个循环、第 20 层的 K。改回真实长度、单行原生注意力后，三条的完整原生续写都通过。停止这个填充内核的直接提交；后续强基线和候选要按真正通过的路径计费。未知输入上的原生参照仍须核查。[三条较短提示](../../evidence/207/ouro4-mixed-attention.jsonl) · [混深首差](../../evidence/207/ouro-cdb-open-smoke.jsonl) · [真实长度阳性对照](../../evidence/207/ouro-cdb-native-smoke.jsonl)

PackLoop 的行内复制值得作为直接对照。按已提交的真实前缀取最近同后缀来源，在 12 条已验证开发续写的 340 个位置中有 54 个能连续复制八词。两组真实三槽续写中分别为 86/220、39/303。给先知任取同末词的历史位置、允许周期性自复制、每次免费多给一个正确词，能覆盖这三组续写的入口拍数仍至少为 169、87、161。相邻起点有重叠，逐位置命中数不能直接折成边际吞吐。[逐位置复制长度与入口界](../../evidence/207/copy-frontier.json) · [PackLoop 算法 1](https://arxiv.org/html/2611.30205)

设备命令沿用前文权重、环境和请求清单。自然宽度给 `elastic_stage_curve.py` 传 `--core-only --policies native_linear --repeats 21`。用 `elastic_cdb_open.py MODEL MANIFEST IDS SLO_TABLE OUT --quarters Q --slots 3 --attention-layout native` 重放保留窗，开发语义运行加 `--smoke`。普通单槽为 `elastic_native_open.py FAMILY MODEL MANIFEST IDS SLO_TABLE OUT --quarters Q --scale 1`；缺测使用 `--decline-unpriced`，开发规则使用 `--admission RULE`。CPU 汇总器 `elastic_open_report.py` 独立按外部到达与逐次实际交付复算。52 个设备进程累计 **4,921.385 / 7,200 秒**，包括捕获、准备、失败与独立核验。剩余曲线 3.901 秒，不再加设备曲线点。[设备账本](../../evidence/207/device-time.json)

### 从可复制位置到实际验证工作

用相同 12 条开发续写和两个原速三槽保留窗，按每次实际提交数前进到下次提议。每一块只用已经提交的前缀找来源，原生续写只参与之后的验证。表中 K 是非重叠的验证块数，V 是送入全深验证的输入位置数，U 是交付的新词数。所有数均扣除预填已交付的首词。每块的原始 [V, U]、发布配置 EOS 及文件散列均在[复制记录](../../evidence/207/copy-frontier.json)。

| 已归档续写 | 深度 | K | V | U | 撤销的位置 | 达到 1.15× Core 加速所需的位置处理率倍率 |
|---|---:|---:|---:|---:|---:|---:|
| 12 条开发续写 | 4 | 199 | 969 | 340 | 629 | 3.28× |
| 保留窗 2 已接入的 3 条 | 4 | 100 | 598 | 220 | 378 | 3.13× |
| 保留窗 3 已接入的 3 条 | 8 | 185 | 1,052 | 303 | 749 | 3.99× |

同一组请求的逐词全深验证要做 R·U 个循环位置，块内全部验证要做 R·V 个。达到表中目标所需的平均位置处理率比为 1.15·V/U。作为对逐浅轮筛除价值的估算，若保留相同的块入口，给先知在第一轮结束时免费杀掉每一个必废位置，工作量可以降至 R·U+(V−U)。上述三个面板对应的所需倍率降至 1.68、1.64、1.51。这是指定草稿与入口下的工作计数。PackLoop 的在线深轮准入、观察浅轮读出的费用、各拍并发以及真实可用的 KV 布局都要单独计时。两种倍率均不能推出整请求 SLO。[原作者的攒块与筛除算法](https://arxiv.org/html/2611.30205)

复核命令为 `python3 scripts/elastic_copy_frontier.py evidence/207/trace-prompts.json scratch/207-inputs/request-token-ids.json OUT evidence/207/ouro4-tail-b1.jsonl.gz evidence/207/ouro-cdb-hold2.jsonl evidence/207/ouro-cdb-hold3.jsonl evidence/207/ouro-raw-native-open.jsonl evidence/207/ouro-admission-hold3.jsonl --native-eos-log evidence/207/ouro-native-slo.jsonl`。逐位置机会与原先的入口界完全相同，另用独立后缀枚举核对了 3,000 条含 EOS 和不同额度的小序列。正式 CDB 重放默认使用真实长度的原生注意力，有反例的填充布局仅供开发哨点。按原生 EOS 重新核算两种普通服务的所有保留窗，达标表逐字节一致。本次复核新增设备用时 0 秒。
