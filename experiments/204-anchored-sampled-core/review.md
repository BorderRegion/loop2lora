# 同一批通道，看见了多少真正改变选词的信息

普通四位 Huginn 第五轮选错、两次独立 BF16 八轮首选一致、普通四位八轮能够修回，共有 181 个这样的位置。每层选 8 个注意力头与 1,536 个前馈神经元，自己走完后三轮，修回其中 43 个。给同一读出喂真实深轮的选中响应为 58 个。解除输出空间约束后两者分别为 40 和 73 个。写入空间限制了能从真样本中提取的信息，实际小循环仍无法产生足以维持八轮质量的信号。

## 真实输出、自主计算和完整计算

下表的命中是与 BF16 八轮首选相同的位置数。KL 的方向为 BF16 八轮到候选的完整词表分布。分别在 Wiki 的 384 个与 PG-19 的 512 个固定前缀定价。最后一列只计这 181 个真修正。

| 五轮之后的计算 | Wiki 命中 | PG 命中 | Wiki KL | PG KL | 找回 / 181 |
|---|---:|---:|---:|---:|---:|
| 直接结束 | 285 | 354 | 0.24667 | 0.27377 | 0 |
| 普通六轮 | 314 | 392 | 0.14913 | 0.15837 | 82 |
| 普通八轮 | 347 | 461 | 0.03735 | 0.02746 | 181 |
| 两类采样共同运行，660 个输出坐标 | 290 | 356 | 0.23688 | 0.27696 | 43 |
| 同上，直接读完整输入行 | 287 | 358 | 0.23564 | 0.27279 | 45 |
| 给真实选中响应，660 个输出坐标 | 303 | 363 | 0.21982 | 0.25703 | 58 |
| 给真实写入的 660 个坐标 | 301 | 381 | 0.18642 | 0.21178 | 65 |
| 两类采样共同运行，写入全部 5,280 维 | 292 | 360 | 0.23194 | 0.27267 | 40 |
| 同上，直接读完整输入行 | 294 | 353 | 0.23008 | 0.28057 | 51 |
| 给真实选中响应，写入全部 5,280 维 | 300 | 380 | 0.19000 | 0.20531 | 73 |

在普通六轮已经找到、到八轮仍正确的 82 处，窄解第六轮找回 24 处，给真实样本找回 27 处，给真实投影为 36 处。宽解第六轮自主回放找回 28 处，给真实样本后找回 45 处。窄解第八轮相对普通五轮，在两次教师一致的 Wiki / PG 位置上，修回 19 / 31 个，另损坏 12 / 23 个。宽解为修回 17 / 29、损坏 7 / 20。真实选中响应带来的 58 到 73 个修正，域内为 Wiki 25 到 24、PG 33 到 49。真样本和真坐标供诊断使用，均依赖深轮。

完整留出含 16 篇 Wiki 的 1,536 个位置与 8 本 PG-19 的 2,048 个位置。窄解与普通五轮的平均 KL 差为 −0.00340 / +0.00509，按文章成对重抽样的 95% 区间均跨零。宽解相对窄解，自主回放的平均 KL 少 0.00654 / 0.00385，给真实选中响应时少 0.04083 / 0.04799。直接读所选完整输入行仍须解决本词状态、严格历史和未采样响应造成的差异。八个可部署配置均未通过两域同质量门槛。[全部收益、损坏、原文 NLL 与按文章区间](../../evidence/204/summary.json)

## 输出维数的独立核查

在第五轮的每个站点保存归一化输入、选中预激活、选中非线性响应和整份写入。后三轮计算所选真实注意力与 SwiGLU 运算，包含新查询、键、值与自己的因果历史。每个站点有独立的输入与输出坐标。回归用同一 96 篇训练文章中深度 6、7、8 相对 5 的 23,040 组变化。另 12 篇 Wiki 的 768 个位置上，三种回归强度 0、0.5、1 对普通四位八轮的 KL 为 0.25314、0.25104、0.25047，选 1。主试后追加一次固定输入的宽输出对照。两次的观测、先验与正则相同，验证集和留出集均未参与宽解拟合。

对共同标准化的观测矩阵 S，窄解的右端是宽解右端的同一线性投影，正则项中的原列先验也满足同一关系。左端 SᵀS/N+0.05I 正定，因此精确算术中 T=V⁺D。逐站实测舍入后的宽解投回窄坐标，相对窄权重最大差 0.00220。两套正规方程最大相对残差分别为 7.40×10⁻¹⁶ 和 8.35×10⁻¹⁶。宽输出仍受样本数和线性观测的秩限制，每列可以写入整个残差流。

按全部留出位置、三轮和四个物理层汇总，对真轨迹上的分支写入增量，表中报告 1−误差平方和/真实变化平方和。末列用同一组宽解，把增量与误差正交分解到原输出空间及其补空间，列出补空间贡献的百分点。1−相对平方误差没有给出贪心命中上界。

| 域和分支 | 真样本经窄解 | 真样本经宽解 | 原空间外补回 |
|---|---:|---:|---:|
| Wiki 注意力 | 16.0% | 37.0% | 21.0 |
| Wiki 前馈 | 9.6% | 26.5% | 16.9 |
| PG 注意力 | 12.3% | 30.8% | 18.4 |
| PG 前馈 | 7.0% | 20.2% | 13.3 |

## 读量和自适应回退的上界

普通五轮与八轮的逻辑矩阵读取分别为 8.49148 与 11.27338 GB/词。窄解各晚轮含原 BF16 适配器 111.514 MB、注意力采样 17.234 MB、前馈采样 25.344 MB。计入首轮捕获、临时向量及晚层历史后，窄解为 8.961 / 8.964 GB/词，宽解为 9.213 / 9.216 GB/词。若完全保住普通八轮质量，按既有等 KL 对照分别有 1.258 / 1.258 倍、1.224 / 1.223 倍。按实际取得的 KL，窄解只有 0.874 / 0.884 倍，宽解为 0.856 / 0.863 倍。低于 1 表示现有对照达到该 KL 所需的读量更少。[主试定价](../../evidence/204/preflight.json) · [宽解定价](../../evidence/204/full-width-preflight.json)

CPU 逐词复盘允许事后在普通五轮和八种自主方案的第六、八轮输出中任选，即 17 个实测输出。假定选择和第五轮以后的全部采样计算免费，每个词都选 KL 最小者，两域 KL 仍为 0.17804 / 0.20692。若以命中为目标分别选取输出，最多为 319 / 411。此价格下的 1.15 倍要求为 KL ≤0.10097 / 0.10366、命中 ≥336 / 424。再提供六个含深轮真值的输出，KL 最多降到 0.14734 / 0.16651。[逐词极值与输出集合](../../evidence/204/summary.json)

另外把普通五、六、七、八轮均加入，允许遇到难词就走完整深度。按同一个实测前缀给予所有候选现成的因果历史、零选择费用和事后真值。十六个采样输出在第五轮之后的费用全部设为零。原生回退只收相应的原矩阵字节。要求同时达到普通四位八轮的平均 KL、原文 NLL 和 BF16 教师命中数。对位置 i、轨迹 j 设三项损失为 ℓᵢⱼ，费用为 cⱼ，三项合计限额为 L。任意非负 λ 给出总增量费用下界 ∑ᵢ minⱼ(cⱼ+λᵀℓᵢⱼ)−λᵀL，这对随机化逐词选择也成立。以线性规划获得 λ，用原始浮点的精确有理数重算下界，普通深度的可行上界另用实际逐词整数选择验证。

| 同时保住普通八轮的三项质量 | Wiki | PG-19 |
|---|---:|---:|
| 免费采样加付费原生回退，最低总 GB/词的下界 | 10.56623 | 10.93982 |
| 相对固定普通八轮的总读量比上界 | 1.06693× | 1.03050× |
| 相对同样可逐词择优的普通深度，额外读量比上界 | 1.00979× | 1.00351× |

上界适用于在这组实测完整输出之间逐词选择，以及所列逻辑读量口径。使用新的观测、新的读出、跨轨迹混合分布或交替历史后产生的新输出，需要重新测量。按现有证据结束这批固定通道的输出扩宽、路由和内核开发。可检验的后续问题是，廉价可取得的某个新观测，能否提前辨认第五轮领先候选中会在八轮换位的词，同时保住原有正确词。这与目标导向降阶的关注量相通，该原理与非线性项离散采样均已有先例。[有理数核查与费用](../../evidence/204/fallback-bound.json) · [逐词可行解和对偶系数](../../evidence/204/fallback-witness.json) · [目标导向降阶](https://www.sciencedirect.com/science/article/pii/S0021999106005535) · [离散经验插值](https://epubs.siam.org/doi/10.1137/090766498)

## 资源、核查和复现

Huginn-0125 修订 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw 修订 `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 清单 SHA-256 为 `df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56`。使用 E202 的固定文本、随机初态和四位数值，在 MTT S4000 上用 BF16 展开四位 Core 权重执行。torch 2.11.0.post1、Transformers 4.57.3。固定前缀已供往期研究使用，本次未做独立任务验证或壁钟加速外推。

普通五、六、八轮与原逐词记录一致。把深轮的每份真实写入送回运行器，三个循环状态逐元素相同。在验证、Wiki 与 PG 各取连续九词做增量缓存核查，两种方案都建立 12 个晚层小 KV 与两个 Coda KV，每段合计 711,936 B。每个历史词后三轮 Core 的 KV 为 36,864 B，原后三轮为 253,440 B，Coda 为 42,240 B。前五轮照常计存。每段九个缓存首选都与相应整段回放一致，但 logits 存在 BF16 数值差，最大平均 KL 为 0.000186。所有站点零变化时从第四轮状态重放一步均精确返回第五轮。

主试拟合与回放 34.69、41.32 秒，附加宽解 29.79、35.41 秒，四次合计 141.21 秒。最大已分配显存 11.54 GiB。私库保存 14.25 MB 的主要校准权重、两套逐词原始数据、逐站测量、源文指纹和命令。可再生的宽系数 97,323,853 B 在远程 scratch，整份 SHA-256 为 `3ca9721c4f06ea4eade9bf0a888f270fcae03dd6a63776a54855a5e451700511`，逐站指纹见拟合记录。[主试逐文核查](../../evidence/204/eval.jsonl) · [附加试验逐文核查](../../evidence/204/full-width-eval.jsonl) · [宽系数及投影核查](../../evidence/204/full-width-fit.json)

下列命令从 E202 已核验的文档轨迹和空的本次输出位置复现。先做主试与读取证据，再执行已经单独登记的宽输出对照。在兼容环境下 CPU 费用及有理数验证也可单独运行。

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
assets=../looped-rope-quant/assets
capture=evidence/202/capture.jsonl
states=scratch/reversible-202
out=evidence/204
protocol=experiments/204-anchored-sampled-core/protocol.md
wide=experiments/204-anchored-sampled-core/output-space.md
dense=scratch/sampled-full204.pt
mkdir -p "$out"
/usr/bin/python scripts/sampled_core_price.py evidence > "$out/preflight.json"
timeout 220s /usr/bin/python -u scripts/sampled_core_fit.py "$assets" "$capture" "$states" "$protocol" "$out/preflight.json" "$out"
timeout 160s /usr/bin/python -u scripts/sampled_core_eval.py "$assets" "$capture" "$states" "$protocol" "$out/fit.json" "$out/weights.pt" evidence/202/positions.npz "$out"
/usr/bin/python scripts/sampled_completion_price.py evidence --layout-from "$out/weights.pt" > "$out/selected-layout.json"
/usr/bin/python scripts/sampled_completion_price.py evidence > "$out/full-width-preflight.json"
timeout 100s /usr/bin/python -u scripts/sampled_completion_fit.py "$assets" "$capture" "$states" "$wide" "$out/full-width-preflight.json" "$out/fit.json" "$out/weights.pt" "$dense" "$out"
timeout 95s /usr/bin/python -u scripts/sampled_completion_eval.py "$assets" "$capture" "$states" "$wide" "$out/full-width-fit.json" "$out/weights.pt" "$dense" "$out/positions.npz" "$out"
OPENBLAS_NUM_THREADS=1 /usr/bin/python scripts/sampled_fallback_bound.py fit evidence "$out/fallback-witness.json" > "$out/fallback-bound.json"
OPENBLAS_NUM_THREADS=1 /usr/bin/python scripts/sampled_fallback_bound.py verify evidence "$out/fallback-witness.json" | cmp - "$out/fallback-bound.json"
OPENBLAS_NUM_THREADS=1 /usr/bin/python scripts/sampled_core_report.py evidence > "$out/summary.json"
~~~
