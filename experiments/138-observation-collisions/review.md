# 三个相同的一步响应有时需要不同的八轮修正

固定每个位置在四轮选出的前两词，以 E137 一次部分循环中本词、近八词、更远词的三个分差变化作输入 $s$。以两步全旧 V 路径的分差为基准，分别考察给全新 V 和给原生八轮所需的分差修正 $d$。把未取整的原始观测按完全相等分组，对于每一组 $G_s$，最佳平方损失预测是该组的均值。因为

$$
\sum_{i\in G_s}(d_i-u)^2=\sum_{i\in G_s}(d_i-\bar d_s)^2+|G_s|(u-\bar d_s)^2,
$$

即使看过这批数据的全部目标，任何只接受这三个数的函数都至少要付第一项。两语料分别有 472 / 636 个不同三元组，1,264/1,536、1,705/2,048 个位置落在重复组。按浅层候选的两个词 ID 和新信息进一步分组会改变此界。[全部计数、覆盖与碰撞样本](../../evidence/138/summary.json)

| 对全旧 V 分差的修正目标 | 三读数同面板任意函数最高解释比例，Wiki / PG-19 | 跨语料线性 | 跨语料按相同输入取均值，未见则线性 |
|---|---:|---:|---:|
| 两步部分循环的全新 V | 76.3% / 79.3% | 49.8% / 57.0% | 37.3% / 48.7% |
| 原生八轮 | **57.8% / 55.5%** | 9.3% / 8.8% | −6.0% / −8.2% |

解释比例的分母为真实修正的平方和。跨语料先看另一语料，三读数恰好见过的比例为 87.4% / 78.2%。查表的失利只评价这个条件均值估计方法；同面板最优结果才给这个有限观测对这批前缀的上界。对全新 V，任意非线性仍有超过 65% 的理论空间。若目标换为真实八轮，三个读数即使看过答案也跨不过 65%。这些差值都相对于两步旧 V 的分差，后者本身也要计算。[线性及同轮对照](../137-source-margin-response/review.md) · [源模型和文本](../132-causal-value-source/review.md)

**一个具体碰撞。** 在 WikiText 的《2010 Claxton Shield》窗口位置 53，浅轮前两词是 `9` 和 `8`；在《View of the World from 9th Avenue》窗口位置 15，是 ` series` 和 ` number`。三个一步修正都精确等于零，两处原生四轮分差均为 +0.125，两步旧 V 分差均为 +0.25，同分优先次序也相同。原生八轮在前一处以 +0.125 选第一词，在后一处以 −0.5 选第二词；两次获胜者也恰好都是八轮全词表首选。这五个标量及同分次序不足以在两处同时给出正确的相对选择。两处候选词确实不同。[原始位置、词 ID 和分差](../../evidence/138/summary.json) · [用原 tokenizer 解码的四个词](../../evidence/138/witness_tokens.json)

加入四轮分差、两步旧 V 分差以及同分次序，在 Wiki / PG 只有 17 / 14 个位置落在重复组，异语料精确命中仅 19 / 18 处。再加入实际两个词 ID，两语料各自全部输入均成为单例，跨语料精确命中均为零。该数据无法以相同输入对更丰富的表示给出有意义的恢复上限。由本例可严格排除的是共享的三读数精确纠正器，连同前述两个分差和同分顺序的接口也有反例。使用词义、完整浅状态或新历史观测的核，以及完整词表、未来 KV 和实测速度，仍需独立验证。该接口不继续上卡搜索。

这一诊断与只看事后决策分差的已有工作关注点不同。Prediction Dynamics 已刻画给定两轮分数更新时，一个赢家保持不变的精确条件。这里限定输入来自可单独干预的前一步历史来源，并求仅依赖这些输入的全部标量预测器的有限样本上界。函数可观测性的物理问题是能否为特定输出取得充足而廉价的观测。线性局部模型中，若观测为 $Px$、目标为 $g^\top x$，精确恢复的充要条件为 $g\in\operatorname{row}(P)$。高维非线性循环需要独立检验这种结构。[Prediction Dynamics](https://arxiv.org/abs/2609.21383) · [函数可观测性](https://pmc.ncbi.nlm.nih.gov/articles/PMC8740740/)

模型和语料版本同 E137。全程复用固定面板，单线程 CPU 第一次分析 0.21 秒，硬限 30 秒，NumPy 2.5.5。四个词用冻结 Huginn 的 tokenizer.json 解码，文件 SHA256 与 E135 相同。校验了两个等价的组内误差公式与加观测后的嵌套上界。[预案](protocol.md) · [逐组程序](../../scripts/observation_collisions.py)

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 30s /tmp/attention-reader-venv/bin/python scripts/observation_collisions.py evidence/132/sources.jsonl evidence/114/margins.jsonl > evidence/138/summary.json
~~~

词 ID 解码在已保存原始 tokenizer 的远端工作目录用 CPU 复核。

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 /usr/bin/python - <<'PY'
from hashlib import sha256
from pathlib import Path
from tokenizers import Tokenizer
import json

path = Path("../looped-rope-quant/assets/huginn/tokenizer.json")
tokenizer = Tokenizer.from_file(str(path))
print(json.dumps({"tokenizer_sha256": sha256(path.read_bytes()).hexdigest(),
                  "tokens": {str(i): tokenizer.decode([i], skip_special_tokens=False) for i in (57, 56, 2529, 786)}}))
PY
~~~
