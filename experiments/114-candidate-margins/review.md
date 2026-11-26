# 浅轮几乎总能提名深轮首选，直接拉开候选分差却把更多对的位置改错

冻结 Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，另用 E022 锁定的八本 PG-19。用 WikiText train 的 128 篇、12,288 个位置校准。评估 16 篇 WikiText test、八本 PG-19，合计 3,584 个给定历史位置。四位模拟只影响 Core 的 16 个大矩阵，按 128 元素分组，权重反量化成 BF16 运算。输出和 Coda 保留 BF16。各路径起点相同，所有 BF16 四/五/六/八轮逐文核对 E022。S4000、Torch 2.11.0.post1、Transformers 4.57.3。[方案](protocol.md) · [完整版本、逐位置分差/选择](../../evidence/114/margins.jsonl) · [复算](../../evidence/114/summary.json)

BF16 四轮的前二、前八、前三十二候选分别覆盖 WikiText 八轮 BF16 首选的 82.81%、94.73%、98.63%，PG-19 的 79.44%、94.58%、98.97%。在两组文本中，四轮前两名分差不超过 0.5 时，八轮在 1,384 个位置中改选 770 次（55.64%）；分差大于 2 时是 544 处中 21 次（3.86%）。这衡量输出排名的接近程度。候选在语义上有多接近需要另外定义。

同深度把 Core 从 BF16 换成四位，四轮时两组各有 10.03%、10.21% 的位置首选变化，八轮时为 11.98%、10.45%。BF16 四轮与四位四轮的前二分差中位数在两语料上均为 0.75，量化分差小于原值的比例各为 45.57%、47.22%。扰动可把首选推到决策面的另一侧；这两个面板没有显示整体分差普遍缩小。

| 输出路径 | WikiText 教师首选一致率 | PG-19 教师首选一致率 |
|---|---:|---:|
| 四位四轮 | 68.23% | 63.18% |
| 同一浅状态，仅前八用 FP32 重新读出 | 68.23% | 62.84% |
| 四位四轮加校准的跨轮分差对比 | 67.77% | 62.89% |
| 秩 16 拟合教师隐藏状态，完整输出 | 68.29% | 61.96% |
| 同秩拟合候选内教师概率，完整输出 | 64.13% | 59.23% |
| 同秩拟合候选两两分差，完整输出 | **62.83%** | **57.52%** |
| 真四位五轮 | **73.11%** | **69.87%** |

分差臂有 168,960 个 FP32 参数。相对四位四轮，在 WikiText 纠正 74 个、破坏 157 个原本一致的位置，在 PG-19 纠正 100 个、破坏 216 个。允许一个免费知道教师的开关逐词选择原浅轮或这个校正，也至多分别选对 1,122/1,536、1,394/2,048 个；真四位五轮为 1,123、1,431 个。其真实词 NLL 也从 3.9077/3.6788 升至 3.9839/3.8222。关闭这一个适配器和它的择时开关。该结果尚不能区分全局线性映射、所选训练目标或可用输入各自的局限。教师首选一致只衡量模仿，真实词另外计分，没有测自由生成。总用时 38.22 秒，硬限 240 秒，未做打包内核计时。[适配权重](../../evidence/114/heads.pt) · [常规全 Core LoRA 参照](../025-merged-frontier/review.md) · [LoopCD](https://arxiv.org/abs/2610.02185)

```sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/candidate_margins.py ../looped-rope-quant/assets scratch/control020-training.pt evidence/020/train_panel.json ../looped-rope-quant/pg19.json evidence/022/shortlist.jsonl evidence/114 --check
timeout 240s /usr/bin/python -u scripts/candidate_margins.py ../looped-rope-quant/assets scratch/control020-training.pt evidence/020/train_panel.json ../looped-rope-quant/pg19.json evidence/022/shortlist.jsonl evidence/114
python3 scripts/candidate_margins_report.py evidence/114/margins.jsonl evidence/022/shortlist.jsonl evidence/114/heads.pt
```
