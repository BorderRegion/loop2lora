# 独立文本上单轮选对的神经元，连续部分更新后只达到约十一轮的质量

冻结 Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`、WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`。八篇官方 test 不与 E114 的 16 篇重合；八本 PG-19 取自官方 test，排除了先前六份额外书单和 E022，共 29 本不同图书。每篇 128 个固定前文位置，总计 2,048。每层、每个词只保留自己上一次真正计算过的神经元数值和时间戳。六轮全宽，十轮更新四分之一，同时保留完整的实际注意力。各臂的历史也沿自己的轨迹变化。[事前规则](protocol.md) · [新书文件身份](../../evidence/120/books.json) · [逐位置双教师、真实词和刷新记录](../../evidence/120/trajectory.jsonl)

| 路径 | 至 BF16 十六轮 KL，Wiki / PG | 至四位十六轮 KL，Wiki / PG | 真实词 NLL，Wiki / PG |
|---|---:|---:|---:|
| 普通四位十一轮 | 0.07800 / 0.07536 | 0.03468 / 0.03409 | 3.3333 / 3.2631 |
| 普通四位十二轮 | 0.06444 / 0.06173 | 0.02346 / 0.02206 | 3.3214 / 3.2527 |
| 普通四位十四轮 | **0.04565 / 0.04593** | **0.00687 / 0.00681** | **3.3071 / 3.2452** |
| 普通四位十五轮 | 0.03979 / 0.04098 | 0.00210 / 0.00224 | 3.3041 / 3.2423 |
| 旧激活大小 | 0.11269 / 0.12948 | 0.06308 / 0.07708 | 3.3645 / 3.3092 |
| 旧门梯度范数 | 0.07577 / 0.07940 | 0.03198 / 0.03211 | 3.3332 / 3.2698 |
| 梯度范数乘经过轮数 | 0.07070 / 0.07834 | 0.02753 / 0.03113 | 3.3282 / 3.2695 |
| 梯度范数乘真实输入距离平方 | **0.07038 / 0.07689** | **0.02710 / 0.02998** | **3.3301 / 3.2660** |
| 事后看当前完整激活变化 | **0.04154 / 0.04160** | **0.00374 / 0.00304** | **3.3056 / 3.2402** |

所有可执行的选法在两语料都未达到十四轮门槛。距离规则在八篇、八书中各有零篇的 BF16 教师 KL 达到十四轮，事后选择是八篇、八书全部达到。后者通过十四轮的两项 KL 和原文 NLL，未达到十五轮。旧门梯度在全算后的第一次部分更新捕获约 77% 的加权变化能量，到第二次降为 52%，而事后选择分别为 92% 和 89%。使用实际输入距离后，第二次为 57% / 56%，第三次为 64% / 66%。加入时间和距离改善了长期未观测行的更新机会，剩余缺口仍很大。[逐轮能量及语料聚合](../../evidence/120/summary.json)

以达到十四轮质量为前提，忽略一切额外开销，当前十六轮部分方案与普通十四轮的矩阵读取量为 14.299 / 16.837 GB，理想比为 1.177×。要保住 15%，每个部分轮在**四个物理层合计**只剩 34.17 MB 额外矩阵读取预算。要保住 10% 则为 100.72 MB。单轮四层同时读取门和上投影的 1-bit 代码就有 94.62 MB，附加分组尺度还要收费。当前真实历史选择的质量落到原生十一轮左右，即使读取达到理想，其对十一轮的比也只有 0.983×。停止此旧门与年龄规则的真实稀疏内核。要继续这条线，须在预算内买到新输入的方向，而非进一步优化旧门阈值。

四类原生深度之外另含四位十一轮，所有全宽第二轮逐元素核查，两份教师各自的 KL 为零。S4000、Torch 2.11.0.post1、Transformers 4.57.3、按 128 组的四位权重展开为 BF16 运算。单进程主体 58.83 秒，硬限 135 秒。原始书文留在 scratch；远端和私库保留内容散列、抽样命令、位置和小型输出。未运行部署内核或自由生成。[执行程序](../../scripts/cached_neuron_age.py)

```sh
python3 scripts/fetch_independent_books.py evidence/022/shortlist.jsonl scratch/pg19-120 evidence/120/books.json --exclude-panel evidence/034/books.json --exclude-panel evidence/055/books.json --exclude-panel evidence/076/books.json --exclude-panel evidence/084/books.json --exclude-panel evidence/085/books.json --exclude-panel evidence/089/books.json --seed 120031 --count 8 --min-bytes 20000
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
timeout --kill-after=2 135s /usr/bin/python -u scripts/cached_neuron_age.py ../looped-rope-quant/assets scratch/pg19-120 evidence/120/books.json evidence/114/margins.jsonl evidence/120/trajectory.jsonl
python3 scripts/cached_neuron_age_report.py evidence/120/trajectory.jsonl evidence/120/books.json evidence/114/margins.jsonl evidence/117/summary.json
```
