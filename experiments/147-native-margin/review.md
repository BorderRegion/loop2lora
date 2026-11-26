# 两处首分歧都成了 BF16 同分，回算当前十六轮只修复一处

在 E146 出现原生单行与固定宽原生分歧的两条自由轨迹上，逐个重放相同前缀、相同位置初态及完整十六轮。两种执行的原始胜者均复现。下表用“单行选中的词减固定宽选中的词”的 logit 差。固定宽原生也完整运行十六轮。复算当前词时，明确选择过去位置使用哪一套真的数值缓存。两处 BF16 同分都由较小词 ID 获胜。[事前设计](protocol.md) · [原始前六名与分数](../../evidence/147/witnesses.jsonl) · [共有前缀及分词](../../evidence/147/tokens.json)

| 执行与历史 | Bintulu 第 49 词，` Centre` / ` Re` | 算术第 3 词，` remains` / ` that` |
|---|---:|---:|
| 普通单行及其完整历史 | +0.125 | +0.0625 |
| 固定宽及其完整历史 | 0 | 0 |
| 只把固定宽末隐藏状态换成单行词表投影 | 0 | 0 |
| 固定宽 Core 输出，改用单行 Coda 及单行历史 Coda KV | 0 | 0 |
| 单行 Core 输出，单行 Coda 读固定宽历史 Coda KV | +0.125 | +0.0625 |
| 历史保留固定宽 KV，当前输入从头到尾重跑单行十六轮 | +0.0625 | 0 |
| 历史和当前均按单行复算 | +0.125 | +0.0625 |

第一处两个原分数 14.8125 / 14.6875 变为 14.75 / 14.75。第二处 15.25 / 15.1875 变为 15.25 / 15.25，公共前缀以 `Answer:\nThe money` 结尾。两处进入 Coda 前状态的相对 L2 差为 1.35% / 1.30%。这两例否定“只在同分时重跑单行输出头就能复现普通单行输出”，算术例也否定“保留批量历史、仅把当前词全部重新运行即可保证普通单行输出”。在同一请求上比较重复性与改变矩阵形状时比较数值目标是两个独立检查。本诊断不估计全局发生率，也不证明所有数学近似失效。模型权重始终为同一份 BF16。[复算实现](../../scripts/native_margin.py) · [批量不变算子的已有研究](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

模型、数据 SHA256、Torch 版本继承并核对 E146 的原始文件。Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`、WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`、S4000。两次前缀及干预分别 26.20 秒、1.38 秒，首个含设备初始预填。另以同一 tokenizer.json 解码四个词 ID。结束该两例诊断。[独立自由生成](../146-verified-longer/review.md)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 timeout -k 5 90 /usr/bin/python scripts/native_margin.py ../looped-rope-quant/assets evidence/146/panel.jsonl evidence/147/witnesses.jsonl
~~~
