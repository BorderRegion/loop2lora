# 同时开始深读与原生验证，128 词的小面板通过初筛

同一张摩尔线程 S4000，冻结 Huginn BF16，逐词贪心，十六轮目标，每组四次共享 Core 调用。两篇新 WikiText-2 test 窗与两个算术提示各自由生成 32 个已验证词。所有七臂在四条轨迹上均与独立的普通单行十六轮及同宽度十六轮逐词一致。两道算术题在此只提供不同自回归前缀。计时含提议、验证、回滚和排空。每个提示轮转方法顺序，每臂一次。[事前协议](protocol.md) · [原始 ID、版本、逐组事件](../../evidence/145/panel.jsonl) · [账本与逐文结果](../../evidence/145/summary.json)

| 解码方式 | 128 词秒数 | 全部四轮组 | 验证时错猜 | 丢弃的后继 |
|---|---:|---:|---:|---:|
| 普通原生十六轮 | 17.103 | — | — | — |
| 同宽顺序十六轮 | 21.261 | — | — | — |
| 普通早轮提议，真轮对角推进，固定宽 | 13.259 | 257 | 39 | 113 |
| 同上，自然宽 | 12.436 | 254 | 38 | 110 |
| 普通末轮提议，下一组才开始真轮 | 11.869 | 224 | 20 | 75 |
| 同组开始真轮，沿用暂定的近期末轮 KV | 10.613 | 197 | 19 | 56 |
| 同组开始真轮，近期优先已完成的最深同阶段真 KV | **9.878** | **182** | **14** | **41** |

最后一臂对本表最快既有单词调度为 1.202×，Wiki 对该域最快的自然宽早读为 1.240×，算术对该域最快的普通末轮提议为 1.130×。相对单行原生为 1.731×。主结果的四轮组平均耗时从 52.99 ms 变为 54.27 ms，节省来自执行了更少的组。四份共用预填 11.123 秒，其中第一次为 10.536 秒，后三次为 0.192–0.202 秒，首文含首次设备初始化开销。将这些实际预填加回后，22.992 秒比 21.001 秒为 1.095×，与解码比不同。临时数组在解码区间外分配，所有历史写入、真实读和回退均在计时内。每次查询按实际因果长度调用原生 SDPA，尚未融合注意力。[代码](../../scripts/early_wake.py)

令一段从初始位置或上次错误后的下一个输入开始，止于发现首个错误或完成请求；每段只有一次启动或排空的净延迟。若共提交 $N$ 词、产生 $S$ 段，且一个提议经过 $d$ 个后续组验证，则完整组数恰为 $N+dS$。因为第 $j$ 个输入发出后的第 $d$ 组才验证它，一段提交 $n$ 词正好执行 $n+d$ 组。这无需独立同分布假设，脚本逐臂逐文验证。普通末轮提议共 24 段，由 $128+4·24=224$ 得到实测组数。若原错猜保持不变，提前一组只会得到 $128+3·24=200$，组数比 1.120×。新的历史选择和提前验证合计实测 18 段、182 组。保持每组成本、取得 1.15× 组数比需要固定错猜时 $S/N\ge3/11$。两项干预的交互需要独立消融。

WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，Torch 2.11.0.post1、Transformers 4.57.3。文件散列、提示 ID、初始 seed 在原始记录内。八轮实现检查的八词也完全相同。下一阶段复核独立长面板、未提前验证但复用中间真 KV、以及普通多词投机。尚无充分证据宣称超越已发表引擎或普适加速。[小规模实现检查](../../evidence/145/smoke.jsonl) · [Late Entry 第 3.3–3.4 节和附录 H](https://arxiv.org/html/2611.24576v1) · [WaveFront](https://arxiv.org/abs/2609.23033)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 timeout -k 5 60 /usr/bin/python scripts/early_wake.py ../looped-rope-quant/assets evidence/145/smoke.jsonl --depth 8 --tokens 8 --docs 0
PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 timeout -k 5 240 /usr/bin/python scripts/early_wake.py ../looped-rope-quant/assets evidence/145/panel.jsonl
python3 scripts/early_wake_report.py evidence/145/panel.jsonl > evidence/145/summary.json
~~~
