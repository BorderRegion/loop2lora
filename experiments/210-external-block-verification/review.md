# E210　提议全对时能合批加速，实付草拟与交付时限各有门槛

在 S4000 上，Ouro 四轮的两个独立保留请求对，各连续交付 46 个首词后的续写词。在零成本、全部正确的后继输入下，每请求同时验证四个位置相对同引擎 CDB 的吞吐倍率为 1.282/1.298 和 1.283/1.308（正序/反序）。反序的客户端 p95 词间隔却从 201/203 毫秒升至 609/611 毫秒。验证器确实把同一份历史用于更多位置，第一个词也确实要等同块的目标计算。按 E207 冻结的逐请求 ITL 时限，两组宽四真后继各有 0/2 条请求的全部间隔达标，CDB 分别为 1/2、0/2。这是四条真实提示上的封闭解码，每组从独立原生预填后的首词开钟。首词、排队与完整开放流 goodput 另需实测。[各请求间隔、顺序与基线](../../evidence/210/summary.json) · [保留段原始交付时钟](../../evidence/210/hold-b2.jsonl)

| 同形重复时的吞吐倍率 | CDB | 上下文复制，最多四位置 | 真后继，最多两位置 | 真后继，最多四位置 |
|---|---:|---:|---:|---:|
| 开发，两条逐一执行 | 1.000 | 0.704 | 1.237 | 1.451 |
| 开发，两条并发 | 1.000 | 0.639 | 1.168 | 1.300 |
| 保留窗 2，两条并发 | 1.000 | 0.538 | — | 1.298 |
| 保留窗 3，两条并发 | 1.000 | 0.783 | — | 1.308 |

前向顺序含首次捕获，反向顺序复用已经出现的形状，两者均计整段时钟。开发两条逐一执行时，宽二真后继的 p95 为 189 毫秒，宽四为 321 毫秒，CDB 为 121 毫秒。宽二使放宽时限的请求保持全部间隔达标。保留段每项只有 23 个间隔，表中 p95 描述实测请求。没有用一批内的多个快速交付反推平均词间隔。所有运行均在计时后检查实际词序、逐词全词表 logits 和每个新增位置四轮 24 层的有效 K/V。数值证据覆盖这六条实际预填的后缀。[单请求](../../evidence/210/dev-b1.jsonl) · [开发并发](../../evidence/210/dev-b2.jsonl)

## 因果外部草稿与验证代价

SmolLM2-135M-Instruct 在同机四个 CPU 线程上，从可见前缀贪心生成最多三个后继。49152 个编号中有 49150 个词条文字相同，两个特例遇到即停用对应提议。草拟 KV 可在已核实前缀上复用。开发双请求实际提出 38 个后继，有 16 个经连续祖先验证后提交；其余 22 行的四轮目标工作都付过费。相同 30 个输出，反序 CDB 为 3.007 秒，全对免费为 2.314 秒，重放该小模型同一组真实提议为 3.991 秒，实付小模型为 5.510 秒。其中 CPU 草拟占 1.515 秒。正序免费和实付相对 CDB 也只有 0.795×、0.530×。这使固定宽四的 135M 分支在开发段即停止。[逐块提议、CPU 时间和原生验证](../../evidence/210/tiny-dev-b2.jsonl) · [词表版本及差异](../../evidence/210/token-map.json)

随后只用 CPU 在六条轨迹的每个原生前缀发出该模型真实提议，共 122 个位置。开发在线实际访问的 14 个前缀，正反序各核一遍，与离线提议逐个相等。给选择器免费预知命中长度且能在首个错误前截断，动态规划找到保留窗 2 两请求分别至少 10、12 块，窗 3 分别至少 7、14 块，相同输出的 CDB 每组 23 拍。每块固定成本加每位置线性成本的模型由 CDB 和全对宽四实测定价。开发双请求宽二的预测与实测速比分别为 1.160/1.128、1.172/1.168。该模型里的最优无错免费选择，在两保留组仅为 1.166–1.175×、1.132–1.143×。即使达到最优分块，窗 2 要保住 1.15×，整组留给草拟和选择的时间也只有 57–83 毫秒。窗 3 连免费的目标计算都越过时间线。最少块数适用于固定的提议表，时间值取决于所拟合的价格。此处没有给任意 LoRA、共享采样噪声或其他引擎的速度设上限。[每一处可用后继与最优分块](../../evidence/210/tiny-prefixes.json) · [实机对拍与价格](../../evidence/210/selector-prices.json)

早筛也有可以量出的代价。四条旧开发轨迹的 92 个真实续写位置，第一轮读出有 28 次会拒绝明知正确的候选，第二、三轮分别为 19、8 次。对这四条轨迹的每个真前缀尝试因果复制，第一轮识别出全部 54 个首错候选，同时会丢掉 51 个祖先正确的复制候选中的 19 个。不同起点的区间可重叠。后续若用浅筛换目标工作，应同时为筛错的真后继和额外读出计费。[逐请求条件计数](../../evidence/210/summary.json)

## 卡时与复现

四个独占设备进程连同加载、捕获及结束共 263.644 秒，计入 E207 并发分项。两阶段合计 97.212/120 分钟，并发项余 536.371 秒。独立草拟模型在 CPU，查表诊断显式隐藏 GPU。目标权重、数据散列、Python 包版本、模型种子与逐词散列见各次原始记录。草拟权重为公开发布的 269060552 字节 safetensors，只在工作缓存保存。[逐进程命令、原始文件散列与余额](../../evidence/210/device-time.json) · [预登记](protocol.md)

设备环境为 `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4`。前三次设备命令使用 `2d31a64`，独立草拟使用 `8ee7eaa`。从仓库根目录重建统计使用下列命令。

```sh
python3 scripts/elastic_block_report.py scratch/207-inputs/request-token-ids.json evidence/210/summary.json \
  evidence/210/dev-b1.jsonl evidence/210/dev-b2.jsonl evidence/210/hold-b2.jsonl evidence/210/tiny-dev-b2.jsonl
MUSA_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 /usr/bin/python scripts/elastic_tiny_selector.py collect \
  scratch/210-assistant/tiny evidence/207/trace-prompts.json scratch/207-inputs/request-token-ids.json \
  /tmp/e210-tiny-prefixes.json evidence/210/dev-b2.jsonl evidence/210/hold-b2.jsonl
python3 scripts/elastic_tiny_selector.py price evidence/210/tiny-prefixes.json evidence/210/summary.json \
  evidence/210/tiny-dev-b2.jsonl evidence/210/selector-prices.json
```
