# 证据与复现

实验编号贯穿全库。例如，E203 的研究设计、复盘和逐词数据分别在同一实验的协议、复盘与编号为 203 的证据目录中。各项实现放在 `scripts/`，精确调用参数随对应复盘或复现清单保存。大型模型权重和可再生的整批轨迹由各实验的资产清单定位。[E203 协议](../experiments/203-residual-transport/protocol.md) · [E203 复盘](../experiments/203-residual-transport/review.md) · [逐词数据与汇总](203/) · [全部编号](../experiments/README.md)

## 核对哪些文件

| 想核对的问题 | 直接依据 |
|---|---|
| 第六轮修正的 82 个词在第五轮排第几？ | `ranks_of_six_repairs` 按 WikiText 和 PG-19 分组，`positions.npz` 保留逐词名次。[汇总](203/summary.json) · [逐词数组](203/positions.npz) |
| 在给定观测和最多 32 个分支修正下，最佳 KL 能有多低？ | `certificate.json` 给出各域下界和已构造的可达值，`witness.npz` 保存逐项核验需要的方向表与阈值。[证书](206/certificate.json) · [数值见证](206/witness.npz) |
| 32K 的三请求吞吐是否在卡上实际测过？ | 两次实机记录分别对应稀疏紧凑 KV 与全覆盖四位 KV，含驻留、分配和计时。吞吐按暖解码口径比较。[E102 原始记录](102/serving.jsonl) · [E109 原始记录](109/serving.jsonl) |
| 服务结论来自设备还是排程回放？ | E207 有客户端实际收到词的间隔。E222 在归档价格上重放相同到达、草稿和期限，两者保留独立的计数口径。[设备尾延迟](207/ouro4-tail-comparison.json) · [混排与分拍回放](222/serialize.json) · [相同守约客户的普通排程](222/cohorts.json) |
| 缓存修复影响了什么存储？ | E233 记录缩宽 CPU 模型逐层的比特与底层存储，E207 保留原 S4000 分配器失败信息。[E233 核验](233/audit.json) · [三条设备失败](207/huginn-slo-recovery.jsonl) |

## 在 CPU 上重放 E232

从仓库根目录运行。归档运行使用 Linux、Python 3.12 和 `prlimit`（util-linux）。脚本使用标准库，将结果写入新建的空目录，并与库内七份 JSON 按字节比较。输入来自归档的设备价格、到达时间、模型版本和提示前缀统计。[复现清单及输入散列](232/reproduction.json) · [运行程序](../experiments/232-active-history-capacity/replay.py)

```bash
replay_dir=$(mktemp -d)
python3 experiments/232-active-history-capacity/replay.py "$replay_dir"
cat "$replay_dir/audit.json"
```

成功时，最后一行命令显示 342 项最大化目标、204 个原生派发组和 12 组有限输出需求的核对结果。这里重算的是原有测量所允许的排程与上界。[归档核对结果](232/audit.json)

## 在 CPU 上核验 E206

证书可以脱离模型权重检查。用装有 NumPy 和 SciPy 的 Python，从仓库根目录执行下列命令。程序读取归档的逐词收益、阈值和具体方向表，重算六组上下界。原环境的包版本记录在证书里。[核验程序](../scripts/branch_sensor_certificate.py) · [实验定义](../experiments/206-branch-sensor/review.md)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/branch_sensor_certificate.py evidence/206 --verify
```

## 重现早期 Huginn 单卡实验

E001–E003 使用 S4000、PyTorch、torch_musa、Transformers 4.57.3 与 PyArrow。先将环境变量 `ASSETS` 设为包含固定版 `huginn/`、WikiText 的 `validation.parquet` 与 `test.parquet` 的目录。以下五条 Python 命令分别采集轨迹、拟合代理、汇总误差、测量真实解码和检验终端回写。新的运行目录能同时保留多次记录。[轨迹拟合 E001](../experiments/001-orbit/review.md) · [设备基线 E002](../experiments/002-decode/review.md) · [终端回写 E003](../experiments/003-return/review.md)

```bash
mkdir -p scratch
run_dir=$(mktemp -d scratch/e001-003.XXXXXX)
python3 scripts/capture.py "$ASSETS" "$run_dir/trajectory" "$run_dir/panel.jsonl"
python3 scripts/evaluate.py "$ASSETS" "$run_dir/trajectory" "$run_dir/panel.jsonl" "$run_dir/fit.pt" "$run_dir/screen.jsonl"
python3 scripts/report.py "$run_dir/screen.jsonl"
python3 scripts/decode.py "$ASSETS" "$run_dir/decode.jsonl"
python3 scripts/return_head.py "$ASSETS" "$run_dir/trajectory" "$run_dir/panel.jsonl" "$run_dir/return.jsonl"
```

ElasticLoop 的 Huginn 和 Ouro 使用各自固定的模型代码与 Transformers 版本。跨实验比较前，可从资产清单确认权重，从请求清单确认输入、深度、采样种子与到达窗。Gate 0 的各项卡时及剩余额度记录在最终账本。[设备资产与权重](207/assets.json) · [请求清单](207/trace-prompts.json) · [两模型运行环境](../experiments/207-elastic-core-slots/review.md) · [最终设备账本](233/device-time.json)
