# Frozen recurrent-depth inference

在冻结 Huginn 等预训练模型的条件下，研究用廉价状态更新接管仍有用的完整循环，衡量同一张卡上的质量、解码延迟和 KV 字节。重要原始观测、选择依据、复算脚本保存在本私库。

接续研究先读 [当前状态](STATE.md)、[已查先例](PRIOR.md) 和最新实验的协议与复盘。大型公开权重、可重新生成的整批隐藏状态及登录信息留在仓库外。

复现实验时在已准备 torch、torch_musa（S4000）、Transformers 4.57.3 与 PyArrow 的环境下，将 ASSETS 设为含固定 huginn/ 及 WikiText parquet 的目录。输出 JSONL 使用新文件路径。以下依次完成采集、训练/筛查、逐文复算及真实解码基线。

```bash
mkdir -p scratch/e001 scratch/runs
python3 scripts/capture.py "$ASSETS" scratch/e001 scratch/runs/panel.jsonl
python3 scripts/evaluate.py "$ASSETS" scratch/e001 scratch/runs/panel.jsonl scratch/e001-fit.pt scratch/runs/screen.jsonl
python3 scripts/report.py scratch/runs/screen.jsonl
python3 scripts/decode.py "$ASSETS" scratch/runs/decode.jsonl
python3 scripts/return_head.py "$ASSETS" scratch/e001 scratch/runs/panel.jsonl scratch/runs/return.jsonl
```
