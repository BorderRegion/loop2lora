# 常规全 Core LoRA 已解释这一批四轮适配的收益

3,198,720 个低秩参数覆盖 17 个大矩阵。原生 4/5/6 轮到八轮教师的开发 KL 为 0.40482/0.23314/0.11916；常规四轮 LoRA 合并 BF16 后为 0.26871。加入 FFN 的真一阶差分为 0.26860，加入二阶门差分为 0.26894，换成同参数量的当轮门特征为 0.27103。二阶相对普通 LoRA 的逐篇 KL 差约 +0.00023，95% 区间 [−0.00182,+0.00244]。全部新门臂停止。未合并 LoRA 的 KL 为 0.26890。四臂零初始化都逐元素重现原生四轮状态，合并后保留原生四轮 KV 布局。

普通 LoRA 的训练 KL 从 0.3041 到 0.1911、0.1395，而开发 KL 在前两轮训练后约 0.2755、0.2757。小校准集的普通拟合已经明显优于只适配输入注入的 E020。对真实下一个词，四轮 LoRA 的 NLL 为 3.60087，优于原生五轮的 3.67629，原生六轮为 3.55626；教师首选词一致率分别为 69.99%、72.01%、79.04%。这一常规参照的真实文本和任务能力关系值得独立核实，二阶方案没有过其预定门槛。

单张 S4000 作业运行 323.64 秒，限时 600 秒。训练分片、模型和开发集同 E020，逐文章数据、曲线、普通及二阶权重在 `evidence/024/`，另外两组可再生比较权重在远端同名目录。普通适配权重 SHA256 为 `0ca9d3a0022f5328c1a3b5460a5f5f730e5ec749e31cafeb8365c0702b30e4d8`。

```sh
PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/internal_gates.py ../looped-rope-quant/assets scratch/e001 evidence/001/panel.jsonl scratch/control020-training.pt evidence/020/train_panel.json evidence/024
python3 scripts/report.py evidence/024/internal.jsonl --reference lora
```
