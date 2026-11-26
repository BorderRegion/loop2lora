# 同一个状态读深层历史可降低误差，三路响应的仿射组合仍输给三轮

首本 32K 书、63 个闭环写缓存的追加位置。以第一次真实循环的末状态为相同输入，真实共享 Core 分别读取第 2、3、4 轮的历史，最终教师 KL 为 **0.47662、0.26561、0.15289**，真实词 NLL 增量为 +0.3112、+0.1719、+0.0576。仅改变历史深度就产生了约三分之二的 KL 降幅。普通三轮宽选块对此书为 0.05696。

再允许每个词提前看完教师的完整分布，在 [−8,8] 内选择最有利的仿射系数。只外推当前状态的 KL 最低 0.29272，只混合历史响应为 0.11356，三个方向一起为 **0.10054**。最后一项逐词最优 KL 的可行值和凸下界之差最大 8.99e−8。受限仿射读出达不到普通三轮的质量，停止这组分支的合批实现和读出拟合。该界限针对所选三个方向和系数范围。

达到的证据覆盖一本书。首个作业在保存第 7 词时被 BF16→FP16 的无损断言中止；改存 BF16 位模式后复现前 6 词每项原始统计，所有 63 词的全读与普通两轮均复现 E047。相同历史三分支 logits 逐元素相同，手动串行四轮复现 E043 的首词。首本累计 81.81 秒超过 78 秒，按预案结束采集；含首次保守计费，总计 90.96 秒。CPU 优化全程 2.66 秒，FP64 重归一与原始 FP32 对照逐项核对各自精度；不把顺序执行三分支的时间作为合批性能。

权重、PG-19 版本和原生快照见 E037、E047。两种可复算的合成凸投影及每个词的最优系数、上下界均保存。[采集](../../evidence/049/probes.jsonl) · [逐词拟合](../../evidence/049/fit.jsonl) · [复算](../../evidence/049/summary.json)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/history_probes.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/047/core.jsonl evidence/043/coupled.jsonl scratch/prefix-snapshots scratch/history-probes-049 evidence/049/probes.jsonl --first-attempt evidence/049/first-attempt.jsonl
/usr/bin/python -u scripts/history_probe_fit.py evidence/049/probes.jsonl scratch/history-probes-049 evidence/049/fit.jsonl
python3 scripts/history_probes_report.py evidence/049/probes.jsonl evidence/049/fit.jsonl
```

从头运行可省略 `--first-attempt`，使用新输出目录；其中的前次计费仅用于本次恢复。
