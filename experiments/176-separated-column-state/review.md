# 双缓冲修复了写回偏差，单卡约一秒一词

用独立缓冲区读取上轮 FP32 残差、写出本轮 FP32 残差，交换后进入下轮。对原先偏差最大的门值投影，四种模式与独立稠密输出相对误差均为 0.0000266，最终核结果与用其真实部分和重新组装的结果逐位相同。复现四种矩阵、三个输入后最大相对误差 0.000110；原同址实现为 0.01415。修复额外使用 995,840 B 的工作空间。修复前代码可从提交 `82ee2fa` 复跑。[同列算术验证](../../evidence/176/arithmetic.jsonl)

| 自由解码，平均毫秒/词 | Wiki | PG |
|---|---:|---:|
| 修复后的十六轮细位按列更新 | 1,019.72 | 1,017.37 |
| 同次普通打包四位十六轮 | 401.84 | 401.19 |
| 同次原生 BF16 十六轮 | 134.49 | 133.55 |
| E174 普通 BF16 十二轮 | 102.62 | 104.55 |

两篇各六次自由回灌均与普通四位十六轮生成相同的词。三个共同输入的四位至候选全词表平均 KL 为 0.00076 / 0.00269。四种形状的微基准之和，免费给出筛选结果时为 14.508 ms，普通打包四位 5.702 ms；完整更新为 15.491 ms。修复后仍然慢于同深度打包四位约 2.54 倍，慢于两域质量达标的原生十二轮约 9.94 / 9.73 倍。关闭当前查表解包与选择器调参。另三种工作得以区分：E172 的等质量理想读取、这里的实际时间、E174 对其余 16 轮的回放实耗。[完整解码、微基准和版本](../../evidence/176/decode.jsonl) · [原生对照与条件预算](../174-column-runtime-budget/review.md)

S4000。算术 15.15 秒，完整解码 74.48 秒。包括 E175 的 12.09 秒，三项主体共 101.72 秒。峰值 9,437,496,320 B。复用 E173 的模型、语料、版本与种子。

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
timeout -k 3 132 bash -c '
  /usr/bin/python -u scripts/column_arithmetic_probe.py ../looped-rope-quant/assets evidence/174/budget.jsonl experiments/176-separated-column-state/protocol.md evidence/176/arithmetic.jsonl &&
  /usr/bin/python -c "import json; r=[json.loads(x) for x in open(\"evidence/176/arithmetic.jsonl\")]; assert r[-1][\"kind\"]==\"complete\" and max(x[\"output\"] for x in r if x[\"kind\"]==\"path\")<.001" &&
  /usr/bin/python -u scripts/packed_column_decode.py ../looped-rope-quant/assets evidence/163/trajectory.jsonl experiments/176-separated-column-state/protocol.md evidence/176/decode.jsonl
'
~~~
