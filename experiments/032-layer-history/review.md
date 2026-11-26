# 对显式历史的依赖不能直接决定多给哪一层一次完整读取

Ouro 四轮、每臂总读槽一致，512 个自然输入词取最后 128 个位置，六篇 WikiText test 与六本 PG-19。将完整访问从层 0、3、23 调给 6、15、18 后，相对原生四轮的全词表 KL 从均匀第 1、3 轮全读的 0.0889/0.0553 增到 0.1126/0.0751（以下均为 WikiText/PG-19）。两组分别恶化 26.7%/35.7%，逐文配对的差值区间为 [0.0050, 0.0408]/[0.0102, 0.0293]。反转分配得到 0.0795/0.0572。每个单元统一截短得到 0.0803/0.1100，前两轮完整、后两轮继承支撑为 0.1130/0.0611。停止把 E030 的值凸包排名直接用作全局访问调度。

保持均匀第 1、3 轮全读，把锚点遗漏集合的概率质量和值贡献交给下一轮，与稀疏保留项合并，KL 降到 0.0506/0.0531。相较同路径无补偿为 43.1%/4.0% 的改善；真实词 NLL 为 2.5273/2.3685，原生四轮为 2.4952/2.3212。按层分配又做同样补偿，KL 升至 0.5533/0.4227。该调度在三个物理层连续三次沿用第一次的统计，其他层的计算路径也随处理发生变化。不能由此单独确定哪种错误导致退化。两项独立验证门槛都未通过，不为这个固定补偿做融合内核。

各方法在每个评分查询上都有相同名义历史读槽。最后 128 个位置每头跨层轮合计 3,102,720 对，完整读取为 5,511,168 对，占 56.30%。该面板稠密计算掩码模拟，未实测带宽。所有位置均走实验臂自己的因果路径，首组改变未来 32 个输入后，前部被评分 logits 的最大差为零。锚点拆分后原样重组的最大相对 RMS 差 0.00276。模型、两组来源、词窗口指纹和逐文章结果见 `evidence/032/`。完整卡时 41.49 秒，上限 300 秒。

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/layer_history.py assets/ouro evidence/028/model.json ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/032/natural.jsonl
python3 scripts/report.py evidence/032/natural.jsonl --corpus wiki --reference even
python3 scripts/report.py evidence/032/natural.jsonl --corpus pg19 --reference even
```
