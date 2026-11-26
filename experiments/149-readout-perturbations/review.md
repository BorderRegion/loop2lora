# 让输出层主动测量两个浅轮位移，最佳分数组合仍落后原生五轮

冻结 Huginn BF16。在 E140 每篇预选位置中取第 1、3、5……项，共 448 处。在同一词的四轮隐状态两侧加入等长扰动。第一条方向是三至四轮的端点差，第二条是同两轮四个物理层注意力更新之差在端点方向的正交分量。错配对照将第二方向按通道乘以固定随机符号，再去掉端点分量。各扰动长均为端点差的一半。三对探针分别经模型真实的两个 Coda 层，只替换当前词的 K/V，严格过去全部使用当前层原生四轮的 K/V。[预案](protocol.md) · [逐文校验、版本与哈希](../../evidence/149/capture.jsonl)

从每对正负扰动的完整词表取奇、偶两列响应，偶响应减去相同批量形状的零扰动分数。将这些列加到原生四轮分数，每个位置都可看八轮教师，在每个系数的 [−8,8] 内选最优值。全词表前向 KL 是系数的凸函数，任意可行点给上界，梯度支撑平面在整个系数箱的最小值给下界。所有位置、所有比较的最大界宽 0.000000326 nat。表中均为对八轮的平均 KL，实际估计系数的模型还需从浅层输入产生系数。[逐位置系数和上下界](../../evidence/149/bounds.jsonl) · [按文章配对](../../evidence/149/summary.json)

| 原生输出或最优扰动组合 | WikiText，192 处 | PG-19，256 处 |
|---|---:|---:|
| 原生四轮 | 0.36270 | 0.45947 |
| 只用端点 | 0.28869 | 0.36868 |
| 只用注意力方向 | 0.28934 | 0.38458 |
| 只用错配方向 | 0.30195 | 0.38234 |
| 端点及注意力方向 | 0.24591 | 0.32048 |
| 端点及错配方向 | 0.25900 | 0.32600 |
| 原生五轮 | 0.20822 | 0.26357 |
| 原生六轮 | 0.11198 | 0.13502 |

双真实方向的最优 KL 比五轮高 0.03770、0.05691，各语料文档配对区间为 [0.00252, 0.07234]、[0.02892, 0.08365]。比同维错配改善 0.01308、0.00552，均低于预定的 0.02。双真实方向有 25/192、43/256 处至少一个系数落在边界。结论限于这两种方向、指定幅度和系数范围，结束这套系数训练与内核计时。以其他词层作读出的 Tuned Lens 和早晚层分数对比 DoLa 已有公开方法，这里实际干预的是在同一份因果历史下的当前词。[Tuned Lens](https://arxiv.org/abs/2303.08112) · [DoLa](https://arxiv.org/abs/2309.03883)

后续若选新的物理读数，可以先对候选分差作局部最坏误差诊断。设同一锚点附近的未解析扰动为 $x$，$\|x\|_2\le \rho$，深轮某对词的分差变化在一阶模型中为 $g^\top x$，运行时实际可读的量为 $Cx$。令 $P=C^\dagger C$ 是观测行空间的正交投影。允许任何读出函数时，整个球上最小的最坏绝对误差恰好是 $\rho\|(I-P)g\|_2$。投影读出达到此误差，沿不可见方向的两个相反扰动给出下界。可在离线完整轨迹估计 $g$，按实际连续块的读取得到 $C$，把分差误差收益与每块的矩阵、KV 字节相比较。若要据此跳过真正的非线性循环，还要覆盖轨迹曲率、名单外候选、BF16 舍入以及后继词所读的历史。E149 只测了指定扰动的输出，未估计这项非线性余量。[非线性系统的函数可观测性](https://doi.org/10.1103/PhysRevResearch.4.043195) · [目标导向的误差估计](https://doi.org/10.1017/S0962492901000010)

原生四轮的 65,536 个 BF16 分数在全部 448 处逐位复现 E140。重写注意力与显式拼接历史作独立校验，两域最大相对误差为 1.21e−7、1.04e−7。用批量探针的零扰动与原生实现相比，平均 KL 为 0.000101、0.000114，首选一致 189/192、254/256；校正以未扰动原实现作底。S4000 单卡采集 22.15 秒，预案 110 秒。四个单线程 CPU 进程求界 8.65 秒，预案 240 秒。全词表探针临时数据 411,044,864 字节留在远端。Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 沿用 E140 八书校验和。Torch 2.11.0.post1、Transformers 4.57.3、NumPy 1.25.0。[因果采集](../../scripts/readout_perturbations.py) · [凸最优界](../../scripts/perturbation_bound.py)

~~~sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=../looped-rope-quant/hf4 timeout -k 4 110 /usr/bin/python scripts/readout_perturbations.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/140/capture.jsonl evidence/114/margins.jsonl scratch/sparse-scores-140 scratch/coda-perturbations-149 evidence/149/capture.jsonl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout -k 4 240 /usr/bin/python scripts/perturbation_bound.py evidence/149/capture.jsonl evidence/140/positions.jsonl scratch/coda-perturbations-149 scratch/sparse-scores-140 evidence/149/bounds.jsonl
python3 scripts/perturbation_bound_report.py evidence/149/capture.jsonl evidence/149/bounds.jsonl evidence/140/positions.jsonl > evidence/149/summary.json
~~~
