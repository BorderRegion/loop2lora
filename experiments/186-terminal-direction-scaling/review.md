# 校正幅度有小的非零最优值，四轮门激活的方向没有跨域成本优势

E185 的零、半步、整步选择漏掉了轻微修正。对每个保存的岭矩阵，用独立 Wiki 验证集 768 处的整张词表选择一个实数步长。普通终端状态、只用最后一轮门、使用四轮门得到 0.18117、0.21762、0.20424。将这些数固定，用一次原始 BF16 词表头读出，在原有 16 篇 Wiki 的 384 处与 8 本 PG-19 的 512 处回放。时序读出在 Wiki 的 KL 比基座少 0.0041，在 PG 多 0.0031。教师首选从基座的 293 / 348 处变为 291 / 340 处。[预案](protocol.md) · [逐处优化、真实文本 NLL 与首选](../../evidence/186/positions.npz)

| 对四轮门读出允许的操作 | Wiki 教师 KL | PG-19 教师 KL | 对 E183 固定方法的等 KL 读取比，Wiki / PG | 加入同等信息的普通读出后 |
|---|---:|---:|---:|---:|
| 四轮量化合并基座 | 0.26804 | 0.32823 | 1.000 / 1.000 | — |
| 固定验证集步长，隐藏修正后真实 BF16 出分 | 0.26393 | 0.33136 | 0.999 / 0.989 | 0.992 / 0.989 |
| 逐处看教师，在四轮与单位步的分数直线上任选实数 | 0.23307 | 0.30027 | 1.058 / 1.018 | 0.990 / 0.988 |
| 逐处看教师，沿同一分数方向任选阈值和二档增益 | 0.19650 | 0.26141 | 1.128 / 1.055 | 0.996 / 0.987 |

两列读取比均指匹配平均 KL 的控制方法矩阵字节除以本方法字节。普通终端仿射准许离线合入词表头，给予理想的零额外矩阵读取；只用最后一轮门的同宽读出与四轮读出都加收 65,733,248 字节。相同信息是指给普通终端和末轮门读出相同的逐处步长权或二分权，再与 E183 固定对照取可混合的下包络。该检查用已存结果追加。固定步长下，四轮门比末轮门好于 8/16 篇 Wiki 和 3/8 本书；把前三轮门换成上一个词，PG 的平均 KL 只差 0.00004。[普通控制、教师授予的信息与逐篇配对](../../evidence/186/controls.json)

给基座分数加 $a d$，其中 $d$ 为实际单位步与基座的 BF16 分数之差。目标对 $a$ 的导数是新分布与教师对 $d$ 的期望之差，二阶导是方差。在异号导数的括区求根，再用切线验证全局最优值。所有位置的最优 KL 证书宽度不超过 $3.44\times10^{-11}$。这一理想界适用于指定分数直线。另行测量了固定步长在真实隐藏向量上施加、重新舍入后的结果。测算用 CPU 的 BF16 词表头，与原卡对照的 896 个基座首选全部相同，逐处 KL 的平均绝对差 0.000027，最大 0.00415。停止为这些固定方向搜步长、二档增益或部署内核。数据来自同一反复用于机制筛查的面板。[数值校验、步长分位数和版本指纹](../../evidence/186/summary.json)

冻结 Huginn bb6621b65e90b6a4b9b29ef88dc83866d450470c，读出层 SHA-256 为 318f03b406272f3ab1b3238851021e05db5e0f50d1900eef4c90d65572663443。WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 输入清单 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56。远端 CPU 八线程，71.08 秒，进程峰值 3.604 GB，零卡时。三张矩阵与门值沿用 E185 的指纹。

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 timeout -k 3 160 /usr/bin/python -u scripts/terminal_direction_scaling.py ../looped-rope-quant/assets/huginn scratch/folded-gate-185 evidence/185/capture.jsonl evidence/185/fit.jsonl evidence/185/summary.json evidence/183/summary.json evidence/183/metrics.npz evidence/140/capture.jsonl scratch/sparse-scores-140 experiments/186-terminal-direction-scaling/protocol.md evidence/186/positions.npz > evidence/186/summary.json
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/terminal_direction_controls.py evidence/183/summary.json evidence/185/summary.json evidence/186/summary.json evidence/186/positions.npz > evidence/186/controls.json
~~~
