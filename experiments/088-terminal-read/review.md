# 宽稀疏读丢掉的一个反转可由末词全读恢复，固定真实出处仍不足

复用 E087 的两份 32,704 词材料、四个封存问题及四轮准确预填。所有臂的指令与前 11 个引文词均执行相同宽读，只在第 12 个引文词预测答案时切换读历史方式。各臂重写同一末词自己的分轮追加地址，先前所有问题状态一致。原宽读逐题复现 E087 的首选词及概率。每份材料都由已给出的 12 词引文唯一匹配到出处，干预前不读答案词。每次固定或排除 4 个连续八词块，远区总数仍为每头 512 块。[模型版本](../../evidence/028/model.json) · [原书](../../evidence/034/books.json) · [题目与材料指纹](../../evidence/087/questions.json) · [逐头命中及逐题概率](../../evidence/088/reads.jsonl)

| 仅在最后引文词采用的读法 | 两材料都能反转的题 / 4 | 自由首词正确 / 8 | 原失利题 0-1-0 交换后的正确对干扰词优势，nat |
|---|---:|---:|---:|
| 原宽读 | 2 | 5 | −0.125 |
| 四轮全历史 | **3** | 6 | **+2.000** |
| 宽读中保留真实出处四块 | 2 | 5 | −0.125 |
| 宽读中保留配对干扰出处四块 | 2 | 5 | −0.375 |
| 宽读中排除真实四块，再按排名补齐 | 1 | 1 | **−9.188** |
| 只在后两轮保留真实出处四块 | 2 | 6 | 0.000 |

0-1-0 的交换版上，普通首轮选择已在 59/384 个物理层与头的组合中包含源词所在块。将这四块强制给所有头，结果与普通宽读相同；主动删除则使正确对数优势下降 9.063 nat。只在最后一个查询位置改为全读，已经恢复 E087 中完整教师成功的三题，在失利题得到 +2.000 nat。若连前面的问题词也全读，该题为 +4.438。当前对照证明末词还来得及修复这一次识别，并表明单纯补入这条出处的 32 词未能做到。其余历史的信息、加权归一化和后轮查询随之改变都可能参与，尚未在本次干预中分解。

四个块的两种保留方法都未达到三题反转与超过假出处 1 nat 的门槛。停止为相同出处窗口调大小。全读末词给出了适合独立验证的参照。它用更多实际历史，部署速度仍需在同样的任务上计时。逐字引文可以直接查表复制，这个小任务能定位模型读出的错误，本身不足以支持新算法的检索或吞吐优势。首版本 36.22 秒，运行共 63.37 秒，硬限 95 秒。[预案](protocol.md) · [指标复算](../../evidence/088/summary.json)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/terminal_read.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/045/queries.json evidence/087/answers.jsonl evidence/087/questions.json --check
timeout 95s /usr/bin/python -u scripts/terminal_read.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/045/queries.json evidence/087/answers.jsonl evidence/087/questions.json evidence/088/reads.jsonl
python3 scripts/terminal_read_report.py evidence/088/reads.jsonl evidence/087/answers.jsonl
```
