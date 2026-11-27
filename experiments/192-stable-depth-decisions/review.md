# 稳定分歧多在现成的几个候选之间，继续循环可以改回

同一批 896 个预测位置，两个独立初态的原 BF16 八轮教师在 832 处选同一词。已合并普通 LoRA 的四位四轮在这些位置错 217 处。教师词在其中 106 处原排第二、82 处原排第三至第八、29 处在前八名以外。这里记录的是词表次序，与词向量距离和语义相似性无关。[逐前缀身份、候选名次及各个真深度的词号](../../evidence/192/positions.npz)

| 同一个合并四轮作为比较起点 | Wiki 稳定修回 / 改坏 | PG-19 稳定修回 / 改坏 | 全部位置命中原八轮，Wiki / PG |
|---|---:|---:|---:|
| E189 已冻结的四轮支路判别 | 1 / 3 | 11 / 9 | 291 / 350 |
| 普通四位五轮 | 22 / 29 | 42 / 35 | 285 / 354 |
| 普通四位六轮 | 39 / 20 | 71 / 24 | 314 / 392 |
| 普通四位八轮 | 60 / 10 | 120 / 12 | 347 / 461 |

普通四位八轮恢复了 180/217 处稳定错误，同时把 22 处稳定正确改走。稳定净恢复占**所有**位置的比例按文档重抽样，95% 区间为 Wiki [9.38%, 16.93%]、PG [15.82%, 26.76%]。两套路径各自从首轮执行，因而这张表只能归因于两套完整路径。E193 从相同四轮状态续算，直接检验增加两轮的因果效果。[逐域所有位宽、误差分组及配对区间](../../evidence/192/summary.json)

只看体系始终一致的普通四位路径，其第四轮有 103 / 169 处稳定错误。第 5、6、7、8 轮首次返回教师的数量依次为 Wiki 33、27、19、11，PG 51、46、39、20。两域各剩 13 处到第八轮仍从未选回。90 / 156 处曾改回的错误中，6 / 17 处在后续观察到的轮次又发生偏离。这反映了候选竞争随深度的实际演变。

无 GPU 或新训练。冻结 Huginn bb6621b65e90b6a4b9b29ef88dc83866d450470c、E024 合并检查点 0ca9d3a0022f5328c1a3b5460a5f5f730e5ec749e31cafeb8365c0702b30e4d8、WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3、PG-19 清单 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56。源文件摘要由脚本逐一核对。[预案](protocol.md)

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 30 /tmp/attention-reader-venv/bin/python scripts/stable_depth_decisions.py evidence/183/metrics.npz evidence/189/positions.npz evidence/190/positions.npz experiments/192-stable-depth-decisions/protocol.md evidence/192/positions.npz > evidence/192/summary.json
~~~
