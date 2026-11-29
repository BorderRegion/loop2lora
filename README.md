# loop2lora · 循环语言模型的推理与服务

这个仓库研究 Huginn 和 Ouro 在单卡上执行多轮 Transformer 的代价。第一阶段问，浅轮已经提出候选词后，能否用更便宜的计算恢复深轮的选择？第二阶段问，当多个请求共用同一组权重时，把空余批宽用于投机或补算，能否让更多请求按时完成？

E001–E233 已归档，自动实验于 2026-11-28 暂停。单请求折叠尚未取得可推广的同质量实机加速。ElasticLoop 也尚未在 S4000 上验证预设的低高并发双向交叉，以及相对最强普通调度的整窗守约增益。[完整阶段记录](STATE.md)

**仓库入口**　[233 项实验索引](experiments/README.md) · [证据与复现](evidence/README.md) · [源码入口](scripts/README.md) · [相关工作与强对照](PRIOR.md)

## 主要结果

| 研究问题 | 观测与适用范围 | 复盘 |
|---|---|---|
| 浅轮知道该改哪个词吗？ | Huginn 第六轮改选并保持到第八轮的 82 个教师首选中，59 个在第五轮已排第二。每词最多改 32 个分支时，浅轮选位置、教师给赔率，在两个语料上可恢复理想 KL 改善的 84%–85%。在 PG-19 上，所测廉价观测即使配上同域最优方向表，也越不过预定的等质量读量门槛。 | [逐词干预 E203](experiments/203-residual-transport/review.md) · [方向上界 E206](experiments/206-branch-sensor/review.md) |
| 读更少的权重，能换来多快的解码？ | Huginn 按列补读细位，在两域相对完整强对照的等 KL 逻辑读量比分别为 1.23×、1.25×。在 S4000 真正打包执行后，每词约 1.02 秒，同深度普通四位实现约 0.40 秒。 | [读量与质量 E172](experiments/172-progressive-column-refresh/review.md) · [实机解码 E176](experiments/176-separated-column-state/review.md) |
| 48 GiB 能装下几个独立的 32K 请求？ | Ouro 的紧凑 KV 让三个请求同时驻留。暖吞吐从普通双请求的 11.02 升到 13.23 词/秒，稀疏方案在一本书上超出质量线。全覆盖四位对照达到 12.57 词/秒，三本书均通过预定质量线。 | [实机驻留 E102](experiments/102-final-prompt-state/review.md) · [近等容量对照 E109](experiments/109-chunked-third-build/review.md) |
| 混排草拟与验证能多守住几个请求？ | 在 19 条完整续写、到达间距拉伸 20 倍的回放中，固定调度决策时，理想混排使全程守约从 8 条增至 11 条。允许普通合批自行重排，它也能守住 11 条。另在两份设备排程中，599 个后来沿用的提前计算位置，派发时所属请求都已失约。 | [同权限重排 E222](experiments/222-full-arrival-reservations/review.md) · [设备时钟 E228](experiments/228-historical-kv-ownership/review.md) |
| Huginn 预填后实际持有多少 KV 存储？ | 让动态缓存接管原生注意力已经生成的紧凑 K/V，CPU 缩宽模型在完整 16/32 轮下少持有 60% 的底层存储，输出和回滚逐位一致。原先显存不足的三条 S4000 请求仍缺修复后的设备结果。 | [四种缓存的对照 E233](experiments/233-huginn-prefill-storage/review.md) |

## 从哪里开始

- **研究循环深度与模型能力**可从 ARC-Challenge 全部 1,172 题的深度曲线开始，再看改变答案的题目中，哪些改对、哪些改错。[任务基线 E016](experiments/016-arc-depth/review.md) · [逐题分析 E134](experiments/134-arc-corrections/review.md) · [第一阶段索引](experiments/README.md#single-request)
- **研究服务系统**可从 Gate 0 的数值等价、首词和词间时限定义开始，再对照 S4000 上的批宽曲线、尾延迟与到达日志。[Gate 0 协议](experiments/207-elastic-core-slots/protocol.md) · [设备实测 E207](experiments/207-elastic-core-slots/review.md) · [第二阶段索引](experiments/README.md#multi-request)
- **复核数字**可先用 CPU 重放 E232，或检查 E206 已归档的数学证书。原始 Huginn 采集、拟合和单卡计时命令也保存在复现指南中。[复现指南](evidence/README.md)
