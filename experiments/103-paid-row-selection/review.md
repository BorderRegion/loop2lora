# 真实刷新同样 8,192 行，按提示中观测到的读取量选行优于按状态变化选行

冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16，PG-19 三段各 32,704 词。每个方法从词 ID 开始，真实运行两轮及第三轮选中的行。全部使用紧凑的跨轮共享历史、相同的四轮宽解码器、相同的首尾 64 行。每臂接 64 个真实词，主要 KL 取后 63 个位置，对照本次全四轮提示及同解码器。下表每格是教师 KL 和完整请求秒数，正式时间每臂每书一次。[预案](protocol.md) · [模型](../../evidence/028/model.json) · [图书版本](../../evidence/076/books.json) · [逐词、位图、物理跨度与分项时间](../../evidence/103/selection.jsonl)

| 书号 | 读取量按块选 | 变化幅度逐词选 | 变化幅度按块选 | 读取量相对较强变化基线的 KL 降幅 |
|---|---:|---:|---:|---:|
| 6941 | 0.03490 / 17.249 | 0.06050 / 16.488 | 0.06535 / 16.689 | 42.3% |
| 28988 | 0.00907 / 16.657 | 0.01412 / 16.488 | 0.01427 / 16.498 | 35.8% |
| 55339 | 0.01485 / 16.543 | 0.02110 / 16.495 | 0.02165 / 16.414 | 29.6% |

读取量三书真实词 NLL 增量为 −0.0414、−0.0025、+0.0055。三书相对较强的逐词变化对照，整请求各慢 4.62%、1.03%、0.29%。读取量符合预设的相对增量，过绝对质量线的书为两本，逐词和成块变化各有一本。读取量对本次四轮速度为 1.311×、1.303×、1.312×，对 E083 普通三轮为 1.071×、1.110×、1.118×。首书本次未过三轮 1.1×，这是本轮第一个进入的部分刷新臂；E099 的充分预热同路径为 16.606 秒。未为小幅速度差再开计时搜索。[逐项复算](../../evidence/103/summary.json) · [同布局复测](../099-refresh-storage/review.md)

地址差异很大。读取量与逐词变化仅共享 2,067、1,948、2,050 个位置。读取量所选位置偏后，实际有效因果词对是完整第三轮的 42.2%、41.3%、40.2%，逐词变化为 24.7%、24.0%、24.9%。逐词各有 5,617–5,796 个连续区段，使用 E081 价格选择 8 个 4,096 词条带，实际调用的逻辑词对包含补齐后为完整三角的 33.4%–34.2%。读取量的对应比例为 40.8%–42.7%。同样的活动行数允许不同的历史工作量，必须单独检查近期位置偏好能解释多少质量差。三种选择的持久缓存都是每请求 13.524 GiB。

FlashLoop 附录 D.1 已提出归一化隐藏变化排序和沿深度嵌套的行集，表 5 对 Ouro 第三轮使用 25%；它还结合第四轮部分刷新、稀疏解码和量化。本实验比较统一执行器中的预填行排序组件。SpecPrefill 已研究按预计重要性挑选提示词。这里成立的是三段已复测文本上的机制对照，尚无独立的论文新意结论。6941 原有失败保留，下一步直接分离已选行数值和未选行深历史的作用。共 230.84 秒，硬限 275 秒。[FlashLoop 附录 D、E](https://arxiv.org/html/2609.29812v2#A4) · [SpecPrefill](https://proceedings.mlr.press/v267/liu25g.html)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/paid_selectors.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/083/requests.jsonl evidence/081/plans.json --check
timeout 275s /usr/bin/python -u scripts/paid_selectors.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/083/requests.jsonl evidence/081/plans.json evidence/103/selection.jsonl
python3 scripts/paid_selector_report.py evidence/103/selection.jsonl evidence/083/requests.jsonl
```
