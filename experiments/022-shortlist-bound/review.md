# 四轮已经提名绝大多数教师首选词，尾部仍足以决定能否赶上六轮

原生四轮提出的前 32 个候选，在新 WikiText-2 test 的 1,536 个位置和 PG-19 的 2,048 个位置分别覆盖 98.63%、98.98% 的八轮教师首选词，承载的教师总概率却只有 74.91%、77.11%。在两个语料上，自由调整这 32 个候选、给它们精确的教师概率并维持尾部相对概率后，可达的最小教师 KL 分别为 0.13780、0.14236。原生六轮已经达到 0.11875、0.12963。依据预设门槛，关闭仅调整这 32 个分数以恢复六轮分布的路线。若目标是选对教师首选词，候选召回仍留下机会，判别器的实际正确率还没有测得。

| 语料 | 原生四轮 | 五轮 | 六轮 | 最佳 top 8 | 最佳 top 32 | 最佳 top 128 |
|---|---:|---:|---:|---:|---:|---:|
| WikiText-2 test（16 篇） | 0.38320 | 0.22285 | 0.11875 | 0.20542 | 0.13780 | 0.08172 |
| PG-19（8 本） | 0.41568 | 0.24345 | 0.12963 | 0.22446 | 0.14236 | 0.07895 |

原生四轮到八轮的 KL 中，候选总质量、候选内相对概率、尾部相对概率三项在 Wiki 分别为 0.02506、0.22035、0.13780；PG-19 为 0.02342、0.24989、0.14236。误差同时来自短名单内部和长尾内部。单个标量温度在旧校准文章拟合到逆温度 1.00372，两个独立测试面板的 KL 改善均小于 0.0001。128 个候选的理论空间大于 32 个，但它需要同样不可用的精确教师数值，不能据此扩大搜索或宣称可部署收益。

冻结 Huginn 与 WikiText 版本见 E020，测试分片及 PG-19 词元窗口文件哈希见原始首行，每篇/本的位置、长度、初始化种子与身份见原始 document 行。链式分解与显式构造的核对在程序内按逐位置执行，程序用时 21.76 秒，上限 150 秒。运行命令如下。

```sh
PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/shortlist_bound.py ../looped-rope-quant/assets scratch/e001 evidence/001/panel.jsonl ../looped-rope-quant/pg19.json evidence/022/shortlist.jsonl
python3 scripts/report.py evidence/022/shortlist.jsonl --reference native4 --corpus wiki_test
python3 scripts/report.py evidence/022/shortlist.jsonl --reference native4 --corpus pg19
```
