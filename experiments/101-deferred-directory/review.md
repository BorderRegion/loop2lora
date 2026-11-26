# 推迟两份目录实际腾出 0.75 GiB，第三份提示随后仍遇到 128 MiB 工作分配失败

三份提示全部建好前不建立任何选块目录。两份紧凑提示在卡上的活跃分配从 E100 的 30.472 GiB 降到 29.722 GiB。普通双请求最后补齐两份目录，各 402,653,184 字节，暖测依旧是 96 个输出共 8.700 秒、11.034 词/秒。首次目录 0.550 秒，第二份 0.021 秒。[原始时延、分配及失败记录](../../evidence/101/serving.jsonl) · [复算](../../evidence/101/summary.json)

第三份紧凑提示已越过上次 7.53 GiB 的预留，在下一次需要 128 MiB 时驱动报告仅余 21.27 MiB，现场报错信息中的活跃张量为 44.63 GiB。整个工作阶段的分配器峰值达到 44.79 GiB，目录推迟仍不足以完成三请求。没有进行三并发性能与质量推断。卡时 62.31 秒，上限 130 秒。[上次基线](../100-resident-requests/review.md) · [预案](protocol.md)

固定的 Ouro 预填只需要两轮后的状态。公开前向接口仍保留初始整篇 embedding，并在列表中保存每轮的完整隐藏状态。此模型的一个整篇 BF16 隐状态为 127.75 MiB。值得单独验证删除无需返回的状态引用后是否真的跨过该阶段的峰值，同时保留已测的目录、缓存与批处理形状。失败记录目前仅给出了申请大小，未能指明算子。

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
timeout 130s /usr/bin/python -u scripts/resident_requests.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/099/requests.jsonl evidence/101/serving.jsonl --defer-directory
python3 scripts/resident_requests_report.py evidence/101/serving.jsonl
```
