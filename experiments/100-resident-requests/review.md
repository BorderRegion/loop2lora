# 双 32K 请求实测 11.03 词/秒，第三份紧凑缓存构建受瞬时显存限制

使用 E099 同样的 BF16 原生历史、刷新地址和 64 词容量。初始逐层分配在普通第二份缓存的构建中失败，活跃张量 34.72 GiB，已预留未用 10.37 GiB，请求的是 130 MiB。把 K/V 和 24 层改为按物理来源预留连续设备存储后，普通双 32K 成功。其缓存 36.024 GiB，进入解码前设备活跃分配 39.447 GiB，建设峰值 39.603 GiB。两个独立请求每次都做四个真实循环和自己的选块，在两次完整的 24 步给定真实词回放中形成 96 个输出，合计 8.701 秒，即 11.03 词/秒，批次平均 181.27 ms。容量比较起点是同一部分第三轮的整面存法。[初次原始失败](../../evidence/100/first-attempt.jsonl) · [按来源分配后的原始测量](../../evidence/100/slabs.jsonl)

紧凑存储一份、两份正常驻留。两份的实际持久缓存 27.049 GiB，加模型、目录等为 30.472 GiB 活跃分配，构建峰值 31.768 GiB。尝试第三份时，第二个物理来源需要分配 7.53 GiB，设备只剩 7.18 GiB，分配器有 37.24 GiB 活跃和 0.84 GiB 已留未用。原定顺序在此停止，未得到三请求吞吐或同形状跨布局比较。两次合计 91.52 秒，预算 155 秒。三个紧凑 KV 本身合计 40.57 GiB，持久空间算术没有覆盖构建峰值。[结果及未通过项目](../../evidence/100/summary.json) · [原方案](protocol.md)

每个已建请求还持有约 0.374 GiB 首轮 K 质心目录，用于未来的单词解码。建设第三份提示时，前两份目录的生命周期与预填没有依赖，推迟约 0.75 GiB 的分配，有机会跨过观测到的约 0.35 GiB 缺口；较晚的工作区和建好三份后的全部索引仍要实际支付。适合下一项单因素检查，沿用本次双请求计时与原门槛。

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/resident_requests.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/099/requests.jsonl --check
timeout 155s /usr/bin/python -u scripts/resident_requests.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/099/requests.jsonl evidence/100/first-attempt.jsonl --individual-allocations
timeout 125s /usr/bin/python -u scripts/resident_requests.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/099/requests.jsonl evidence/100/slabs.jsonl --prior-seconds 29.41240923013538
python3 scripts/resident_requests_report.py evidence/100/slabs.jsonl
```

第一次运行在采用连续来源布局前，命令未传入先前时间，硬限 155 秒；首个失败的原始记录保留。连续布局使用同一 MUSA 分配器，并在新来源预留前归还可释放的缓存，未进行主机卸载。
