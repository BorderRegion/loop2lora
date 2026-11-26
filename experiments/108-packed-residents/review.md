# 两份全覆盖四位请求成功，第三份稠密构建在第三轮后段耗尽工作空间

S4000 BF16、冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` 和 E106 三段不同的 32,704 词提示。512 词固定三轮流式末状态与公开前向逐元素相同。前两本成功建立三轮全位置四位缓存，各花 12.51、11.41 秒，两份持久 KV 为 27.229 GiB，设备活跃分配为 29.911 GiB。此时还没有创建目录。第三本在零基坐标 (2,17) 处申请 352 MiB 失败，驱动仅余 68.43 MiB。错误文字报告 PyTorch 已分配 44.21 GiB、另有 1.07 GiB 保留但未分配。异常被捕获并退出，48.63 秒即停。[预案](protocol.md) · [原始逐步分配和驱动报错](../../evidence/108/serving.jsonl) · [复算](../../evidence/108/summary.json)

这次没有取得三请求吞吐，按预案也不再重复普通双请求。E106 根据最终持久载荷算出的容量仍须逐阶段验证。第三轮全部位置经过原生宽 5,632 的 FFN，一个整篇 BF16 中间张量有 351.31 MiB，与失败量接近；日志定位到层，未直接定位到具体线性算子。逐位置 FFN 可以分块，并继续让注意力计算完整 32K 因果图。此项成为下一次修改的单一变量。[单请求质量和缓存](../106-packed-third/review.md) · [融合后的单请求读出](../107-fused-packed-read/review.md)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
timeout 158s /usr/bin/python -u scripts/packed_residents.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/106/packed.jsonl evidence/083/requests.jsonl evidence/107/summary.json evidence/108/serving.jsonl
python3 scripts/packed_residents_report.py evidence/108/serving.jsonl evidence/102/summary.json
```
