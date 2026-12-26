# 描述子距离与异步提交

包含 `<plamatrix/tensor.h>`。提供这些接口的版本定义 `PLAMATRIX_TENSOR_DISTANCE_API` 为 1。
完整示例见 [tensor-distance.cpp](../examples/tensor-distance.cpp)。

## 距离与排序

查询矩阵形状为 `[M,D]`，目标矩阵为 `[N,D]`。两者须在同一 CPU 或 CUDA 设备上，
类型相同且 `D > 0`，行数可以为零。支持非连续视图，必要时先整理为连续存储。

| DistanceMetric | 输入元素 | 距离元素 | 含义 |
|---|---|---|---|
| SquaredL2 | Float32 或 Float64 | 与输入相同 | 对各分量之差平方求和 |
| L2 | Float32 或 Float64 | 与输入相同 | 上述和的平方根 |
| Hamming | UInt8、UInt16 或 Int64 | Int64 | 对各分量异或后统计全部置位数 |

`popcount(x)` 接受表中三种整数类型，返回同形状的 Int64 张量，逐元素统计固定位宽中的 1。
Int64 负数按 64 位补码处理。浮点距离直接做差，以减少近邻向量相减时的精度损失。
CPU 与 CUDA 的求和顺序可能不同，极接近的距离可能改变排序。

- `pairwise_distance(a,b,metric)` 分配完整的 `[M,N]` 距离矩阵。
- `nearest2(a,b,metric)` 返回距离和 Int64 目标行号两个 `[M,2]` 张量。只保留最小两项。
  距离相同取较小行号，NaN 排在有效数值之后。缺位行号为 -1，浮点距离用正无穷，整数距离用 Int64 最大值。
- `stream.pairwiseDistance(a,b,metric)` 和 `stream.nearest2(a,b,metric,reverse)` 返回任务。
  `wait()` 按上述顺序返回向量。若 `reverse=true`，第 3、4 项为目标到查询的距离和行号，形状为 `[N,2]`。
  双向搜索复用同一批距离，按行和列各保留两项，不分配完整距离矩阵。

CUDA 对连续化后首地址均按 4 字节对齐的 `UInt8[M,64]` 和 `UInt8[N,64]` 使用专用 Hamming 内核。
每批最多处理 4096×4096 对，单向候选缓冲最多 1 MiB，双向最多 2 MiB。每行的全部 512 位都参与计算。
其他布局及类型仍走通用路径，每批最多处理 1024×1024 对，双向候选缓冲最多约 4 MiB。
以上缓冲上限按单个任务计算，不包含输入、连续化副本、最终输出、并发任务和分配器缓存。

## 二维坐标近邻

单独包含 `<plamatrix/tensor/ops/nearest_xy.h>`。同步调用 `nearest_xy(queries, targets, k)`，返回形状均为
`[Q,k]` 的 Float32 平方距离和 Int64 目标行号。输入是同一 CPU 或 CUDA 设备上的 Float32
`[Q,2]` 和 `[T,2]`，可包含非连续视图，Q 可为零。要求 `1 <= k <= min(10,T)`，T 不超过 Int32 最大值。
类型、形状、k 或设备错误会抛出 `invalid_argument`，目标行数超限会抛出 `overflow_error`。

每个查询遍历全部目标，只保留最近的 k 个结果。两项平方分别以 Float32 舍入后相加，按距离升序返回，
NaN 排在所有数值之后，并列时保留行号小的点。将同一张坐标表传给两个参数时，查询行本身也参与排序。
用法见[图像与近邻示例](../examples/image-filters.cpp)。

## 流、传输和任务寿命

```cpp
namespace pm = plamatrix;
pm::TensorStream stream(pm::kCUDA);
auto upload = stream.transfer(hostQueries, pm::kCUDA);
auto queries = upload.wait()[0];
auto job = stream.nearest2(queries, deviceTargets, pm::DistanceMetric::SquaredL2, true);
auto pairs = job.wait();
auto ids = stream.transfer(pairs[1], pm::kCPU).wait()[0];
```

流要求指定可用的实际设备。CPU 在调用内完成计算。CUDA 使用非阻塞流，每个任务有自己的完成事件。
复制流句柄会共享队列，分别构造的流可独立调度。同一流上可以先提交多个独立任务，再按需等待。
跨流使用结果前先调用 `wait()`。非法设备、形状、类型或传输方向会抛出 `std::invalid_argument`。

`transfer` 仅支持 CPU 与当前 CUDA 设备之间的传输，不改变形状和类型。
上传在返回前将主机输入复制到页锁定缓冲，随后可修改或释放借用的主机内存。
下载在完成等待时将页锁定缓冲复制到最终 CPU 张量。分配、整理视图和主机复制可能阻塞。
距离任务和下载会持有设备输入句柄，调用方在完成前不得修改输入、其别名或释放外部借用的设备存储。
与此不同，[TensorBatch](tensor-batch.md) 在提交时为输入创建独立快照。

任务析构等待已提交工作。显式 `wait()` 可观察设备错误。取消会丢弃结果，已入队的内核仍须运行完毕。
详见 [TensorBatch 的任务契约](tensor-batch.md)。
