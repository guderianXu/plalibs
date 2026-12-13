# PlaMatrix 大图性能改进建议

本轮边界：只修改 PlaMatch，没有修改相邻 PlaMatrix 源码或子模块指针。
现有公开 Tensor API 已能完成 HCT/SIFT。以下是性能实现建议，不是新的正确性门槛，
也不要求完整复刻 LibTorch、增加 autograd 或把 HCT/SIFT 算法放进矩阵库。

默认 40000 特征当前约 25 s 主要花在整个匹配阶段（包含局部过滤），但最终内部追踪失败，不能仅凭该数值判断 Hamming 与后处理各占多少。建议先补选择/缓存的可观测性并排查追踪异常，再评估 topk、融合距离 top-2 和批处理；长行 scatter 改进不能代替整链测量。4000 对照的四个回退案例也需保留为验收项，详见 [实测报告](SCALE_OPTIMIZATION.md)。

## 1. 改善长行有序 scatter 的并行度

当前实现证据来自相邻库：

- `src/ops/indexing/cuda_histogram.cuh`：一个 warp 处理一个直方图行，4 个 warp 组成一个 block，
  网格大小为 `ceil(rows/4)`。重复 bin 按原源项顺序累加。
- `src/ops/indexing/cuda_sorted_scatter.cuh`：512..1024 项、16..256 bin 的稠密行，使用稳定的
  block radix sort，之后每个 bin 按原顺序折叠；一个 block 处理一行。
- 这意味着 8×80000 项、128 bin 的长行仍只有两个 block。它不只是一次加法算得慢，
  还缺少足够的 block 去占用 GPU。当前短行优化已经存在，不应再次作为缺失功能提出。

本轮独立探针在 RTX 5080 上的例子：

| 形状 | 整行 scatter | 连续 1024 项多次 scatter | 按 bin 展开后 ordered_sum |
|---|---:|---:|---:|
| 8×32768，128 bin | 0.720 ms | 2.630 ms | 33.181 ms |
| 8×80000，128 bin | 1.680 ms | 4.680 ms | 81.510 ms |

这是包含公开 API 检查、分配和完成边界的调用墙钟时间；不是纯内核时间。
原始数据为 `build/tmp/scale-optimization/frozen-histogram.csv`，使用本轮固定的 PlaMatrix 源码副本。
探针包含随机重复 bin、20% 零项、有符号非精确 Float32 值，全部方法逐位通过独立标量左折叠真值。
后两种组合写法没有进入生产，不能用“分块更容易实现”替代实测。

建议首先在现有 `scatter_add_` 内部评估两个实现，不需要新的算法 API：

1. **长行稳定排序后按 bin 左折叠。** 将 bin key 和原顺序对应的源值稳定排序，
   每个 bin 由独立线程按源顺序累加。可对一行连续取 1024 项，在同一 CTA 内循环，
   保留共享直方图初值；不要为每个 1024 项从主机重新提交 API。
2. **极少行时扩展 bin 并行度。** 按行及 bin 范围分配 block，让 8 行也有足够 CTA；
   同一 bin 只由一个确定的所有者按原顺序折叠。需要实测额外扫描/排序的成本，
   不承诺该方案在所有 rows/length/bin 组合下都更快。

禁止把每个分块先普通 sum 再合并，这会改变 Float32 舍入；普通原子浮点投票同样不能保留源顺序。
已有短行分派和一般 stride 回退应保留，阈值必须由端到端调用与内核数据共同决定。

建议验收矩阵：

- rows=1/8/64/128，bins=36/128/256，length=625/961/1024/1025/1681/6889/8192/32768/80000。
- 均匀、集中单 bin、相邻长重复、零值、有符号抵消、非零初值，以及非连续输入和输出。
- 同时保持非法索引失败时原目标完全不变、别名/生命周期和取消语义，不能以忽略检查换取速度。
- Float32 逐项舍入参考逐位一致；对支持的 Float64/整数分别验证，避免扩大浮点承诺。
- 比较 API 墙钟、GPU 时间、CTA 数及临时/池内存；然后运行 PlaMatch 固定几何、重复性、实图校验码。

PlaMatch 已先减少无效负载：HCT 方向利用 `abs(scale_offset)<=1` 的已验收界缩小采样网格，
从 41×41 改成各层安全上界，仍保留有效票的行优先顺序；前两层也可进入现有短行排序分派。
CUDA 特征批次预算增大以提供更多独立行。它们不是对矩阵库有序契约的替代。

## 2. 按实际链路扩展批处理，而不是继续补独立 API

现有 `TensorBatch` 的实际范围是：Float32/Float64、Add/Mul、同形状或整 Tensor 标量、
最多 64 个二元命令、默认 64 MiB 拥有内存预算。submit 同步快照输入，CUDA 私有 stream 执行，
wait 才交付输出；取消等待设备工作排空，job 析构等待且不抛异常。
这些语义已有实现，扩展时应保留，不能把已有 Add/Mul 批次当成整链异步能力。

首个小而具体的目标是 Gaussian tile：

```text
input windows [rows, cols, 2R+1] (read-only view)
  index_select(left), index_select(right)
  add -> broadcast mul(weights [R])
  ordered_sum(dim=2, initial=center_product [rows, cols])
  return tile [rows, cols]
```

在现有 batch 体系中补齐 Int64 索引输入、只读视图/广播、index_select 和带 Tensor 初值的
ordered_sum，就能先把这组操作按一个完成边界交付；pad/下一轴可暂时在批次边界外。
预算应按实际活跃临时量复用 arena，不能把所有中间结果永久累积后立即撞上 64 MiB。
一开始无需在 batch 内增加动态 nonzero、整个排序网络或通用 in-place 图。

随后再针对方向/描述子阶段扩展：

| 链路需要 | 批处理缺少的类别 |
|---|---|
| 坐标、梯度、权重 | sub/div/neg、abs/floor、sqrt/exp、sin/cos/atan2、索引与广播 |
| 有效票和地址 | Bool 比较/逻辑、where、Int64 转换/位操作和只读 reshape/view |
| 方向/描述子投票 | 保留初值和源顺序的 scatter_add、普通 sum/max、截断与归一化 |
| MLDB | ordered_sum、比较、UInt8/Int64 转换及整数打包 |

有动态输出长度的 nonzero、迭代停止条件以及主机输出，仍可作为显式完成边界；
无需一开始承诺整条流水线完全异步。错误应在可定位的 wait/checkStatus 中报告，
不得隐藏非法索引或在返回结果后才发现数据无效。

输入快照和跨 stream 依赖也需要计入端到端成本。若新增可选只读绑定，必须明确拥有权、
提交后至完成前禁止修改的约束与验证方式，不能直接取消当前快照保护。
可优先保留快照，先用真实 Gaussian tile 验证收益，再决定是否增加绑定模式。

## 3. 后续匹配优化的边界

4000 特征的 SIFT 穷举仍产生大量 128×512×128 的差分、平方、归约及 top-2 调用；
HCT 现已改为 128×512×32 Int64 打包 XOR、UInt8 查表、Int64 归约及 top-2；未要求 UInt16 新 API。现有工作空间有界，但总成本随像对特征数乘积增长。

若追踪确认匹配成为主导，可以在 PlaMatrix 内评估融合 pairwise top-2：

- HCT 保持精确整数 Hamming；SIFT 保持当前直接差分距离约定。
- 不能直接用 `norm(a)+norm(b)-2*dot(a,b)` 替换，因为相同/近似描述子存在消减误差和排名风险。
- 两个最小值的相等距离须按原行号决定，并验证跨 target block 的 top-2 合并、ratio 和 mutual。
- 返回两项索引/距离，不建立全 N×M 常驻矩阵；预算、错误和取消均需明确。

这是后续可选的融合性能入口，不是当前缺少可用 API。完整规模、传输/显存与对照方法见
[大图基准](SCALE_BENCHMARK.md)。本轮未在 PlaMatch 引入任何直接 CUDA/OpenCL/Vulkan 实现。

还有一个具体的选择问题：固定版本 `src/ops/selection/cuda/selection.cu` 的 `selectGeneral`
对每条 lane、每个 rank 重新顺序扫描整个 axis；一维 `topk(N/2)` 因此为 O(N²) 且只有一条 lane。
PlaMatch 先修正自身用法：HCT 局部过滤只需要第五邻距的上中位数，大样本 CUDA 路径改用非负
Float32 位序二分和设备计数归约，最多 31 步，仅回读标量计数，保留精确阈值。
这无需新增 API，但不是适用于任意带符号/NaN 输入的通用 median。

库内建议先优化现有 `topk` 的大 k 选择，再考虑公开 `kthvalue(k, dim, keepdim)`。
需明确 k 从 1 开始、NaN/无穷排序、相等值索引规则、空输入错误以及非连续视图语义。
不能为取一个秩值分配前 k 项并逐 rank 扫描。验收包含 N=511/512/513/4097/40000、k=1、2、10、N/2、N，
重复值、次正规数、正负零和无穷，并比较单行/多行吞吐。

## 4. 增加缓存可观测性，避免大小类别相互挤占

本轮固定版本的 `src/tensor/cuda_cache.cpp` 使用精确字节数匹配，缓存上限 64 MiB/256 个块、
单块范围 4096 字节至 16 MiB，容量不足时 `evictLargest()` 驱逐最大块。
`src/tensor/cuda_pool.cpp` 的缓存未命中进入 `cudaMallocFromPoolAsync` 后执行同步。
小于 4096 字节的中间结果也不会进入该 ready cache。PlaMatch 的网格、特征尾批和不同直方图大小产生大量尺寸。

在有效的 1024 HCT 双提取加匹配探针中，记录到 46341 次 `cudaMallocFromPoolAsync` 和
140431 次 `cudaStreamSynchronize`。这证明此链路存在大量分配/同步；尚不能单凭总次数断言每次波动由最大块驱逐引起。
建议在库内补充按尺寸区间统计的 hit/miss/eviction、缓存字节数、等待事件次数及分配同步次数。
通过可选诊断接口或 benchmark 输出即可，不必进入算法 API。

随后评估：

1. 按使用近期性和尺寸类别保留热点，而不是优先驱逐每次匹配都要用的大块。
2. 可复用容量大于等于请求的块或分档 arena，记录请求大小与实际容量；保证对齐、别名和 stream 生命周期正确。
3. 将同步限制在真正需要主机可见结果/验证状态的边界。不能直接删除同步而破坏异步错误、输入生命周期或取消语义。
4. 用交替不同分辨率的提取/匹配基准检验缓存稳定性；同时报告峰值保留显存，不能只通过无限增大缓存换取时间。

默认 HCT 特征上限是 40000；完整配对具有约 16 亿距离对，4000 上限只有约 1600 万。
即使分配优化有效，仍应优先评估第 3 节的精确 Hamming top-2 融合，减少展开、查表和中间矩阵。
