# CUDA 性能诊断与优化

后续已接入 PlaMatrix 的压缩工作区和顺序归约优化，移除 128 元素 topk 特例；
当前行为与复测命令见 [顺序归约接入](ORDERED_REDUCTION.md)。以下追踪保留历史环境与结论。

本页保留首轮诊断。第二轮仅修改 PlaMatch，固定同一份 PlaMatrix 源码副本后比较，见 [CUDA 调用开销优化](CUDA_CALL_REDUCTION.md)。相邻库后续已有分配池、元数据缓存和融合索引检查，以下历史计数不能直接当作当前热点。

日期：2026-10-29。当前 GPU 性能工作以 CUDA 为主。PlaMatch 仍只使用 PlaMatrix 公开 Tensor API，没有 GPU SDK 调用、设备内核或外部图像解码库；本轮没有修改 PlaMatrix 源码或子模块指针。

## 环境与测量边界

- Windows x64，MSVC 19.44.35227，CMake 3.31.6，CUDA Toolkit 13.1.115。
- NVIDIA GeForce RTX 5080，驱动 591.86；CPU AMD Ryzen 9 9950X3D。
- `windows-plamatrix-cuda-release` 仅启用 PlaMatrix CUDA，关闭 OpenCL/Vulkan，按本机架构编译。
- 相邻 PlaMatrix 为 `e8192ed-dirty`。该源码树在诊断期间另有更新，包括并行归约、归约工作区和线性逐元素路径。下述旧追踪对应更新前的实现，不能把跨依赖版本的差异归因于 PlaMatch。

`plamatch_benchmark --size 160 --repeat 3 --execution gpu` 输出冷启动 run=0 和后续热运行。提取时间不含解码与合成影像生成；匹配包含索引对象创建。比较时丢弃 run=0，每轮取两幅图提取耗时的均值，再统计热运行中位数。不同后端、不同 PlaMatrix 源码或不同特征数量不能直接作为同一次优化的加速比。

基础算子表的 `wall_ms_per_call` 是公开 API 墙钟时间，包含分配、检查、提交、同步，并摊入末次显式回读。它不是纯设备内核耗时。Nsight 的 API 与 GPU 时间可能重叠，不能相加作为总耗时。

## 已落地的 PlaMatch 改动

1. 候选索引压缩从 `arange(...).masked_select(mask)` 改为 `mask.nonzero()`，直接生成稳定的扁平 Int64 索引，避免先创建整段索引值；入口要求 Bool 掩膜。
2. 空候选直接跳过方向分组；描述子不再扫描 SIFT 高斯金字塔中没有精化特征的保护层。
3. CUDA Float32 小图高斯滤波可批量构造对称采样对，再沿核轴归约。范围限制为不超过 16384 像素、半径 5–32；大图、窄核、CPU 和其他 GPU 后端保留流式实现。早期测量中 160/256 边长的展开反而更慢，因此没有全面展开。
4. **HCT 显式使用流式高斯与 MLDB 单元累加。** 并行 `sum` 不承诺顺序，早期候选版本依赖顺序的假设在 PlaMatrix 更新后不成立。SIFT 批量滤波与流式参考按绝对误差 `<2e-6` 验证；HCT 的临界极值和二进制描述子继续采用原顺序。MLDB 单元仍在设备上批量处理各特征/通道/格子，只沿每格 16 或 49 个样本依次加法；这是数值兼容成本，后续可评估有明确顺序语义的融合实现。

每个展开中间缓冲的上限为 `16384*33` 个 Float32 元素；整条流水线的峰值显存尚未测量，不能将单缓冲上限当作总显存。

## 重复性与独立真值

新增 `plamatch_tensor_diagnostics`，与基准共享固定种子合成影像，提供：

- `stability`：先固定拥有主机数据的特征集，仅重复匹配；再重复提取和整链匹配。比较关键点字段、描述子、匹配身份、距离、顺序和阶段计数。首次差异保存期望/实际特征或匹配；初始结果意外为空也保存参考输入。
- `primitives`：独立检查算术、类型转换、索引、归约、top-2、压缩、精确二进制分数投票及非零偏移单元素视图；测量 32–262144 规模的调用成本。
- `gaussian`：40/80/128/160/256 边长和多个 sigma，对照流式/自动路径的数值与耗时。

同设备重复性不能替代 CPU 数学真值或真实影像质量验收，故同时保留 Tensor 阶段与流水线测试。该工具也不把未复现的 Vulkan 异常判为已修复。

```powershell
cmake --preset windows-plamatrix-cuda-release
cmake --build --preset windows-plamatrix-cuda-release --parallel 4
ctest --preset windows-plamatrix-cuda-release
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode stability --iterations 20 --size 96 --require-cuda --output-dir build/tmp/cuda-performance/repeat96
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode stability --iterations 10 --size 160 --require-cuda --output-dir build/tmp/cuda-performance/repeat160
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode primitives --iterations 30 --require-cuda
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode gaussian --iterations 15 --require-cuda
```

`--require-cuda` 检查实际设备类型，不能用 Auto 落到 CPU 冒充 CUDA。CUDA preset 还注册了 3 轮、96×96 的 `PlaMatchCudaRepeatability` CTest。

## 旧实现的 Nsight 证据

以下是本轮较早实现的实测热点，用于说明定位依据；PlaMatrix 后续更新后需要重新追踪，不能当作当前内核占比。

使用 Nsight Systems 2025.5.2 的 `profile --trace=cuda --sample=none --cpuctxsw=none`，目标为 CUDA benchmark 的 `--size 160 --repeat 1 --execution gpu`。**一次追踪包含冷/热两轮，共 8 次影像提取和 4 次像对匹配**，不是单张图。追踪期间有其他 CPU 编译活动，所以不使用其墙钟时间作为无干扰性能数字。

| 项目 | 次数或 GPU 时间 |
|---|---:|
| `cudaStreamSynchronize` | 102304 次 |
| `cudaMalloc` / `cudaFree` | 各 99476 次 |
| `cudaLaunchKernel` | 46632 次 |
| `cudaMallocAsync` | 574 次，API 总时间约 162.61 ms |
| generic Int64 内核 | GPU 1614.14 ms，占被追踪内核时间 92.6% |
| 其中单 block Int64 内核 | 8618 次，GPU 1601.53 ms |
| CUB DeviceSelectSweep | 574 次，GPU 总时间约 0.86 ms |
| compactRowsKernel | 574 次，GPU 总时间约 0.60 ms |

当时 `src/ops/indexing/indexing.cpp` 的索引检查分别调用 `min().item()` 与 `max().item()`；通用归约按输出元素串行扫描归约轴。长 Int64 索引边界检查与单 block 低并行热点相符，但没有逐调用标记，不能断言所有 Int64 时间都来自边界检查。应用层大量小算子进一步放大了依赖的分配与同步成本。

## PlaMatrix 的优化优先级

### 更新后实现的复测

最终版本重新追踪同样的 `--size 160 --repeat 1` 工作量，文件为 `current-pipeline-trace.*`、`current-pipeline-stats_*`：

| 项目 | 当前追踪 |
|---|---:|
| `cudaStreamSynchronize` | 84084 次，API 总时间约 1588.87 ms |
| `cudaMalloc` / `cudaFree` | 各 80785 次 |
| `cudaLaunchKernel` | 53844 次 |
| `cudaMallocAsync` | 558 次，API 总时间约 99.24 ms |
| generic Float32 内核 | GPU 约 76.60 ms，占被追踪内核时间 58.7% |
| generic Int64 内核 | GPU 约 7.70 ms，占 5.9% |

当前不再把“长 Int64 串行归约”当作首要待修问题。两份追踪之间 PlaMatrix 与 PlaMatch 均有变化，HCT 顺序求和也增加了加法提交，所以上表不能用于分离两个库各自的提速贡献。API 等待/分配仍显著，接下来优先做压缩工作区、通用元数据/分配复用，以及有明确顺序语义的 HCT 单元累加融合；索引错误标志合并继续用微基准评估。不要只按 GPU 内核时间占比忽略主机提交成本。

当前未开启 Nsight 的两次独立运行，每次丢弃冷启动，合计每项 6 个热运行样本：

| 图像 | 算法 | 单图提取中位数 | 提取样本范围 | 像对匹配中位数 |
|---|---|---:|---:|---:|
| 96×96 | HCT | 207.54 ms | 179.96–224.37 ms | 39.54 ms |
| 96×96 | SIFT | 277.66 ms | 257.25–328.16 ms | 3.92 ms |
| 160×160 | HCT | 301.83 ms | 281.69–329.09 ms | 45.25 ms |
| 160×160 | SIFT | 520.37 ms | 435.80–574.40 ms | 7.22 ms |

这些仍明显慢于此前标量 CPU 小图结果，且样本有较大波动；本轮没有把它们声明为显著、可隔离的 PlaMatch 加速比。160×160 的 HCT 匹配为 50/50 正确，SIFT 为 78/79 正确。原始 CSV 与统计在 `current-benchmark-*`、`current-summary.json`。后续严格性能门禁应固定整个依赖源码快照、控制后台负载并增加样本。

### 具体实现建议

**现有 API 足够表达 HCT/SIFT；这里是实现优化要求，不要求新增算法 API。** 相邻库的并行归约与线性逐元素路径已在本轮后段出现，需要按新结果重新排序，避免重复开发。以下保留各项的边界，执行优先级以上面的当前追踪为准。

1. **索引检查**：并行归约能改善长轴瓶颈，随后比较“并行 min/max + 两次标量回读”与“融合边界检查 + 单个错误标志”。保留清晰越界异常，先验证后访问，不能简单删除检查。覆盖负值、超界、空输入、strided/非零 offset 和完整 Int64 范围。
2. **压缩工作区复用**：旧 `src/ops/candidates/cuda.cu` 每次构造 `IndexingWorkspace`。优先按 context/stream 租用可复用缓冲；仅输出索引时避免无用 values 缓冲。维护流所有权、状态检查和临时对象寿命。上述 CUB 内核时间远小于分配 API 时间，先换选择算法的收益可能有限。
3. **通用元数据与分配**：小 rank 布局可通过参数传入，或复用元数据上传缓冲与分配池，减少每个操作的短小 H2D 和 malloc/free。线性逐元素快路径是这一方向的已有改进；仍要验证广播、偏移及混合 dtype。
4. **提交/等待与批处理**：在生命周期、异常传播和 stream 依赖明确后再减少同步。直接删掉 `synchronize()` 会让临时张量与错误状态出现隐患。
5. **行直方图 scatter**：评估按连续行做分段投票、共享存储或分阶段归约。应先用更新后的追踪确认它的实际占比，并保持 HCT/SIFT 的数值验收。

若未来提供可选的“顺序归约”语义，需要明确浮点累加顺序及适用设备；通用 `sum` 的并行优化不应被迫维持某个旧内核的串行实现。当前 HCT 已通过流式组合避免依赖这项隐含假设。

## 产物与限制

结果、基线二进制、CSV、Nsight `.nsys-rep` / SQLite、分析脚本及依赖变化时的失败快照保留于 `build/tmp/cuda-performance/`，用于复现及比较。旧追踪为 `pipeline-trace.*` 与 `pipeline-stats_*`；早期配对基准为 `paired-*`，不能当作最终依赖版本的加速比。

最终实际测试结果同步记录于 [验证记录第 12 节](VALIDATION.md#12-cuda-性能诊断与优化)。未执行 Linux/GCC、macOS、CUDA ASan、真实行星影像或峰值显存验收。没有执行 commit、push、tag 或 Release。
