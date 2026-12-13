# PlaMatrix 优化后的复核

日期：2026-10-29。当前 HCT/SIFT 用例能够使用新增能力，正确性与 CUDA 性能均有实际改善，没有必须再补的算法 API。

本轮没有修改 PlaMatrix 或算法实现。开始复核时，PlaMatch 已接入 ordered_sum、顺序分块高斯和 MLDB 单元归约，并移除了旧短掩膜 topk 规避；这些现有改动均予保留。这里评估的是这次库和已有接入改动的组合，不能把整链加速全部归因于单个 PlaMatrix 内核。

## 实际使用的依赖

已重新执行两个标准 preset，CUDA/CPU 构建缓存均切回相邻 `../plamatrix`，不再使用上一轮 `cuda-call-reduction/plamatrix-source` 副本。原始源码及子模块指针没有被本轮改动。

环境为 Windows x64 / MSVC 19.44 / CUDA 13.1 / RTX 5080，驱动 591.86。PlaMatrix HEAD 仍为 `e8192ed`，包含大量未提交实现。性能、重复性与快照对应 645 文件的测量版，哈希见 measured-source-manifest.json。收尾又检测到新增 2D pooling 实现，另做增量构建和完整回归；正式构建缓存目前对应 647 文件的收尾版，哈希见 source-manifest.json，复核未改变。文件均位于 `build/tmp/plamatrix-recheck/`。

首次构建期间，压缩/坐标源码还在更新，初始哈希检查检测到变化，旧生成工程出现 compactCountCuda / coordinatesCuda 的 LNK2019。随后重新记录源码、执行 configure/build，纳入新增 cuda_coordinates.cu，最终全量测试通过。这不是尚未解决的算法失败；初始记录与错误日志也保留用于解释构建过程。

收尾增加的 2D pooling 快路径不在当前 SIFT/HCT 的 3D 候选调用路径中。追加全量回归确认当前算法链路没有失败，但不等同于单独验收该新增接口。下述性能数据始终对应保存的测量版程序，没有把两个源码状态混为同一测量。

```powershell
cmake --preset windows-plamatrix-cuda-release
cmake --build --preset windows-plamatrix-cuda-release --parallel 8
ctest --preset windows-plamatrix-cuda-release -V
cmake --preset windows-plamatrix-release
cmake --build --preset windows-plamatrix-release --parallel 8
ctest --preset windows-plamatrix-release -V
```

## 能力复核

| 能力 | 结论与使用边界 |
|---|---|
| ordered_sum | 提供 Float32/Float64 单轴左折叠；初值可为标量或同设备/同 dtype 的逐输出 Tensor。支持 HCT 中心项先行、按半径累加与 MLDB 按样本顺序累加 |
| CUDA 压缩 | 索引专用的稳定选择、context 工作区复用与主机计数快路径已存在，旧 topk 规避已不合适 |
| 元数据/标量/索引 | 已有小 rank 参数内联、标量快速运算/比较、连续 gather 和映射状态等路径，减少临时张量和短传输 |
| scatter/直方图 | 有源顺序保证及若干专用路径，固定描述子和独立投票真值通过；仍是后续 GPU 热点 |
| TensorBatch | 有输入快照、任务完成、取消及寿命契约，但目前仅 CPU/CUDA 同 dtype Float32/Float64 的 Add/Mul，支持相同形状或整张量标量。不能视为整条 SIFT/HCT 已实现异步批处理 |

普通 sum/matmul 仍不应被用来隐含要求顺序累加。ordered_sum 不保证所有设备对 NaN payload 或次正规数逐位一致；当前算法验收使用对应数值契约，未放宽既有 HCT 阈值。

HCT 高斯现在先计算左右采样和、再乘权重，中心项单独作为 initial，保持横轴后纵轴及半径递增顺序。每个展开缓冲按不超过 1048576 个样本分块；这是单缓冲限制，不是峰值显存测量。CPU 标量 Float32 参考还覆盖有符号输入和横/纵分块边界。

## 本轮重测的整链性能

保留重建前的静态链接旧程序，与当前程序按旧、新、新、旧的 ABBA 顺序运行。每次丢弃 run=0，各版本每项共 10 个热样本；提取取同轮两幅图均值后统计中位数。测量时未运行本任务的其他构建、测试或 profiler。

**旧程序也在本轮重新测量，不能直接拿上一轮文档中的绝对耗时计算倍数。** 本次比较包含库和已有接入的共同变化，不是固定算法组合下对每个后端改动的单独归因。

| 尺寸 | 算法 | 单图提取：旧→新 | 像对匹配：旧→新 |
|---|---|---:|---:|
| 96×96 | HCT | 112.10→43.51 ms（2.58×） | 11.77→4.47 ms（2.63×） |
| 96×96 | SIFT | 133.89→62.16 ms（2.15×） | 1.40→1.00 ms（1.40×） |
| 160×160 | HCT | 154.64→60.61 ms（2.55×） | 14.53→5.10 ms（2.85×） |
| 160×160 | SIFT | 232.30→100.31 ms（2.32×） | 2.00→1.15 ms（1.75×） |

160×160 提取样本范围：HCT 旧 151.63–167.50、新 56.98–63.63 ms；SIFT 旧 225.14–239.42、新 96.60–105.56 ms。所有样本的特征数、directional/before-local 计数、匹配数和正确数一致：160×160 HCT 为 50/50 正确、SIFT 为 78/79；96×96 分别为 8/8、22/22。该基准本身检查这些计数；额外快照对照见下文，均不代替真实行星影像的质量验收。

小图 GPU 提取仍高于此前标量 CPU 的耗时。本轮没有重测标量 CPU 性能或宣称 GPU 已超过 CPU。

## 基础调用与追踪

同一公开 API 组合的微基准也有改善。例如非零 offset 的 128 项交替掩膜，nonzero 墙钟均值由 1.24451 降到 0.04070 ms；当前实验 topk 为 0.63182 ms，生产 nonzero 为 0.04149 ms，因此移除旧规避有明确依据。16384 项 index_select 约 0.08958→0.02097 ms。

这些是包含检查、分配、提交、同步及摊入末次回读的 API 墙钟时间，不是纯内核时间。25 个尺寸/sigma 组合中，当前 ordered 高斯与保留的逐项公开运算参考完全相同；自动平行路径满足 <2e-6 的误差限。80×80、sigma=1.52 的当前同库调用中，逐项参考约 0.61858 ms、ordered 为 0.39128 ms。

Nsight 两个程序均执行 `--size 160 --repeat 1 --execution gpu`，每份追踪包含 **8 次影像提取、4 次像对匹配**，不是一张图：

| 调用计数 | 旧构建 | 当前构建 |
|---|---:|---:|
| cudaStreamSynchronize | 116591 | 73018 |
| cudaLaunchKernel | 45220 | 37284 |
| cudaMemcpyAsync | 34716 | 4516 |
| cudaMallocFromPoolAsync | 55532 | 32628 |
| cudaMallocAsync | 298 | 1 |

这里是调用次数，不等同于字节传输量；CPU API 与 GPU 时间不能相加当作端到端时间。与上一轮相比，本次同步调用数也确有下降。

当前最重的单类 GPU 内核为 histogram<float,false,true,true>，66 次、GPU 总时间约 36.16 ms，占这份追踪 GPU 内核时间的 39.1%。全部 histogram 家族旧/新约 37.48/36.41 ms，绝对时间变化很小；占比突出主要因其他开销下降。没有逐阶段调用标记，不能把这 39.1% 全归到某一类方向或描述子。

后续优先验证实际长行投票场景的 scatter/直方图，再评估批处理扩展或阶段融合。同步和池分配仍有大量逐次调用，TensorBatch 当前的 Add/Mul 子集不能自动消除它们。无需为了当前算法再补完整 LibTorch 功能，也没有依据直接删除同步或改变浮点累加顺序。

## 正确性与保留数据

- 测量版 CUDA 全量 CTest 8/8、PlaMatrix CPU 全量 7/7，通过；追加收尾版完整回归也分别 8/8、7/7，通过。
- CUDA 96×96 固定特征/整链重复检查 20 轮、160×160 10 轮，通过。
- 当前 96×96 的 6 份特征/匹配快照与已有 ordered-integration/before 参考 SHA-256 一致；160×160 的 6 份与该轮 final160 参考一致。包含这两组夹具的关键点字段、描述子、行身份、距离及顺序，不泛化为所有影像或跨设备保证。
- 压缩、算术、索引、归约、top-2、投票及非零偏移的独立真值通过；高斯逐项参考及分块边界检查通过。
- 固定几何 3 个 HCT 描述子位差为 0；SIFT 非 Root 最大 L2 约 2.30e-7、Root 约 1.30e-7。
- 流水线夹具：HCT CPU/Tensor 106/106，SIFT 75/74；平移匹配 HCT 51/51、SIFT 74/74 正确。该夹具与性能基准的合成图不同，不混用计数。

具体命令和日志见 [验证记录第 14 节](VALIDATION.md#14-plamatrix-优化后复核)。新旧程序分别保存在 `accepted/`、`baseline/`，compare.py 重测也指向这两份保存的程序，二进制哈希见 binary-manifest.json。源码哈希、CSV、快照、Nsight/SQLite、构建和测试日志及分析脚本一并保留在 `build/tmp/plamatrix-recheck/`，用于复现和解释前后变化；仅清理本轮 Python 编译缓存。

本轮没有运行全库所有 API 测试、Vulkan/OpenCL、Linux/GCC、macOS、ASan、真实影像或峰值显存验证。没有修改原 PlaMatrix、算法实现或子模块指针，没有执行 commit、push、tag 或 Release。
