# CUDA 小图调用开销优化

本页为前轮实验记录。最新复核已切回相邻 PlaMatrix，并直接使用新的 nonzero 与 ordered_sum，旧 128 项 topk 策略已移除，见 [当前复核](PLAMATRIX_RECHECK.md)。下述固定缓存是当时配置；历史二进制/CSV 可用于回看，不能把当前构建直接当作本实验的优化后程序。

日期：2026-10-29。本轮只修改 PlaMatch，PlaMatrix 改进项作为建议交付。GPU 数值计算只调用 PlaMatrix 公开 API，没有新增 GPU SDK 调用、设备内核或外部依赖。

## 固定依赖后比较

开始时相邻 PlaMatrix 又有更新，已有 CUDA 分配池、操作元数据复用与融合索引检查。因此不沿用上一轮的分配/同步计数，也不把这些改进算作 PlaMatch 收益。

本轮把 PlaMatrix 的 src/include/cmake、CMakeLists 与许可证原样复制到 `build/tmp/cuda-call-reduction/plamatrix-source/`，共 539 个文件，保存 SHA-256 清单 `dependency-manifest.json`。没有改动相邻 PlaMatrix 的源码或子模块指针。基线与优化后程序链接同一份固定依赖，标准 preset 本身仍指向相邻源码；本轮构建缓存显式使用副本：

```powershell
$snapshot = (Resolve-Path build/tmp/cuda-call-reduction/plamatrix-source).Path
cmake --preset windows-plamatrix-cuda-release "-DPLAMATCH_PLAMATRIX_SOURCE_DIR=$snapshot"
cmake --build --preset windows-plamatrix-cuda-release --parallel 8
ctest --preset windows-plamatrix-cuda-release -V
```

首次针对固定副本完整重建依赖。`baseline/frozen_benchmark.exe` 是未应用本轮生产代码修改的静态链接程序；早先的 `baseline/plamatch_benchmark.exe` 与 `before-*.csv` 使用此前构建，**不作为这轮前后比较的基线**。

本轮两个 PlaMatrix 构建缓存均指向固定副本，以便复现。日常开发若要重新跟随相邻库，重新执行不带覆盖项的 `cmake --preset windows-plamatrix-cuda-release`（CPU 对应 `windows-plamatrix-release`）再构建；preset 中原始源码路径没有修改。只执行 build 会继续使用已缓存的固定副本。

## PlaMatch 改动

### 短掩膜压缩

CUDA 且掩膜长度不超过 128 时，先在设备计算选中数，仅回读一个 Int64 调度计数。空集合直接返回；全选直接返回 arange；其余用 where 把未选位置替换为长度哨兵，再用 topk 返回升序位置值。选中位置唯一且小于哨兵，输出身份与 nonzero 的 C-order 一致。没有下载掩膜或索引数组给 CPU。

大掩膜及其他后端保留 nonzero。微基准包含空、全选、交替与稀疏模式以及设备上的非零 offset。topk 通用选择在大输入上会退化，因此不扩大到所有尺寸。`--mode compaction` 同时测量 nonzero、实验 topk 与生产分派；实验 topk 的大尺寸结果用于说明边界，不表示生产代码采用它。

```powershell
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode compaction --iterations 10 --require-cuda
```

### SIFT 迭代停止

精化仅需知道是否仍有候选移动，改用 Bool max 的一个标志，避免为此构造完整压缩索引。判断移到坐标更新前；无移动时原来的 x/y/level 更新均加零，因此可一并省略。停止条件与有效候选的数值计算保持原规则。

### HCT 极性分组复用

每种极性的两组行号与描述子只筛选一次，供正向和反向匹配复用。极性、方向、ratio、目标唯一性、输出顺序及后过滤保持原流程；没有引入跨调用的设备缓存或延长用户输入的生命周期。

### Canonical 身份还原

CUDA 上不超过 512 行的 canonical 身份还原，用整数 scatter 将排序后的结果写回原行位置，替代对排列再做一次全对排名。排列中每个目标位置唯一，写入值小于行数，不依赖浮点归约顺序。大集合及其他后端继续走原路径。

HCT 高斯、MLDB 单元累加的顺序与原来的数值验收阈值保持不变。

## 验证方法

### 同依赖的热运行结果

RTX 5080 / CUDA 13.1 / MSVC 19.44。按基线、优化、优化、基线的 ABBA 顺序运行，每个程序每次 5 个热运行样本，丢弃各自 run=0；每项合计 10 个热样本。单图提取以同一轮两幅图耗时的均值统计中位数，匹配以像对耗时统计。测量时未同时运行本任务的构建、测试或 Nsight。

| 尺寸 | 算法 | 单图提取中位数：前→后 | 像对匹配中位数：前→后 |
|---|---|---:|---:|
| 96×96 | HCT | 199.45→190.33 ms（1.05×） | 43.64→17.55 ms（2.49×） |
| 96×96 | SIFT | 265.73→221.40 ms（1.20×） | 3.76→2.24 ms（1.68×） |
| 160×160 | HCT | 297.92→262.83 ms（1.13×） | 40.73→23.24 ms（1.75×） |
| 160×160 | SIFT | 454.41→376.22 ms（1.21×） | 4.44→2.79 ms（1.59×） |

提取样本波动仍较大：96×96 HCT 前/后范围为 179.70–229.41 / 170.94–207.05 ms，小幅中位数差不声明统计显著；160×160 HCT 为 259.93–336.07 / 224.93–290.86 ms，SIFT 为 378.97–552.53 / 364.50–429.53 ms。以上是本机观测值，不承诺所有 GPU、影像或尺寸均有同样收益，GPU 小图提取仍明显慢于此前标量 CPU。

所有前后样本的特征数、directional/before-local 计数、匹配数和正确数一致。160×160 HCT 为 50/50 正确，SIFT 为 78/79；96×96 为 HCT 8/8、SIFT 22/22。此处不声称跨版本全部关键点/描述子逐位比较。原始数据为 `paired-*.csv`，统计为 `paired-summary.json`，重测入口为临时分析脚本 `compare.py --measure`。

### 同工作量的 Nsight 对照

两个程序均执行 `--size 160 --repeat 1 --execution gpu`，各包含 **8 次影像提取、4 次像对匹配**。这些计数不能当作一张图；带 profiler 的时间不作为上表的热运行时间。

| 计数 | 基线 | 优化后 |
|---|---:|---:|
| Compact 内核 / 相应 cudaMallocAsync | 558 / 558 | 298 / 298 |
| cudaLaunchKernel | 45784 | 45220 |
| cudaStreamSynchronize | 115785 | 116591 |
| cudaMallocFromPoolAsync | 55266 | 55532 |
| 普通 cudaMalloc / cudaFree | 4 / 4 | 5 / 5 |

高成本压缩次数减少约 46.6%，但 **整链同步次数没有下降**，池分配次数也没有下降：短掩膜的公开组合增加了一些轻量操作。不能把此次结果说成全局分配/同步已解决。相邻库的分配池已使普通 malloc/free 从旧版本的高次数降到个位数；这是固定依赖已有能力，未计为 PlaMatch 改动。当前进一步提速仍需要合适的批处理与融合。

### 数值与功能

- 压缩用 CPU 标量扫描作独立真值，覆盖 0/1/2、127/128/129、256/257、512/1024 等长度、非零偏移、二维掩膜、空/全选/稀疏模式及非法 dtype。
- Canonical 用包含宽 Int64 ID 和重复身份的 CPU 首次出现位置作真值，覆盖 512/513 分界。
- 原有 SIFT 精化、HCT/SIFT 固定几何描述子、平移、ratio/tie、匹配阶段和取消测试继续执行。
- 独立同设备重复性检查覆盖固定特征匹配与整链提取；它不等同于跨版本全部描述子逐位比较。

## PlaMatrix 后续建议

当前副本已有分配池、元数据缓存与融合索引校验，应先复核它们在真实调用中的收益，不重复要求已完成的优化。

1. `src/ops/candidates/cuda.cu` 的 Compact 仍逐次构造 IndexingWorkspace，并创建临时 values。建议增加按 context/stream 租用的复用工作区，以及仅输出索引的路径；维护流所有权、错误状态与缓冲寿命。短掩膜 topk 是 PlaMatch 当前的局部规避，通用压缩本身仍应优化。

   PlaMatrix 完成此项后应重跑 compaction 微基准，重新选择或移除 PlaMatch 的 128 元素阈值，避免永久保留已经失去收益的特例。
2. 非零偏移、广播、strided 的通用调用仍需元数据上传。复用分配不等于消除短 H2D 和同步；以最新追踪决定是否值得把小 rank 元数据放进参数或做批量提交。
3. HCT 高斯与 MLDB 的顺序累加仍拆成多个公开操作。如果提供可选的顺序归约，应明确 Float32 的累加次序、起始值、NaN 和有符号零语义，并跨后端测试；不能将普通 sum/matmul 恰好采用串行实现当作顺序保证。该建议用于融合提速，现有 API 仍足够正确实现算法。
4. 减少同步前先约定任务完成、临时张量寿命、取消和异常传播；不要仅删除 synchronize。此类改动需在 PlaMatrix 自身验证，本轮没有实施。

全部基线、CSV、构建/测试日志、依赖副本、分析脚本和追踪产物保留于 `build/tmp/cuda-call-reduction/`，用于复现同一依赖下的比较。实际结果同步到 [验证记录](VALIDATION.md)。未执行 commit、push、分支、tag 或 Release。
