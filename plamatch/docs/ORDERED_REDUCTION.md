# PlaMatrix 顺序归约接入

2026-10-29：此轮使用相邻 PlaMatrix 当前源码，接入显式 `ordered_sum`。
HCT/SIFT 的公开配置、设备选择和取消异常保持原约定；自定义 PlaMatrix 依赖必须提供该自由函数。
历史性能记录中的 128 元素压缩分派和逐项 HCT 加法描述属于此前版本。

- `tensor_order.cpp` 的 Bool 压缩统一使用 `nonzero`，空掩膜直接返回空索引；移除 CUDA ≤128 的 topk 分支。
  `--mode compaction` 仍测量 topk 参考和通用路径，覆盖 127/128/129、全空/全选/稀疏及非零 offset。
- MLDB 每个单元从 Float32 +0 开始，按采样点的原逻辑次序左折叠；以 `ordered_sum(cell_values,3)`
  代替公开加法循环。该顺序来自 API 契约，而非普通 sum 的某个实现。
- HCT 高斯先独立计算中心乘积，再按半径 1..R 累加“左+右”的乘权重结果。
  相加、乘法和累加保留各自的 Float32 舍入边界，中心乘积作为逐输出初值传入 `ordered_sum`。
  当前 CUDA 任一展开缓冲最多 2,097,152 个 Float32 样本（8 MiB），CPU 为 1,048,576（4 MiB）；
  大图按行/列分块，各块之间检查取消。预算对照及实图测量方法见 [大图基准](SCALE_BENCHMARK.md)。
  CPU 索引上传强制拥有型复制，避免同设备 `.to()` 继续借用已销毁的临时 vector。
- SIFT 原有 CUDA 小图并行高斯分派保持；其既有容差不变。

顺序归约适用于 CPU/CUDA/OpenCL/Vulkan 的已支持浮点类型；NaN payload、次正规数仍遵守
PlaMatrix 的设备契约。调用过程保持同步。PlaMatrix 另提供受限 CPU/CUDA Add/Mul 批量接口，
带完成、寿命、逻辑取消和异常契约；PlaMatch 本轮仍通过同步公开操作完成这些算法阶段。

## 复现

从 PlaMatch 根目录运行，临时构建均使用当前相邻 PlaMatrix：

```powershell
cmake --preset windows-plamatrix-cuda-release -B build/tmp/ordered-integration/cuda
cmake --build build/tmp/ordered-integration/cuda --config Release --parallel 6
ctest --test-dir build/tmp/ordered-integration/cuda -C Release --output-on-failure
.\build\tmp\ordered-integration\cuda\Release\plamatch_tensor_diagnostics.exe --mode compaction --iterations 20 --require-cuda
.\build\tmp\ordered-integration\cuda\Release\plamatch_tensor_diagnostics.exe --mode gaussian --iterations 20 --require-cuda
.\build\tmp\ordered-integration\cuda\Release\plamatch_tensor_diagnostics.exe --mode stability --iterations 20 --size 96 --require-cuda --snapshot --output-dir build/tmp/ordered-integration/repeat96
```

`gaussian` 同时测量保留在 benchmark 内的原公开加法组合、顺序归约路径与自动路径。
每个尺寸/σ 先检查顺序路径与原组合完全一致，再检查 SIFT 并行路径的原有 2e-6 容差。
`--snapshot` 保存参考 HCT/SIFT 的两端特征与匹配，可跨源码版本比较；重复性检查仍逐项比较每轮结果。
固定种子合成图和机器性能不能替代真实影像验收。

CPU-only 使用 `windows-plamatrix-release`，Vulkan 使用 `windows-plamatrix-vulkan-release`。
Vulkan SDK/toolchain 路径按 [迁移文档](TENSOR_MIGRATION.md) 配置；不将机器路径写入 preset。
测试另有独立 volatile Float32 高斯真值，覆盖正负输入、复制边界和横/纵跨块场景。

## 已验证范围

Windows/MSVC Release：PlaMatch CPU-only CTest 7/7、CUDA CTest 8/8、Vulkan Tensor CTest 5/5，
后者包含关闭 shaderInt64 的两项。没有放宽固定几何描述子与算法回归容差。
CUDA 96×96 连续 20 轮、160×160 连续 10 轮通过；96×96 修改前后的 6 份特征/匹配快照一致。
本轮不声明所有影像或跨设备逐位一致。

构建、修改前算法源码、前后快照、原始 CSV 与日志保留于 `build/tmp/ordered-integration/`，
用于复现比较；机器实测汇总为该目录的 `summary.md`。不更新上层子模块指针，不提交机器产物。
