# PlaMatrix 对 SIFT/HCT 的 API 覆盖与验证

大图阶段：[当前实测与限制](SCALE_OPTIMIZATION.md)。当前公开 API 仍足够。长行 scatter 的实际负载、内部并行度分析及 TensorBatch 分阶段扩展建议见
[PlaMatrix 大图性能建议](PLAMATRIX_SCALE_RECOMMENDATIONS.md)，复现入口见 [大图基准](SCALE_BENCHMARK.md)。本轮只修改 PlaMatch。

最新复核：ordered_sum、CUDA 索引专用压缩与工作区复用、小 rank 元数据内联、标量/索引等优化已存在并通过当前 HCT/SIFT 集成验证，**没有必须再补的算法 API**。TensorBatch 目前仅 Add/Mul 子集，不能等同于整链批处理。当前构建、数据和剩余热点见 [PlaMatrix 优化复核](PLAMATRIX_RECHECK.md)；以下前轮建议与结果保留为历史，不重复要求已经完成的事项。

2026-10-29 第二轮：按用户要求只修改 PlaMatch。对比使用原样复制、带哈希清单的同一份依赖；该副本已有 CUDA 分配池、操作元数据复用和融合索引检查，不再将它们当作尚缺的能力。短掩膜压缩等应用层改动与仍需优化的通用压缩工作区、顺序累加融合建议见 [CUDA 调用开销优化](CUDA_CALL_REDUCTION.md)。

2026-10-29 增量：性能诊断以 CUDA 为主，已加入 CUDA preset、重复性工具和 Nsight 追踪。现有公开 API 仍足够；旧实现的长 Int64 归约、索引检查、临时分配和同步是主要热点。诊断期间相邻库新增了并行归约和线性逐元素路径，因此优化顺序及数据必须区分依赖版本。具体证据、已有改进与剩余工作见 [CUDA 性能记录](CUDA_PERFORMANCE.md)，不再仅凭此前 Vulkan 数据决定 CUDA 优先级。

更新：2026-10-28，P0/P1/P2 API 及同设备转换、无 shaderInt64 驻留路径补齐后的复核。检查对象为 PlaMatrix 当前工作区源码，包含未提交的新文件。

**此前列出的 API 和两处设备驻留问题均已补齐，当前 PlaMatrix 能力满足实现 SIFT/HCT 的需要，无需继续补新 API。** 正常与强制禁用 shaderInt64 两种模式均通过驻留和组合验证；PlaMatch 的数值阶段已全部接入 Tensor；性能仍未验收。本轮另发现视图比较实现缺陷，已用公开 clone 在设备内规避，见第 4 节。

## 1. 当前覆盖

| 需求 | 已有公开入口 | 当前判断 |
|---|---|---|
| 设备与存储 | Device、isAvailable、defaultDevice、Tensor.to/device | 可显式指定与查询存储设备；Tensor 与旧 Matrix 的调度仍分别处理 |
| 高斯边界 | nn::functional::pad(replicate)、conv2d | 可组合出两个方向的复制边界滤波；不再需要新增 padding API |
| 尺度空间与邻域 | slice/narrow/select/unfold、stack/cat/arange、广播算术 | 可构建 Gaussian/DoG/LoG、邻域和分块视图 |
| SIFT 初筛 | local_extrema3d、比较/逻辑、where/isfinite、nonzero | 可保留严格 26 邻域、正极大/负极小、阈值与边界规则 |
| HCT 初筛 | unfold、max/min(dim)、gather/index_select、比较/逻辑 | 可表达 2×2×2 源块首个相等峰、块外严格比较及原扫描顺序，已验证 |
| 亚像素定位 | 基础算术、linalg::solve_ex 与逐矩阵 info | 可组合 Hessian/梯度，支持批量 3×3 和奇异状态筛选 |
| 方向与描述子 | gather/index_select、atan2/sin/cos/exp/sqrt、scatter_add_、sum/clamp | 已接通方向直方图、SIFT 投票与归一化；按 Float32 数值约定验证 |
| MLDB | UInt8、比较、位运算、索引查表、整数归约 | 可实现打包与精确汉明距离，不必用字节数值 L2 代替 |
| 匹配 | Tensor.matmul、范数/归约、topk(2)、cat/gather | 可以分块计算并归并最近两项，融合 pairwiseTop2 属于后续性能优化 |

公开入口为 `<plamatrix/tensor.h>`、`<plamatrix/nn/functional.h>`、`<plamatrix/linalg.h>`。本轮探针仅包含公开头，没有 OpenCV、外部解码库、GPU SDK 调用或 PlaMatrix internal 头。

## 2. 本轮组合验证结果

原生平台：Windows x64、MSVC 19.44、Release。独立构建开启 PlaMatrix Vulkan，关闭 CUDA/OpenCL。

| 用例 | CPU 与 Vulkan:0 的实际结果 |
|---|---|
| 复制边界高斯 | 17×19 非常量图，两次 pad+方向卷积，与中心先加对称项的标量参考最大误差 5.96046e-08 |
| 尺度组装与 DoG | stack/narrow/sub 组合与标量逐像素结果一致（容差 1e-6） |
| HCT 源块扫描 | 5×20×22 固定 LoG 响应体，70 个初筛候选；身份和顺序与独立标量穷举完全一致，包含正/负相等峰、块外比较及越界尺度赢家拒绝 |
| SIFT 匹配距离 | 7×19 个 128 维描述子，matmul/范数形成平方 L2，与 double 标量参考最大误差 4.06797e-05；top-2 身份一致 |
| MLDB 汉明距离 | 3×7 对 64 字节描述子，498 位有效且 padding 清零；XOR+查表+整数归约逐项精确一致 |
| 批量求解 | 2 个 3×3 系统，正常解与预期一致，奇异系统返回正 info |
| 直方图与归一化 | 重复 bin 的 scatter_add_ 投票、截断、重新归一化通过；角度/三角函数链结果有限 |
| 当前源码相关单测（正常模式） | 519 例，183 通过、336 跳过、0 失败；4 个 Vulkan 驻留用例均通过 |
| 强制关闭 shaderInt64 | 新进程运行 Primitives/TensorResidency：276 例，95 通过、181 跳过、0 失败；4 个 Vulkan 驻留用例均通过并检查特性已关闭 |
| 独立组合探针复跑 | 正常/强制无 shaderInt64 两种模式均通过，仍含 HCT 70 个候选与精确 MLDB 汉明距离 |

HCT 探针验证的是亚像素细化之前的候选扫描，不代表原 HCT 全流程逐位复现。SIFT 误差来自 float 累加/点积结合顺序，未把近似数值一致表述为逐位一致。

跳过项包括构建中关闭的 CUDA/OpenCL、Vulkan 不支持的 Float64，以及对应操作不适用的 dtype。明细见 `residency-tests.log/json`、`no-int64-tests.log/json`。已验证被测操作数不下载；CUDA/OpenCL、实际影像质量及整条 SIFT/HCT 的驻留/性能未验收。

## 3. 驻留问题已修复，后续进行算法迁移与性能验证

1. **同设备跨 dtype 已改成设备转换。** `src/tensor/conversion.cpp` 转发 `internal::casting::copy`，由转换内核处理 dtype、广播和视图。Vulkan 所有可用 dtype 两两转换、非连续目标及非法浮点转换原子性测试通过，Storage 操作数下载计数不增加。浮点转整数允许回读 4 字节校验状态；显式跨设备迁移仍可能经主机。
2. **缺少 shaderInt64 的主机回退已移除。** `src/ops/elementwise/vulkan.cpp` 改用 checked 32 位元数据与双 uint32 整数 shader，越界明确报错。强制禁用特性的驻留与 SIFT/HCT 组合用例均通过，含宽 Int64 精度、位操作和 UInt8 转换。存储设备信息仍不等于整条算法的性能报告，后续接入时继续测量必要传输。
3. **取整规则由算法端适配。** 新 round 为半值取偶；现有部分 C++ std::round 为半值远离零。可用现有 where/abs/floor/算术组合保留需要的规则，不必修改通用 round 语义。
4. **逐位复现与速度需分别验收。** HCT 的对称高斯累加、3×3 求解顺序可能影响临界候选或描述子位；SIFT 的范数相减也存在消减误差。先建立阶段真值/容差，再测吞吐和传输量。
5. **选择/归约的性能待实测。** scatter_add_ 当前按目标位置顺序累加源索引，portable matmul 使用通用 stride 内核，公开操作同步返回。融合距离/top-2、工作区复用和算子融合可以后续优化，不作为这次 API 补齐的新增门槛。

不要求在 PlaMatrix 中增加 SIFT/HCT 算法，也不要求额外实现训练、autograd、完整神经网络模块或 LibTorch ABI。

## 4. PlaMatch 当前行为与接入顺序

PlaMatch 已切换原 Matrix matcher，设备上实现 Gaussian/LoG/DoG、候选、精化、方向、描述子、配额、距离/top-2 和匹配后过滤。最终 std::vector 收发、校验与主机调度仍保留，动态长度/停止判断存在标量同步。没有中间图像/描述子下载给 CPU 算法。

HCT 的余子式、MLDB 位顺序与空间配额分别对照；SIFT 的 Float32 方向峰与标量 double 存在少量差异，固定几何描述子单独做紧容差验证。不声称逐位复现或已经取得加速。

本轮暴露的实际缺陷是 GPU 候选比较没有正确处理连续视图的非零 storage offset。已用 clone 在索引/单行属性列/相邻 ID 比较边界规避，仍在设备执行，不阻塞当前迁移。最小复现和内部修复建议见 [视图问题记录](PLAMATRIX_GPU_VIEW_ISSUE.md)。这是已有接口的实现修复，不是新增 API 需求；本轮未修改 PlaMatrix 或子模块指针。

完整数据流、文件、规则与性能限制见 [Tensor 迁移记录](TENSOR_MIGRATION.md)，当前集成结果见 [验证记录](VALIDATION.md)。前文通用 API 独立复核是此前阶段结果，不等同于本轮算法集成验收。

小图调用开销已在 PlaMatch 侧通过批量索引、投票和有限规模排名降低，160×160 提取相对旧 GPU 路径约快 2.4 倍，但仍远慢于标量 CPU。后续重点是既有算子的提交/等待、缓冲复用和连续行直方图 scatter_add_，无需新增算法 API。具体测量、实现建议及尚未定位的重复运行异常见 [小图性能记录](SMALL_IMAGE_PERFORMANCE.md)。

## 5. 复现与保留产物

探针源码、preset、构建树与日志保留在 `build/tmp/plamatrix-audit/`，用于复现本轮数值和规则验证。该目录中的 preset 复用本机现有工具路径，是验证配置，不作为可移植发布配置。

```powershell
cmake --preset windows-vulkan -S build/tmp/plamatrix-audit
Push-Location build/tmp/plamatrix-audit
cmake --build --preset windows-vulkan --parallel 3
Pop-Location
$env:PLAMATRIX_VULKAN_SHADER_DIR = (Resolve-Path build/tmp/plamatrix-audit/build-vulkan/plamatrix/vulkan-shaders).Path
& build/tmp/plamatrix-audit/build-vulkan/Release/match_primitives_audit.exe
& build/tmp/plamatrix-audit/build-vulkan/plamatrix/test/Release/plamatrix_tensor_tests.exe --gtest_filter='*Primitives*:*Candidates*:*Topk*:*Conv2d*:*TensorResidency*' --gtest_brief=1
$env:PLAMATRIX_VULKAN_DISABLE_SHADER_INT64 = '1'
& build/tmp/plamatrix-audit/build-vulkan/plamatrix/test/Release/plamatrix_tensor_tests.exe --gtest_filter='*Primitives*:*TensorResidency*' --gtest_brief=1
& build/tmp/plamatrix-audit/build-vulkan/Release/match_primitives_audit.exe
$env:PLAMATRIX_VULKAN_DISABLE_SHADER_INT64 = '0'
```

最新日志为 `residency-configure.log`、`residency-build.log`、`residency-probe.log`、`residency-tests.log/json`、`no-int64-probe.log` 及 `no-int64-tests.log/json`，保留用于复现正常/兼容路径。目录中原 `primitives-*`、`probe.cpp/probe.log` 是此前审查记录；当前以上表 519/276 例结果为准。

构建通过；出现已有 OpenMP D9025/C4849 以及新模板的 Bool 运算 C4804 提示，本次未修改依赖来消除它们。未执行 commit、push、分支、tag 或 Release 操作。
