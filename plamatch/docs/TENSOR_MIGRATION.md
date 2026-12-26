# PlaMatch Tensor 数值计算流水线

## 直接传入设备影像

启用 `PLAMATCH_WITH_PLAMATRIX`，使用方包含 `<plamatch/tensor.h>` 并链接
`PlaMatch::plamatch` 和 `plamatrix::plamatrix`。如输入来自 PlaCV，额外包含
`<placv/tensor.h>`、链接 `placv::placv`。各目标须使用同一 PlaMatrix 构建。

```cpp
// filtered 是已经完成的单波段 Float32 GpuImage，范围为 [0,1]。
auto pixels = placv::shareGrayTensor(filtered);
plamatch::HctOptions h;
plamatch::SiftOptions s;
h.execution.execution = s.execution.execution = plamatch::Execution::PlaMatrixGpu;
auto hct = plamatch::extractHctTensor(pixels, h);
auto sift = plamatch::extractSiftTensor(pixels, s);
```

- 接受 CPU 或 CUDA 的二维 Float32 张量，形状为 `[height,width]`。可选的第三个参数是同形、
  同设备和同类型的掩码指针，沿用原有双线性采样和非零判断。像素与掩码都要求有限且在 [0,1] 内。
  设备端范围检查通过 `all_in_range` 完成，旧版 PlaMatrix 使用组合算子。无隐式归一化或截断。
- `PlaMatrixAuto` 保留输入的设备和编号。`PlaMatrixGpu` 要求 CUDA，`Cpu` 要求 CPU。
  两个入口使用 Tensor 算法，原有标量 CPU 算法仍通过 GrayImage 入口调用。尺寸限制和选项检查共用原有规则。
- 传入前须完成写入。若数据来自异步任务，先调用 `wait()`。调用期间不要修改任何别名或复用其缓冲。
  非连续视图会在原设备整理为连续布局。结果返回时已完成，关键点和描述子仍由主机持有。
  新接口消除的是图像交接中的整图往返，后续匹配仍会上传主机特征。
- [独立安装包联测](../tests/placv_interop/resident_images.cpp) 以固定种子构造 257×193 的 UInt16 平移图像对，
  在 GPU 上归一化和滤波，比较主机中转和共享存储的完整结果。
  从四个源码目录的父目录配置 `cmake -S plamatch/tests/placv_interop -B placv/tmp/tasks/interop/build -DCMAKE_PREFIX_PATH=<安装前缀>`，
  构建后运行 `ctest --test-dir placv/tmp/tasks/interop/build -V`。程序单独接受 `--host` 或 `--resident` 以便跟踪传输。

## HCT 高斯层和极值

支持 `PLAMATRIX_TENSOR_FILTER_CHAIN_API` 时，CUDA Float32 路径按组调用
`symmetric_filter2d_chain`。首组包括输入平滑，后续组以第 3 层抽取的图像作为第 0 层。
CPU 和 Tensor 入口共享高斯系数生成，中心项和对称像素对的累加顺序相同。

支持 `PLAMATRIX_TENSOR_HCT_LAPLACIAN_API` 时，`hct_laplacian_extrema` 在共享内存中
按块构造响应，保留两种极性的获胜编码，压缩后只为入选点重算精定位所需的 19 个样本。
旧版依赖可继续使用 `laplacian_stack` 与 `hct_extrema` 或其组合算子实现。
分阶段基准的 `laplacian_detect_ms` 含响应、检测和精定位，融合时不再拆分单独的耗时。

## CUDA 描述子匹配

在支持 `PLAMATRIX_TENSOR_DISTANCE_API` 的安装包上，HCT 和 SIFT 使用公开的
`TensorStream::nearest2` 同时计算两个方向的最近和次近候选。HCT 极性组共享一个流，
各组单独等待完成事件。SIFT 仍使用原来的比值筛选和互检。
取消在提交前和结果消费时检查，已排入流的任务需要完成。大任务的取消可能需要等候全部分块。

CUDA 下的 HCT 直接上传 `UInt8[N,64]`，其中 MLDB 有效位为 498 位，剩余位按 `HctFeatures::validate` 要求为零。
对先负后正的连续极性组，索引缓存保存原描述子和原行号的切片。外部传入的交错极性仍按原顺序收集各组。
新版 PlaMatrix 每个 64×64 距离块同时统计行、列前两名，距离相同优先小行号。每个双向任务的候选工作区最多 2 MiB。
只提供通用 `nearest2` 的版本仍可接受 UInt8。CPU Tensor 和没有距离接口的旧包保留 32 列 Int64 打包路径。
若另有 `plamatrix/tensor/ops/hct_matching.h`，HCT 将各极性组的 Int64 双向结果直接传给
`hct_match_candidates`。每个方向只统计通过严格比值检验的查询，删除目标冲突后按检测点对去重。
距离并列时沿用原始组序、正向优先和组内行序。筛选前计数、规范位置和获胜方向均保留。
`hct_local_mask` 使用两侧各自的第五邻居上中位数和平方半径，逐行检查至少三个共同邻居。
筛选仍在设备上完成。没有这些接口时仍走原组合算子。
新版 `search_ms` 包含方向去重和规范排序，跨版本比较请用完整的 `match_ms`。

测量方法及结果见 [高斯金字塔、Laplacian 与匹配调度](HCT_PYRAMID_SCHEDULING.md) 和
[Hamming 与双向 Top-2 对照](HCT_HAMMING_TOP2.md)。

启用 `PLAMATCH_BUILD_BENCHMARKS` 和 `PLAMATCH_WITH_PLAMATRIX` 后，在构建目录运行
`./plamatch_matching_benchmark hct-gpu 7 hct.csv` 和
`./plamatch_matching_benchmark sift-gpu 7 sift.csv`。基准使用固定的 512×512 合成影像，
分别匹配原图、平移图和加噪图组成的三对影像。提取使用 CPU 并在计时区间外完成。
每对影像先预热一次再测七次，最后一轮输出行号、描述子行号、距离和比值。
完整 GPU 提取与匹配请另运行 `plamatch_tensor_diagnostics --mode stability --iterations 5 --size 192 --require-cuda --output-dir stability`。

### 先前验证

此前复核已切回相邻库源码，CUDA/CPU 全量、重复性和参考快照均通过；本轮前后数据及剩余热点见 [PlaMatrix 优化复核](PLAMATRIX_RECHECK.md)。

当前 HCT 高斯/MLDB 已接入 PlaMatrix 显式顺序归约，并移除短掩膜 topk 特例；
代码行为、依赖要求及最新验证见 [顺序归约接入](ORDERED_REDUCTION.md)。下述优化轮次按历史保留。

第二轮 CUDA 优化包含短掩膜压缩、SIFT 停止标志、HCT 极性分组复用及小集合 canonical 排列还原；未改变 HCT 顺序累加规则。固定依赖的前后对比和最新 PlaMatrix 建议见 [CUDA 调用开销优化](CUDA_CALL_REDUCTION.md)。

2026-10-29 增量：CUDA 是当前性能工作主线，独立 preset 和诊断命令见 [CUDA 性能记录](CUDA_PERFORMANCE.md)。候选压缩直接使用 nonzero，空分组与 SIFT 保护层跳过无用处理。SIFT 的 CUDA 小图高斯可批量归约；HCT 的高斯与 MLDB 单元累加保持原顺序，避免依赖通用 sum 的串行实现。此前 Vulkan 结果不代表 CUDA 的当前性能或数值结果。

更新：2026-10-28。第二阶段已实现精化、方向、描述子、选择和后处理，继续只使用 PlaMatrix 公开 API；没有要求新增 API，也没有修改 PlaMatrix、子模块指针或宿主生产模块。

## 实际执行位置

| 阶段 | Execution::Cpu | PlaMatrixAuto / PlaMatrixGpu |
|---|---|---|
| 自有解码、输入/参数校验 | 主机 | 主机，Tensor 输入的像素值在原设备校验 |
| Gaussian、LoG/DoG、首层采样 | 原标量实现 | 选定 Tensor 设备 |
| HCT 源块 / SIFT 严格极值收集 | CPU | 设备，保留候选坐标，不下载图像 |
| 亚像素精化与边缘/对比度过滤 | CPU | 设备，HCT 余子式，SIFT 批量 solve_ex |
| 方向直方图、平滑、峰值插值 | CPU | 设备，批量采样、scatter_add_、归约和压缩 |
| HCT MLDB / SIFT / RootSIFT | CPU | 设备，包含旋转、投票、归一化及位打包 |
| HCT 空间配额 / SIFT 排名与身份 | CPU | 设备，稳定排序网络、前缀操作、分组和配额 |
| 距离、top-2、ratio、互检和唯一性 | CPU | 设备 |
| HCT canonical 归并与局部一致性 | CPU | 设备 |
| 返回 std::vector、结果校验 | 主机 | 最终输出回读后在主机装配和校验 |

`Cpu` 完全不要求编译 PlaMatrix；默认只使用标准库及其系统线程支持。HctIndex 的 CPU 树现在首次 CPU 查询时通过 call_once 构造，GPU 匹配不再为未使用的树支付构建成本。

`PlaMatrixAuto` 允许选到 CPU；`PlaMatrixGpu` 要求 Float32、Int64、UInt8、Bool 能力均可用的 GPU。所有 Tensor 显式使用同一设备，错误不会在 PlaMatch 内部重试 CPU。execution 字段报告实际后端、编号和执行阶段，不能仅依据编译选项认定使用 GPU。

这不是无主机参与或完全异步的流水线：当前公开特征集由 std::vector 拥有，提取返回时必须回读，独立 matcher 再上传这些输入。非零计数、压缩长度、SIFT 是否继续迭代等少量标量也会同步。程序循环按八度、尺度和批次调度，常量模板与 Gaussian 系数在主机准备；中间图像、偏移、直方图、描述子、配额和匹配筛选不再交给 CPU 算法处理。

## 实现文件

- `src/compute/tensor_features.h`：私有设备特征、匹配输入及阶段接口。
- `tensor_extrema.cpp`：HCT 源块和 SIFT 极值压缩；生产入口返回设备坐标。
- `tensor_refine.cpp`：HCT 原有余子式表达式；SIFT 最多五轮批量精化、掩膜、奇异与边界筛选。
- `tensor_orientation.cpp`：批量梯度与 36-bin 方向；HCT 最多十峰，按原 bin 顺序展开。
- `tensor_order.cpp`：现有位运算、索引、where 组合稳定字典序排序网络，以及整数前缀和/前缀最大值；没有借用 CPU sort。
- `tensor_export.cpp`：设备上按尺度生成描述子、canonical 身份和最终特征导出。
- `tensor_matching.cpp` / `tensor_match_io.cpp`：设备最近两项与最终匹配收发。
- `src/hct/tensor_descriptor.cpp` / `tensor_selector.cpp` / `tensor_local_filter.cpp`：MLDB、网格 water-fill 配额与邻域一致性。
- `src/sift/tensor_descriptor.cpp`：4×4×8 三线性投票、L2 截断归一化及 RootSIFT。
- 两个算法的 `tensor_pyramid.cpp`、`plamatrix_matching.cpp`：完整设备数值流水线的编排。

GPU 路径不包含任何 GPU SDK 或设备内核，不引用 PlaMatrix internal 头。阶段参考测试可以下载结果做校验，生产路径只在公开输出和必要计数边界回读。

## 数值与并列规则

HCT 保留 2×2×2 源块内第一个相等峰、块外严格比较、极性、越界赢家拒绝及原扫描顺序。Gaussian 仍按原系数和“中心先算、对称项顺序相加”组合。精化使用原余子式分组；MLDB 保留网格、通道/比较位顺序与 498 位 padding。

Tensor 路径使用 Float32。SIFT 标量实现的部分计算使用 double，GPU 的 exp/atan2、直方图舍入、对比度临界值和峰值门槛可能改变少量候选、方向或行顺序；不承诺逐位一致。CPU std::round 的半值远离零通过 floor/where 显式实现，不直接套用半值取偶的通用 round。

SIFT 距离改为设备平方差归约，不用范数减点积；现在 ratio、互检及最终 sqrt 也在设备，不再把最近两项交回 CPU 用 double 重算。报告距离为设备 Float32 结果扩展成 public double；多个极近候选、严格 ratio 临界值可能与 double 穷举不同。HCT 汉明距离仍为精确整数。

空间选择按原主次响应、尺度、极性、八度、层级与几何字段排序并分配配额，输出恢复原输入行序。完全相同的全部排序键采用原行号作为稳定最终键。GPU 局部邻域按距离、原行号选择；CPU AABB 在相等截断距离时保留先遍历到的点，这种并列边界可能产生不同邻居。正常非并列样例、独立距离/邻域真值和实际变换正确率分别验证。

## 内存与性能

描述子按有限采样批次处理，CUDA 方向/描述子单批基础采样预算为 524288 点，CPU 为 131072 点，分别最多 128/64 行；单行本身超过预算时仍处理一行。SIFT 每个基础采样有 8 个三线性投票。MLDB 分批 128 行，描述子输出预分配后分批写入。一次提取内复用只读常量，调用结束即释放缓存；没有跨调用持久显存缓存。HCT 方向按精化允许的尺度偏移上界缩小采样网格，保持所有有效票的原顺序。排序在 N≤512 时使用稳定的两两比较排名，单张矩阵最多 262144 个元素；超过阈值使用 O(N log²N) 排序网络，避免大特征集平方内存。旧版组合算子的匹配距离块为 HCT 128×512×32 Int64、SIFT 128×512×128 float 量级。该路径将 HCT 相邻字节显式打包成非负 16 位值，使用 UInt8 popcount 表并以 Int64 求和，保留精确汉明距离；单个展开 Int64 缓冲不超过 16 MiB，top-2 跨块留在设备。SIFT 匹配只上传描述子，不再打包它不读取的 HCT 身份/几何字段。

HCT 局部邻域当前是分块穷举，峰值工作缓冲有界，但总工作量为 O(M²)，大匹配集应继续优化为空间索引。CUDA 大样本局部过滤的第五邻距上中位数使用最多 31 次非负 Float32 位序计数归约，不再生成前 N/2 项；仅标量计数回读，保持精确阈值。设备 Gaussian 金字塔目前为后续按组描述子计算保留，输入大时显存峰值需要实测；解码工作缓冲限额不等于提取器显存限额。

小图路径已合并精化的 19 点采样、方向梯度采样、SIFT 八角投票和 HCT 三组 MLDB 采样。HCT 块数不超过 32768 时按 4096 块批量检查 26 邻居，超过阈值保留流式邻域检查。Gaussian 保留中心项加对称对的原有累加顺序。基准、结果及剩余瓶颈见 [小图性能记录](SMALL_IMAGE_PERFORMANCE.md)。

通用同步算子、直方图 scatter_add_、显式复制与分配仍有开销，小图 GPU 路径仍可慢于标量 CPU。对旧 GPU 实现的提速不等同于快于 CPU；不把 argsort/cumsum 或专用 SIFT/HCT API 当作继续工作的前提。

## PlaMatrix 视图边界适配

本轮实际发现 GPU 候选比较对“连续但非零 storage offset”的视图处理不正确，影响单候选索引及相邻 ID 比较。PlaMatch 在这些边界用公开 clone 物化独立设备缓冲，精化与 canonical 测试通过。没有退回 CPU。

最小复现、已定位文件及依赖修复建议见 [视图问题记录](PLAMATRIX_GPU_VIEW_ISSUE.md)。这是原有 API 的实现缺陷，不需要新增 API；独立复制带来的额外开销可在 PlaMatrix 修复并通过同样测试后移除。

## 构建、运行和验证

```powershell
cmake --preset windows-msvc-release
cmake --build --preset windows-msvc-release --parallel 4
ctest --preset windows-msvc-release
cmake --preset windows-plamatrix-release
cmake --build --preset windows-plamatrix-release --parallel 4
ctest --preset windows-plamatrix-release
cmake --preset windows-plamatrix-vulkan-release
cmake --build --preset windows-plamatrix-vulkan-release --parallel 4
ctest --preset windows-plamatrix-vulkan-release
```

Vulkan SDK、loader 和 shader 编译全部由 PlaMatrix 处理；需要可发现的工具链，必要时 configure 提供 Vulkan_INCLUDE_DIR、Vulkan_LIBRARY、PLAMATRIX_GLSLANG_VALIDATOR。正式 preset 不写本机绝对工具路径，CTest 自动指定源码构建的 shader 目录。

```powershell
$env:PLAMATRIX_VULKAN_SHADER_DIR = (Resolve-Path build/windows-plamatrix-vulkan-release/plamatrix/vulkan-shaders).Path
.\build\windows-plamatrix-vulkan-release\Release\plamatch_cli.exe hct first.png second.jpg matches.csv --execution gpu
.\build\windows-plamatrix-vulkan-release\Release\plamatch_cli.exe sift first.tif second.bmp matches.csv --execution gpu
```

CLI 的 cpu/auto/gpu 与 --plamatrix 兼容别名保持不变。当前代码通过 Windows/MSVC 的原生 CPU 和 PlaMatrix 集成验证，具体测试、平台范围与保留产物见 [验证记录](VALIDATION.md)。没有用真实行星影像作质量或性能验收，没有由 Vulkan 结果推定 CUDA/OpenCL、Linux/GCC、macOS 均通过。
