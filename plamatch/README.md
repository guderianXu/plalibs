# PlaMatch

C++20 影像匹配库，当前实现独立的 **HCT** 和 **SIFT / RootSIFT**，以及自行编写的 PNG、JPEG、TIFF、BMP、PBM/PGM/PPM 解码器。

**依赖约束：不使用 OpenCV、libpng、libjpeg、libtiff、zlib 或 stb_image；PlaMatch 内没有 GPU SDK 调用或 GPU 内核。** 默认 CPU 库仅使用 C++20 标准库。可选 PlaMatrix 集成通过公开 Tensor API 执行 HCT/SIFT 的提取、选择、匹配与后处理数值阶段。

## 当前能力

| 模块 | 已实现范围 |
|---|---|
| HCT | LoG、方向分配、498-bit MLDB、空间配额、8-tree/4-branch 索引、双向 ratio、目标唯一性、方向归并、局部一致性 |
| SIFT | Gaussian/DoG、多尺度极值、亚像素定位、对比度/边缘过滤、36-bin 方向、128 维描述子、RootSIFT、双向互检 |
| 几何验证 | 可选 CPU RANSAC、局部优化、H/F/E 模型、内点及原始匹配下标 |
| PNG | 自有 DEFLATE/Huffman、五种行过滤、Adam7；灰度/调色板/RGB/Alpha，合法的 1/2/4/8/16-bit 组合 |
| JPEG | 自有 Huffman、顺序/渐进 DCT 扫描、restart、IDCT；8-bit 灰度、RGB/YCbCr，常见色度采样 |
| TIFF | 灰度/调色板/RGB、unsigned 1/2/4/8/16-bit 合法组合；strip/tile、chunky/planar、大小端、Classic/BigTIFF；无压缩、LZW、Deflate、PackBits、8-bit JPEG；整数水平 predictor |
| BMP | 常见 DIB；1/4/8-bit 调色板、16/24/32-bit、上下方向、RGB bitfields、RLE4/RLE8 |
| PBM/PGM/PPM | P1–P6，ASCII/二进制、注释；PGM/PPM maxval 1–65535 |
| PlaMatrix | Tensor 尺度/精化/方向/描述子/配额及匹配后处理；报告实际设备，支持 GPU 强制模式 |

HCT 提取器复用了 PlaScan 中用户自有算法的 CPU 数学实现。树使用实例私有 RNG，坐标统一为左上像素中心 `(0,0)`。此版本不承诺与旧工程逐位一致。匹配后可在 CPU 上执行 F/H/E 几何验证。尚未抽取 coarse 预选、guided matching 或 SfM。

`loadImage()` 输出 RGB8；`loadGrayImage()` 对 TIFF/PGM/PPM 的 unsigned 16-bit 直接归一化为 float，供特征提取使用，避免先量化到 8-bit。PNG 当前仍经 RGB8。Alpha 丢弃且不合成背景。TIFF 读取首页和原始栅格，GeoTIFF 可读取支持编码的像素，不解析投影或地理参考。特殊影像格式后续按实际数据需求加入。所有子格式限制见 [解码与 API 边界](docs/PROJECT_ARCHITECTURE.md)。

## Windows 原生构建与测试

在本目录执行，需 CMake 3.25+、VS2022 C++ 工具链。测试中的 Pillow、NumPy、tifffile 只用于生成夹具和独立解码参考，不进入库或 CLI：

```powershell
cmake --preset windows-msvc-release
cmake --build --preset windows-msvc-release --parallel 4
ctest --preset windows-msvc-release
```

默认自动复用 PlaScan 根目录 `.venv/Scripts/python.exe`。其他环境通过 `PLAMATCH_TEST_PYTHON` 指定含上述测试依赖的解释器。Linux/GCC 与 macOS/Apple Clang 有对应 preset，但本次未在这些平台构建。

可选 PlaMatrix CPU 集成验证：

```powershell
cmake --preset windows-plamatrix-release
cmake --build --preset windows-plamatrix-release --parallel 4
ctest --preset windows-plamatrix-release
```

该 preset 从相邻 `../plamatrix` 源码树构建自己的依赖副本，关闭它的 GPU 后端，不修改其源码。正式接入已有安装时用 `PLAMATCH_WITH_PLAMATRIX=ON`，提供 `plamatrix_DIR` 或 `CMAKE_PREFIX_PATH`；也可以复用上层已有 `plamatrix::plamatrix` target。

CUDA 是当前 GPU 性能工作的主要后端。安装 CUDA Toolkit 与 VS2022 CUDA 集成后执行：

```powershell
cmake --preset windows-plamatrix-cuda-release
cmake --build --preset windows-plamatrix-cuda-release --parallel 4
ctest --preset windows-plamatrix-cuda-release
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode stability --iterations 20 --size 96 --require-cuda --output-dir build/tmp/cuda-performance/repeat
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode primitives --iterations 30 --require-cuda
```

该 preset 仅开启 PlaMatrix CUDA，按本机 GPU 编译；`--require-cuda` 会拒绝 CPU 或其他 GPU 后端。诊断工具检查固定输入匹配、整链重复运行、基础算子、高斯滤波和 `--mode compaction` 压缩。当前已切回相邻 PlaMatrix，使用包含公开 ordered_sum 的实现；最新结果见 [PlaMatrix 优化复核](docs/PLAMATRIX_RECHECK.md)。前轮同依赖比较见 [CUDA 调用开销优化](docs/CUDA_CALL_REDUCTION.md)，早期追踪见 [CUDA 性能记录](docs/CUDA_PERFORMANCE.md)。

## 运行

```powershell
.\build\windows-msvc-release\Release\plamatch_cli.exe --help
.\build\windows-msvc-release\Release\plamatch_cli.exe hct first.png second.jpg matches.csv
.\build\windows-msvc-release\Release\plamatch_cli.exe sift first.png second.jpg matches.csv
.\build\windows-msvc-release\Release\plamatch_cli.exe decode first.png decoded.ppm
.\build\windows-msvc-release\Release\plamatch_cli.exe gray first.tif samples.csv
.\build\windows-plamatrix-release\Release\plamatch_cli.exe hct first.tif second.bmp matches.csv --plamatrix
```

示例输入文件由调用者提供。匹配 CSV 默认保留原有七列，包含两端位置行、原图像素坐标和距离。`--details` 追加两端的检测点 ID、来源行、实际描述子行及最近邻距离比。`gray` 输出首行宽高、随后逐行 float 灰度值，用于检查高位深输入。重复运行时输出文件会被覆盖。CLI 默认 CPU，`--execution auto`（兼容别名 `--plamatrix`）同时选择提取与匹配的 Tensor 路径，`--execution gpu` 要求 Tensor 阶段实际使用 GPU。输出分别列出两幅图的提取阶段和匹配阶段设备。库 API 支持内存输入和取消 token。

默认输出原始匹配。启用 `--verify` 后只输出几何内点，找不到模型时仅保留表头。可在匹配命令末尾追加以下选项。

- `--verify h --threshold 1.5 --details` 估计从第一幅图到第二幅图的单应矩阵，适用于平面等场景。
- `--verify f` 估计基础矩阵，适用于未标定的双视图。
- `--verify e fx1 fy1 cx1 cy1 fx2 fy2 cx2 cy2` 估计本质矩阵。将八个参数替换为两相机的像素内参，输入坐标应已去畸变，假定零倾斜。

三种模型的阈值都用像素表示，默认 1.5。H 使用正向投影误差，F/E 使用 Sampson 距离。几何验证始终在 CPU 执行。

### HCT 对比度过滤

`HctOptions::contrastThreshold` 和 CLI 的 `--hct-contrast` 设置保留的最低关键点响应，CPU、Tensor 均支持。默认 0 关闭过滤。取值必须有限且非负。响应为精化后尺度归一化 LoG 绝对值的 3 倍，等于阈值时保留。过滤发生在第一次空间选择前。此选项与几何验证的像素阈值 `--threshold` 独立。新增字段改变了 HctOptions 的结构布局，升级后请重新编译调用方。

例如 `plamatch_cli hct first.png second.png matches.csv --hct-contrast 0.04`。0.04 是测试用值，可能会过滤掉有用的低对比度特征。详见 [HCT 提取对照](docs/HCT_EXTRACTION.md)。

### HCT 提取阶段分析

开启 `PLAMATCH_BUILD_BENCHMARKS` 后，运行 `plamatch_hct_profile cpu 3` 或 `plamatch_hct_profile gpu 3` 分别测量 512、1024、2048 和 4096 四档方图。可在末尾追加单个边长。GPU 模式需要启用 PlaMatrix 并有可用 GPU。阶段计时与总耗时分别采样，详见 [HCT 分阶段对照](docs/HCT_PROFILE.md)。

### 大规模匹配

CPU SIFT 和 RootSIFT 默认并行精确搜索。大图可用 `--sift-checks 512` 或设置 `MatchOptions::siftChecks = 512` 开启近似 KD 树搜索。每个方向的每个查询最多检查 512 个候选，预算覆盖目标集合时该方向使用精确搜索。0 表示默认精确模式，1 无法计算次近距离。近似模式仅支持 CPU，可能改变最近邻、次近邻和 ratio，尤其在噪声较大时。需要复现原有匹配时保留默认值。

多像对 HCT 匹配时，建议为每幅图构造一次 `HctIndex`，在不同像对间复用。Tensor 路径首次使用时自动缓存描述子分组、检测点身份和坐标。使用查表法的后端还会缓存查找表。每个索引只保留最近一次使用的设备副本。可用 `deviceUploadCount()` 查看累计准备次数，用 `clearDeviceCache()` 手动释放设备缓存。释放后再次匹配会重新上传，CPU 索引不受影响。

## 在 C++ 项目使用

安装导出 `PlaMatch::plamatch`；完整消费者位于 [tests/consumer](tests/consumer/CMakeLists.txt)。

```cmake
find_package(PlaMatch CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE PlaMatch::plamatch)
```

公开入口为 `plamatch/image.h`、`plamatch/hct.h`、`plamatch/sift.h` 和 `plamatch/geometry.h`。`extractHct()`/`extractSift()` 返回拥有数据的特征集，`HctIndex` 持有特征和索引供多个像对复用。`matchHct()`/`matchSift()` 返回匹配及阶段统计。错误用标准异常报告，找不到匹配则返回正常空结果。

`Match.first/second` 仍为位置行，HCT 使用检测点的代表行，SIFT 使用方向行。复算 `distance` 时请用 `firstDescriptor/secondDescriptor`，它们指向实际参与匹配的方向行。`ratio` 为胜出方向的最近与次近距离之比。**Match 和 MatchOptions 结构布局已变更，升级时请重新编译调用方。**

```cpp
// a、b 是提取得到的 SIFT 特征集
auto raw = plamatch::matchSift(a, b);
plamatch::GeometryOptions options;
options.model = plamatch::GeometryModel::Homography;
auto verified = plamatch::verifyGeometry(a.keypoints, b.keypoints, raw.matches, options);
```

`verifyGeometry()` 默认估计 F。它先按两端的 `detectorId` 组合去重，保留距离最小的方向，距离相同则保留输入中较早的一项。自建关键点时，请为各物理点分配独立 ID。单独去重可使用 `uniqueDetectorMatches()`。验证成功后，`inliers` 与 `inputIndices` 一一对应，后者指向原始匹配列表。样本不足或无法估计模型时 `success` 为 false。

## GPU 状态

HCT、SIFT/RootSIFT 的尺度空间、候选、亚像素精化、方向、描述子、排名/空间配额和匹配后处理均已接入公开 Tensor API。`PlaMatrixGpu` 要求选中 GPU，无可用设备明确失败；Auto 允许使用 PlaMatrix CPU。

可选的 [Tensor 影像入口](docs/TENSOR_MIGRATION.md#直接传入设备影像) 接受已完成的单波段 Float32 张量，
支持在原设备上直接读取 PlaCV 输出。两个库仍可独立构建。

原有 GrayImage 输入和提取结果由主机 std::vector 拥有，解码、参数/结果校验、常量准备和任务调度仍在 CPU；中间数值不再下载给 CPU 算法。最终特征与匹配按公开 API 回读，动态计数也会同步。PlaMatrix 内部索引检查还可能触发归约和标量回读，不能仅按算法层显式回读估算同步次数。HctIndex 的 CPU 树延迟到首次 CPU 查询构建。

当 PlaMatrix 提供 `PLAMATRIX_TENSOR_DISTANCE_API` 时，CUDA 匹配使用分块双向 Top-2。
HCT 直接统计异或结果的置位数，两个极性组先提交再分组等待。SIFT 直接累加分量差的平方。
CPU、旧版 PlaMatrix 和需要保留单候选填充约定的调用继续使用原组合算子。复测命令见 [Tensor 流水线](docs/TENSOR_MIGRATION.md)。

使用提供 `PLAMATRIX_TENSOR_ORDERING_API` 的 PlaMatrix 时，特征排序在 CPU/CUDA 上使用稳定索引排序，
配额使用前缀扫描，HCT 距离通过 `kthvalue` 取上中位数。旧版安装包仍可使用原有的组合算子。
启用 CUDA 安装包、测试和基准时，CTest 会注册 `PlaMatchCudaRepeatability`。

设备路径使用 Float32，SIFT 与标量 double 计算、严格临界值及并列邻居选择可能有差异。HCT 高斯和 MLDB 用 ordered_sum 保留顺序；新 CUDA 压缩已使旧短掩膜 topk 规避失去收益，当前直接使用 nonzero。性能以实际验证记录为准，小图 GPU 提取仍慢于此前标量 CPU。完整执行边界和测试见 [Tensor 迁移记录](docs/TENSOR_MIGRATION.md)。

此前 Vulkan 测试发现 PlaMatrix 的非零偏移连续视图比较缺陷，已用公开 clone 在设备内规避；[最小复现与修复建议](docs/PLAMATRIX_GPU_VIEW_ISSUE.md) 已记录。无需新增 API，也未修改 PlaMatrix。

## 文档

- [大图与实图基准、传输/显存测量方法](docs/SCALE_BENCHMARK.md)
- [高层 match() 接口设计（草案，尚未实现）](docs/HIGH_LEVEL_MATCH_API_DESIGN.md)
- [算法专属参数与深度学习扩展设计（草案，尚未实现）](docs/MATCH_PARAMETER_DESIGN.md)
- [匹配结果、概率与算法扩展信息设计（草案，尚未实现）](docs/MATCH_RESULT_DESIGN.md)
- [输入预处理、有效域与坐标还原设计（草案，尚未实现）](docs/MATCH_PREPROCESSING_DESIGN.md)
- [实际项目结构与接口](docs/PROJECT_ARCHITECTURE.md)
- [匹配优化测试记录](docs/MATCH_OPTIMIZATION_20261212.md)
- [第二批 SIFT 搜索与 HCT 设备缓存对照](docs/MATCH_SEARCH_CACHE_20261212.md)
- [原算法来源与审阅](docs/ALGORITHM_REVIEW.md)
- [实施状态、验证与后续工作](docs/IMPLEMENTATION_PLAN.md)
- [本轮实际验证记录](docs/VALIDATION.md)
- [Tensor 迁移与 GPU 运行](docs/TENSOR_MIGRATION.md)
- [小图性能优化、基准与剩余瓶颈](docs/SMALL_IMAGE_PERFORMANCE.md)
- [CUDA 性能诊断、重复性与优化边界](docs/CUDA_PERFORMANCE.md)
- [CUDA 调用开销优化与同依赖对比](docs/CUDA_CALL_REDUCTION.md)
- [当前 PlaMatrix 优化后的正确性与性能复核](docs/PLAMATRIX_RECHECK.md)
- [PlaMatrix API 覆盖与优化顺序](docs/PLAMATRIX_REQUIREMENTS.md)

当前大图/实图与默认 HCT 负载结果见 [大图优化报告](docs/SCALE_OPTIMIZATION.md)，库内性能建议见 [PlaMatrix 建议](docs/PLAMATRIX_SCALE_RECOMMENDATIONS.md)。

## PlaCV 与 PlaMatch 的 CUDA 联测

使用本源码构建并安装静态 PlaMatch、启用 CUDA 的 PlaCV 和 PlaMatrix。将三个安装前缀加入
`CMAKE_PREFIX_PATH`，然后在 PlaMatch 根目录执行以下命令。

```sh
cmake -S tests/placv_interop -B build/interop -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/interop --target resident_images pipeline_profile --parallel 1
ctest --test-dir build/interop --output-on-failure
build/interop/pipeline_profile 257 193 35 0 0
build/interop/pipeline_profile 3840 2160 4 0 1
```

`resident_images` 逐项核对主机输入与显存输入的关键点、描述子和匹配结果。
`pipeline_profile` 是可选的 CSV 采样工具，参数依次为宽、高、次数、是否逐次变尺寸、是否记录分段时间。
变尺寸时每次从宽和高中分别减去迭代编号对 13 和 7 的余数。固定随机种子的纹理只覆盖左上角最多 320×256
像素，其余补零，第二幅图平移 (5,3)。两幅图都按完整尺寸计算金字塔。总时间包含上传、归一化、滤波、
HCT、SIFT 和匹配，不含构造输入和初始显存统计。首轮单列，前五轮作预热。额外分段统计通过线程局部
观察器累加本线程的墙钟时间，需使用同一份源代码构建的静态库。分段只覆盖选定操作，不能相加替代总时间。

若 PlaMatrix 头文件提供 `PLAMATRIX_TENSOR_BLOCK_EXTREMA_API`，五层 HCT 体在 CUDA 上直接进行
2×2×2 块极值筛选。CPU 和旧版 PlaMatrix 继续使用原有张量组合路径。
