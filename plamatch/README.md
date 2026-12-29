# PlaMatch

C++20 影像匹配库，当前实现独立的 **HCT** 和 **SIFT / RootSIFT**，以及自行编写的 PNG、JPEG、TIFF、BMP、PBM/PGM/PPM 解码器。

**依赖约束：不使用 OpenCV、libpng、libjpeg、libtiff、zlib 或 stb_image；PlaMatch 内没有 GPU SDK 调用或 GPU 内核。** CPU 库基于 C++20，不引入第三方运行时依赖。x86-64 上的 HCT 会按处理器和操作系统能力选用 AVX-512F 灰度校验、高斯卷积、Laplacian 响应和极值预筛，以及 AVX-512 VPOPCNTDQ 汉明距离内核。CPU SIFT 和 RootSIFT 共用灰度校验、高斯卷积，并支持 AVX-512F 的 DoG 极值预筛和双精度 L2 搜索。可用 `-DPLAMATCH_ENABLE_X86_SIMD=OFF` 关闭这些专用路径。Windows 在检测到两个核心数相同、容量不对称的三级缓存域时，CPU HCT、SIFT 和 RootSIFT 会在并发提取中按影像分配辅助线程。单图可同时使用两个缓存域，中等大小的卷积优先使用大缓存域。`-DPLAMATCH_ENABLE_X3D_SCHEDULING=OFF` 可单独关闭这项调度。可选 PlaMatrix 集成通过公开 Tensor API 执行 HCT/SIFT 的提取、选择、匹配与后处理数值阶段。

## 当前能力

| 模块 | 已实现范围 |
|---|---|
| HCT | LoG、方向分配、498-bit MLDB、空间配额、8-tree/4-branch 索引、双向 ratio、目标唯一性、方向归并、局部一致性 |
| 引导 HCT | CPU / CUDA 双层特征、种子匹配、空间预测、局部双向汉明检索、按方向行去重和局部一致性 |
| SIFT | Gaussian/DoG、多尺度极值、亚像素定位、对比度/边缘过滤、36-bin 方向、128 维描述子、RootSIFT、双向互检 |
| 几何验证 | 可选 CPU RANSAC、局部优化、H/F/E 模型、内点及原始匹配下标 |
| PNG | 自有 DEFLATE/Huffman、五种行过滤、Adam7；灰度/调色板/RGB/Alpha，合法的 1/2/4/8/16-bit 组合 |
| JPEG | 自有 Huffman、顺序/渐进 DCT 扫描、restart、IDCT；8-bit 灰度、RGB/YCbCr，常见色度采样 |
| TIFF | 灰度/调色板/RGB、unsigned 1/2/4/8/16-bit 合法组合；strip/tile、chunky/planar、大小端、Classic/BigTIFF；无压缩、LZW、Deflate、PackBits、8-bit JPEG；整数水平 predictor |
| BMP | 常见 DIB；1/4/8-bit 调色板、16/24/32-bit、上下方向、RGB bitfields、RLE4/RLE8 |
| PBM/PGM/PPM | P1–P6，ASCII/二进制、注释；PGM/PPM maxval 1–65535 |
| PlaMatrix | Tensor 尺度/精化/方向/描述子/配额及匹配后处理；报告实际设备，支持 GPU 强制模式 |

HCT 提取器复用了 PlaScan 中用户自有算法的 CPU 数学实现。坐标统一为左上像素中心 `(0,0)`。此版本不承诺与旧工程逐位一致。匹配后可在 CPU 上执行 F/H/E 几何验证。像对预选和多视图 SfM 由上层处理。

`loadImage()` 输出 RGB8；`loadGrayImage()` 对 TIFF/PGM/PPM 的 unsigned 16-bit 直接归一化为 float，供特征提取使用，避免先量化到 8-bit。JPEG 灰度解码保留 RGB8 的逐通道舍入和灰度加权，省去完整的 RGB 中间图。PNG 当前仍经 RGB8。Alpha 丢弃且不合成背景。TIFF 读取首页和原始栅格，GeoTIFF 可读取支持编码的像素，不解析投影或地理参考。特殊影像格式后续按实际数据需求加入。所有子格式限制见 [解码与 API 边界](docs/PROJECT_ARCHITECTURE.md)。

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

示例输入文件由调用者提供。HCT 和 SIFT 命令并行读取两张输入图，输出顺序与参数顺序一致。匹配 CSV 默认保留原有七列，包含两端位置行、原图像素坐标和距离。`--details` 追加两端的检测点 ID、来源行、实际描述子行及最近邻距离比。`gray` 输出首行宽高、随后逐行 float 灰度值，用于检查高位深输入。重复运行时输出文件会被覆盖。CLI 默认 CPU，`--execution auto`（兼容别名 `--plamatrix`）同时选择提取与匹配的 Tensor 路径，`--execution gpu` 要求 Tensor 阶段实际使用 GPU。输出分别列出两幅图的提取阶段和匹配阶段设备。库 API 支持内存输入和取消 token。

默认输出原始匹配。启用 `--verify` 后只输出几何内点，找不到模型时仅保留表头。可在匹配命令末尾追加以下选项。

- `--verify h --threshold 1.5 --details` 估计从第一幅图到第二幅图的单应矩阵，适用于平面等场景。
- `--verify f` 估计基础矩阵，适用于未标定的双视图。
- `--verify e fx1 fy1 cx1 cy1 fx2 fy2 cx2 cy2` 估计本质矩阵。将八个参数替换为两相机的像素内参，输入坐标应已去畸变，假定零倾斜。

三种模型的阈值都用像素表示，默认 1.5。H 使用正向投影误差，F/E 使用 Sampson 距离。几何验证始终在 CPU 执行。

### 引导 HCT

在 C++ 中包含 `<plamatch/guided_hct.h>`。同一场景按照片顺序复用一个 `GuidedHctBuilder`。提取完成后可并发读取索引，匹配不同像对。提取和匹配分别选择设备，默认都使用 CPU。以下示例显式要求 CUDA。

```cpp
plamatch::GuidedHctBuilder builder;
plamatch::GuidedHctOptions extraction;
extraction.execution = plamatch::Execution::PlaMatrixGpu;
plamatch::MatchOptions matching;
matching.execution.execution = extraction.execution;
auto first = builder.extract(firstGray, extraction);
auto second = builder.extract(secondGray, extraction);
auto pair = plamatch::matchGuidedHct(first, second, matching);
for (const auto& m : pair.expanded.matches) {
    const auto& a = first.detail.keypoints[m.first];
    const auto& b = second.detail.keypoints[m.second];
    // 将两端的方向行 ID 和像素观测交给轨迹构建器。
}
```

`pair.seeds` 来自普通 `matchHct` 种子匹配，行号属于 `seeds.features()`。种子匹配不足 10 对时，扩展结果为空。扩展时每个极性分组的局部搜索至少需要 256 个候选。对特征很少的照片可选用普通 HCT。`pair.expanded` 的行号只对应 `detail`，相同像素的不同方向允许有独立行。

```powershell
plamatch_cli guided-hct a.jpg b.jpg matches.csv --execution gpu --details
plamatch_cli guided-batch all.csv a.jpg b.jpg c.jpg d.jpg --execution gpu --details
```

CUDA 版需要启用 `PLAMATCH_WITH_PLAMATRIX`，并使用带有 `hct_guided.h` 的 CUDA 版 PlaMatrix。显式要求 GPU 时，设备不可用会报错。`--execution auto` 使用 PlaMatrix 默认设备，当前引导算子支持 CPU 和 CUDA。命令行分别报告提取、种子检索和引导扩展设备。参见[构建、执行范围和实测结果](docs/GUIDED_HCT_GPU.md)。

### 引导 HCT 批量匹配

`guided-batch` 按输入顺序提取一次，分块处理全部无序像对。输出在普通匹配列之前增加 `first_image,second_image`，图像序号从 0 开始。无匹配的像对不写数据行。C++ 可只传入需要匹配的像对。

```cpp
std::vector<plamatch::GuidedHctIndex> levels;
for (const auto& path : paths)
    levels.emplace_back(builder.extract(plamatch::loadGrayImage(path), extraction));
const std::array<std::size_t, 2> edges[]{{0, 1}, {0, 2}, {1, 2}};
auto results = plamatch::matchGuidedHctBatch(levels, edges, matching);
for (const auto& level : levels) level.clearDeviceCache();
```

上例复用上文的 `builder`、`extraction` 和 `matching`，需要至少三张输入。返回顺序与像对顺序一致，支持重复、反向和自匹配。第四个参数 `maxInFlight` 默认为 6，取值为 1 到 16，设为 1 可关闭重叠调度。CUDA 提取默认同时预装种子、细节描述子及网格索引。`preloadDeviceDetail = false` 将两层缓存准备分别延后至首次种子匹配和首次实际扩展。大场景可分批传入像对，处理完一张影像的所有像对后调用 `clearDeviceCache()` 释放它的种子和细节缓存。详见[预装、空间预测与批量测试](docs/GUIDED_HCT_SPATIAL.md)和[上一轮显存常驻对照](docs/GUIDED_HCT_BATCH.md)。

### HCT 对比度过滤

`HctOptions::contrastThreshold` 和 CLI 的 `--hct-contrast` 设置保留的最低关键点响应，CPU、Tensor 均支持。默认 0 关闭过滤。取值必须有限且非负。响应为精化后尺度归一化 LoG 绝对值的 3 倍，等于阈值时保留。过滤发生在第一次空间选择前。此选项与几何验证的像素阈值 `--threshold` 独立。新增字段改变了 HctOptions 的结构布局，升级后请重新编译调用方。

例如 `plamatch_cli hct first.png second.png matches.csv --hct-contrast 0.04`。0.04 是测试用值，可能会过滤掉有用的低对比度特征。详见 [HCT 提取对照](docs/HCT_EXTRACTION.md)。

### HCT 提取阶段分析

开启 `PLAMATCH_BUILD_BENCHMARKS` 后，运行 `plamatch_hct_profile cpu 3` 或 `plamatch_hct_profile gpu 3` 测量 512、1024、2048 和 4096 四档方图。`gpu` 使用 GPU 提取与 CPU 匹配，`gpu-match` 同时启用 GPU 匹配。两个模式都需要启用 PlaMatrix 并有可用 GPU。总耗时只统计单张图的提取，阶段耗时单独采样。追加单个边长可让一个进程只测一档，例如 `plamatch_hct_profile gpu 5 4096`。CPU 可指定到 8192，例如 `plamatch_hct_profile cpu 3 8192`。只有单档 CUDA 进程报告活跃 Tensor 的显存峰值。

用同一版统计程序分别链接新旧库后，运行 `python benchmarks/compare_hct.py --before old.exe --after new.exe --output results --repeat 5`。脚本按旧、新、新、旧顺序运行每档，排除预热，对比特征、匹配记录和显存，保留原始 CSV。使用 `--mode gpu-match` 核对完整 GPU 路径，使用 `--mode cpu` 核对默认 CPU 路径。每个进程只计一次匹配，`--rounds` 指定交替测量组数。详见 [HCT 分阶段对照](docs/HCT_PROFILE.md)。

每个进程在最后一轮提取后匹配一次。追加 `--rounds 3` 可让每版每档采集六次匹配耗时。匹配总时间含两个 HctIndex 的构造、检索、局部过滤和结果导出。`search_ms`、`local_ms` 为设备匹配内部计时。

### CPU SIFT 和 RootSIFT

继续使用 `extractSift()` 和 `matchSift()`。设置 `SiftOptions::rootSift = true` 可提取 RootSIFT。两者共用高斯金字塔、DoG 检测和并行方向分配。默认保留响应最强的 4,000 个方向行，`maxKeypoints = 0` 保留全部方向。描述子只为入选方向计算。支持 AVX-512F 的 CPU 可并行计算多行精确 L2 距离，仍按原维度顺序逐项累加 double。

使用默认尺度参数时，支持 AVX-512F 的 CPU 在大图上分块连续计算高斯层和 DoG，直接用刚生成的行筛选三个尺度的极值。每个八度独立选择路径。小图、较宽的卷积核、其他尺度间隔数及无 AVX-512F 的环境沿用分带实现。无需修改调用参数。

多幅图像可由多个调用线程独立提取。支持的 Windows 双 CCD 主机为 HCT 和 SIFT 共同分配计算资源。两类算法的空闲缓存独立，SIFT 与 RootSIFT 共用一份。用 `setSiftWorkspaceCacheLimit(bytes)` 调整上限或传 0 禁用跨图复用，用 `clearSiftWorkspaceCache()` 清理空闲内存。默认上限及平台条件见下文。

启用 `PLAMATCH_BUILD_BENCHMARKS` 后，用 `plamatch_sift_cpu --size 2048 --images 8 --workers 4 --repeat 3` 测试并发提取，追加 `--root` 测试 RootSIFT。静态构建可追加 `--stages`，记录每图尺度空间与检测、选点、方向、描述子的平均耗时。参见 [大图高斯与 DoG 对照实验](docs/SIFT_CPU_SCALE.md) 和 [第一轮 CPU 优化](docs/SIFT_CPU.md)。

### 大规模匹配

CPU SIFT 和 RootSIFT 默认并行精确搜索。大图可用 `--sift-checks 512` 或设置 `MatchOptions::siftChecks = 512` 开启近似 KD 树搜索。每个方向的每个查询最多检查 512 个候选，预算覆盖目标集合时该方向使用精确搜索。0 表示默认精确模式，1 无法计算次近距离。近似模式仅支持 CPU，可能改变最近邻、次近邻和 ratio，尤其在噪声较大时。需要复现原有匹配时保留默认值。

支持 AVX-512F 且查询量足够时，KD 树会按叶节点批量计算距离，保持原有分支访问顺序与候选预算。双向搜索可并行建树，转置叶节点的额外存储合计最多 32 MiB。可用 `plamatch_sift_cpu --size 2048 --checks 512` 对照默认精确搜索的耗时和匹配点数。

默认 CPU 的 HCT 在每个极性组内按行并行查询最近和次近描述子，最多使用 8 个工作线程。所有分区完成后统一检查目标唯一性，按原行序合并结果。小集合按工作量减少线程数。

多像对 HCT 匹配时，建议为每幅图构造一次 `HctIndex`，在不同像对间复用。Tensor 路径首次使用时自动缓存描述子分组、检测点身份和坐标。使用查表法的后端还会缓存查找表。每个索引只保留最近一次使用的设备副本。可用 `deviceUploadCount()` 查看累计准备次数，用 `clearDeviceCache()` 手动释放设备缓存。释放后再次匹配会重新上传，CPU 索引不受影响。

## 在 C++ 项目使用

安装导出 `PlaMatch::plamatch`；完整消费者位于 [tests/consumer](tests/consumer/CMakeLists.txt)。

```cmake
find_package(PlaMatch CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE PlaMatch::plamatch)
```

公开入口为 `plamatch/image.h`、`plamatch/hct.h`、`plamatch/guided_hct.h`、`plamatch/sift.h` 和 `plamatch/geometry.h`。`extractHct()`/`extractSift()` 返回拥有数据的特征集，`HctIndex` 持有特征和索引供多个像对复用。`matchHct()`/`matchSift()` 返回匹配及阶段统计。错误用标准异常报告，找不到匹配则返回正常空结果。

`Match.first/second` 仍为位置行，HCT 使用检测点的代表行，SIFT 使用方向行。复算 `distance` 时请用 `firstDescriptor/secondDescriptor`，它们指向实际参与匹配的方向行。`ratio` 为胜出方向的最近与次近距离之比。**Match 和 MatchOptions 结构布局已变更，升级时请重新编译调用方。**

```cpp
// a、b 是提取得到的 SIFT 特征集
auto raw = plamatch::matchSift(a, b);
plamatch::GeometryOptions options;
options.model = plamatch::GeometryModel::Homography;
auto verified = plamatch::verifyGeometry(a.keypoints, b.keypoints, raw.matches, options);
```

`verifyGeometry()` 默认估计 F。它先按两端的 `detectorId` 组合去重，保留距离最小的方向，距离相同则保留输入中较早的一项。自建关键点时，请为各物理点分配独立 ID。单独去重可使用 `uniqueDetectorMatches()`。验证成功后，`inliers` 与 `inputIndices` 一一对应，后者指向原始匹配列表。样本不足或无法估计模型时 `success` 为 false。

### 批量读取与边读边提取

要保留整批像素，可调用 `loadImages(paths)` 或 `loadGrayImages(paths)`。两者都按输入顺序返回，支持不同尺寸、不同格式和重复路径。只需特征时，可用 `forEachGrayImage` 逐图处理。工作线程可以复用回调未移走的灰度缓冲区，因此不要在回调结束后继续访问该图像的引用或像素指针。

```cpp
#include <plamatch/sift.h>

std::vector<plamatch::SiftFeatures> readAndExtract(
    std::span<const std::filesystem::path> paths, std::stop_token stop = {})
{
    plamatch::ImageBatchOptions batch;
    batch.workers = 4;
    batch.cancellation = stop;
    plamatch::SiftOptions sift;
    sift.execution.cancellation = stop;
    std::vector<plamatch::SiftFeatures> result(paths.size());
    plamatch::forEachGrayImage(paths, [&](std::size_t i, const plamatch::GrayImage& gray)
    {
        result[i] = plamatch::extractSift(gray, sift);
    }, batch);
    return result;
}
```

回调可并发、乱序执行。示例预分配结果，按原始下标写入互不重叠的元素。设置 `sift.rootSift = true` 即可使用 RootSIFT。HCT 也可以在回调里调用 `extractHct`。`workers` 限制同时处理的文件数，包含回调。默认 0 表示自动选择，最多 8 路，设为 1 可串行处理文件。单次提取内部仍可能使用多个线程。

`batch.decode` 的像素、输入字节和工作区限额独立应用于每张图。批量读取在文件之间、调用回调之前检查取消状态。正在进行的单次解码会先结束。所有工作线程退出后再向调用方抛出异常，已执行的回调不会回滚。调用者应自行同步共享状态，若要在回调后保留像素，可用 `GrayImage&&` 接收并移走图像。

在 Ryzen 9 9950X3D 上批量读取并提取 CPU SIFT，可从默认的 8 路开始。444 张 6000×4000 航片的同轮复测中，8、12 和 16 路的中位耗时分别为 23.94、23.05 和 22.82 秒，12 路比 16 路少用约 358 MiB 峰值内存。对于 8 张 8192×8192 JPEG，4 路与 8 路均约 1.8 秒，4 路少用约 921 MiB。不同负载下的耗时会波动，可按图像尺寸和可用内存选择并发数。

[各分辨率与并发数的最新对照](docs/SIFT_PIPELINE.md) · [上一轮 JPEG 与批量读取](docs/JPEG_BATCH.md) · [公开接口](include/plamatch/image.h) · [从文件开始计时的基准](benchmarks/image_batch.cpp)

### CPU HCT 的批量提取与内存

在不同调用线程上对独立图像执行 `extractHct` 即可。符合条件的 Windows 双 CCD 主机自动调节同一时刻在建的金字塔数量，各调用仍按原 API 同步返回。调度只临时调整辅助线程的亲和性。进程或调用线程已有 CPU 集合或亲和性限制时保留系统调度。普通提取和 Guided HCT 共用这项调度，Guided 的建索引顺序仍遵循 `GuidedHctBuilder` 的约定。

CPU 提取会复用已经空闲的金字塔和行缓冲。HCT 和 SIFT 各自最多保留 8 套。每份缓存的默认预算在 Windows 上为物理内存的 1/32，最高 2,176 MiB，其他平台为 256 MiB。这个预算只约束空闲工作区，不包含输入、输出、运行中的金字塔和分配器开销。

- `plamatch::clearHctWorkspaceCache()` 释放当前空闲工作区，返回释放的有效载荷字节数。正在计算的图像不受影响。
- `plamatch::setHctWorkspaceCacheLimit(bytes)` 更新进程内的预算并返回旧上限。设为 0 可关闭跨图复用。常驻程序可以在一批影像全部完成后清理，或按可用内存调小预算。

CPU HCT 的单图提取、匹配和 1/2/4/8 路并发结果见[金字塔工作区与双 CCD 调度](docs/HCT_CPU_CONCURRENT.md)，覆盖 512×512 到 8192×8192。另有[单图 CSV](docs/HCT_CPU_CONCURRENT.csv)和[并发 CSV](docs/HCT_CPU_BATCH.csv)。此前的对照包括 [CPU 高斯卷积缓存、方向分配与 MLDB](docs/HCT_CPU_CACHE.md)、[大图高斯金字塔与 Laplacian 检测](docs/HCT_CPU_LARGE_SCALE.md)、[CPU 高斯金字塔与八树近似搜索](docs/HCT_CPU_PYRAMID_FOREST.md)、[CPU 方向分配和 MLDB 并行化](docs/HCT_CPU_ORIENTATION_MLDB.md)、[高斯金字塔、Laplacian 与匹配调度](docs/HCT_PYRAMID_SCHEDULING.md)和 [Hamming 与双向 Top-2](docs/HCT_HAMMING_TOP2.md)。

## GPU 状态

HCT、SIFT/RootSIFT 的尺度空间、候选、亚像素精化、方向、描述子、排名/空间配额和匹配后处理均已接入公开 Tensor API。`PlaMatrixGpu` 要求选中 GPU，无可用设备明确失败；Auto 允许使用 PlaMatrix CPU。

可选的 [Tensor 影像入口](docs/TENSOR_MIGRATION.md#直接传入设备影像) 接受已完成的单波段 Float32 张量，
支持在原设备上直接读取 PlaCV 输出。两个库仍可独立构建。

原有 GrayImage 输入和提取结果由主机 std::vector 拥有。解码、参数和结果校验、常量准备及任务调度仍在 CPU。HCT 先检查图像和掩码的尺寸及存储。支持范围归约的 CUDA 后端对不少于 65,536 像素的输入在上传后检查有限值和 [0,1] 范围。最终特征与匹配按公开 API 回读，HCT 在组装公开结果时还原原图坐标与同一检测点的首行编号。动态计数和 PlaMatrix 内部索引检查仍可能同步。HctIndex 的 CPU 树延迟到首次 CPU 查询构建。

当 PlaMatrix 提供 `PLAMATRIX_TENSOR_DISTANCE_API` 时，CUDA 匹配使用分块双向 Top-2。
HCT 直接上传每行 64 字节的 MLDB，两个极性组先提交再分组等待。支持 64 字节专用内核的 PlaMatrix 在同一个距离块上选取行、列两组最近邻。SIFT 直接累加分量差的平方。
CPU、旧版 PlaMatrix 和需要保留单候选填充约定的调用继续使用原组合算子。复测命令见 [Tensor 流水线](docs/TENSOR_MIGRATION.md)。

新版 PlaMatrix 在 CUDA 上连续生成一组高斯层，分块计算 Laplacian 响应并直接选择极值。提供 `hct_matching.h` 时，HCT 在设备上统一处理比值、目标冲突、方向去重与排序。`nearest_xy` 计算局部筛选所需的十个二维近邻，邻域交集按行处理。旧版依赖沿用对应的组合算子。

默认 CPU 路径按条带计算高斯层，循环保留检测所需的四行响应。局部匹配复用前十个邻居中的第五距离。邻居缓存限为 16 MiB，超出时分两轮查询。

使用提供 `PLAMATRIX_TENSOR_ORDERING_API` 的 PlaMatrix 时，特征排序在 CPU/CUDA 上使用稳定索引排序，
配额使用前缀扫描，HCT 距离通过 `kthvalue` 取上中位数。旧版安装包仍可使用原有的组合算子。
启用 CUDA 安装包、测试和基准时，CTest 会注册 `PlaMatchCudaRepeatability`。

设备路径使用 Float32，SIFT 与标量 double 计算、严格临界值及并列邻居选择可能有差异。提供 `hct_selection.h` 和 `hct_pyramid.h` 的 PlaMatrix 可在 CUDA 上按网格配额筛选并跨层生成方向直方图和 MLDB。方向分配每批最多处理 65,536 个候选点，跨批保留行序。其他后端及旧版依赖保留组合算子路径。完整执行边界和测试见 [Tensor 迁移记录](docs/TENSOR_MIGRATION.md)。

此前 Vulkan 测试发现 PlaMatrix 的非零偏移连续视图比较缺陷，已用公开 clone 在设备内规避；[最小复现与修复建议](docs/PLAMATRIX_GPU_VIEW_ISSUE.md) 已记录。无需新增 API，也未修改 PlaMatrix。

## 文档

- [CPU SIFT 和 RootSIFT 的灰度解码、特征提取和精确匹配实测](docs/SIFT_PIPELINE.md)
- [JPEG 解码、批量读取和并发 SIFT 实测](docs/JPEG_BATCH.md)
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
