# PlaCV

面向行星影像的轻量 C++20 影像读写和基础处理库。默认 CPU 库仅依赖 C++ 标准库；可选 CUDA 后端使用 PlaMatrix 公开 Tensor。OpenCV、GDAL、libpng、libjpeg、libtiff、zlib 不参与构建。测试统一使用 PlaTest 0.3，仅作为测试依赖，不传递到核心库及其安装包。

当前提供同步读写、元数据、像素存储、基础处理、几何变换和高斯金字塔，以及部分算子的 GPU 实现。
读取、容器、ROI、处理和统计的统一调用方式见 [API 使用指南](docs/API_GUIDE.md)。

## 基本接口

```cpp
#include <placv/placv.h>

// 只解析头信息，不分配整幅影像的像素缓冲。
const auto info = placv::readImageInfo("terrain.tif");

// 保留原始采样精度；不自动转为 8 位或归一化到 [0,1]。
auto image = placv::readImage("terrain.tif");
if (image.pixelType() == placv::PixelType::UInt16)
{
    const auto value = image.at<std::uint16_t>(0, 0);
}

// 直接读取窗口；坐标是原始影像中的列、行、宽、高。
auto tile = placv::readImageWindow("terrain.tif", {100, 200, 512, 512});

// 借用已有像素，不复制；view 的使用期限不能超过 image 的存储寿命。
auto roi = image.view({10, 10, 64, 64});

// 自己创建影像，并直接借用一行像素。
placv::Image canvas(640, 480, placv::PixelType::Float32);
auto row = canvas.row<float>(0);

// 重复读取同一文件时，复用头信息和文件句柄。
placv::ImageReader reader("terrain.tif");
auto first = reader.readWindow({0, 0, 256, 256});
auto second = reader.readWindow({256, 0, 256, 256});
```

示例假设影像尺寸足以容纳指定区域；实际调用应先根据 `ImageInfo` 检查范围。

## 基础处理

公开接口见 `include/placv/imgproc.h`，聚合头 `placv/placv.h` 已包含它。
已实现类型转换、通道拆合、RGB/灰度转换、算术与位运算、阈值/Otsu/自适应阈值、通用直方图、均衡/CLAHE、逐波段统计与归一化、均值/中值/高斯滤波、形态学、Sobel、缩放/翻转、remap、仿射/透视变换和高斯金字塔。
具体参数、数值和边界约定见 [API 使用指南](docs/API_GUIDE.md)。
批处理支持readImage(path,destination)、split(source,span<Image>)、upload(source,GpuImage&)及download(source,Image&)复用，reader与窗口读取同样支持。匹配布局保留像素/显存；工作缓冲另计，复用IO晚期失败可能部分写入并清空元数据。
逐点算术只匹配尺寸、类型和波段，不因颜色标签不同拒绝。histogram提供UInt8/UInt16逐值计数及八类型显式范围计数；thresholdOtsu(source, destination)同时返回实际阈值。GPU传输/算子的最后一个可选参数统一为GpuContext，仍同步完成。
尺寸算子统一用`Size{width,height}`；加权使用`addWeighted(left,right,{alpha,beta,gamma})`，Sobel使用`SobelOptions`，remap/warp共用`WarpOptions`。仿射与透视为具名变换类型，提供identity/inverse/compose；多影像输入统一先列输入再放输出。

```cpp
// 例：读取单波段地形影像，保留浮点精度，计算平滑后的梯度幅值。
auto source = placv::readImage("terrain.tif");
auto pixels = placv::convertTo(source, placv::PixelType::Float32);
auto smooth = placv::gaussianBlur(pixels, 5, 1.2);
auto gx = placv::sobel(smooth, 1, 0);
auto gy = placv::sobel(smooth, 0, 1);
auto strength = placv::magnitude(gx, gy);
auto display = placv::normalizeMinMax(strength, 0, 255, placv::PixelType::UInt8);
placv::Image mask = placv::thresholdMask(display, 64);
const auto selected = placv::countNonZero(mask);

// 多幅同布局影像重复处理时，输出对象放在循环外即可复用像素内存。
placv::Image buffer;
placv::gaussianBlur(pixels, buffer, 5, 1.2); // 自动准备输出。
placv::gaussianBlur(pixels, buffer, 5, 1.2); // 布局相同，复用已有像素缓冲。
```

算子直接接受具名 `Image`（仅借用像素，不复制），也支持非连续ROI视图。同步返回值形式还接受临时Image，例如 `placv::gaussianBlur(placv::readImage("terrain.tif"), 5, 1.2)`；仅在函数调用内借用，不放开临时对象的视图/span获取。
返回值接口产生独立存储；主要处理算子提供 `Image&` 输出重载，自动创建所需布局、复用匹配存储，并在成功时清空输出元数据。
需要写入指定 ROI 时显式传入预先准备的 `ImageView`，该接口不修改持有者元数据。输入输出不能重叠。
普通算子不自动应用scale/offset或排除NoData；返回结果元数据为空。含无效值的影像进入滤波/重采样前由调用方处理，事后掩码不能防止邻域污染。
掩码统一单波段UInt8、0/非零，生成0/255；`validMask(image)`从逐波段NoData与NaN/Inf提取整像素有效性，`thresholdMask(image, value)`生成单波段阈值掩码。普通`threshold`保留原类型。
整数输出饱和并按半值远离零舍入；统计可以显式传入掩码和 NoData。
高斯滤波使用有限行缓存，归一化只计算所需极值；工作内存约定见 API 指南。尚未进行与 OpenCV 的性能比较。

## 新增处理、写出与 GPU

```cpp
// gray 为单波段 UInt8/UInt16 影像；16位不经过8位中转。
placv::Image gray = placv::readImage("gray.tif");
placv::Image enhanced = placv::clahe(gray, 2, 8, 8);
placv::Image mask = placv::thresholdMask(enhanced, placv::otsuThreshold(enhanced));
placv::Image cleaned = placv::morphology(mask, placv::MorphOperation::Open);
std::vector<placv::Image> pyramid = placv::buildGaussianPyramid(gray, 5);
placv::writeImage("cleaned.tif", cleaned);

// 启用了 CUDA 且设备可用时，连续处理保持影像驻留设备。
placv::GpuImage device = placv::upload(gray);
placv::GpuImage smooth = placv::gaussianBlur(device, 5, 1.2);
placv::GpuImage half = placv::pyrDown(smooth);
placv::Image result = placv::download(half);
placv::writeImage("half.tif", result);
```

写出支持 PNG、JPEG、TIFF/BigTIFF、BMP、PNM、PFM 和 RAW。TIFF/RAW 保留全部八种采样类型；PNG 保留 UInt8/UInt16，JPEG 仅支持8位灰度/RGB且有损，其他不兼容类型报错。
PNG 使用无压缩 stored Deflate，TIFF 使用不压缩条带。`writeImage(path, image)` 默认将 Image 中的 GeoTIFF 坐标变换、CRS键、RPC、GDAL元数据和NoData写回TIFF/BigTIFF；窗口读取自动调整空间定位。写出覆盖文件，失败可能留下部分文件。
视图没有元数据，写出ROI时须通过 `ImageWriteOptions::metadata` 显式提供裁剪后的描述；像素处理与GPU传输仍不自动传播元数据。具体示例见 [地理信息读写](docs/API_GUIDE.md#地理信息读写)。

GPU 当前支持类型转换、阈值、均值/高斯滤波、缩放、remap、仿射/透视变换、pyrDown 和金字塔构建。
中值、形态学、位运算、直方图方法、Sobel、pyrUp 和文件 IO 当前使用 CPU 接口。
所有 GPU 调用同步完成，显式传输、明确报错；不自动回退 CPU。完整类型、参数、边界与内存约定见 [API 指南](docs/API_GUIDE.md)。

CUDA 安装包另外提供 [共享灰度 Tensor 的接口](docs/API_GUIDE.md#共享灰度-tensor)。
单波段 Float32 影像可直接交给 PlaMatch，两个库必须使用同一份 PlaMatrix。

## 数据与所有权

- `ImageInfo` 保存宽、高、波段数、`PixelType` 和 `ColorModel`，检查尺寸、类型、颜色模型与字节数溢出。
- `Image` 拥有经正确对齐和初始化的像素对象；禁止隐式拷贝；clone()显式深复制像素及元数据，移动后源对象为空。
- 类型包括 UInt8、Int8、UInt16、Int16、UInt32、Int32、Float32、Float64。
- 存储统一为本机字节序、左上角原点、从上到下、逐像素波段交错（HWC）。RGB 顺序为 RGB，不是 BGR。
- `ImageView` 可写，`ConstImageView` 只读；ROI 保留父影像的行间距。`row<T>()` 不包含行间隙，不能把非连续 ROI 当作一个连续数组访问。
- 通过 `samples<T>()`、`at<T>()` 访问时检查类型；没有隐式转换。临时 `Image` 的 `at<T>()` 返回值，禁止从临时 `Image` 借用 span 或 view。
- `ImageMetadata` 保存来源路径、格式、可选的逐波段 NoData、scale/offset、单位、名称及字符串属性。元数据中的标定参数不会自动作用于像素，NoData 不会自动生成掩码。
- `setMetadata()` 要求波段元数据为空或与影像波段数一致。

## 读取格式与边界

根据文件签名识别格式，不依赖扩展名。TIFF 和多幅 PNM 默认读取第一幅影像。TIFF 可用 readTiffOverviews 和 ImageReadOptions::tiffOverview 选择降采样目录，也可用 buildTiffPyramid 生成分块 PackBits BigTIFF 缓存，详见 [使用指南](docs/API_GUIDE.md#tiff-概览与磁盘金字塔)。

| 格式 | 当前支持 |
| --- | --- |
| PBM/PGM/PPM | P1–P6，ASCII/二进制；PGM/PPM 原始 UInt8/UInt16；二进制 16 位按大端解析 |
| PFM | PF/Pf，RGB/灰度 Float32，大小端及倒序行；scale 绝对值记录在波段元数据中，像素保持原值 |
| BMP | Windows DIB 头，不压缩的 8 位调色板、24/32 位 BGR；行填充、正负高度；32 位 BI_RGB 的保留字节不作为 alpha |
| PNG | 1/2/4/8/16 位的合法灰度、RGB、调色板及 alpha 组合；五种滤波、Adam7、tRNS；CRC/Adler 校验；16 位保留为 UInt16 |
| JPEG | 8 位灰度/RGB/YCbCr，Huffman 顺序式和渐进式 DCT，采样恢复及重启标记 |
| TIFF/BigTIFF | 大小端、strip/tile、交错/分波段；UInt8/16/32、Int8/16/32、Float32/64；1/2/4 位单波段及调色板；无压缩/LZW/Deflate/PackBits；整数水平 predictor 2 |
| RAW | 用户指定尺寸、类型、大小端、头偏移、行/波段字节间距；BIP/BSQ/BIL；读取后统一为 HWC |

明确限制：

- PNG 格式本身没有 32 位整数或 Float32 采样；此类影像使用 TIFF、PFM 或 RAW。低于 8 位的 PNG/TIFF 灰度采样展开为 UInt8，保留原始数值范围；PBM 的黑白位展开为 0/255。
- PNG 调色板展开为 RGB/RGBA UInt8，TIFF 调色板展开为 RGB UInt16，以保留 16 位颜色表精度。
- TIFF 原始 WhiteIsZero 采样不会自动反色；`tiff.photometric` 属性记录解释方式。alpha 保留原值，关联性记录在 `tiff.alpha`。
- 当前 TIFF 要求 Orientation=1、FillOrder=1、相同波段类型及位深；不支持 JPEG/CCITT 压缩、浮点 predictor 3、任意多页选择及自动处理其他朝向。
- JPEG 不支持 12/16 位、无损、算术编码或 CMYK/YCCK。JPEG 解码结果可能与其他实现有少量舍入差异。
- 不执行 EXIF 自动旋转、ICC/gamma 色彩变换、辐射标定或坐标重投影；GeoTIFF按原始标签保存坐标/CRS及RPC，不查询EPSG或归一化轴序。不解析PDS/ISIS、外部世界文件或aux.xml；RAW可在调用方已知布局时读取未压缩标量栅格。
- PNG/APNG 仅读取默认静态图像，不提供动画帧 API。
- 不支持上述范围之外的压缩、打包 RAW（如 10/12 位紧凑数据）或格式变体，遇到时返回错误。

### RAW 示例

```cpp
placv::ImageReadOptions options;
options.raw = placv::RawImageOptions{};
options.raw->info = {4096, 2048, 1, placv::PixelType::Float32, placv::ColorModel::Gray};
options.raw->byteOrder = placv::ByteOrder::LittleEndian;
options.raw->layout = placv::RawLayout::BandSequential;
options.raw->dataOffset = 1024;

auto image = placv::readImage("terrain.raw", options);
```

## 窗口、预算与错误

RAW、二进制 PNM、PFM、BMP 按行定位窗口；TIFF 只解压与窗口相交的 strip/tile。ASCII PNM 需要扫描窗口之前的文本采样。
PNG/JPEG 当前先解整图再裁剪，整图也必须满足解码预算；不能依靠小窗口绕过其整图内存开销。

`ImageReadOptions` 默认限制输出像素缓冲 512 MiB、文本/目录头处理预算 1 MiB、单个编码缓冲/ASCII 扫描 512 MiB、工作数据缓冲 1 GiB。
可按实际数据调整；对 TIFF，输入缓冲限制针对每个编码块，不限制可定位的整个文件大小。
预算覆盖相应数据缓冲，不是进程 RSS 硬上限；容器管理开销、部分小元数据和固定算法栈空间另计。
`readImageInfo()` 不受输出像素预算限制，但仍校验布局、可定位的数据范围和头信息预算；它不保证压缩像素流可解码。

文件失败抛出 `ImageReadError`，可通过 `code()` 和 `path()` 获得错误类别和源路径。信息字符串中的路径为 UTF-8。
非法窗口抛RangeError，像素类型不匹配抛ArgumentError，移动后的reader抛StateError。库主动诊断的错误统一继承Error，可按category()分类；读写继承IoError并共享IoErrorCode。标准库分配异常仍可能传播；完整约定见API指南。
读取失败不向调用方交付部分影像。同一个 `ImageReader` 不支持并发调用；独立 reader 可分别读取。

## 构建与验证

要求 C++20 编译器、CMake 3.25+、Ninja。默认启用测试，需要先安装 PlaTest 0.3，并通过 `CMAKE_PREFIX_PATH` 指定安装前缀；只构建库可指定 `-DPLACV_BUILD_TESTS=OFF`，无需 PlaTest。Windows 在已初始化 MSVC x64 的终端中运行。
日常开发使用以下正式 preset；agent 的实验与一次性验证按 `AGENTS.md` 用 `-B` 指定项目根目录 `tmp/` 下的独立构建树。

```powershell
cmake --preset windows-msvc-release -DCMAKE_PREFIX_PATH="<PlaTest安装前缀>"
cmake --build --preset windows-msvc-release --parallel 1
ctest --preset windows-msvc-release
```

另提供 `linux-gcc-release` preset；Linux/GCC 的 CPU 回归、Sanitizer 和安装包验证入口见下文。
可选 GPU 构建要求 CUDA Toolkit 和启用 CUDA 的 PlaMatrix 安装包，在同一终端中运行：

```powershell
cmake --preset windows-msvc-cuda -DCMAKE_PREFIX_PATH="<PlaMatrix安装前缀>;<PlaTest安装前缀>"
cmake --build --preset windows-msvc-cuda --parallel 1
ctest --preset windows-msvc-cuda
```

将尖括号路径替换为实际安装目录；其编译器、运行时和构建配置需兼容。Linux 对应 `linux-gcc-cuda`。
CUDA preset 默认按本机 GPU 编译，交叉编译或分发时显式指定 CMAKE_CUDA_ARCHITECTURES。GPU 测试要求实际可用设备，没有设备时明确失败，不伪装为 CPU 通过。
preset 的默认正式构建树为 `build/<preset>/`。CTest 生成的夹具位于实际构建树的 `tests/data/`。

构建产生 `placv` 库、`placv_image_info <image-path>` 示例，以及基于 PlaTest 的 `placv_tests` 测试程序。
安装后可用 `find_package(PlaCV CONFIG REQUIRED)` 和 `target_link_libraries(app PRIVATE placv::placv)`。

### PlaTest 测试

测试通过 `find_package(platest 0.3 CONFIG REQUIRED)` 使用安装包。可先安装相邻的 PlaTest 项目（编译前检查资源，保持单任务运行）：

```sh
cmake -S ../platest -B tmp/tasks/platest/build -DCMAKE_BUILD_TYPE=Release -DPLATEST_BUILD_TESTS=OFF -DPLATEST_BUILD_EXAMPLES=OFF
cmake --build tmp/tasks/platest/build --parallel 1
cmake --install tmp/tasks/platest/build --prefix "$PWD/tmp/tasks/platest/install"
```

以下命令中的安装前缀可替换为上面的 `tmp/tasks/platest/install` 绝对路径。
以下为 Linux 示例，编译前检查资源，资源有限时保持单任务运行：

```sh
cmake -S . -B build/platest -DPLACV_BUILD_TESTS=ON -DCMAKE_PREFIX_PATH="<platest安装前缀>"
cmake --build build/platest --parallel 1
ctest --test-dir build/platest --parallel 1 --output-on-failure
```

`placv_tests` 是唯一测试运行器，通过 `platest_discover_tests` 逐用例注册到 CTest。
原有 Image 组拆为 8 种像素类型和 1 项参数验证，其余 20 组保持既有检查；加上 15 个细粒度用例、7 个编解码健壮性用例和 11 个缩放/滤波精度及掩码用例，以及 3 个磁盘窗口分块流程用例和 5 个算子优化回归用例，共 70 项。
原生用例覆盖 Image/ROI、统计、转换、输出复用和 PNM 读写，使用比较断言、异常检查回调及带坐标、布局的失败上下文。
ASSERT_THROW_CHECK 的字段检查产生新失败时，在回调结束后终止当前测试；EXPECT_THROW_CHECK 则继续。
测试依赖不传递到 `placv` 库及其安装包。关闭 `PLACV_BUILD_TESTS` 后，不查找或链接 PlaTest。

```sh
./build/platest/tests/placv_tests --pt_list_tests
./build/platest/tests/placv_tests '--pt_filter=Image.*'
./build/platest/tests/placv_tests --placv_data=build/platest/tests/data/manual --pt_junit=build/platest/tests/manual-results.xml
```

`--placv_data` 是生成夹具的目录，CTest 自动传入并在构建树的 `tests/platest-results/` 下为每个用例输出独立 XML。
每项在独立进程运行，设有 60 秒超时；共享文件夹具使用资源锁。默认共 70 个 PlaTest/CTest 项，不再重复注册旧的 21 组入口；同时开启基准工具时另注册1项CLI检查，共71项。
可用 `ctest --test-dir build/platest -R '^placv.LegacyImage.UInt16$' --parallel 1 --output-on-failure` 单独运行。
手动运行且未指定数据目录时，文件相关用例会明确跳过；列表和纯内存测试无需此参数。
既有用例的 `require` / `throws` / `readError` 辅助函数委托 PlaTest 断言，使用 C++20 `source_location` 将原始调用位置带入失败上下文；
未捕获异常同时报告测试定义位置及执行阶段，原生断言报告断言语句位置。
CPU 构建中的 GPU 测试只验证不可用后端的行为，不代表 CUDA 验证。

### 完整验证与 Sanitizer

`cmake/Validate.cmake` 顺序执行配置、单任务构建、CTest、安装，以及只依赖已安装 PlaCV 的独立项目构建与测试。
Windows 在已初始化 MSVC 的终端使用，默认选择 `windows-msvc-release`；Linux 默认选择 `linux-gcc-release`。
先按 `AGENTS.md` 检查可用内存、Swap、CPU 配额和负载；脚本固定单任务，但不代替资源监测。以下命令从项目根目录运行，验证目录中只放此次验证产物：

```sh
cmake -DPLACV_VALIDATION_DIR=tmp/tasks/cpu-validation -DPLACV_PLATEST_PREFIX="<PlaTest安装前缀>" -P cmake/Validate.cmake
```

Linux/GCC 另提供 `linux-gcc-sanitize` preset，以 `-O1 -g1` 启用 AddressSanitizer 和 UndefinedBehaviorSanitizer；任一诊断使程序失败。
可以通过同一脚本验证库、测试及安装后的消费者：

```sh
cmake -DPLACV_VALIDATION_DIR=tmp/tasks/sanitizer-validation -DPLACV_PLATEST_PREFIX="<PlaTest安装前缀>" -DPLACV_VALIDATION_PRESET=linux-gcc-sanitize -P cmake/Validate.cmake
```

独立配置时使用 `-DPLACV_WITH_SANITIZERS=ON`，仅支持启用相应运行时的 GCC/Clang CPU 工具链；与 CUDA 组合或 MSVC 构建会明确报错。
该选项默认关闭。启用时编译和链接选项传递给测试与安装后的消费者，以覆盖公开头中的内联代码；此类安装包用于诊断，消费者须使用兼容的 Sanitizer 工具链。

`CodecRobustness.*` 使用合成 PNG/JPEG/TIFF 种子，覆盖所有截断前缀、每个字节的三种固定 XOR 变异，以及输出、头信息、输入和工作缓冲预算。
TIFF 包括经典/BigTIFF 与大小端；部分 PNG 变异重算 CRC，以进入 IHDR、过滤器及压缩流检查。
变异输入分别经过头信息、整图和单像素窗口读取；仍合法的输入可以成功，其余必须产生带路径的 IO 错误，其他异常和 Sanitizer 诊断不被吞掉。
这些用例是有界、可复现的变异检查，不代表格式穷举、独立编解码器交叉验证或覆盖引导模糊测试；预算也不是进程 RSS 硬上限。

### 真实文件 CPU 基准

可选的 `placv_benchmark` 使用现有公开 API，接受TIFF/BigTIFF、PNM/PFM、PNG、JPEG、BMP等自描述影像格式的实际 DEM/DOM 文件，核心库与测试均不新增依赖。
`PLACV_BUILD_BENCHMARKS` 默认 OFF，关闭测试时无需 PlaTest。以下为 Linux 示例；构建前检查资源，保持单任务：

```sh
cmake -S . -B build/benchmark -G Ninja -DCMAKE_BUILD_TYPE=Release -DPLACV_BUILD_TESTS=OFF -DPLACV_BUILD_EXAMPLES=OFF -DPLACV_BUILD_BENCHMARKS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build/benchmark --parallel 1
mkdir -p tmp/tasks/dem-benchmark/output
./build/benchmark/benchmarks/placv_benchmark --input /path/to/dem.tif --window 0 0 2048 2048 --repeats 7 > tmp/tasks/dem-benchmark/output/results.csv
```

Windows 可在已初始化 MSVC 的终端采用同样的 CMake/Ninja 选项，运行 `build/benchmark/benchmarks/placv_benchmark.exe`。
输入只读，不写处理影像。省略窗口时取左上角至多1024×1024；`--full` 显式测整图，与 `--window X Y W H` 互斥。
`--kernel` 默认5（允许1–255奇数）、`--sigma` 默认1.2；所有计算固定单线程、Float32、Reflect101，线性缩放到宽高各减半并向下取整（最小为1）。
原始读取精度保留，转换到Float32是单独计时的明确步骤。工具不应用scale/offset，不进行地理重投影或颜色转换。

CSV分开记录预打开reader的原生类型读取、转Float32、高斯滤波、原Float32输入的线性缩放，以及“打开文件→读取→转换→高斯→缩放”的流程。
整图用 `read/readImage`，窗口用 `readWindow/readImageWindow`；读取阶段不含打开/头解析，流程包含，写出均不在计时内。
每次分配输出，2次预热后记录 `--repeats` 次的min/median/max及输入MPix/s。输出销毁与校验哈希不计入单算子时间；流程内部临时影像销毁计入流程时间。
输入有效性检查不在计时内。各次结果须有一致的全字节FNV64哈希，流程还须与分阶段求值结果相同，否则失败且不输出CSV。
哈希用于同构建/同输入的确定性核对，不作为不同库数值误差的判断依据。

默认 `--max-mib 256` 限制预估的像素/滤波工作缓冲总量，超限在读取像素前报错；PNG/JPEG窗口的整图解码也纳入估算。
`--io-mib 64` 分别限制编码输入与解码工作缓冲，压缩TIFF的大strip可能需要显式调整。两项预算彼此独立，不是进程RSS硬上限，元数据、容器、运行时及codec内存仍须监测。
较大的窗口/整图应先核对内存再显式增加预算。NoData/NaN/Inf及转Float32后产生的非有限值默认拒绝；
只有 `--allow-invalid` 才按普通像素语义运行，含无效值的邻域仍会参与计算，不会忽略或重归一化。

CSV带源码版本（配置时的git描述，工作区改动标为dirty）、编译器、平台、配置、CMake C++ flags、Sanitizer/CUDA开关、窗口、类型、参数和预算。
改动源码或切换提交后重新配置以更新版本记录；完整编译命令可查 `compile_commands.json`。
比较时另存CPU型号、内存和系统信息，并用外部工具记录峰值RSS，例如Linux的 `/usr/bin/time -v`；Windows可记录进程峰值工作集。
这是预热后的文件/像素流程基准，不清理操作系统文件缓存，不代表冷盘读取；比较OpenCV时须匹配线程、精度、边界、插值、输出分配和计时范围。

同时启用 `PLACV_BUILD_TESTS=ON` 时，基准工具注册 `placv.benchmark_cli` 检查CSV阶段、参数错误和预算拒绝，使用CMake脚本，不新增Python依赖。
完整验证脚本可加 `-DPLACV_VALIDATION_BENCHMARKS=ON`，在Linux/GCC或已初始化MSVC终端中一起验证基准工具、70项PlaTest回归及安装消费者：

```sh
cmake -DPLACV_VALIDATION_DIR=tmp/tasks/operator-validation -DPLACV_PLATEST_PREFIX="<PlaTest安装前缀>" -DPLACV_VALIDATION_BENCHMARKS=ON -P cmake/Validate.cmake
```

`OperatorOptimization.*` 包含整数/浮点形态学、UInt8滑动中值、自适应阈值临界比较、多波段remap及TIFF大小端/BigTIFF/复用的参照回归。
`TiledWorkflow.*` 另以小型合成GeoTIFF验证带halo的窗口滤波、ROI、复用、NoData/NaN/Inf、内存预算拒绝与写回；它不依赖真实数据或基准工具，默认测试构建即可运行。

## 文档

- [API 设计与定型审查](docs/API_DESIGN.md)：当前接口清单、默认参数、CPU/GPU差异及需要确认的设计点。
- [API 指南](docs/API_GUIDE.md)：日常调用、像素精度、所有权、输出复用及算法边界。
- [项目架构](docs/PROJECT_ARCHITECTURE.md)：源码分层、模块职责及测试边界。
- [源码来源](docs/CODEC_SOURCES.md)：编解码实现来源与格式规范。
- [开发规范](AGENTS.md)：接口设计、修改、实验与验证规则。
- [第三方参考源码](3rdparty/README.md)：OpenCV 参考副本的来源与版本。
