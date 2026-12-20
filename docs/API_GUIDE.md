# PlaCV API 使用约定

PlaCV 的公开 API 以简单调用、明确所有权和保留影像精度为目标。默认 CPU 路径仅依赖 C++20 标准库；可选 CUDA/PlaMatrix 后端使用显式 GpuImage。所有接口同步执行。
普通调用统一包含 `<placv/placv.h>`；按需包含各模块头文件也可，不需要配置工厂、上下文或通用输入输出代理。
需要审查接口是否适合长期定型时，见 [当前 API 设计与定型审查](API_DESIGN.md)，其中列出签名、默认值、输出重载例外及待判断设计点。

## 常用入口

| 任务 | 调用 | 像素存储行为 |
| --- | --- | --- |
| 读取影像 | `readImage(path)` / `readImage(path, destination)` | 返回新Image或复用匹配像素缓冲，保留原始类型和文件元数据 |
| 只读头信息 | `readImageInfo(path)` | 不分配整幅影像像素 |
| 只读 GeoTIFF 标签 | `readGeoTiffMetadata(path)` | 返回首个 TIFF/BigTIFF 目录中的地理标签和 RPC，不读取条带或瓦片索引 |
| 读取文件窗口 | `readImageWindow(path, region)` | 返回独立 Image；解码范围依格式而定 |
| 反复读取同一文件 | `ImageReader reader(path)` | 复用头信息与文件句柄；返回新Image，或read(destination)复用像素缓冲 |
| 创建影像 | `Image(width, height, type, bands)` | 分配并清零像素；默认 UInt8、单波段 |
| 查看影像属性 | `image.size()/width()/height()/bands()/pixelType()` | Image 和视图使用相同名称 |
| 访问像素 | `image.at<T>(x, y, band)` | 类型及边界检查，无类型转换 |
| 逐行处理 | `image.row<T>(y)` | 返回借用的 span，包含 width×bands 个样本 |
| 访问连续样本 | `image.samples<T>()` | 借用 Image 的全部样本，限拥有连续存储的 Image |
| 内存 ROI | `image.view(region)` | 借用像素并保留行间距，不复制、不分配像素 |
| 单次处理 | `Image result = gaussianBlur(image, 5, 1.2)` | 返回独立结果 |
| 重复处理 | `gaussianBlur(image, result, 5, 1.2)` | 自动创建或复用 Image 输出 |
| 写入目标 ROI | `gaussianBlur(source, destinationView, 5, 1.2)` | 写入已有区域，不改变其布局 |
| 拆分与合并波段 | `split(image)` / `merge(bands)` | 返回独立结果；merge 直接接受 Image 集合或视图集合 |
| 统计 | `statistics(image)` / `minMax(image)` | 返回逐波段结果，不创建结果影像 |
| 单波段非零计数 | `countNonZero(image)` | 返回计数，不创建结果影像 |
| 写出影像 | `writeImage(path, image)` | 同步写像素及TIFF支持的空间元数据，按扩展名选择格式 |
| GPU 处理 | `upload(image)` / `download(deviceImage)` | 显式传输，中间影像留在设备 |

`Image(width, height, type, bands)` 的颜色模型为 Unspecified。
需要声明 RGB、Gray 等颜色含义或初始元数据时，使用已有的 `Image(ImageInfo, ImageMetadata)`。
直接构造影像的 UInt8 默认值不会影响文件读取：文件读取始终按格式保留支持范围内的原始采样类型。

## 读取、查看和处理

```cpp
#include <placv/placv.h>

auto image = placv::readImage("terrain.tif");
auto info = placv::readImageInfo("terrain.tif");

auto tile = placv::readImageWindow("terrain.tif", {100, 200, 512, 512});
auto roi = image.view({100, 200, 512, 512});

auto pixels = placv::convertTo(roi, placv::PixelType::Float32);
auto smooth = placv::gaussianBlur(pixels, 5, 1.2);
auto gx = placv::sobel(smooth, 1, 0);
auto gy = placv::sobel(smooth, 0, 1);
auto strength = placv::magnitude(gx, gy);
auto ranges = placv::minMax(strength);
```

示例区域要求影像足够大；区域坐标始终是 `x, y, width, height`，像素坐标是 `x, y, band`，从左上角开始。
`tile` 拥有独立像素，修改它不会改变 image；`roi` 借用 image 的像素，修改它会影响 image。
PNG/JPEG 的文件窗口目前仍先解码整图；不要将窗口 API 视为所有格式都能局部解码的承诺。

## TIFF 概览与磁盘金字塔

```cpp
const auto sizes = placv::readTiffOverviews("terrain.tif");
if (!sizes.empty())
{
    placv::ImageReadOptions options;
    options.tiffOverview = 1;
    placv::ImageReader level("terrain.tif", options);
    auto pixel = level.readWindow({0, 0, 1, 1});
}
placv::TiffPyramidOptions cache;
cache.maxLastEdge = 256;
cache.progress = [](double fraction) { return true; }; // 返回 false 取消
bool complete = placv::buildTiffPyramid("terrain.tif", "preview.tif", cache);
```

目录查询按宽、高降序返回降采样 IFD 和尺寸较小的 SubIFD，跳过普通页和掩膜，最多遍历 1024 个目录。仅扫描目录，不保证像素可解码。默认头预算 1 MiB，大幅影像可显式调高查询的第二个参数和读取选项 maxHeaderBytes。0 表示主图，1 起对应查询结果。选定后窗口坐标、元数据和输出复用均相对于该目录，未写入的稀疏块以 NoData 或 0 填充。读取外部 .ovr 时显式打开该文件，其主图就是首层概览。tiff.blockWidth、tiff.blockHeight、tiff.bits 和 tiff.compression 属性记录原始块尺寸、位深及压缩编号。

buildTiffPyramid 同步按像元中心作最近邻抽样，每层宽高减半并向上取整，直至最长边不超过 maxLastEdge。第一层为缓存主图，后续层为缩小目录。保留原始解码精度、NoData、地理变换和 RPC，使用分块 PackBits BigTIFF。每次仅保留输入窗口、编解码工作区和目录索引，readOptions 约束单次读取预算。源尺寸每轴最多 32 位。回调在块之间和发布前收到 0 到 1 的进度，返回 false 取消且清理临时缓存。目标必须不存在，父目录须支持硬链接以便无覆盖发布。失败抛出带路径的 I/O 异常。调用方管理源文件变更检测和缓存失效。

## 自己创建与访问像素

```cpp
placv::Image image(640, 480, placv::PixelType::Float32);
image.at<float>(10, 20) = 42.0f;

for (std::size_t y = 0; y < image.height(); ++y)
{
    auto row = image.row<float>(y);
    // row[x * image.bands() + band]，无像素复制。
}

auto roi = image.view({10, 20, 100, 80});
auto nested = roi.subview({0, 0, 50, 40});
```

Image 和 ImageView 的 `row<T>()` 都排除行间隙。ROI 可以不连续，不应将其首行地址直接当作整块连续数组。
需要只读视图时，从 `const Image&` 获取；处理函数把输入作为只读像素使用。
从临时 Image 借用行、样本或视图被禁止，应先将影像存入变量。
Image与GpuImage都不可拷贝：拷贝构造和拷贝赋值在编译期禁止。Image的显式clone()深复制像素及元数据；共享像素用视图，转移所有权用std::move。
Image返回值和std::vector<Image>的移动/扩容仍可用；复制整个vector或用要求元素复制的initializer_list构造则不可用。

```cpp
placv::Image independent = image.clone();
placv::Image transferred = std::move(independent); // independent变为空对象。
std::vector<placv::Image> images;
images.push_back(image.clone()); // 显式复制，再移动进集合。
images.emplace_back(1024, 768, placv::PixelType::UInt16);
```

### 临时影像与链式调用

同步返回Image、统计值或拥有者集合的函数接受临时Image，无需先创建中间变量：

```cpp
placv::Image smooth = placv::gaussianBlur(placv::readImage("terrain.tif"), 5, 1.2);
placv::Image mask = placv::thresholdMask(placv::meanBlur(smooth), 100);
std::size_t selected = placv::countNonZero(placv::thresholdMask(smooth, 100));
```

临时拥有者存活到完整表达式结束，函数在调用内通过具名只读引用借用像素，不复制或移动输入，也不返回输入的借用视图。
absdiff/addWeighted/magnitude/双图位运算支持两端的任意临时组合，remap的源图和映射图也可为临时结果；split、统计、Otsu标量、金字塔集合及upload同样支持。
所有默认参数、数值和元数据行为与原视图内核一致；传入std::move(image)不会消费它的像素存储。
Image&/ImageView目标输出形式仍使用具名源图或显式视图；本次只增加同步返回值形式的临时输入能力。
仍禁止从临时Image隐式转换、构造或获取ConstImageView，以及调用view/row/samples/bytes借用其存储；mask和视图集合中的借用也须由调用方保证拥有者寿命。
链式调用不自动传播地理元数据，也不意味着工作缓冲零分配，相关约定见后续章节。

## 重复调用与输出复用

```cpp
placv::Image converted;
placv::Image smoothed;

// 把输出对象放到批处理循环外；不需要手动填写 ImageInfo。
placv::convertTo(image, converted, placv::PixelType::Float32);
placv::gaussianBlur(converted, smoothed, 5, 1.2);
// 下一幅相同布局的影像仍使用这两个输出对象。
```

逐像素、邻域滤波、阈值/直方图、几何变换及 pyrDown/pyrUp 算子支持自动 Image 输出；尺寸、类型、波段和颜色模型都匹配时保留像素地址，否则先计算新结果再替换。
源像素不因输入适配而复制，复用输出时不分配新的输出像素缓冲。滤波等算子的工作缓冲仍可能分配。
参数错误或新存储分配失败保留原输出；成功后清空输出元数据，避免沿用旧文件或标定信息。

输出不能与输入像素重叠。写入已有 ROI 时显式传 ImageView，它要求预先匹配的布局，且不修改持有者元数据。
split同时提供输出span复用，reader和CPU/GPU传输也支持输出复用，见下一节；merge与金字塔集合仍返回新影像。滤波工作区和直方图查找表的分配另计。

## 读取、拆分及传输的批处理复用

```cpp
placv::Image frame;
placv::Image downloaded;
placv::GpuImage device;
std::vector<placv::Image> bands(3); // 本例输入固定为3波段。
for (const std::filesystem::path& path : paths)
{
    placv::readImage(path, frame);        // 同ImageInfo复用输出像素，不先生成另一张Image。
    placv::split(frame, bands);           // 个数必须恰好等于frame.bands()。
    placv::upload(frame, device);         // 默认设备0；同布局、同设备复用显存。
    placv::download(device, downloaded);  // 同布局复用CPU像素。
}
```

重复访问同一文件，可使用reader.read(destination)和reader.readWindow(destination, region)；便捷窗口函数为readImageWindow(path, destination, region, options={})。
完整布局包含宽高、类型、波段和ColorModel；不匹配时先准备新存储，成功后替换旧目标。新目标准备失败保留旧对象。

| 入口 | 成功后的元数据 | 工作缓冲及失败边界 |
| --- | --- | --- |
| readImage/readImageWindow、reader.read/readWindow | 替换为当前文件或窗口元数据，保留支持的GeoTIFF/RPC/NoData；窗口从原始元数据调整原点 | 同布局直接解码进目标；打开、头信息、region及基本预算预检失败保留目标。解码开始后，复用缓冲失败可能部分写入并清空元数据；新布局失败保留旧目标 |
| split(source, span<Image>) | 各波段为Gray且元数据为空 | 精确一个目标对应一个源波段；先检查所有目标与源不重叠，再准备不匹配的波段。参数/申请失败保留所有目标；全匹配时无像素及工作缓冲分配 |
| upload(source, GpuImage&, context={}) | 不传输元数据 | 始终按显式/default设备0选择；不从目标推导设备。参数/准备失败保留目标，CUDA写入失败可能部分更新复用显存 |
| download(source, Image&) | 清空元数据 | 参数/准备失败保留目标；传输已写入后失败可能部分更新并清空元数据，新布局失败保留旧目标 |

无压缩、无预测器、非调色板、8bit及以上的交错TIFF支持按连续范围/行直接读取到输出并转换字节序，不为该块申请编码/解码副本。
其他交错TIFF解码后按行复制，平面、调色板和位打包保留原路径；现有按完整块计的输入/工作预算限制不变，即使直读时的实际工作缓冲更小。
读取仍可能分配文件、行、strip/tile及编解码工作缓冲；PNG/JPEG整图输出直接复用目标，窗口读取仍需要完整解码影像，预算包含窗口输出与整图工作区。
传输同步完成并恢复原CUDA设备。UInt8/UInt16/Int32/Float32/Float64直接复制，上传支持非连续ROI；Int8/Int16/UInt32使用CPU提升/收窄工作缓冲，同样复用目标显存/CPU像素。没有隐式CPU回退。
读取与split的输入/输出所有者须为具名对象或显式视图；原有返回值形式仍支持临时Image，不能保存临时借用。

## 波段与统计

```cpp
auto bands = placv::split(image);
auto combined = placv::merge(bands, image.info().colorModel);
if (bands.size() >= 2)
{
    auto pair = placv::merge({bands[0], bands[1]});
}

auto full = placv::statistics(image); // count、极值、位置、均值、标准差。
auto range = placv::minMax(image);    // 只计算 count、极值及位置。
```

merge 要求各输入都是同尺寸、同类型的单波段影像或视图；直接借用 Image 集合，不先复制像素或创建临时视图数组。
指定 ColorModel 只声明颜色语义，不执行颜色转换。
统计结果始终按波段返回；使用数值和位置前检查相应的 count，排除全部样本时 count 为零。
掩码、NoData 和非有限值规则通过可选 StatisticsOptions 显式指定。

## 尺寸、Options 与变换类型

单影像输入把输出放第二位；多影像输入先列完输入，再放输出，最后才是数值参数或Options。返回值形式省略输出参数。
因此双输入统一为`(left, right, destination)`，remap为`(source, mapX, mapY, destination, options)`；transform属于几何参数，warp输出仍放第二位。
这轮定型调整直接替换原长位置参数签名，没有保留另一套旧参数顺序重载。

Size用于resize、warpAffine/warpPerspective和pyrUp：`{width, height}`；Image、ImageView和GpuImage均可用size()取得尺寸。容器Image现有宽高构造及ImageInfo字段仍保留。
resize/warp要求正尺寸；pyrUp的`Size{}`表示两倍，每个零分量独立选择对应轴的两倍尺寸。

| 类型 | 字段与默认值 | 使用范围 |
| --- | --- | --- |
| AddWeightedOptions | alpha=1、beta=1、gamma=0；函数要求显式传options | CPU addWeighted，结果alpha×left+beta×right+gamma |
| WarpOptions | interpolation=Linear、border=Constant、borderValue=0 | CPU/GPU remap、warpAffine、warpPerspective |
| SobelOptions | outputType=nullopt、scale=1、delta=0、border=Reflect101 | CPU sobel；未指定类型时新Image为Float32，视图采用目标类型 |
| GpuContext | deviceIndex=nullopt | 全部GPU传输/算子的最后一个默认参数；上传选0，驻留输入推导设备 |

Sobel显式outputType只允许Float32/Float64，且必须匹配目标视图；冲突在任何写入前报错。Image&输出按选定类型自动准备或复用存储。
Options通过const引用同步借用，不存储引用、不复制像素，也不引入参数代理或额外像素分配。后续字段只追加到末尾并提供保持现有行为的默认值，既有字段含义、默认值和顺序固定；建议使用具名字段。源代码调用稳定不等于跨版本二进制ABI保证，更新公开结构后需重新编译消费者。

```cpp
placv::Image blended = placv::addWeighted(left, right, {.alpha = .25, .beta = .75, .gamma = 2});
placv::Image buffer;
placv::addWeighted(left, right, buffer, {.alpha = .25, .beta = .75});
placv::Image reduced = placv::resize(image, {.width = 640, .height = 480});
placv::Image gradient = placv::sobel(image, 1, 0, {.outputType = placv::PixelType::Float64, .scale = .125});
placv::AffineTransform shift{.coefficients = {1, 0, 10, 0, 1, 20}};
placv::AffineTransform scale{.coefficients = {2, 0, 0, 0, 2, 0}};
placv::AffineTransform combined = shift.compose(scale); // 先缩放，再平移。
placv::AffineTransform backward = combined.inverse();
placv::Image warped = placv::warpAffine(image, combined, image.size(),
                                      {.interpolation = placv::Interpolation::Nearest, .borderValue = -9999});
placv::remap(image, mapX, mapY, buffer, {.border = placv::BorderMode::Replicate});
```

AffineTransform系数依次为`m00,m01,m02,m10,m11,m12`，作用于列向量：x'=m00*x+m01*y+m02、y'=m10*x+m11*y+m12。
PerspectiveTransform保存完整3×3行优先矩阵，乘列向量[x,y,1]后除以第三分量；坐标均以像素中心为单位。
两者均提供identity()、inverse()和compose(before)，后者返回矩阵乘积this×before，即先before再this；inverse返回实际矩阵逆，不只返回齐次等价缩放。
系数可显式修改；inverse/compose/warp使用时检查非有限输入，inverse/warp拒绝奇异或数值不可逆变换，方法结果无法表示时抛ResourceError。组合运算本身允许有限的奇异矩阵。
这些类型仅表示和组合坐标变换，不负责估计变换、重投影或更新影像地理元数据。

## 处理算子速查

| 操作 | 入口与约定 |
| --- | --- |
| 类型转换 | `convertTo(source, type, scale, offset)`，逐样本计算 value×scale+offset |
| 颜色转换 | `cvtColor(source, conversion)`，RGB→Gray、RGBA→Gray、Gray→RGB、RGBA→RGB |
| 算术 | `absdiff(a, b)`、`addWeighted(a, b, {alpha, beta, gamma})`；输入尺寸、类型、波段及颜色模型相同 |
| 梯度幅值 | `magnitude(gx, gy)`，仅 Float32/Float64 |
| 阈值 | `threshold(source, value, maximum, mode)`，支持 Binary、BinaryInverse、Truncate、ToZero、ToZeroInverse |
| 区间掩码 | `inRange(source, lower, upper)`，上下界各包含每波段一个值，所有波段满足闭区间才输出255，否则0 |
| 阈值掩码 | `thresholdMask(source, value, mode=Binary)`，单波段任意类型输入，UInt8/Gray 0/255输出 |
| 有效性掩码 | `validMask(image)`，逐波段NoData与NaN/Inf转为单波段UInt8/Gray 0/255；全波段有效才通过 |
| 归一化 | `normalizeMinMax(source, lower, upper, type, options)`，逐波段映射，不合并波段范围 |
| 缩放和翻转 | `resize(source, Size{width, height}, interpolation)`；`flip(source, axis)` |
| 高斯滤波 | `gaussianBlur(source, kernel_size, sigma, border=Reflect101)`，CPU/GPU均必填核大小和sigma；核为正奇数，sigma有限且大于零，不支持sigma=0自动推导 |
| 梯度 | `sobel(source, dx, dy, options={})`，3×3一阶导数，(dx,dy)只能为(1,0)或(0,1) |
| 均值/中值 | `meanBlur(source, kernelSize, border)` / `medianBlur(source, kernelSize, border)`，正奇数核 |
| 形态学 | `erode` / `dilate` / `morphology(source, operation, kernelSize, shape, iterations, border)` |
| 位运算 | `bitwiseAnd/Or/Xor(a,b)` / `bitwiseNot(source)`，仅整数类型，保留有符号位模式 |
| Otsu | `otsuThreshold(source)` 返回阈值；`thresholdOtsu(source, maximum, mode)` 返回二值影像 |
| 自适应阈值 | `adaptiveThreshold(source, blockSize, offset, method, maximum, mode)` |
| 均衡 | `equalizeHist(source)`；`clahe(source, clipLimit, tilesX, tilesY)` |
| 重映射 | `remap(source, mapX, mapY, options={})`，输出大小由映射图决定 |
| 仿射/透视 | `warpAffine/warpPerspective(source, transform, Size{width, height}, options={})` |
| 高斯金字塔 | `pyrDown(source)` / `pyrUp(source, Size{width, height})` / `buildGaussianPyramid(source, levels, border)` |

均值默认 Reflect101，中值默认 Replicate；中值与形态学任一选中样本为 NaN 时传播 NaN。
CPU meanBlur 在默认舍入模式下，对整数15–31及满足有限值、指数跨度条件的Float32 25–31奇数核使用滑动和。
Float32 先扫描输入范围，再按误差界逐样本确认与原加权可分离卷积的舍入位模式一致；临界样本按原累加顺序重算，
一行中临界样本过多时，其余行复用工作缓冲切回原卷积。Float64、其他核大小、非有限值、Float32最大幅值、过宽指数跨度和非默认舍入模式保留原路径。
这不改变整数舍入/饱和、Float32精度、ROI独立边界或NaN/Inf规则，也不隐式解释NoData。
形态学形状为 Rectangle、Cross、Ellipse；操作为 Erode、Dilate、Open、Close、Gradient、TopHat、BlackHat。
iterations 对每个腐蚀/膨胀阶段生效，零次为恒等阶段；差值输出遵循类型饱和规则。

Otsu、自适应阈值、均衡和 CLAHE 仅接受单波段 UInt8/UInt16；UInt16 使用完整 65536 bins，不转换为8位。
Otsu 并列取最小阈值，常量影像阈值为0；普通均衡对常量影像保持原值。
自适应阈值使用 Replicate 边界，blockSize 为正奇数，比较 `sample > localMean - offset`；Mean/Gaussian 采用浮点局部均值，不先取整。
自动 Gaussian 的 sigma 为 `0.3*((blockSize-1)*0.5-1)+0.8`。二值方法仅接受 Binary/BinaryInverse，默认 maximum=255；16位需要全范围时显式传65535。
CLAHE 默认 clipLimit=2、8×8 tiles；0表示关闭裁剪，正值按每 tile 像素数/bin数归一化，阈值至少1。
影像右/下不足整 tile 时用 Reflect101 补齐，CDF 不减首个非零项，在 tile 中心间双线性插值；不承诺与 OpenCV 的整数舍入逐位相同。

```cpp
// 以下直方图操作要求 image 为单波段 UInt8/UInt16。
placv::Image filtered = placv::medianBlur(image, 3);
placv::Image mask = placv::thresholdMask(filtered, placv::otsuThreshold(filtered));
placv::Image cleaned = placv::morphology(mask, placv::MorphOperation::Open);
placv::Image enhanced = placv::clahe(image, 2, 8, 8);
std::vector<placv::Image> levels = placv::buildGaussianPyramid(image, 5);
placv::writeImage("enhanced.tif", enhanced);
```

几何映射坐标以整数像素中心为准，左上中心为(0,0)。mapX/mapY 是同尺寸单波段 Float32/Float64，可分别使用不同浮点类型；绝对坐标指向输入 ROI。
AffineTransform/PerspectiveTransform是具名结构，coefficients保存行优先的6/9个系数，默认单位变换；均为源→目标前向映射，库内部求逆采样。奇异或非有限矩阵报错。
默认 Linear + Constant(0)，也支持 Replicate/Reflect101；非有限映射坐标和投影分母为0时使用options.borderValue，任何边界模式均如此。
options.borderValue可以为NaN/Inf，输出仍按目标像素类型转换；Linear 的 Constant 边界逐邻居混合背景，Nearest 使用 floor(coord+0.5)。

pyrDown 使用固定 `[1,4,6,4,1]/16` 可分离核，再采样源偶数坐标，输出为 ceil(W/2)×ceil(H/2)。
pyrUp 零插入后使用每轴 `[1,4,6,4,1]/8` 和 Reflect101，默认两倍尺寸，指定尺寸允许与两倍相差1。
buildGaussianPyramid 的 levels 包含独立拷贝的原图，必须大于0，到1×1时提前结束，不重复末层。

数值计算使用 double 中间值；整数输出饱和并按半值远离零舍入，NaN 转整数为0，±Inf 转为整数上下限。
Float32 超范围输出为有符号 Inf，浮点结果保留 NaN/Inf；不能假定与其他库的整数定点路径逐字节一致。
当前 CPU 线性 resize 对 Float32 每轴恰好减半的输入提供内部专用路径，不创建通用坐标表，支持非连续输入和目标 ROI。
它仍使用 double 中间值；先检查行数据的有限性和指数跨度，仅在中间平均值可精确表示时简化计算；异常行再以小块判断，含负零等不满足条件的块沿用原插值规则，前两个块均需回退时不再细分剩余部分，不解释 NoData。
RGB 顺序为 RGB，不是 BGR；灰度采用 .299R+.587G+.114B，不进行 gamma 校正或 alpha 合成。
普通数值参数要求有限；inRange 上下界允许 ±Inf、禁止 NaN，且下界不得大于上界。
threshold 按严格 sample>threshold 判定，等于阈值时走否定分支，浮点 NaN 在所有模式中保留；inRange 中 NaN 不通过。
countNonZero 要求单波段，NaN/Inf 也计为非零。

## 有效性、统计和归一化

掩码统一为同尺寸、单波段UInt8，0表示无效/未选中，任意非零表示有效/选中；颜色模型不参与输入掩码校验。
当前 CPU `validMask` 对没有显式或逐波段 NoData 设置的整数影像，在完成原有校验后直接生成全 255 掩码，不读取像素；浮点与存在 NoData 设置的输入仍逐像素判断。
`thresholdMask`、`validMask`和`inRange`新生成的掩码均为Gray、0/255，支持返回Image、Image&复用和ImageView输出，拒绝输入输出重叠；返回值支持临时Image。
threshold/Otsu/自适应阈值仍是保留原像素类型的数值影像接口，不能将其UInt16结果直接传入mask字段。
单波段Otsu掩码可写为`thresholdMask(image, otsuThreshold(image))`；自适应二值影像可再用`thresholdMask(binary, 0)`转为规范掩码。

```cpp
placv::Image valid = placv::validMask(image); // 读取Image元数据中的逐波段原始NoData。
placv::Image selected = placv::thresholdMask(image, 100); // image为单波段，可为UInt16/Float32等。
placv::Image mask = placv::bitwiseAnd(valid, selected); // 两个规范0/255掩码相交。
placv::StatisticsOptions options;
options.mask = mask.view(); // 借用具名掩码，存活至statistics返回。
options.ignoreNonFinite = true;
std::vector<placv::BandStatistics> bands = placv::statistics(image, options);
```

`validMask(image)`中任何波段为NaN/Inf或等于该波段NoData，整像素无效；无波段NoData描述时只排除非有限值。
`validMask(image, -9999)`显式覆盖所有波段的元数据NoData。比较使用原始样本转double后的精确相等，不应用scale/offset、容差或标定。
视图没有元数据，`validMask(image.view(region), -9999)`须显式传NoData；省略时只排除NaN/Inf。逐波段NoData不同时，先对拥有者生成掩码再取相同ROI。
`thresholdMask`只接受Binary（sample>value）和BinaryInverse（sample<=value）；阈值必须有限，NaN/Inf样本在两种模式下都输出0。有限NoData仍按数值比较，需要与validMask组合。
`inRange`保留闭区间比较语义（无穷界可包含无穷样本），范围选择不等于数据有效性，需要时同样与validMask组合。
任意非零输入掩码可用于统计，但位运算按位计算；组合任意0/非零掩码前可用`thresholdMask(mask, 0)`规范成0/255。

统计先检查 mask 和 NoData，再处理非有限值；NoData 可以显式设为 NaN。
StatisticsOptions.noData仍是显式逐样本筛选，不读取Image元数据，作用于所有波段；它可能让不同波段得到不同count。需要统一的整像素有效性时使用validMask与options.mask。
ignoreNonFinite=false 只对被选中的 NaN/Inf 报错，已被掩码或 NoData 排除的样本不报错。
极值并列时返回行优先的第一个位置，坐标相对于输入 ROI；没有有效样本时 count=0，数值结果为 NaN，位置无效。
statistics 使用 Welford 双精度累积和总体标准差；有限输入若使矩累积溢出则报错，极小方差仍可能下溢。
只需极值时使用 minMax，避免均值/方差开销及矩累积的溢出限制。

归一化的常量波段映射到 lower；排除或无效的样本输出浮点 NaN/整数0，整数0不能唯一表示无效像素，应按需保留掩码。
归一化支持有限的极端及次正规数输入范围；它不依赖完整统计的二阶矩计算。
长期契约：普通CPU/GPU邻域、重采样及逐点算子只处理像素值，不解释NoData，也没有可选mask参数；统计、归一化与通用histogram按显式选项筛选，validMask负责提取有效性。
含无效值时，调用方须在邻域滤波、金字塔和插值前明确处理，例如先选取全部有效的ROI，或按业务规则填补并记录掩码。当前未提供忽略无效样本并重新归一化权重的滤波/重采样接口。
仅生成掩码、把无效值替换成0，或事后遮盖结果，都不等价于排除无效邻域。例如[10,-9999,10]直接高斯滤波会污染两侧像素；将-9999换成NaN也会传播。填补本身会影响结果，须由调用方确定是否符合业务要求。
非零权重的 NaN 通常传播，零权重不引入相邻 NaN。

公开直方图由 `placv/imgproc/histogram.h` 提供，聚合头也已包含：

```cpp
placv::Histogram counts = placv::histogram(image); // 单波段UInt8/UInt16，256/65536桶。
const double cutoff = placv::otsuThreshold(counts); // 只扫描已有桶，不再读取影像。
placv::Image binary = placv::threshold(image, cutoff);

placv::Image reusable;
const double actual = placv::thresholdOtsu(image, reusable); // 同时得到阈值和输出；只统计一次。

placv::Histogram heights = placv::histogram(floatImage,
    {.bins = 512, .lower = -10000, .upper = 20000}); // 全八类型，显式范围与桶数。
```

HistogramOptions字段依次为可选bins、lower、upper、mask，默认均无值。上下界必须同时指定或同时省略：省略时UInt8/UInt16推导[0,256)/[0,65536)，默认逐值桶；其他类型必须显式给范围。显式范围未给bins时用256桶，显式bins必须大于0。只传mask不改变16位范围。范围为[lower,upper)，下界包含、上界排除，有限且宽度有限为正；桶宽不得下溢为0。mask遵循单波段UInt8、0/非零，可借用非连续ROI。
histogram默认对UInt8/UInt16选择逐值桶；其他类型要求在options中显式给出上下界，避免猜测32位/浮点数据范围。均要求单波段，可先split。返回Histogram拥有counts数组，另有lower/upper、underflow/overflow/nonFinite计数；未选中样本不计数，NaN及±Inf统一计入nonFinite。
直方图不读取NoData；需要筛选时显式传validMask所得mask。otsuThreshold(Histogram)只使用范围内counts，校验范围、非空桶、uint64计数和；无计数报ComputationError，计数和溢出报ResourceError。
Otsu并列取第一桶，返回该桶下边界；只占一桶时返回lower。逐值整数桶保持原Otsu结果，量化桶给出近似阈值。诊断计数不参与Otsu。
thresholdOtsu(source, Image&/ImageView, ...)返回double阈值；原返回Image形式不变。二值输出仍保留输入类型，不自动变成UInt8掩码。

## 视图输出、边界和内存

普通视图输出只要求尺寸、类型、波段匹配，不比较ColorModel；convertTo/normalizeMinMax的输出类型由目标视图决定，resize的宽高由目标视图决定。
Sobel输出要求Float32/Float64；inRange等掩码输出要求单波段UInt8，视图的颜色标签由调用方保留。cvtColor仍检查输入语义与转换目标标签。
absdiff、addWeighted、magnitude和位运算只匹配像素布局，Gray与Unspecified可直接运算。返回Image及Image&输出沿用第一输入标签；视图输出不修改持有者标签。ImageInfo相等及Image::create/拥有者存储复用仍比较完整描述，颜色标签变化可触发布局替换。
输入、第二输入及归一化 mask 均不能与目标像素重叠；同一持有者中互不相交的 ROI 可用于视图输入/输出。
ImageView::overlaps 按实际行像素判断，排除行间隙。

需要自行准备目标时可用 Image::create(info)：布局匹配则保持像素及现有视图，不清零；布局变化则分配零初始化存储，旧视图失效。
成功时清空元数据，校验或分配失败保留原对象。调用期间输入和参数不得被其他线程修改。

Nearest 源坐标为 floor(dstIndex×srcSize/dstSize)；Linear 采用半像素中心 (dstIndex+0.5)×srcSize/dstSize−0.5，并钳制到边缘。
缩小时没有面积抗混叠。滤波边界提供 Replicate 和 Reflect101，默认后者不重复边界像素；单像素维度映射到唯一像素。
ROI 被视为独立影像，不访问父图中 ROI 外的像素；分块处理需要足够重叠区，Gaussian halo 为 kernelSize/2，Sobel 为1。
Sobel 不隐式除以8，需要单位像素梯度时显式指定 scale=1/8。

Gaussian 使用有限行 Float64 缓存。设 W=宽、H=高、B=波段、K=核大小、R=min(K,H)，
逻辑工作缓冲为 `8*W*B*(R+1) + 8*K + sizeof(size_t)*R` 字节，不含输出和容器开销；Sobel 仅需固定大小的局部变量。
meanBlur 的滑动和路径工作缓冲为 `8*W*B*(R+1) + sizeof(size_t)*R` 字节，不含输出和容器开销；
原卷积路径与Gaussian相同。输入/输出均可为非连续ROI，Float32范围扫描不分配整图缓冲。
CLAHE 的主要查找表为 `8*tilesX*tilesY*bins` 字节，UInt16 默认8×8 tiles约32MiB，另有一个直方图缓冲；UInt8中值在7–255奇数核下使用256个size_t桶的栈上滑动直方图，不申请核面积工作区，其余类型/核仍使用核面积工作区。
矩形形态学整数7–255奇数核使用单调队列，工作区含一幅同类型水平中间影像及至多 `sizeof(size_t)*(max(W,H)+K-1)` 字节索引。
浮点矩形形态学保留中心样本优先的原始比较次序与整幅水平中间影像；NaN与正负零规则不变。
单次erode/dilate直接写入目标；多次及复合形态学仍可能保留多幅阶段影像，不宣称全流程零分配。
自适应阈值使用有限行Float64缓存，主要工作缓冲为 `8*W*(min(K,H)+1) + 8*K + sizeof(size_t)*min(K,H)` 字节，
不含输出和容器开销；沿用两遍加权卷积的累加次序与最后的阈值比较，不用整数近似局部均值。
Constant 边界仅用于 remap/warp，邻域滤波仍只接受 Replicate/Reflect101；pyrUp 固定 Reflect101。
读取预算不约束处理算子的分配；大图窗口与块间重叠仍由调用者安排，没有文件流式处理调度器。

### 按窗口执行邻域滤波

一次高斯或均值滤波需要 `kernel_size/2` 像素halo，先扩展读取范围，处理后只消费块的核心区域。
以下示例要求输入已按业务规则处理NoData/非有限值；普通滤波不会自动忽略无效样本。

```cpp
placv::ImageReader reader("dem.tif");
const placv::ImageInfo info = reader.info();
const std::size_t kernel_size = 5;
const std::size_t radius = kernel_size / 2;
const std::size_t block_size = 512;
placv::Image tile;
placv::Image smooth;
for (std::size_t y = 0; y < info.height; )
{
    const std::size_t height = std::min(block_size, info.height - y);
    for (std::size_t x = 0; x < info.width; )
    {
        const std::size_t width = std::min(block_size, info.width - x);
        const std::size_t left = x - std::min(x, radius);
        const std::size_t top = y - std::min(y, radius);
        const std::size_t right = x + width + std::min(radius, info.width - x - width);
        const std::size_t bottom = y + height + std::min(radius, info.height - y - height);
        reader.readWindow(tile, {left, top, right - left, bottom - top});
        placv::gaussianBlur(tile, smooth, kernel_size, 1.2);
        const placv::ConstImageView core = smooth.view({x - left, y - top, width, height});
        // 在此消费core，例如逐行复制到目标。下一轮可能复用/替换smooth，不能保存借用。
        static_cast<void>(core);
        x += width;
    }
    y += height;
}
```

示例使用 `placv/placv.h`，另需 `<algorithm>`；匹配尺寸时tile和smooth复用像素，尾块布局变化时允许重新分配。
裁剪在影像外边界截断，滤波再按整图真实边界执行Reflect101；只消费核心区域可避免把块边缘当成影像边缘。
读取的窗口元数据有原点偏移，滤波输出仍按既有契约清空元数据；保存输出空间描述时须明确提供与实际输出网格匹配的描述。
多次邻域处理的halo需累计依赖范围；缩放/warp还需保持全局像素中心与坐标，不能把每块独立缩放直接视为等价流程。
这是调用范式，不提供全流程调度、写出拼接或RSS硬预算；真实文件基准入口和预算说明见README。

## 少量高级选项与统一错误行为

RAW 没有自描述头，必须说明尺寸、类型和字节序；不要让库根据扩展名或文件大小猜测：

```cpp
placv::RawImageOptions raw;
raw.info = {4096, 2048, 1, placv::PixelType::Float32};
raw.byteOrder = placv::ByteOrder::LittleEndian;

placv::ImageReadOptions options;
options.raw = raw;
auto image = placv::readImage("terrain.raw", options);
```

普通格式无需提供 options；大影像、特殊布局和预算控制才使用 ImageReadOptions。
默认预算、格式支持和完整错误类别见 [README](../README.md)。
PlaCV主动诊断的错误统一继承 `placv::Error`（它继承std::runtime_error），可只catch一次并通过category()区分：

| 异常 | ErrorCategory | 情形 |
| --- | --- | --- |
| ArgumentError | Argument | 非法参数、类型/波段不匹配、别名 |
| RangeError | Range | 像素/窗口越界 |
| ResourceError | Resource | 尺寸、字节数、统计累积或直方图计数溢出 |
| StateError | State | 使用移动后的reader |
| ComputationError | Computation | 严格统计的非有限样本、Otsu无有效计数 |
| DeviceError | Device | GPU未启用、设备不可用/不匹配、CUDA或后端执行失败 |
| IoError | Io | 文件错误基类；ImageReadError、ImageWriteError分别表示读、写 |

IoError统一提供code()/path()，共用IoErrorCode：OpenFailed、InvalidData、UnsupportedFormat、TruncatedData、ResourceLimit、IoError。写出目前不会产生TruncatedData，但共享枚举包含此项；诊断路径为UTF-8。
标准库分配失败仍可抛出std::bad_alloc/std::length_error，构造异常自身也可能分配失败；IO编解码边界将这些资源错误转换为带路径的ResourceLimit，不承诺在全局内存耗尽时仍能构造异常。
GPU后端的标准执行异常转换为DeviceError并保留nested_exception；已有PlaCV错误及标准分配失败保持原类别。

```cpp
try
{
    placv::Image image = placv::readImage(path);
}
catch (const placv::Error& error)
{
    report(error.category(), error.what()); // report由调用方提供；可进一步catch IoError查看code/path。
}
```

NoData、scale/offset、单位、地理坐标不会隐式应用到像素；需要可视化拉伸或转换时显式调用对应算子。

## 写出影像

```cpp
placv::writeImage("result.tif", image); // 自动选择格式，保留支持的采样类型。
placv::ImageWriteOptions options;
options.byteOrder = placv::ByteOrder::BigEndian;
options.forceBigTiff = true;
placv::writeImage("result-big.tif", image, options);
```

writeImage 支持非连续 ROI，不自动转8位、改变颜色或归一化；按扩展名或 options.format 选择编码器。
传入 Image 时使用其元数据，传入 ConstImageView/ImageView 时只能使用 options.metadata；显式 options.metadata 优先于 Image 自带描述，不复制像素。
TIFF/BigTIFF 和 RAW 支持全部八种像素类型；TIFF 为单条带不压缩输出，可显式选择大小端与 BigTIFF，经典偏移容纳不下时自动使用 BigTIFF。
PNG 为 UInt8/UInt16、1–4波段，采用无损 stored Deflate，无压缩率优化；JPEG 仅 UInt8 灰度/RGB，质量1–100、默认90、基线4:4:4有损编码。
BMP 为 UInt8灰度/RGB；PGM/PPM 为 UInt8/UInt16，PBM 仅接受0/255灰度；PFM 为 Float32灰度/RGB，RAW 支持 BIP/BSQ/BIL。
PFM/RAW/TIFF 可选字节序；RAW 输出不含头部、行填充或自描述信息，读取时需自行保留布局参数。
TIFF/BigTIFF 支持保存 GeoTIFF、RPC、GDAL元数据及NoData，详见下一节；不笼统序列化任意 attributes、ICC或手动构造的波段描述。
写出覆盖目标文件，参数校验在打开文件前执行；写入过程失败可能留下部分文件，不提供原子替换契约。
失败抛出 ImageWriteError，包含 code/path；使用共享IoErrorCode，通常产生OpenFailed、InvalidData、UnsupportedFormat、ResourceLimit或IoError。

### 地理信息读写

只需要定位、CRS 或 RPC 时，从文件独立读取标签。

```cpp
const std::optional<placv::GeoTiffMetadata> tags = placv::readGeoTiffMetadata("georeferenced.tif");
```

返回值拥有标签数据。首个 TIFF/BigTIFF 目录没有这些标签时返回 `std::nullopt`。
默认 1 MiB 的预算只计算 TIFF 目录和所读取的地理标签，可通过第二个参数调整。
该接口跳过像素编解码检查、条带与瓦片索引和像素数据，因此使用浮点 Predictor 3 或大型索引的文件也可读取标签。
GDAL XML 元数据和 NoData 通过影像读取接口获取。文件打不开、标签损坏或读取超出预算时抛出 `ImageReadError`。

```cpp
placv::Image image = placv::readImage("georeferenced.tif");
placv::writeImage("copy.tif", image); // 原调用方式，默认保留支持的地理标签。

placv::Image tile = placv::readImageWindow("georeferenced.tif", {100, 200, 512, 512});
placv::writeImage("tile.tif", tile); // 裁剪后的坐标关系已经更新。
```

`ImageMetadata::geoTiff` 是可选 GeoTiffMetadata，保存原始 ModelPixelScale、ModelTiepoint、ModelTransformation、GeoKeyDirectory、GeoDoubleParams、GeoAsciiParams，以及92项RPC系数。
字段分别为 modelPixelScale/modelTiepoints/modelTransformation/keyDirectory/doubleParams/asciiParams/rpcCoefficients；validate() 检查长度、坐标有限性和键引用边界。
不解释或重建投影，不查询EPSG，未知的合法GeoKey及行星自定义椭球/投影参数仍保持原值；保存 PixelIsArea/PixelIsPoint，不额外加减半像素。
GDAL_METADATA（42112）完整保存在 attributes["tiff.gdal_metadata"] 并写回，GDAL_NODATA（42113）从逐波段noData写回；TIFF该NoData标签要求所有波段同值，否则明确报错。
读取预算同样约束地理标签，损坏或越界的GeoKey不静默忽略；本功能不复制任意未知TIFF私有标签，也不读取外部world file/aux.xml。

文件窗口读取自动调用 `ImageMetadata::forWindow(region)`：所有tiepoint的栅格I/J减去窗口偏移；4×4矩阵右乘栅格平移；RPC的LINE_OFF/SAMP_OFF减去行/列偏移。
CRS与PixelIsPoint键不变。forWindow只检查非空和元数据有效性，区域是否在影像内由调用方或reader/view校验。

```cpp
// 写出内存ROI：视图本身不带元数据，必须显式提供相同区域的描述。
const placv::ImageRegion region{100, 200, 512, 512};
placv::ImageWriteOptions options;
options.metadata = image.metadata().forWindow(region);
placv::writeImage("roi.tif", image.view(region), options);
```

传入拥有地理信息、RPC、GDAL元数据或NoData的Image，却选择PNG/JPEG等当前不支持保存这些描述的格式时，默认在打开目标前报 UnsupportedFormat。
确需像素图时显式设置 `options.preserveMetadata=false`；所有格式均会按此选项跳过元数据，包括TIFF。
显式传裸视图仍是像素写出；该视图无法得知源图是否带有地理信息，库不能据此自动检测元数据丢弃。

普通滤波、转换等算子与GPU传输仍不继承元数据。仅当结果的空间网格、波段和标定描述仍适用时，可在写出前执行 `result.setMetadata(image.metadata())` 或指定 options.metadata。
resize、flip、remap、warp、金字塔改变空间关系，不能直接复制原图坐标标签；本次新增的自动变换只涵盖文件窗口和显式forWindow裁剪，不承诺通用几何运算元数据推导。

## 使用 GPU

默认构建不需要 CUDA 或 PlaMatrix。启用方式见 [构建说明](../README.md#构建与验证)，GPU 实现只使用 PlaMatrix 公开 Tensor 的分配、存储和传输接口，图像专用 CUDA 内核由 PlaCV 实现。

```cpp
placv::Image image = placv::readImage("terrain.tif");
placv::GpuImage device = placv::upload(image, {.deviceIndex = 0});
placv::GpuImage smooth = placv::gaussianBlur(device, 5, 1.2);
placv::GpuImage half = placv::pyrDown(smooth);
placv::Image result = placv::download(half);
placv::writeImage("half.tif", result);
```

GpuImage 仅可移动，不可拷贝，没有暴露指针、ROI 或隐式 CPU/GPU 转换。upload 接受 CPU 非连续 ROI，download 返回独立 CPU Image；元数据不随传输复制。
支持全部八种逻辑像素类型；Int8/Int16 在设备上提升为 Int32、UInt32 提升为 Int64，以适配后端并精确保留整数值。
像素计算采用 double 中间值、相同饱和和舍入规则，浮点运算存在设备误差；不承诺所有边界半值都逐位相同。
尺寸每轴不超过 INT32_MAX，样本与实际存储字节数还受 Tensor 有符号索引范围及设备内存限制。

GPU 已提供 convertTo、threshold、meanBlur、gaussianBlur、resize、remap、warpAffine、warpPerspective、pyrDown、buildGaussianPyramid。
convertTo、threshold、meanBlur、gaussianBlur、resize、pyrDown 支持 GpuImage& 输出复用；匹配布局和设备时复用存储，拒绝原地输入输出。
remap 要求两幅映射图已上传至同一设备；不在算子内上传或下载影像。滤波每次分配整图 Float64 中间缓冲并上传少量核系数，尚未缓存工作区。
中值、形态学、位运算、直方图类操作、Sobel、pyrUp 和文件 IO 当前只有 CPU 实现，没有 GPU 重载；需要时由调用方显式下载。

gpuAvailable(index)仅查询可用性。未启用CUDA时返回false，显式GPU操作抛出带启用方式的DeviceError。启用后非法参数抛ArgumentError/ResourceError，设备或CUDA执行错误抛DeviceError，不静默回退。
算子同步等待设备完成，再返回并恢复调用前设备；调用期间不要并发修改输入、输出或使用同一输出对象。
参数错误保留旧输出；CUDA运行错误可能使复用输出部分更新。
所有GPU传输和算子在最后接收const GpuContext& context={}。deviceIndex无值时，upload选择设备0，其余从源GpuImage推导；显式索引必须非负且匹配驻留源图，不做跨设备迁移，设备不匹配在准备/写入输出前报DeviceError。
例如gaussianBlur(device, 5, 1.2, BorderMode::Reflect101, {.deviceIndex=0})；已有省略context的短调用保持相同设备与同步行为。
GpuContext是后续执行选项的扩展位置，目前没有stream/event字段。今后即使选择stream，现有函数仍须等待完成；真正异步提交需要独立的寿命、完成与错误接口，不能靠新增字段改变同步契约。当前没有异步流、取消或调度实现。
设备驻留时间不等于包含传输和 IO 的整流程时间，尚未作与 OpenCV 的同条件性能比较。

### 共享灰度 Tensor

CUDA 构建单独提供 `<placv/tensor.h>`。使用方链接 `placv::placv` 和 `plamatrix::plamatrix`。
`shareGrayTensor(GpuImage&)` 接受非空、单波段 Float32 影像，其他布局抛出 `ArgumentError`。
它不调整数值范围。下例假定单波段 UInt16 原图的有效范围为 0 到 65535，且已处理无效像素。

```cpp
auto pixels = placv::convertTo(source, placv::PixelType::Float32, 1.0 / 65535);
auto filtered = placv::gaussianBlur(pixels, 3, 0.7);
auto gray = placv::shareGrayTensor(filtered);
```

返回张量的形状为 `[height,width]`，按元素计的步长为 `[width,1]`，保留源设备编号。
PlaCV 在返回影像前已完成计算，交接不需要额外事件。张量持有原分配，影像移动或销毁后仍可读取。
共享的是可写存储。任一端修改像素或复用同布局的目标缓冲，另一端都能看到更改。
读取期间禁止同时写入。若要独立副本，显式调用 `gray.clone()`。

## 当前模块范围

公开入口包括容器与元数据、文件读写、基础 imgproc 和可选 GPU；没有额外参数代理或通用算法对象层。
内部职责见 [项目架构](PROJECT_ARCHITECTURE.md)。特征提取、匹配、几何模型估计、SGBM 和 DNN 尚未实现。
