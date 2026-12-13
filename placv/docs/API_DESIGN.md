# PlaCV 当前 API 设计与定型审查

本文用于审查“调用方式是否适合长期固定”，按当前公开头文件整理，不代表接口已经完成定型。
核对日期：2026-10-31；CMake 项目版本：0.1.0。本文与当前实现同步，包含地理信息读写修复新增的元数据类型与写出重载，尚不代表接口已经冻结。
日常调用及完整数值约定见 [API 使用指南](API_GUIDE.md)，维护约束见 [AGENTS.md](../AGENTS.md#常用-api-定型与长期维护)。

## 1. 建议先看的设计点

下面是当前设计中的取舍或缺口，需要在冻结前判断是否接受；“待判断”不等于本次要修改。

| 编号 | 当前设计事实 | 对长期调用的影响 | 定型前需要判断的内容 |
| --- | --- | --- | --- |
| D01（已处理） | CPU/GPU的gaussianBlur均必填kernel_size与sigma，border默认Reflect101 | 返回值与输出复用形式一致；sigma须有限且大于零，不支持0自动推导 | 固定此契约，关键滤波参数由调用方明确指定 |
| D02（已处理） | 多影像输入先列完再放输出；addWeighted使用AddWeightedOptions，remap/warp使用WarpOptions，Sobel使用SobelOptions | 核心必填保留位置参数，其余选项按名字配置；统一修改CPU/GPU及临时输入入口 | 固定新顺序，后续选项只追加保留旧行为的默认字段 |
| D03（已处理） | 同步返回Image/统计值/集合的入口已支持临时Image，隐式Image→视图及view/span右值借用仍禁止 | 可以写 gaussianBlur(readImage(path), 5, 1.2)，不增加输入像素复制；输出复用形式仍要求具名输入或显式视图 | 已按安全的函数输入借用实现，定型时保留这条边界 |
| D04（已处理） | Image/GpuImage均仅可移动；Image显式clone深复制像素及元数据 | 普通赋值不能意外复制整图；vector移动/扩容与返回值仍可用，容器拷贝需显式逐项处理 | 固定不可拷贝契约，不为方便调用重新开放隐式深复制 |
| D05 | CPU 视图没有公共外部内存包装入口；GpuImage 没有公开数据访问、设备视图或 Tensor 互操作入口 | 外部算法不能直接把已有内存包装成视图，也不能通过公开接口共享 GPU 像素 | 与 PlaMatrix、匹配库及其他调用方共享内存所需的最小接口 |
| D06（已处理） | 读取/窗口/reader、split(span<Image>)、upload/download均已提供复用；merge和金字塔集合仍返回新对象 | 高频入口匹配布局时复用像素/显存；编解码及提升转换工作缓冲另计 | 已补齐用户指定热路径；复用IO/传输可能部分写入的失败边界见指南 |
| D07（已处理） | 掩码固定单波段UInt8、0/非零，生成0/255；thresholdMask与保留原类型的threshold分工，validMask显式提取NoData | 统计可复用同一掩码；普通CPU/GPU算子始终不解释NoData，邻域处理前由调用方处理无效性 | 按此契约维护；当前没有忽略无效邻域的滤波/重采样入口 |
| D08 | BorderMode 包含 Constant，但邻域滤波不接受；pyrUp 固定 Reflect101 | 共用枚举不代表每个函数支持全部枚举值 | 是否接受各算子边界能力不同，还是应统一常见边界 |
| D09 | Image的TIFF写出已保存GeoTIFF/RPC/GDAL信息，窗口会平移坐标；普通处理/GPU仍不传元数据 | 纯读写保留定位，处理后及通用几何运算仍需调用方管理 | 哪些处理应自动传播或更新空间描述 |
| D10（已处理） | 普通算子只匹配尺寸/类型/波段，ColorModel不阻止数值运算；cvtColor保留语义检查 | 返回/拥有者输出沿用第一输入标签，目标视图保留调用方标签；完整ImageInfo与存储复用判断仍包含标签 | 固定像素布局匹配与语义检查的边界 |
| D11（已处理） | resize/warp/pyrUp使用Size；仿射与透视为具名结构，提供identity/inverse/compose | 明确宽高、行优先、源→目标及先后组合语义；容器构造与ImageInfo字段保留 | 详见API指南的尺寸、Options与变换类型 |
| D12（已处理） | PlaCV主动诊断的错误统一继承Error，可按category区分；读写继承IoError并共享IoErrorCode | 一个catch可处理库内错误；标准分配异常仍可能传播，IO边界转换为ResourceLimit | 固定错误类别和IO代码含义，见第7节 |
| D13 | 核心类型公开使用 STL，当前没有跨编译器/工具链的二进制兼容验证 | 保持源代码调用不变，不自动等于旧 DLL 可直接替换 | 长期要求是重新编译即可，还是还需要明确的二进制兼容范围 |

建议先判断尚未处理的设计点，再确认详细签名。本文中的D编号用于讨论，不表示接口已整体冻结；标注“已处理”的项目已按用户要求完成对应调整。

## 2. 公开模块与调用模型

统一入口为 `#include <placv/placv.h>`，公开类型和函数位于 `placv` 命名空间。
不要求创建全局上下文、工厂或算法对象；普通处理使用自由函数。默认 CPU 构建只依赖标准库，CUDA 后端按构建选项启用。

| 模块 | 公开头文件 | 职责 |
| --- | --- | --- |
| 类型与元数据 | [core/image_info.h](../include/placv/core/image_info.h) | 尺寸、类型、颜色、区域、逐波段描述 |
| 容器与视图 | [core/image.h](../include/placv/core/image.h)、[core/image_view.h](../include/placv/core/image_view.h) | 拥有像素、借用像素、ROI与逐行访问 |
| 文件读取 | [io/image_reader.h](../include/placv/io/image_reader.h) | 整图、头信息、文件窗口和读取预算 |
| 文件写出 | [io/image_writer.h](../include/placv/io/image_writer.h) | 格式选择、编码和写出错误 |
| 基础处理与统计 | [imgproc.h](../include/placv/imgproc.h) | 转换、通道、算术、阈值、统计、缩放、高斯与梯度 |
| 错误模型 | [error.h](../include/placv/error.h) | Error分类、IoError与共享IoErrorCode |
| 邻域与直方图 | [imgproc/filtering.h](../include/placv/imgproc/filtering.h)、[imgproc/histogram.h](../include/placv/imgproc/histogram.h) | 均值、中值、形态学、位运算、通用直方图、Otsu、均衡、CLAHE |
| 几何与金字塔 | [imgproc/geometry.h](../include/placv/imgproc/geometry.h) | 重映射、仿射/透视、高斯上下采样 |
| 公共选项 | [imgproc/types.h](../include/placv/imgproc/types.h) | 阈值/插值/边界枚举与AddWeightedOptions、WarpOptions、SobelOptions |
| 尺寸 | [core/size.h](../include/placv/core/size.h) | Size{width,height} |
| 坐标变换 | [imgproc/transform.h](../include/placv/imgproc/transform.h) | 仿射/透视具名结构与identity/inverse/compose |
| 掩码 | [imgproc/mask.h](../include/placv/imgproc/mask.h) | thresholdMask、validMask及统一UInt8掩码约定 |
| GPU | [gpu.h](../include/placv/gpu.h) | GpuImage、显式传输和部分处理重载 |

以下签名省略外层 `namespace placv`，每组列出当前实际视图主入口；输出重载按第5节展开，同步返回值入口另支持临时Image，见5.1节。示例中的source可以是已准备的具名影像，也可按适用形式传入临时结果。

## 3. 类型、容器与像素访问

### 3.1 基础值类型

| 类型 | 当前字段、成员或取值 |
| --- | --- |
| PixelType | UInt8、Int8、UInt16、Int16、UInt32、Int32、Float32、Float64 |
| ColorModel | Unspecified、Gray、GrayAlpha、RGB、RGBA |
| ImageRegion | `std::size_t x=0, y=0, width=0, height=0` |
| ImageInfo | `std::size_t width=0, height=0, bands=0`；`PixelType pixelType=UInt8`；`ColorModel colorModel=Unspecified` |
| ImageInfo 方法 | `validate()`、`sampleCount()`、`rowBytes()`、`byteCount()`，后三者返回 std::size_t；提供默认字段相等比较 |
| 像素类型辅助 | `std::size_t pixelTypeSize(PixelType)`；`const char* pixelTypeName(PixelType)`；`template<typename T> constexpr PixelType pixelTypeOf()` |
| BandMetadata | `std::string name, unit`；`std::optional<double> noData`；`double scale=1, offset=0` |
| ImageMetadata | `std::filesystem::path sourcePath`；`std::string format`；`std::vector<BandMetadata> bands`；`std::map<std::string,std::string> attributes`；`std::optional<GeoTiffMetadata> geoTiff` |
| GeoTiffMetadata | `std::vector<double> modelPixelScale, modelTiepoints, modelTransformation, doubleParams, rpcCoefficients`；`std::vector<std::uint16_t> keyDirectory`；`std::string asciiParams`；`validate()` |
| 元数据窗口 | `ImageMetadata ImageMetadata::forWindow(ImageRegion region) const`，复制描述并调整tiepoint、矩阵和RPC的栅格原点，不执行重投影 |

内存固定为本机字节序、HWC交错、左上原点；坐标依次为 x、y、band。RGB 按 RGB 排列，没有 BGR 模式。
ImageInfo 的有效布局必须宽、高、波段均大于0；默认全零仅用于空对象状态，不能直接分配为有效影像。
元数据的 bands 可为空，否则必须与波段数一致；描述性的 scale/offset/NoData 不自动应用到像素。

### 3.2 Image：拥有 CPU 像素

```cpp
Image();
explicit Image(ImageInfo info, ImageMetadata metadata = {});
Image(std::size_t width, std::size_t height,
      PixelType type = PixelType::UInt8, std::size_t bands = 1);
```

| 调用 | 返回与语义 |
| --- | --- |
| `empty()` | bool；默认构造和移动后的对象为空 |
| `info()` / `metadata()` | const 引用，不允许直接改写内部布局或元数据 |
| `width()` / `height()` / `bands()` | std::size_t |
| `size()` | Size{width,height}；空影像返回Size{} |
| `pixelType()` | PixelType |
| `rowStrideBytes()` / `byteCount()` | std::size_t；空影像为0 |
| `setMetadata(metadata)` | 校验后替换元数据，失败保留原值 |
| `create(info)` | 同布局复用像素，不清零；不同布局分配零初始化存储；成功清空元数据 |
| `clone()` | Image；深复制像素及元数据 |
| 拷贝构造、拷贝赋值 | 已删除；显式clone()才复制像素及元数据 |
| 移动构造、移动赋值、`swap(other)` | 转移或交换所有权，无像素深复制 |
| `samples<T>()` | 可写/只读 std::span，覆盖整幅连续像素 |
| `bytes()` | 可写/只读 std::span<std::byte>，按 const 性质返回 |
| `row<T>(y)` | 可写/只读 std::span，长度为 width×bands |
| `at<T>(x,y,band=0)` | 左值对象返回可写/只读引用；临时对象的 const&& 入口返回值 |
| `view()` / `view(region)` | 非 const 拥有者返回 ImageView；const 拥有者返回 ConstImageView |

新建 Image 的像素为0；简单尺寸构造的颜色模型始终为 Unspecified，即使 bands=1或3。
访问样本时校验 T 与 PixelType，不能通过 row<float>() 读取 UInt16 并期待自动转换。
从临时 Image 获取 span/view 被禁止；具名 Image 可隐式转换成只读视图，借用不复制像素。
该禁令不阻止同步返回值函数接受临时Image：函数内部借用一个具名引用参数，调用结束前完成全部读取，不返回输入的借用视图。

### 3.3 ImageView / ConstImageView：借用 CPU 像素

二者分别是 `BasicImageView<false>` / `BasicImageView<true>` 的类型别名。
当前通过 Image.view()、view(region) 或视图.subview(region) 获取，没有公开的外部指针包装构造或默认构造入口。

| 调用 | 当前语义 |
| --- | --- |
| `info()/size()/width()/height()/bands()/pixelType()/empty()` | 与容器采用同名查询 |
| `rowStrideBytes()` / `isContinuous()` | 保留并检查父影像 stride，不假定 ROI 连续 |
| `row<T>(y)` / `at<T>(x,y,band=0)` | ImageView 可写；ConstImageView 只读 |
| `subview(region)` | 返回同类嵌套视图，保留原行间距 |
| `asConst()` | 返回 ConstImageView；可写视图也可隐式转只读视图 |
| `overlaps(other)` | bool；按实际逐行像素判断重叠，不把行间隙计入 |
| `validateRegion(info,region)` | 静态校验区域必须非空且位于布局内 |

`const ImageView` 仍是可写像素视图；要限制像素写入必须使用 ConstImageView。
视图不持有像素所有权或元数据。拥有者销毁、存储替换后视图失效；仅修改像素或同布局 create 不使其失效。
ROI 在滤波中被视为独立影像，不访问父图中 ROI 外的邻居。

## 4. 文件读写

### 4.1 读取入口

```cpp
ImageInfo readImageInfo(const std::filesystem::path& path, ImageReadOptions options = {});
Image readImage(const std::filesystem::path& path, ImageReadOptions options = {});
void readImage(const std::filesystem::path& path, Image& destination, ImageReadOptions options = {});
Image readImageWindow(const std::filesystem::path& path, ImageRegion region,
                      ImageReadOptions options = {});
void readImageWindow(const std::filesystem::path& path, Image& destination, ImageRegion region,
                     ImageReadOptions options = {});
```

重复读取同一文件使用 ImageReader：

```cpp
explicit ImageReader(const std::filesystem::path& path, ImageReadOptions options = {});
const ImageInfo& info() const;
const ImageMetadata& metadata() const;
Image read();
void read(Image& destination);
Image readWindow(ImageRegion region);
void readWindow(Image& destination, ImageRegion region);
```

ImageReader 可移动、不可拷贝；打开时解析头，不分配整图像素；同一 reader 不支持并发调用。
读取按签名探测格式，提供 raw 配置时改用显式 RAW；TIFF及多幅PNM默认读取第一幅。TIFF 可显式选择降采样概览，不提供任意页选择。
PNG/JPEG 的文件窗口仍解码整图；TIFF按相交strip/tile读取；ASCII PNM需扫描前面的采样。
文件窗口返回独立像素并记录 placv.window.x/y 元数据属性，不是内存视图。
若存在GeoTIFF/RPC描述，还会同步平移空间定位；CRS和PixelIsPoint键保持原值。

| ImageReadOptions 字段 | 类型与默认值 | 作用 |
| --- | --- | --- |
| maxDecodedBytes | std::size_t，512MiB | 返回像素缓冲预算；PNG/JPEG窗口还需容纳整图 |
| maxHeaderBytes | std::size_t，1MiB | 文本和目录头解析预算 |
| maxInputBytes | std::size_t，512MiB | 编码缓冲等输入预算，不是所有格式的文件总大小限制 |
| maxWorkingBytes | std::size_t，1GiB | 编解码工作缓冲预算，不是进程RSS硬上限 |
| raw | std::optional<RawImageOptions>，无值 | 显式指定RAW布局 |

RawImageOptions 的字段为 `ImageInfo info`、`ByteOrder byteOrder=Native`、`RawLayout layout=PixelInterleaved`、
`std::uint64_t dataOffset=0`、`std::size_t rowStrideBytes=0, bandStrideBytes=0` 和 `ImageMetadata metadata`。
stride 单位是字节，0表示紧密存储；ByteOrder 取 Native/LittleEndian/BigEndian，RawLayout 取 PixelInterleaved/BandSequential/LineInterleaved。

读取复用直接写入匹配的像素缓冲，不先生成完整临时结果再复制。新布局成功后才替换；打开/region/基本预算预检失败保留目标，解码开始后的复用失败可能部分写入并清空元数据。PNG/JPEG窗口仍有整图工作区，其他格式仍有行/块缓冲。详情见API_GUIDE批处理复用小节。

### 4.2 写出入口

```cpp
void writeImage(const std::filesystem::path& path, ConstImageView image,
                ImageWriteOptions options = {});
void writeImage(const std::filesystem::path& path, const Image& image,
                ImageWriteOptions options = {});
```

| ImageWriteOptions 字段 | 类型与默认值 |
| --- | --- |
| format | ImageFormat::FromExtension |
| byteOrder | ByteOrder::Native，用于 RAW/PFM/TIFF |
| rawLayout | RawLayout::PixelInterleaved |
| jpegQuality | int，90，合法范围1–100 |
| forceBigTiff | bool，false；经典偏移容纳不下时仍自动选择BigTIFF |
| metadata | std::optional<ImageMetadata>，无值；为视图提供描述或覆盖Image自带元数据 |
| preserveMetadata | bool，true；false显式要求丢弃元数据，仅写像素 |

ImageFormat 包含 FromExtension、Png、Jpeg、Tiff、Bmp、Pnm、Pfm、Raw。
写出接受具名 Image 或非连续 ROI；覆盖目标文件，格式/类型校验在打开之前，写入过程失败可能留下部分文件。
Image入口默认保存TIFF支持的GeoTIFF坐标/CRS、RPC、GDAL_METADATA与NoData；视图无自带元数据，需显式options.metadata。无法保留空间元数据的输出默认报错，可显式选择丢弃。
新增Image重载保持普通调用写法，函数指针须以准确签名消歧；没有公开的压缩等级、条带大小、窗口写入、内存编解码或原子替换接口。
窗口自动更新空间描述；resize/warp/金字塔等通用几何处理尚不自动推导元数据。支持标签与ROI示例见 [地理信息读写](API_GUIDE.md#地理信息读写)。

| 格式 | 读取采样概况 | 写出采样概况 |
| --- | --- | --- |
| PNG | 合法1/2/4/8/16位组合；调色板展开，16位保留 | UInt8/UInt16，1–4波段，stored Deflate无压缩率优化 |
| JPEG | 8位灰度/RGB，顺序式或渐进式Huffman DCT | UInt8灰度/RGB，基线4:4:4有损 |
| TIFF/BigTIFF | 八种标量类型，部分低位深和调色板；strip/tile及部分压缩 | 八种标量类型，单strip无压缩，可选大小端和BigTIFF |
| BMP | 非压缩调色板8位及24/32位输入 | UInt8灰度/RGB，8位调色板或24位 |
| PNM | P1–P6；PGM/PPM UInt8/UInt16 | 二进制PBM/PGM/PPM；PBM要求0/255 |
| PFM | Float32灰度/RGB，大小端 | Float32灰度/RGB，大小端 |
| RAW | 八种标量类型，三种布局及显式间距 | 八种标量类型，三种紧密布局，无自描述头 |

上表是 API 能力概况，格式变体及压缩限制以 [README](../README.md#读取格式与边界) 为准。

## 5. CPU 处理：统一形式与例外

### 5.1 三种输出形式

多数单输入算子采用下列已实现形式，以 meanBlur 为例：

```cpp
Image meanBlur(ConstImageView source, std::size_t kernel_size = 3,
               BorderMode border = BorderMode::Reflect101);
void meanBlur(ConstImageView source, Image& destination, std::size_t kernel_size = 3,
              BorderMode border = BorderMode::Reflect101);
void meanBlur(ConstImageView source, ImageView destination, std::size_t kernel_size = 3,
              BorderMode border = BorderMode::Reflect101);
```

| 形式 | 所有权及分配 | 元数据 |
| --- | --- | --- |
| 返回 Image | 独立拥有结果，创建结果像素存储 | 不继承输入元数据 |
| Image& 输出 | 自动准备布局；完全匹配时复用输出，否则计算新结果后替换 | 成功后清空旧元数据 |
| ImageView 输出 | 调用方预先准备精确布局，可写入ROI；不替换输出存储 | 不改持有者元数据，由调用方管理 |

输入可以是具名 Image，适配为 ConstImageView 时不复制像素。
同步返回Image、统计值或拥有者集合的CPU入口也接受临时Image：单输入采用const Image&&重载，多输入采用限定Image/ImageView/ConstImageView且至少一个Image为右值的重载。
它们只委托给原视图内核，算法、默认值、异常和元数据行为不变，不复制或移动输入像素；`std::move(image)`作为输入也不消耗image。
absdiff/addWeighted/magnitude/双图位运算支持任一或两个临时输入；remap支持源图及两幅映射图的任意临时组合。
split、统计、Otsu阈值标量、金字塔集合和CPU→GPU上传同样支持临时源图；merge已有的Image集合入口可同步借用临时集合。
Image&/ImageView输出重载的输入形式保持原样，未增加临时输入重载；不能把这一扩展用于保存视图、mask、span或构造借用集合。

```cpp
// 同步调用期间临时拥有者仍存活；结果拥有自己的像素。
placv::Image smooth = placv::gaussianBlur(placv::readImage("terrain.tif"), 5, 1.2);
placv::Image mask = placv::thresholdMask(placv::meanBlur(smooth), 100);
std::size_t selected = placv::countNonZero(placv::thresholdMask(smooth, 100));
```
输入和输出像素不允许重叠；Image& 输出也不能借用自身像素作为输入，即使请求改变输出布局。
参数错误保留旧目标；工作缓冲仍可能分配，不能把“输出复用”理解为整个算子零分配。

**输出位置和尺寸/类型参数的实际例外：**

| 函数 | Image& 输出的当前参数顺序 | ImageView 输出差异 |
| --- | --- | --- |
| convertTo | `(source, destination, type, scale=1, offset=0)` | 删除 type，由目标视图决定类型 |
| normalizeMinMax | `(source, destination, lower, upper, type, options={})` | 删除 type，由目标决定 |
| absdiff / magnitude / bitwiseAnd/Or/Xor | `(left, right, destination)` | 同位置 |
| addWeighted | `(left, right, destination, options)` | 同位置 |
| inRange | `(source, destination, lower, upper)` | 同位置 |
| thresholdMask / validMask | `(source, destination, value, mode=Binary)` / `(source, destination, no_data=nullopt)` | 同位置，目标须为UInt8/Gray单波段 |
| remap | `(source, map_x, map_y, destination, options={})` | 同位置，尺寸须与映射图一致 |
| resize | `(source, destination, Size, interpolation=Linear)` | 不传Size，由目标视图决定 |
| warpAffine / warpPerspective | `(source, destination, transform, Size, options={})` | 不传Size |
| sobel | `(source, destination, dx, dy, options={})` | options.outputType未指定时采用目标类型；指定时须匹配，限Float32/64 |
| pyrUp | `(source, destination, Size={})` | 不传Size |

上表除已明确写出的默认值外，其余默认值与下节主入口一致；不是所有位置都可统一机械推导。
split有返回集合及span<Image>输出两种形式，后者目标个数须等于源波段数；merge/buildGaussianPyramid仍只返回新对象或集合。otsuThreshold/统计函数返回标量或统计集合，没有上述三种输出形式。

Size{width,height}用于尺寸算子；Image/ImageView/GpuImage均有size()。AddWeightedOptions含alpha=1、beta=1、gamma=0且函数要求显式传入；WarpOptions含interpolation=Linear、border=Constant、borderValue=0；SobelOptions含outputType=nullopt、scale=1、delta=0、border=Reflect101。未指定Sobel类型时拥有者输出Float32、视图采用目标类型；显式类型须匹配视图。Options按const引用同步借用，新增字段仅末尾追加且默认保持旧行为；不承诺跨版本二进制ABI。

### 5.2 类型、颜色、波段与算术

```cpp
Image convertTo(ConstImageView source, PixelType type, double scale = 1, double offset = 0);
std::vector<Image> split(ConstImageView source);
void split(ConstImageView source, std::span<Image> destinations);
Image merge(std::span<const ConstImageView> bands, ColorModel color_model = ColorModel::Unspecified);
Image merge(std::span<const Image> bands, ColorModel color_model = ColorModel::Unspecified);
Image merge(std::initializer_list<ConstImageView> bands, ColorModel color_model = ColorModel::Unspecified);
Image cvtColor(ConstImageView source, ColorConversion conversion);
Image absdiff(ConstImageView left, ConstImageView right);
Image addWeighted(ConstImageView left, ConstImageView right, const AddWeightedOptions& options);
Image magnitude(ConstImageView x, ConstImageView y);
Image bitwiseAnd(ConstImageView left, ConstImageView right);
Image bitwiseOr(ConstImageView left, ConstImageView right);
Image bitwiseXor(ConstImageView left, ConstImageView right);
Image bitwiseNot(ConstImageView source);
```

ColorConversion 只有 RGBToGray、RGBAToGray、GrayToRGB、RGBAToRGB；没有BGR互换、HSV或其他色彩空间入口。
merge 输入必须是同尺寸同类型的单波段影像；默认颜色模型是Unspecified。split 的各结果标记为Gray，不保留原逐波段元数据。
双图算术、magnitude及双图位运算只要求尺寸、类型、波段匹配；颜色标签不参与匹配。返回/拥有者输出沿用第一输入标签，视图输出保留目标标签；cvtColor保留颜色语义及转换目标检查。完整ImageInfo相等和拥有者存储复用判断仍包含ColorModel。
magnitude 仅接受Float32/Float64；位运算仅接受整数，按整数位模式执行，没有标量或mask参数。

### 5.3 阈值、掩码和直方图

```cpp
Image threshold(ConstImageView source, double value, double maximum = 255,
                ThresholdMode mode = ThresholdMode::Binary);
Image inRange(ConstImageView source, std::span<const double> lower, std::span<const double> upper);
Image thresholdMask(ConstImageView source, double value, ThresholdMode mode = ThresholdMode::Binary);
Image validMask(const Image& source, std::optional<double> no_data = std::nullopt);
Image validMask(ConstImageView source, std::optional<double> no_data = std::nullopt);
double otsuThreshold(ConstImageView source);
Image thresholdOtsu(ConstImageView source, double maximum = 255,
                    ThresholdMode mode = ThresholdMode::Binary);
Image adaptiveThreshold(ConstImageView source, std::size_t block_size = 11, double offset = 2,
                        AdaptiveMethod method = AdaptiveMethod::Gaussian, double maximum = 255,
                        ThresholdMode mode = ThresholdMode::Binary);
Image equalizeHist(ConstImageView source);
Image clahe(ConstImageView source, double clip_limit = 2, std::size_t tiles_x = 8, std::size_t tiles_y = 8);
```

ThresholdMode 包含 Binary、BinaryInverse、Truncate、ToZero、ToZeroInverse；Otsu与自适应二值输出只接受前两种。
AdaptiveMethod包含Mean、Gaussian；影像Otsu、自适应阈值、均衡和CLAHE接受单波段UInt8/UInt16，16位使用完整65536 bins。通用histogram可显式配置八类型范围。
threshold 支持八种类型和多波段，输出保留类型；inRange 的每波段上下界必须齐全，结果为单波段UInt8/Gray，0或255。
有效性掩码统一UInt8单波段、0/非零，生产者输出Gray的0/255；保留类型的二值影像不属于掩码接口。
thresholdMask只接受单波段八类型、有限阈值及Binary/BinaryInverse；严格>或<=比较，NaN/Inf总输出0，有限NoData仍参与比较。
validMask要求全波段有限且不等于NoData：Image入口读取逐波段元数据，显式no_data覆盖全部波段；视图无元数据，省略no_data仅检查有限性。逐波段不同NoData的ROI先生成全图掩码再裁相同窗口。
两者提供Image&复用和ImageView输出，输出无元数据且拒绝重叠，返回形式接受临时Image。完整调用及组合见API_GUIDE的有效性小节。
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


### 5.4 滤波、梯度与形态学

```cpp
Image meanBlur(ConstImageView source, std::size_t kernel_size = 3, BorderMode border = BorderMode::Reflect101);
Image medianBlur(ConstImageView source, std::size_t kernel_size = 3, BorderMode border = BorderMode::Replicate);
Image gaussianBlur(ConstImageView source, std::size_t kernel_size, double sigma,
                   BorderMode border = BorderMode::Reflect101);
Image sobel(ConstImageView source, unsigned dx, unsigned dy, const SobelOptions& options = {});
Image erode(ConstImageView source, std::size_t kernel_size = 3, MorphShape shape = MorphShape::Rectangle,
            std::size_t iterations = 1, BorderMode border = BorderMode::Reflect101);
Image dilate(ConstImageView source, std::size_t kernel_size = 3, MorphShape shape = MorphShape::Rectangle,
             std::size_t iterations = 1, BorderMode border = BorderMode::Reflect101);
Image morphology(ConstImageView source, MorphOperation operation, std::size_t kernel_size = 3,
                 MorphShape shape = MorphShape::Rectangle, std::size_t iterations = 1,
                 BorderMode border = BorderMode::Reflect101);
```

这些算子接受八种输入类型；Sobel 输出限Float32/Float64且颜色模型为Unspecified，其余保持输入布局含义。
核为正奇数正方形，只有一个kernel_size；没有公开非方形核、自定义卷积核、anchor、独立sigmaX/sigmaY参数。
Sobel 固定3×3一阶导数，(dx,dy)只能是(1,0)/(0,1)，默认不除以8。
MorphShape 为 Rectangle/Cross/Ellipse；MorphOperation 为 Erode/Dilate/Open/Close/Gradient/TopHat/BlackHat。
iterations 作用于每个腐蚀/膨胀阶段，零次阶段为恒等；形态学差值按原类型饱和。

### 5.5 重采样、变换与金字塔

```cpp
Image resize(ConstImageView source, Size size,
             Interpolation interpolation = Interpolation::Linear);
Image flip(ConstImageView source, FlipAxis axis);
Image remap(ConstImageView source, ConstImageView map_x, ConstImageView map_y, const WarpOptions& options = {});
Image warpAffine(ConstImageView source, const AffineTransform& transform, Size size, const WarpOptions& options = {});
Image warpPerspective(ConstImageView source, const PerspectiveTransform& transform, Size size,
                      const WarpOptions& options = {});
Image pyrDown(ConstImageView source, BorderMode border = BorderMode::Reflect101);
Image pyrUp(ConstImageView source, Size size = {});
std::vector<Image> buildGaussianPyramid(ConstImageView source, std::size_t levels = 4,
                                       BorderMode border = BorderMode::Reflect101);
```

Interpolation 为 Nearest/Linear，FlipAxis 为 Horizontal/Vertical/Both。
resize 的Nearest取floor(dst×srcSize/dstSize)，Linear用半像素中心并钳制到边缘，缩小不自动抗混叠。
AffineTransform/PerspectiveTransform为具名结构，coefficients分别保存行优先6/9项，默认单位变换；源→目标前向矩阵，内部求逆采样。identity/inverse/compose的顺序、校验及数值异常契约见API_GUIDE尺寸与Options小节；不估计矩阵。
remap 的两幅图为同尺寸单波段Float32/Float64，存放绝对源像素坐标，可以使用不同浮点类型；非有限坐标使用背景。
pyrDown 固定二项式5抽头核，采源偶数坐标，输出ceil半尺寸；pyrUp零插入重建，0尺寸表示两倍，显式尺寸允许相差1。
金字塔levels包含独立拷贝的原图，到1×1停止；不是单独存放缩小层，也不会重复末层。

### 5.6 统计与归一化

```cpp
std::vector<BandStatistics> statistics(ConstImageView source, const StatisticsOptions& options = {});
std::vector<BandMinMax> minMax(ConstImageView source, const StatisticsOptions& options = {});
std::size_t countNonZero(ConstImageView source);
Image normalizeMinMax(ConstImageView source, double lower, double upper, PixelType type,
                      const StatisticsOptions& options = {});
```

| 类型 | 字段与意义 |
| --- | --- |
| PixelPosition | `std::size_t x=0, y=0`，相对于输入ROI |
| BandMinMax | `std::size_t count=0`；`double minimum=0, maximum=0`；`PixelPosition minimumPosition, maximumPosition` |
| BandStatistics | 与BandMinMax同类字段，另有 `double mean=0, standardDeviation=0`；不是从BandMinMax继承 |
| StatisticsOptions | `std::optional<ConstImageView> mask`；`std::optional<double> noData`；`bool ignoreNonFinite=true` |

统计逐波段返回，总体标准差；并列极值取第一个位置。无有效样本时count=0，数值为NaN，位置不可使用。
mask要求同尺寸单波段UInt8，非零有效；noData为调用方显式提供的原始值，作用于全部波段，不读取元数据中的逐波段NoData。该便捷选项逐样本筛选，可能产生不同波段count；共享整像素有效性使用validMask与mask。
ignoreNonFinite=false 对选中非有限值报错；countNonZero限单波段，NaN也计为非零。
normalizeMinMax 的常量波段映射到lower，排除样本输出浮点NaN/整数0，不额外返回有效性掩码。

## 6. GPU 接口及 CPU/GPU 差异

### 6.1 设备影像与传输

```cpp
bool gpuAvailable(int device_index = 0) noexcept;
GpuImage upload(ConstImageView source, const GpuContext& context = {});
void upload(ConstImageView source, GpuImage& destination, const GpuContext& context = {});
Image download(const GpuImage& source, const GpuContext& context = {});
void download(const GpuImage& source, Image& destination, const GpuContext& context = {});
```

GpuImage 默认构造为空，可移动、不可拷贝；提供 empty/info/size/width/height/bands/pixelType/deviceIndex 查询，空对象deviceIndex=-1。
没有公开构造尺寸、create/clone、row/at、ROI、底层指针或Tensor共享接口。
upload支持非连续CPU视图，download返回独立CPU影像；两者都有目标缓冲复用重载，均不传播元数据。upload要求布局和显式/default设备0匹配才复用，download按完整ImageInfo匹配；原生存储类型直接复制，Int8/Int16/UInt32使用CPU转换工作缓冲。
upload另有const Image&&输入重载，允许 `upload(meanBlur(readImage(path)))`，同步传输完成后才结束调用。
支持八种逻辑类型；设备中Int8/Int16提升为Int32，UInt32提升为Int64，查询仍返回原逻辑类型。

### 6.2 当前设备算子清单

GPU输入均为const GpuImage&，返回对应GpuImage；所有传输/算子最后均接收const GpuContext& context={}。GpuContext只有std::optional<int> deviceIndex，默认无值；上传选择0，其他操作推导源设备，显式索引必须非负且匹配驻留源。remap的源图与映射图须同设备；不自动迁移。

| 操作 | GPU 默认参数及与 CPU 的差异 | GpuImage&输出 |
| --- | --- | --- |
| convertTo | type必填，scale=1，offset=0 | 有，第二位 |
| threshold | value必填，maximum=255，mode=Binary | 有，第二位 |
| meanBlur | kernel_size=3，border=Reflect101 | 有，第二位 |
| gaussianBlur | kernel_size、sigma必填，border=Reflect101；CPU/GPU一致，sigma有限且>0 | 有，第二位 |
| resize | Size必填，interpolation=Linear；与CPU一致 | 有，第二位 |
| remap | map_x/map_y必填，WarpOptions默认Linear/Constant/borderValue=0 | 无 |
| warpAffine / warpPerspective | transform/Size必填，WarpOptions与CPU一致 | 无 |
| pyrDown | border=Reflect101 | 有，第二位 |
| buildGaussianPyramid | levels=4，border=Reflect101 | 无，返回std::vector<GpuImage> |

CPU/GPU 都同步执行；GPU 显式上传和下载，中间算子不自动搬回CPU，不支持的操作没有GPU重载。
中值、形态学、位运算、直方图方法、Sobel、pyrUp及文件IO当前只有CPU实现。
GPU 输出复用要求同布局、同设备且不是源对象；参数错误保留旧输出，CUDA运行失败可能使复用输出部分更新。
默认CPU构建仍提供GPU声明，但gpuAvailable返回false、显式GPU调用抛出DeviceError。
GpuContext预留执行选项扩展位置，目前没有stream/event字段、异步提交、取消或跨设备自动迁移。现有函数永远保持完成后返回；将来异步接口须另定寿命/完成/错误契约。GPU滤波分配整图Float64工作缓冲。

## 7. 必须与签名一起审定的行为

| 维度 | 当前约定 |
| --- | --- |
| 空输入 | 普通处理拒绝；Image/GpuImage可以空构造作为输出占位 |
| 原始精度 | 读取保留支持的原始类型，类型转换需显式调用；不自动归一化到8位 |
| 数值规则 | 通常使用double中间值；整数半值远离零并饱和，NaN转整数为0，Float32溢出为有符号Inf |
| 通道规则 | HWC、RGB顺序；灰度采用.299R+.587G+.114B，没有gamma/alpha合成 |
| 无效值 | validMask显式提取有效性，统计/归一化按显式选项筛选；普通CPU/GPU算子不解释NoData，不做有效性加权；通用histogram可显式使用mask。调用方在邻域/重采样前处理无效数据，事后掩码不能防止污染 |
| 边界 | 邻域只接受Replicate/Reflect101；warp/remap另支持Constant；pyrUp固定Reflect101 |
| 元数据 | 读入/显式clone保留；窗口更新空间原点；普通处理/传输不继承；Image的TIFF写出保存受支持的空间与GDAL标签 |
| 线程与寿命 | reader不支持自身并发；处理调用期间不得并发修改其输入、输出和借用存储 |
| 失败恢复 | 参数校验先于像素写入；不提供所有运行期失败的事务回滚，文件写出也非原子操作 |
| 扩展边界 | 新增能力不应改变已定型接口、默认值或调用流程；内部实现调整不能重新定义契约 |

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

## 8. 从调用代码审查设计

以下片段假定 source 已是具名CPU Image。直方图示例另要求单波段UInt8/UInt16。

```cpp
placv::Image converted = placv::convertTo(source, placv::PixelType::Float32);
placv::Image smooth = placv::gaussianBlur(converted, 5, 1.2);
placv::Image gradient = placv::sobel(smooth, 1, 0);

placv::Image reusable;
placv::meanBlur(source, reusable, 3);
placv::meanBlur(source, reusable, 3); // 复用输出，工作缓冲另计。

placv::ConstImageView roi = source.view({0, 0, 64, 64}); // source尺寸至少64×64。
placv::Image cropped = placv::medianBlur(roi, 3);

std::vector<placv::Image> pyramid = placv::buildGaussianPyramid(source, 5);
placv::writeImage("last-level.tif", pyramid.back());
```

```cpp
// CPU 默认路径可用；此片段还要求启用CUDA且设备可用。
placv::GpuImage device = placv::upload(source, {.deviceIndex = 0});
placv::GpuImage filtered = placv::gaussianBlur(device, 5, 1.2);
placv::GpuImage half = placv::pyrDown(filtered);
placv::Image result = placv::download(half);
```

审查时建议分别判断：日常调用是否简短、参数能否凭名称理解、CPU/GPU是否足够一致、类型/掩码是否适合原项目，以及已有内存能否低成本接入。
当前没有通用Mat式矩阵运算、特征/描述子/匹配、几何模型估计、立体匹配、DNN或GUI接口；这些缺失不能通过更改上述既定接口来隐式补齐。
本项目可以成为替换原项目OpenCV使用点的基础，但本文不表示OpenCV全模块覆盖，也不表示数值行为与OpenCV逐位等同。

## 9. 定型状态与核对方式

- 当前状态：公开实现已存在，常用API尚未完成整体审定；D03已处理，其余设计点仍供用户判断。本文同步描述地理信息修复及安全临时输入重载的实际行为。
- 文档依据：第2节列出的11个公开头文件，以及现有输出准备、通道、阈值和设备处理实现；签名以头文件为准。
- 后续若决定调整某个设计点，应先完成对应实现与回归验证，再将最终签名和行为写回 [API 使用指南](API_GUIDE.md)，标明定型范围。
- 定型后执行 [AGENTS.md](../AGENTS.md#常用-api-定型与长期维护) 的长期固定规则，不以保留旧接口或版本升级代替接口不变的要求。
