# PlaCV 项目架构

独立构建的 C++20 影像容器、读写和基础处理库，默认 CPU 仅依赖标准库。可选 CUDA 后端依赖 PlaMatrix 安装包的公开 Tensor，当前未接入 PlaScan 主工程。

```text
include/placv/
  error.h                 Error分类、IoError及共享IoErrorCode
  core/image_info.h       像素类型、尺寸、颜色模型、区域和元数据
  core/size.h             像素尺寸Size{width,height}
  core/image_view.h       非拥有、带行间距的可写/只读视图
  core/image.h            拥有类型化存储、支持 create 复用布局的 Image
  core/detail/image_input.h 私有约束与输入借用辅助，仅用于同步返回值重载
  io/image_reader.h       Reader、整图/头信息/窗口读取和错误契约
  io/image_writer.h       格式选择、写出选项及带路径错误
  imgproc.h               类型、通道、颜色、掩码、统计、重采样和滤波接口
  imgproc/types.h         阈值/插值/边界枚举与加权、Sobel、几何Options
  imgproc/transform.h     仿射/透视具名结构、单位/求逆/组合契约
  imgproc/mask.h          统一UInt8掩码、thresholdMask与validMask接口
  imgproc/histogram.h     直方图配置/计数、预计算Otsu及阈值输出接口
  imgproc/filtering.h     均值/中值、形态学、位运算及直方图接口
  imgproc/geometry.h      remap、仿射/透视和高斯金字塔接口
  gpu.h                   不暴露后端类型的 GpuImage、显式传输及 GPU 重载
  placv.h                 聚合公开头
src/
  core/image.cpp          类型、尺寸校验、像素存储和生命周期
  core/georeference.cpp   GeoTIFF元数据校验、窗口坐标及RPC偏移调整
  imgproc/detail.h        私有类型分发、饱和转换、输入和边界校验
  imgproc/point.cpp       转换、算术、阈值和范围掩码
  imgproc/channels.cpp    通道拆合及 RGB/灰度转换
  imgproc/statistics.cpp  掩码/NoData 选择、逐波段统计与归一化
  imgproc/mask.cpp        阈值掩码、逐波段NoData/非有限值提取
  imgproc/mask_detail.h   掩码布局及统计输入共用校验
  imgproc/resample.cpp    最近邻/双线性缩放、翻转
  imgproc/filters.cpp     可分离高斯滤波与 3x3 Sobel
  imgproc/output.cpp      自动创建/复用 Image 输出，调用同一组视图内核
  imgproc/output.h        新算子共享的输出准备、别名校验及替换辅助
  imgproc/neighborhood.cpp 均值和中值滤波
  imgproc/morphology.cpp  结构元素、迭代腐蚀/膨胀及复合操作
  imgproc/bitwise.cpp     整数位模式运算
  imgproc/histogram_data.cpp 通用八类型直方图、掩码计数与预计算Otsu
  imgproc/histogram.cpp   Otsu、自适应阈值及全局均衡
  imgproc/clahe.cpp       完整位深直方图、裁剪和 tile 中心插值
  imgproc/geometry.cpp    逆向采样、浮点映射图及边界处理
  imgproc/geometry_math.h 矩阵校验与缩放归一化求逆
  imgproc/transform.cpp   仿射/透视公开求逆及组合，无第三方依赖
  imgproc/pyramid.cpp     固定二项式核、上下采样和金字塔集合
  io/image_reader.cpp     格式分发、预算、错误封装和压缩图像裁剪
  io/raw_reader.cpp       RAW 布局与通用按行窗口读取
  io/pnm_reader.cpp       P1–P6/PFM 头解析、ASCII 采样
  io/bmp_reader.cpp       DIB、调色板、朝向与行布局
  io/compressed_reader.cpp PNG/JPEG 头探测和完整解码适配
  io/tiff_pyramid.cpp     分块生成独立的 PackBits BigTIFF 多级缓存
  io/tiff_reader.cpp      TIFF strip/tile、类型、预测及窗口读取
  io/image_writer.cpp     写出分发、参数/格式校验及错误封装
  io/write_common.*       检查式二进制输出、字节序及行采样
  io/write_formats.cpp    BMP、PNM、PFM、RAW 编码
  io/write_png.cpp        流式 stored Deflate、CRC/Adler 及16位PNG
  io/write_tiff.cpp       大小端经典 TIFF/BigTIFF、标量位模式保存
  io/write_tiff_metadata.* 地理标签、RPC、GDAL元数据和NoData编码
  io/write_jpeg.cpp       独立基线 DCT、量化和规范 Huffman 编码
  io/detail/             私有文件定位、文本扫描、栅格描述和 TIFF 目录
  io/detail/tiff_metadata.* GeoTIFF/RPC/GDAL标签读取与类型校验
  io/codecs/             独立的 PNG、JPEG、Deflate、TIFF 压缩实现
  gpu/image.cpp          GpuImage 生命周期及查询
  gpu/storage.h          隐藏后端 Tensor 的所有权边界
  gpu/transfer.cpp       PlaMatrix 公开分配/传输、整数存储映射
  gpu/processing.cpp     GPU 参数校验、输出复用及工作区准备
  gpu/runtime.h          设备选择、恢复和错误传播
  gpu/kernels.h          主机与 CUDA 内核之间的私有视图接口
  gpu/device.cuh         设备采样、舍入饱和和边界辅助
  gpu/filters.cu         类型转换、阈值及可分离滤波 CUDA 内核
  gpu/geometry.cu        缩放、remap 和变换 CUDA 内核
  gpu/unavailable.cpp    CPU-only 构建的明确不可用错误
tests/                    PlaTest 测试运行器、断言及确定性最小夹具
examples/image_info.cpp   只读影像信息命令行示例
cmake/                    安装后 CMake package 配置；MSVCDependencies.cmake 修复本地化 Ninja 头依赖探测
3rdparty/opencv/          本地参考源码，未参与构建
docs/API_GUIDE.md         读取、容器、ROI、处理和统计的统一调用约定
docs/API_DESIGN.md        当前公开接口、默认参数、CPU/GPU差异与定型审查入口
```

## 内存与接口边界

`Image` 采用不同标量 `std::vector` 的 `std::variant`，保证对齐及对象寿命，不把未建立对象寿命的任意字节缓冲当作标量数组。
公开像素访问有类型和边界检查；Image仅可移动，显式clone深复制像素与元数据，视图借用共享像素。基础存储固定为连续 HWC，ROI 视图保留父行间距。
可直接按宽、高、类型和波段创建 Image，通过 row<T>() 访问行、view(region) 获取 ROI；Image 与视图的尺寸/类型查询保持一致。

`ImageInfo` 只描述内存中的影像；磁盘的大小端、倒序行、平面布局及压缩方式由私有栅格描述保存。
`ImageReader` 用 pimpl 隐藏流和格式实现，先解析头，再在预算内按请求读取。文件状态不与返回的 `Image` 共享；返回值与Image&输出共用直接写入目标的内核，匹配布局不再分配结果Image，成功安装当前文件元数据。复用解码晚期失败可部分写入并清空元数据，新布局采用成功后提交。
`readImageInfo/readImage/readImageWindow` 是同一 reader 的便捷封装，没有第二套解码行为。

`ImageMetadata` 的 scale/offset、NoData 仅作描述，读取路径保持原始采样。不在读取时隐式做可视化拉伸、归一化、无效像素填补或颜色空间变换。
`imgproc.h` 的处理函数接受只读视图，具名 `Image` 可无复制借用为输入；按调用分发标量类型，内部按行访问而不假定 ROI 连续。
同步返回值入口另提供const Image&&重载，多输入使用限制类型且至少包含一个临时Image的受约束重载；内部只把具名引用转换为视图，委托原实现，不复制或移动输入。
Image本身的右值view/span获取和右值到ConstImageView的转换继续禁止；输出复用重载的输入契约不变。上传临时CPU影像也同步完成，不保留借用。
返回值处理输出拥有独立内存，不继承文件元数据；`Image&` 输出自动准备布局、复用匹配存储，成功清空元数据。
需要精确控制 ROI 时显式传目标视图，该入口不修改持有者元数据；两种输出都拒绝输入像素别名。
统计显式支持掩码/NoData；minMax 和归一化仅归约极值，避免不必要的二阶矩计算。
尺寸算子使用Size；加权、Sobel和几何算子用简单Options结构收拢配置，同步按const引用借用，参数在进入像素循环前解析。多影像输入先列完再放输出；坐标变换结构保存行优先源→目标矩阵，compose(before)约定先before再当前变换，公开inverse返回实际矩阵逆；采样内核继续使用避免除法溢出的齐次等价逆矩阵。
所有掩码使用同尺寸单波段UInt8，输入0/非零，生成0/255。validMask(Image)显式读取逐波段NoData并要求整像素有效，视图须显式传NoData；thresholdMask与保留类型的threshold独立。普通CPU/GPU邻域与重采样不解释NoData，不存在隐式掩码或无效权重归一化；调用方在进入这些算子前处理无效数据。
split提供span<Image>输出，先验证所有别名并准备不匹配目标，全匹配路径不分配像素或工作数组；merge借用Image或视图集合，经同一内核合并，不额外组装或复制输入像素。
高斯滤波使用两次一维卷积和有限行 Float64 缓存，避免整数中间舍入和整幅中间影像；Sobel 按行读取并展开非零核项，输出 Float32/64。
CPU 算子同步执行，没有线程池。均值使用有限行缓存，整数15–31及符合数值范围条件的Float32 25–31奇数核采用滑动和，其他情况使用可分离卷积；矩形形态学拆成水平/垂直阶段，整数7–255奇数核使用单调队列；浮点保留原比较次序，其他形状直接扫描结构元素。单次腐蚀/膨胀直接写目标。
带halo的磁盘窗口滤波由TiledWorkflow回归与整图逐像素核对，包含ROI、预算、复用及元数据边界；尚无文件流式调度器。
UInt8中值7–255奇数核使用滑动直方图，其余中值使用单窗口工作区；自适应阈值直接从整数输入生成有限行Float64缓存，不分配两幅整图Float64中间影像；CLAHE 使用完整 UInt8/UInt16 bins 和逐 tile 查找表，不隐式压缩位深。
金字塔用有限行 Float64 缓存；warp逐像素生成坐标并跨波段复用邻点与权重，不分配整幅映射图。

写出按行处理非连续视图，保留目标格式支持的采样类型；PNG 采用流式不压缩 Deflate，TIFF 使用单 strip，JPEG 为独立基线编码。
IO 无GPU隐式传输；ImageMetadata可携带GeoTiffMetadata的原始坐标/CRS/RPC字段，TIFF读写不依赖GDAL或libtiff。
拥有者writeImage重载使用Image元数据，视图重载使用显式options.metadata，二者共用同一编码器；不支持保存空间描述的输出默认拒绝，preserveMetadata=false表示显式丢弃。
文件窗口使用forWindow调整tiepoint、4×4矩阵和RPC栅格偏移，不进行重投影。GDAL_METADATA作为原文保留，NoData作为公共波段值写回。
普通像素算子/GPU仍不自动传播元数据，通用几何变换也不自动推导新空间描述。写入异常带路径，文件原子替换由调用方负责。

GpuImage 是 move-only pimpl，公开头不包含 PlaMatrix/CUDA。CPU 库只编译不可用实现，不查找 GPU 依赖；启用测试时单独查找 PlaTest 安装包。
CUDA 构建中 Tensor 管理设备存储和传输，PlaCV 的图像内核只拿公开 data_ptr；不依赖 PlaMatrix 内部实现，也不修改相邻源码。
源图显式上传一次后连续处理，输出可复用；Int8/Int16/UInt32 在设备内提升为后端可表示的精确整数类型。
GPU参数及别名校验在写入前完成，内核同步并传播错误，恢复调用前设备；滤波使用整图Float64中间缓冲。上传/下载提供输出复用，原生类型直接CUDA复制；三种提升整数类型使用CPU转换工作缓冲，保持目标显存/CPU像素复用。
GpuContext作为所有GPU传输/算子的末尾参数，以可选deviceIndex选择上传设备或约束驻留源设备；不隐式迁移。当前无stream/event字段，将来扩展选项仍保持同步返回，异步提交须独立约定寿命/完成/错误。
没有异步流、隐式 CPU 回退或全算子 GPU 覆盖；支持矩阵和详细内存契约见 [API 指南](API_GUIDE.md)。

主动诊断的错误统一继承Error，category区分参数、范围、资源、状态、计算、设备和IO；读写异常共用IoErrorCode并携带路径。标准分配异常仍可传播，IO边界转换为ResourceLimit；GPU执行边界封装后端标准异常并保留嵌套原因。
普通运算匹配忽略颜色标签，拥有者结果沿用第一输入标签、视图保留目标标签；cvtColor仍检查语义。完整ImageInfo相等和拥有者存储复用继续包含标签。
公开histogram支持单波段八类型范围/掩码及独立诊断计数；UInt8/UInt16默认逐值桶。预计算Otsu只扫描桶，thresholdOtsu输出重载返回double阈值并复用Image。

## 验证边界

测试统一使用 PlaTest 0.3 的注册、断言、fixture、筛选和 JUnit XML 报告，通过 `platest_discover_tests` 逐用例接入 CTest。
原有 21 组的检查全部保留，其中 Image 拆为八种类型和参数验证；加上 15 个细粒度用例、7 个编解码健壮性用例及 11 个缩放/滤波精度及掩码用例和3个磁盘窗口分块流程用例、5个算子优化回归用例，共 70 项，不再维护独立的旧运行器。
`test_support.h` 中的 `require`、`throws` 和 `readError` 委托 PlaTest，失败上下文保留原始调用位置。
PlaTest 仅链接测试目标；`PLACV_BUILD_TESTS=OFF` 时不查找它，PlaCV 安装包也不依赖它。
`test_codec_robustness.cpp` 通过公开 IO 接口执行固定截断与字节变异，覆盖 PNG/JPEG、大小端 TIFF/BigTIFF、头信息/整图/窗口和四类预算；PNG CRC 修复使部分变异进入像素解码路径。
`test_processing_precision.cpp` 固定 Float32 半尺寸/通用线性缩放和 5 点高斯的数值规则，覆盖指数范围边界、次正规数、极值、NaN/Inf、符号零、非连续 ROI 与目标哨兵；有限结果逐位比较，NaN 检查其分类，不放宽已有数值断言；额外覆盖长行的异常块、尾块和密集异常回退。
`test_mask_fast.cpp` 验证六种整数的无 NoData 常量掩码路径、逐波段/显式 NoData、浮点非有限值，以及 ROI、元数据、别名和输出复用规则。
`cmake/Validate.cmake` 提供可供本地或 CI 调用的串行构建、测试和安装验证入口；`tests/package` 独立验证已安装的聚合头、ROI、输出复用和 Float32 TIFF 读写，不链接 PlaTest。
`PLACV_WITH_SANITIZERS` 默认关闭，开启时为 GCC/Clang CPU 库和调用方传播 ASan/UBSan 编译及链接选项；不更改公开 API 或普通发布配置。

`test_histogram.cpp`覆盖八类型范围、ROI/掩码、边界/非有限值、逐值16位、预计算Otsu及同时取得阈值和输出；`test_error_color_context.cpp`固定Error分类、共享IO代码、宽松颜色匹配、CPU不可用与真实GPU上下文行为。
CTest 包含影像生命周期、ROI、类型、整数溢出、RAW 三种布局、字节序、精度、PNM/PFM/BMP、PNG/JPEG/TIFF、损坏数据和内存预算检查。
`test_processing.cpp`、`test_spatial.cpp`、`test_statistics.cpp` 验证八种标量类型、非连续 ROI、整数边界、
掩码与 NoData、非有限值、半像素插值、边界扩展和梯度符号；高斯输出与独立的直接二维卷积对照。
`test_destination.cpp`、`test_resample_destination.cpp` 验证缓冲复用、实际行像素重叠、目标 ROI 外哨兵、参数错误时不写入及浮点位模式保留。
`test_simple_api.cpp` 验证直接 Image 输入、12 个自动输出入口、跨类型布局替换及失败时保留旧目标。
`test_api_workflow.cpp` 验证容器简化接口、split/merge 直接衔接，以及文件读取、窗口、ROI、处理和统计的集成调用。
`test_temporary_input.cpp` 编译期验证临时调用可用但视图/span借用仍禁用，运行期验证八类型单输入、混合多输入、remap组合、文件链式调用及原存储不被消费。
`test_mask.cpp` 验证八类型阈值掩码、逐波段NoData、全像素有效性、NaN/Inf、非零输入掩码、ROI/输出复用、别名与失败行为，并固定普通算子不自动解释NoData的契约。
`test_extended_processing.cpp` 验证八类型邻域参考、形态学组合、整数位运算、16位直方图、CLAHE 裁剪/补边/插值及目标哨兵。
`test_geometry.cpp` 验证前向矩阵语义、remap、奇异矩阵、非有限坐标和与独立二维参考一致的高斯上下采样。
`test_reuse.cpp`验证八类型拆分/RAW复用、各编码格式与窗口的像素地址、GeoTIFF/NoData刷新、克隆/移动及晚期失败边界；test_gpu中的传输复用覆盖八类型、非连续ROI、布局变化、无效设备与空输入。
`test_options_transform.cpp` 验证Size、Options及输出复用、非连续映射图、视图类型冲突和失败不写入；用不交换的缩放/平移验证组合顺序，验证仿射/透视求逆、矩阵尺度和奇异/非有限/溢出路径。
`test_writers.cpp` 验证各编码器读回、大小端、经典/BigTIFF、RAW布局、位深/浮点位模式及写出失败路径。
`test_geotiff.cpp` 使用独立构造的TIFF夹具，验证核心地理标签、RPC、PixelIsPoint、GDAL元数据、NoData、窗口偏移、大小端/BigTIFF互换和失败前不截断目标。
`test_gpu.cpp` 在 CPU 构建验证不可用契约，在 CUDA 构建要求真实 GPU，对照八类型 CPU 结果和显式传输、几何/金字塔及参数错误行为。
测试夹具生成在实际构建树，agent 的验证构建树和额外实验均放在项目根目录的 `tmp/` 下。
文件格式支持范围以根目录 README 为准，不以文件扩展名或单个成功样例推断完整格式覆盖。

`benchmarks/` 提供默认关闭的真实文件CPU基准目标 `placv_benchmark`，只调用公开API；分别测量预打开读取、转换、滤波、缩放和含打开/读取的流程，CSV记录配置和确定性校验。具体命令、内存预算与计时范围见README，不将合成测试视为真实数据性能结论。

无压缩、无预测器、非调色板的8bit及以上交错TIFF按连续区间或逐行直接读入目标并处理字节序；其他交错解码结果逐行复制，平面/调色板/位打包继续使用原路径。原有strip/tile输入与工作预算校验保留。基准CLI检查仅在测试和基准均开启时注册，默认无额外运行时依赖。
