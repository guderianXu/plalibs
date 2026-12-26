# PlaMatch 当前项目结构与接口

最新大图与默认负载实测见 [大图优化报告](SCALE_OPTIMIZATION.md)，前轮记录见 [PlaMatrix 优化复核](PLAMATRIX_RECHECK.md)。正式 preset 仍默认指向相邻库；本轮一次性对照构建使用固定副本，以排除外部源码变化。

更新于 2026-12-12。HCT 高斯/MLDB 使用 PlaMatrix 显式 ordered_sum，短掩膜统一使用 nonzero，具体舍入、分块、诊断与验证见 [顺序归约接入](ORDERED_REDUCTION.md)。此前性能阶段见 [CUDA 性能记录](CUDA_PERFORMANCE.md)。

## 1. 强制边界

- C++20，默认运行时只有标准库；没有 OpenCV 或第三方图像解码器。
- PNG 的 zlib/DEFLATE、JPEG 熵解码/IDCT、TIFF LZW/PackBits、BMP 与 PNM 均由本项目实现。
- GPU 计算仅允许调用 PlaMatrix 的公开 API。本库不编译设备内核，不引用 GPU SDK，不依赖 `plamatrix/internal/`。
- Qt 工程、`.pimatch`、候选像对任务、轨迹、重建和 BA 保持在上层，本次不改动 PlaScan 的生产路径。
- 当前支持 HCT 和 SIFT/RootSIFT，匹配后可单独执行 CPU 几何验证。尚未实现学习型匹配。

## 2. 实际目录

```text
plamatch/
├── CMakeLists.txt
├── CMakePresets.json
├── cmake/PlaMatchConfig.cmake.in
├── include/plamatch/
│   ├── image.h              # RGB8、GrayImage、解码限额、内存/文件解码
│   ├── features.h           # 坐标/身份、Match、统计、执行与取消
│   ├── geometry.h           # H/F/E 验证选项、模型与内点
│   ├── hct.h                # MLDB、HCT 特征、可复用 HctIndex
│   └── sift.h               # SIFT/RootSIFT 特征与配置
├── src/
│   ├── common.h             # 参数、取消和尺寸检查
│   ├── features.cpp         # 检测点对去重及匹配行校验
│   ├── geometry.cpp         # RANSAC、局部优化与输入行映射
│   ├── geometry_fit.h/.cpp  # 归一化模型估计与像素误差
│   ├── image.cpp            # 类型校验、格式识别、文件读取、RGB→灰度
│   ├── image_ops.h/.cpp     # 自有 Gaussian、采样和最高档扩展
│   ├── compute/              # 仅启用 PlaMatrix 时编译，全部使用公开 Tensor API
│   │   ├── tensor_backend.h/.cpp # 设备、传输、对称 Gaussian、顺序分块归约、采样、LoG
│   │   ├── tensor_constants.h # 单次提取内的只读常量复用与嵌套/线程隔离
│   │   ├── tensor_transfer.h # 可选的线程局部输入输出传输计时观察器
│   │   ├── tensor_extrema.cpp # HCT 块扫描、SIFT 26 邻域与压缩
│   │   ├── tensor_features.h # 私有设备特征、阶段与匹配接口
│   │   ├── tensor_refine.cpp # 批量余子式 / 迭代精化和 solve_ex
│   │   ├── tensor_orientation.cpp # 方向直方图、平滑和峰展开
│   │   ├── tensor_order.cpp # 小规模排名/大规模排序网络、共享梯度采样与 canonical
│   │   ├── tensor_export.cpp # 分组描述子生成及最终导出
│   │   ├── tensor_match_io.cpp # 主机输入打包与最终匹配导出
│   │   └── tensor_matching.cpp # 设备分块距离和 top-2 归并
│   ├── codecs/
│   │   ├── decoder.h       # 受检字节读取
│   │   ├── inflate.cpp     # 自有 zlib/DEFLATE/Huffman/Adler
│   │   ├── png.cpp         # PNG 块/CRC、扫描线、调色板、Adam7
│   │   ├── jpeg.h/.cpp     # JPEG frame/table/marker 解析
│   │   ├── jpeg_entropy.cpp # 顺序/渐进扫描、restart、系数恢复
│   │   ├── jpeg_idct.cpp   # 分离 IDCT、色度上采样、颜色转换
│   │   ├── samples.h/.cpp  # TIFF/PNM 归一化样本、RGB8/float 灰度转换
│   │   ├── pnm.cpp         # P1–P6、注释、8/16-bit 网络字节序
│   │   ├── bmp.cpp         # DIB、调色板、bitfields、RLE
│   │   ├── tiff.h/.cpp     # strip/tile 与 unsigned 样本组装
│   │   ├── tiff_directory.cpp # Classic/BigTIFF、端序、IFD 与受检字段
│   │   └── tiff_compression.cpp # LZW、PackBits、Deflate、水平 predictor
│   ├── hct/
│   │   ├── internal.h      # 私有候选/八度类型
│   │   ├── pyramid.cpp     # CPU 高斯金字塔、分带计算与跨八度临时缓冲复用
│   │   ├── detector.cpp    # CPU Laplacian 响应、尺度极值筛选和精定位
│   │   ├── descriptor.cpp  # 方向与 MLDB
│   │   ├── selector.h      # 空间配额与排名
│   │   ├── extractor.cpp   # HCT 提取流水线及公开边界
│   │   ├── tensor_pyramid.cpp # 完整设备 HCT 提取流水线
│   │   ├── tensor_descriptor.cpp # 设备旋转采样、MLDB 与 498 位打包
│   │   ├── tensor_selector.cpp # 设备多字段排序与空间配额
│   │   ├── tensor_local_filter.cpp # 分块邻域和局部一致性
│   │   ├── index.h/.cpp    # 8-tree/4-branch 近似 Hamming top-2
│   │   ├── matcher.cpp     # 极性分组、双向/唯一性、方向归并
│   │   ├── local_filter.cpp # AABB 邻域一致性
│   │   └── plamatrix_matching.cpp # 设备极性/唯一性/canonical/局部过滤
│   └── sift/
│       ├── internal.h      # 私有尺度候选
│       ├── detector.cpp    # DoG、Hessian、迭代定位、边缘过滤
│       ├── descriptor.cpp  # 方向与 4×4×8 描述子
│       ├── extractor.cpp   # 金字塔、身份、配额和 RootSIFT
│       ├── tensor_pyramid.cpp # 完整设备 SIFT 提取流水线
│       ├── tensor_descriptor.cpp # 设备三线性投票、归一化和 RootSIFT
│       ├── matching.h      # 私有 nearest-two 记录
│       ├── matcher.cpp     # 搜索分派、ratio² 和 mutual
│       ├── search.cpp      # CPU 并行精确搜索及可选 KD 树搜索
│       └── plamatrix_matching.cpp # 设备 ratio、mutual 与最终距离
├── examples/match_images.cpp # 中文路径可用的 CLI
├── benchmarks/
│   ├── small_images.cpp    # 可选的固定种子小图提取/匹配 CSV 基准
│   ├── matching.cpp        # SIFT 候选预算、HCT 多像对复用、上传量和逐行结果
│   ├── hct_extraction.cpp  # HCT 提取耗时、检测点与方向行、已知平移和噪声对照
│   ├── hct_profile.cpp     # HCT 六阶段计时、独立总耗时与逐次输出校验
│   ├── scale_fixture.h     # 多分辨率基准共用的场景生成器和特征校验
│   ├── scaled_images.cpp   # 合成图、原尺寸实图与传输计时，CPU HCT 合成图支持到 8192
│   ├── run_scale_benchmarks.py # 串行编排、ABBA 对照、独立 Nsight/显存采样
│   ├── analyze_scale_benchmarks.py # 输出校验、延迟/吞吐、CUDA 分配峰值和传输统计
│   ├── synthetic_image.h   # 基准与重复性诊断共享的固定种子影像
│   ├── tensor_diagnostics.h/.cpp # 诊断入口、设备与参数检查
│   ├── tensor_stability.cpp # 固定特征匹配、整链重复性与失败快照
│   ├── tensor_primitives.cpp # 算子独立真值、调用耗时和高斯对照
│   ├── tensor_compaction.cpp # 短掩膜真值与 nonzero/topk/生产分派对照
│   └── tensor_histogram.cpp # 长行 scatter/连续分块/顺序归约与独立浮点真值
├── tests/
│   ├── test_algorithms.cpp  # 数学边界、变换、掩膜、错误与取消
│   ├── test_hct_scale_space.cpp # 高斯层逐像素对照、分带接缝与极值并列规则
│   ├── test_geometry.cpp    # 带噪声和离群点的模型验证、退化与取消
│   ├── test_tensor_pipeline.cpp # 扫描真值、CPU 几何/方向对照、设备流水线
│   ├── test_tensor_stages.cpp # 固定几何描述子、解析精化及视图边界
│   ├── test_tensor_postprocess.cpp # 排序/配额/局部过滤/身份的独立真值
│   ├── test_codecs.py       # PNG 真值与 Pillow/libjpeg 对照
│   ├── test_common_formats.py # TIFF/BMP/PNM 对照、16-bit 精度、跨格式匹配
│   ├── test_boundaries.py   # 无 OpenCV/解码依赖/私有 GPU 接口门禁
│   └── consumer/            # 安装后独立 find_package 消费者
├── docs/
└── build/
    ├── <preset>/            # 正式构建树
    └── tmp/<task>/          # 各任务临时产物，完成后检查清理
```

当前导出单一 target `PlaMatch::plamatch`，不预先创建空组件或插件注册系统。实现继续扩大后再按依赖和独立消费需求拆 target。

## 3. 数据与身份

`Image` 拥有 RGB8；`GrayImage` 拥有行优先 float，要求有限且位于 [0,1]。公开接口校验维度、长度与数据范围。灰度采用固定 RGB 权重，不读取文件名后缀猜格式。

`decodeGrayImage()` / `loadGrayImage()` 在 TIFF/PGM/PPM 上直接从 unsigned 样本归一化到 float，保留 16-bit 分辨率；彩色按 0.299/0.587/0.114 加权。PNG/JPEG/BMP 经过 RGB8。RGB 三通道相同则直接保留单通道值，避免不同容器灰度路径的权重舍入影响尺度极值。

所有公开像点坐标以左上像素中心 `(0,0)` 为原点，x 向右、y 向下；方向为弧度，尺度为原图像素下的 Gaussian sigma。HCT 内部保留旧实现的半像素约定，在输出处减去 0.5；整数降采样和最高档会还原到原图域。

`detectorId` 表示检测点，`sourceId` 是该检测点方向展开后的 canonical 行。HCT 的方向行归并发生在双向匹配与目标唯一性之后。Match 的 first/second 索引属于传入的两份特征集；不能跨算法、重新提取或跨配置随意复用。当前没有持久化 FeatureSetId，宿主适配需要另行设计内容/版本身份。

HCT 描述子固定 64 字节，其中 498 位有效，byte62 的高 6 位及 byte63 清零。SIFT 固定 128 个非负 float，提取结果归一化；RootSIFT 的 schema 由单独标志区分，禁止两者混配。

## 4. 算法行为

### HCT

首层支持 downscale=0/1/2/4/8，0 为 `(2W-1)×(2H-1)` 格点扩展。CPU 的高斯卷积复用临时缓冲区，按卷积核偏移依次处理连续像素，保持每像素累加顺序。每组金字塔构建后立即检测并释放 LoG 层，只保留方向和描述子需要的中间三层高斯影像。Tensor 路径在堆叠 LoG 响应后释放独立响应层，并清理首尾高斯层。

CPU 与 Tensor 都在首次分配空间配额前剔除响应低于 `HctOptions::contrastThreshold` 的候选和掩膜无效的中心，随后选择候选、展开方向，再做最终空间配额。响应为精化后尺度归一化 LoG 绝对值的 3 倍。阈值默认 0。中心检查不保证整个描述子支持域都在掩膜内。两条路径都只为最终入选的方向行计算 MLDB，CPU 通过 detector_id 取回原始组内坐标和尺度，避免坐标往返造成舍入差异。

每份 HctIndex 拥有特征副本；CPU 两个极性组的索引首次查询时通过 call_once 构建，GPU 匹配不构建 CPU 树。每组 8 棵树、4 分支、叶阈值 200、约 1000 个唯一候选的查询预算。私有 mt19937 用固定 seed，每实例隔离；同 seed/相同行序可重复，不依赖进程 rand。

PlaMatrix 路径按极性分组穷举。公开 64 字节描述子按相邻字节显式打包为 32 个非负 Int64 值，执行 XOR，再经 65536 项 UInt8 popcount 查表与 Int64 归约。每块距离同时用于正反向 top-2，跨块归并留在设备。打包与主机字节序无关，单块最多 128×512×32 个 Int64 元素，不依赖 UInt16 API。有效位以外的 padding 在公开边界要求清零，距离为精确整数。相等距离按组内原行序稳定选择。

每个 HctIndex 懒加载一份不可变的 Tensor 输入，包含坐标、身份、极性分组行与描述子和 popcount 表。实际设备变化时重建。准备阶段只锁当前索引，完整构造后才发布，计算阶段通过共享引用维持生命周期。清理缓存不影响正在计算的像对。每次匹配仍独立应用 ratio、唯一性与局部过滤，缓存不保存像对结果。

两个方向独立执行严格 float ratio，目标方向行在该方向被选择多次时全部剔除。双向取并集，再按检测点对保留最小汉明距离，平局按输入顺序选取。位置行 first/second 归并到 canonical 行，firstDescriptor/secondDescriptor 记录实际胜出的方向行，ratio 对应胜出的搜索方向。MatchOptions.mutual 只用于 SIFT。

局部过滤默认开启，比较两侧空间邻居身份；不超过 7 对时没有足够支持，返回空集。MatchOptions.localConsistency 只用于 HCT。它不等价于 F/E/H 几何内点。

引导 HCT 的 CPU 接口为 `guided_hct.h`。每个场景由 `GuidedHctBuilder` 按图像顺序建立两层特征。种子按尺度配额选择，细节按响应配额选择，共享金字塔。构建种子索引时显式维护批次内的随机序列和相等距离的访问顺序。查询使用普通 `matchHct`，至少 10 对种子通过筛选后，由占用网格预测双向位置，缺乏邻域支持时尝试单应变换。扩展查询在目标同极性的 3×3 网格中搜索，至少访问 256 个描述子，执行严格最近邻比值检验。结果按方向行对去重，可继续执行局部一致性过滤。不同方向的相同像素保留各自行号。该路径不执行像对预选。迁移来源见 [算法审阅](ALGORITHM_REVIEW.md)。

HCT 在 CUDA 上每批处理最多 1024 个方向候选，且每批采样位置总数不超过 1048576。圆形支持域与中心边界检查共同保证梯度采样有效。MLDB 每批最多处理 1024 行，保持原有单元格求和顺序。增大批次减少了 Tensor 操作的调用次数，同时增加了单批临时存储。其他后端仍使用原有批次上限。

### SIFT

使用原图大小作为第一八度，假定输入模糊 sigma=0.5，默认初始 sigma=1.6，每八度 3 个尺度间隔。实现 26 邻居 DoG 极值、最多 5 轮三维亚像素定位、对比度与 Hessian 边缘过滤。

方向为 36-bin 加权直方图；描述子为 4×4 空间格、8 方向的三线性投票，L2 归一化、0.2 截断再归一化。可选 RootSIFT 执行 L1 再平方根。它是独立实现，不承诺与 OpenCV 的检测点和描述子逐行兼容。

CPU matcher 用 double 累加平方 L2，以 ratio² 筛选。默认启用 mutual，精确搜索遍历每对描述子一次，同时更新正反向最近与次近邻。大批量查询按连续行划分给最多 8 个工作线程，按分区顺序合并反向 top-2，额外反向缓冲区上限为 32 MiB。Tensor 路径复用同一距离块及其转置，分块合并两个方向的近邻。单向模式跳过反向更新。输出 distance 为 L2，ratio 使用正向的 L2 距离比。相同描述子导致的 0/0 歧义会被严格 ratio 拒绝。

`siftChecks` 为 0 时保持精确搜索。CPU 预算模式在每个需要近似搜索的方向按最大方差轴和中位数构建平衡 KD 树，每个叶子最多 16 行。查询优先访问分割面距离下界较小的分支，最多检查指定数量的描述子。未访问的行可能改变最优结果和 ratio。双向预算为 K 时，完整距离计算最多为 K×(N+M)，另有建树和分支队列开销。预算覆盖某一方向的全部目标时，该方向直接精确搜索。

### 可选几何验证

`verifyGeometry()` 在 CPU 上先按检测点对去重，再使用固定种子的 RANSAC、自适应迭代上限和可关闭的局部重采样及重拟合。单应矩阵 H 使用归一化 DLT，最少 4 对，按正向投影误差评分。基础矩阵 F 与本质矩阵 E 使用八点法，施加秩约束，按像素空间的 Sampson 距离评分。E 还要求两相机内参和已去畸变的像素坐标，并约束两个非零奇异值相等。

默认使用 F、1.5 像素阈值、0.999 置信度和最多 2000 次迭代。`minInliers` 默认取求解器最小点数，业务可提高该门槛。输出矩阵按行排列，`inputIndices` 将各内点映射回去重前的匹配列表。输入不足或拟合失败时返回空内点和 `success=false`。

## 5. 图像解码边界

| 格式 | 当前支持 | 明确不做 |
|---|---|---|
| PNG | 非交错/Adam7；合法灰度/调色板/RGB/灰度Alpha/RGBA bit depth；所有 DEFLATE block 类型 | APNG 动画帧序列、色彩配置/gamma 应用；只返回默认静态图 |
| JPEG | SOF0/SOF1 顺序和 SOF2 渐进；8-bit Huffman DCT；单/多扫描及 restart；灰度/RGB/YCbCr | CMYK/YCCK、算术编码、无损、12-bit、分层 JPEG、DNL 延迟高度、非整数采样比例 |
| TIFF | Classic/BigTIFF、大小端、strip/tile、chunky/planar；灰度含可丢弃 alpha、调色板、RGB(A)；unsigned 灰度/调色板 1/2/4/8/16-bit、RGB 8/16-bit；raw/LZW/Deflate/PackBits，8-bit chunky JPEG；predictor=1/2 | 只读首页；不做方向标签变换、地理参考、ICC；不支持 CCITT、旧 JPEG=6、非 JPEG YCbCr、CMYK、FillOrder=2、signed/float、多光谱 |
| BMP | CORE/INFO/V2/V3/V4/V5 DIB；1/4/8-bit 调色板、16-bit 555/bitfields、24-bit BGR、32-bit/bitfields、top-down/bottom-up、RLE4/RLE8 | 不处理嵌入 JPEG/PNG、CMYK、alpha 合成或 ICC |
| PBM/PGM/PPM | P1–P6；ASCII/二进制、注释、PBM 行末 padding；PGM/PPM maxval 1–65535，16-bit 大端 | 一次只接受一张图，不支持串接、PAM/PFM |

PNG 16-bit 全范围四舍五入到 8-bit，Alpha 丢弃且不合成背景，透明像素保留其 RGB。PNG 会校验所有块 CRC、zlib Adler、行长度和关键块顺序；未知关键块报错。JPEG 使用 double 分离 IDCT 和双线性上采样，允许与参考解码器有舍入/上采样差异。

不应用 EXIF/TIFF 自动旋转，也不做 ICC 色彩管理；返回文件栅格顺序。输入本身若带方向标签，调用方应明确处理，不能假设解码器已经旋转。GeoTIFF 的像素按 TIFF 解码，地理标签不作为匹配器坐标变换；不调用系统或第三方解码器回退。

DecodeOptions 分别限制编码输入、像素数与工作缓冲。默认 512 MiB 输入、1 亿像素、1 GiB 工作空间；JPEG 系数可能先于像素上限触及工作空间限额。失败信息保留文件路径；不静默读出半张图。

## 6. 执行、错误和线程

公开函数使用标准异常，非法参数为 invalid_argument，解码失败、取消和能力不足给出 runtime_error。空特征或无有效匹配是正常空结果。当前尚无稳定数字错误码 ABI。

ExecutionOptions 携带 stop_token。特征提取在金字塔卷积行、检测阶段及特征处理边界检查取消，匹配在查询/矩阵块检查。解码和 HctIndex 建树暂未提供取消 token；调用 GUI 时仍应从 worker 调用同步 API。

不同算法调用可独立并行；HctIndex 的 const 匹配可共享，查询 scratch 使用线程局部存储。索引/输入必须在调用期间存活，调用者不得同时修改公开特征数组。无进度回调或设备异步公开接口。

Tensor 提取在单次调用内复用 Gaussian 索引/权重、方向/描述子网格与 MLDB 常量。私有 TensorConstants 按线程和嵌套作用域隔离，缓存只读拥有型 Tensor，返回或异常时释放；不保存跨照片的结果。Gaussian 的 CUDA 展开缓冲限制为 2 Mi 个 Float32 样本，CPU 为 1 Mi。完整基准方法及指标边界见 [大图基准](SCALE_BENCHMARK.md)。

Execution::Cpu 是默认值。启用 PlaMatrix 后，Auto/Gpu 都接通提取、选择、匹配及后处理的 Tensor 数值阶段。Gpu 要求选中 GPU，否则报错；Auto 可选择 CPU。特征集与匹配结果的 execution 记录具体设备和执行阶段，不再输出设备未知标签。

精化、方向/描述子、排序/配额及后过滤现均使用设备 Tensor；没有中间金字塔回读。公开特征由主机数组拥有，最终结果才回读，独立 matcher 再上传。必要的动态计数和迭代停止判断允许少量标量同步，不表示完全异步。

SIFT 的设备距离、ratio 和最终 sqrt 均为 Float32，不再在主机用 double 重算。HCT 汉明距离精确。局部过滤在大样本 CUDA 路径用非负 Float32 位序计数归约求精确上中位数，避免 topk(N/2) 生成无用结果。完全相等排序键按原行号稳定选取；局部邻域的相等截断距离采用行号并列规则，与 CPU AABB 遍历规则可能有差别。完整数值约定见 [Tensor 迁移记录](TENSOR_MIGRATION.md)。

非零偏移连续视图的 GPU 比较缺陷已在边界用 clone 规避，具体复现与依赖修复建议见 [视图记录](PLAMATRIX_GPU_VIEW_ISSUE.md)。未通过私有接口或主机镜像绕过。

## 7. 构建、包与后续边界

高层 `match(影像1, 影像2, 算法)` 入口目前处于设计阶段，拟议参数、结果与兼容方案见 [高层匹配接口设计](HIGH_LEVEL_MATCH_API_DESIGN.md)。当前公开头文件和实际调用方式仍以本文前述接口为准。

算法专属参数建议使用强类型结构体与 variant，公共运行配置独立；后续学习型流水线、模型与结果适配边界见 [参数与深度学习扩展设计](MATCH_PARAMETER_DESIGN.md)。该方案尚未实现，不表示当前已有学习模型或推理依赖。

高层结果拟保留对应坐标、可选距离/分数/概率及强类型算法扩展；质量定义、概率事件和诊断输出控制见 [匹配结果设计](MATCH_RESULT_DESIGN.md)。现有低层 MatchResult 仍只提供原先的匹配索引、距离和统计。

必要输入准备、严格掩膜支持域、可选缩小/百分位拉伸及模型输入适配的边界见 [预处理设计](MATCH_PREPROCESSING_DESIGN.md)。独立 preprocess 配置、双图掩膜包装和 preparation 报告尚未实现；本设计不改变现有解码行为或引入 PlaCV 依赖。

主 target 不暴露第三方类型，通过 Threads::Threads 声明标准线程运行时以支持 call_once。启用 PlaMatrix 时通过私有链接与安装包 find_dependency 传递依赖；不向库注入 PlaScan 路径、Qt 或 OpenCV。构建过程不联网下载源码或权重。

独立消费者必须通过安装导出的 PlaMatch::plamatch 验证。Linux/GCC、macOS/Apple Clang 尚未在本机运行，不能由 MSVC 结果推定通过。

后续若加学习模型、持久缓存或端到端算法，应另行定义模型、配置、内容指纹及跨像对身份契约。

## 8. 实现依据

- [PNG 规范](https://www.w3.org/TR/png-3/)：文件块、扫描线与 Adam7。
- [RFC 1951](https://www.rfc-editor.org/rfc/rfc1951)：DEFLATE 位流与 Huffman 编码。
- [JPEG T.81](https://www.w3.org/Graphics/JPEG/itu-t81.pdf)：顺序/渐进 DCT 扫描与 restart。
- [TIFF 6.0](https://www.itu.int/itudoc/itu-t/com16/tiff-fx/docs/tiff6.pdf)：IFD、像素布局、LZW/PackBits、predictor。
- [BigTIFF](https://libtiff.gitlab.io/libtiff/specification/bigtiff.html)：64 位 IFD 与偏移。
- [BMP BITMAPINFOHEADER](https://learn.microsoft.com/en-us/windows/win32/api/wingdi/ns-wingdi-bitmapinfoheader)：栅格方向、bitfields 与行对齐。
- [Netpbm PGM](https://netpbm.sourceforge.net/doc/pgm.html)、[PPM](https://netpbm.sourceforge.net/doc/ppm.html)、[PBM](https://netpbm.sourceforge.net/doc/pbm.html)：文本/二进制与 maxval。
- [Lowe SIFT 论文](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)：尺度空间、定位、方向和描述子方法。
