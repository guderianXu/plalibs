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
│   ├── image.h              # RGB8、GrayImage、解码限额、单图与批量读取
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
│   ├── image_batch.cpp      # 文件任务分配、按序返回、灰度回调与取消
│   ├── image_ops.h/.cpp     # 自有 Gaussian、采样和最高档扩展
│   ├── gaussian_row.h      # 分带卷积和 SIFT 分块共用的 AVX-512F 行核
│   ├── gaussian_cache.h/.cpp # 输出写入策略、Windows 三级缓存拓扑和亲和性保护
│   ├── cpu_schedule.h/.cpp  # HCT 和 SIFT 共用的并发额度、可取消等待和双 CCD 辅助线程池
│   ├── pyramid_workspace.h/.cpp # 64 字节对齐的工作区、两套独立的缓存预算和清理接口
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
│   │   ├── jpeg_entropy.cpp # 位缓冲、Huffman 前缀表和系数恢复
│   │   ├── jpeg_scan.cpp    # 顺序/渐进扫描、restart、块缓冲与逆变换交接
│   │   ├── jpeg_idct.cpp    # 双精度分离 IDCT 与 AVX-512F 实现
│   │   ├── jpeg_simd.h      # 向量舍入与饱和转换
│   │   ├── jpeg_render.cpp  # 色度上采样、颜色转换和直接灰度输出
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
│       ├── internal.h      # 私有尺度候选和分带视图
│       ├── pyramid.cpp     # 逐八度选择计算路径及跨八度复用存储
│       ├── tiles.h/.cpp    # 大图按列分块、跨尺度行缓冲及就地检测
│       ├── detector.cpp    # DoG 预筛、26 邻域、迭代定位、边缘过滤与去重
│       ├── descriptor.cpp  # 方向与 4×4×8 描述子
│       ├── extractor.cpp   # 提取入口、响应排序、方向配额与并行描述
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
│   ├── image_batch.cpp     # 读图、提取、匹配和峰值内存的整批测量
│   ├── generate_jpeg_batch.py # 已知平移的彩色 JPEG 测试集
│   ├── sift_cpu.cpp        # SIFT 与 RootSIFT 的单图、批次、峰值内存和匹配观测
│   ├── compare_sift_cpu.py # 新旧 CPU 二进制交替测量和校验值对照
│   ├── sift_stereo.py      # 双视图实拍数据上的视差真值评估
│   ├── hct_extraction.cpp  # HCT 提取耗时、检测点与方向行、已知平移和噪声对照
│   ├── hct_profile.cpp     # HCT 六阶段计时、独立总耗时与逐次输出校验
│   ├── hct_concurrent.cpp  # 多影像提取吞吐量、进程内存和逐批输出校验
│   ├── compare_hct_concurrent.py # 按 ABBA 顺序比较不同并发数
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
│   ├── test_jpeg.cpp        # 短码、长码、填充、截断、重启、采样、工作区和并行块
│   ├── test_image_batch.cpp # 顺序、混合格式、回调、异常和取消
│   ├── test_image_benchmark.py # 文件清单、计时与特征和匹配校验值
│   ├── test_sift_cpu.cpp    # 多尺度分带、分块接缝、去重、方向配额、双向检索及缓存并发
│   ├── test_sift_histograms.cpp # 主方向、双方向投票与两种归一化的标量对照
│   ├── test_hct_scale_space.cpp # 高斯层逐像素对照、分带接缝与极值并列规则
│   ├── test_hct_cache.cpp      # 灰度范围、方向分箱、MLDB 字节、非对齐卷积和线程恢复
│   ├── test_hct_workspace.cpp  # 引用生命周期、缓存限额、并发与取消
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

`decodeGrayImage()` 和 `loadGrayImage()` 在 TIFF/PGM/PPM 上直接从 unsigned 样本归一化到 float，保留 16 位分辨率。JPEG 按三通道各自舍入和截断到 RGB8 后再按 0.299/0.587/0.114 加权，灰度路径不分配整幅 RGB 图。RGB 三通道相同则直接使用单通道归一化值。PNG 和 BMP 经 RGB8 转换。

常见顺序式 YCbCr JPEG 解码到灰度图时，在四个 MCU 行之间循环写入样本。三个行缓冲用于垂直色度插值，另一个允许下一行的 IDCT 与颜色转换并行。单图线程预算至少为 3 且每行至少有 64 个 MCU 时才启用独立的颜色转换线程。所有样本按行顺序交接，最后单独处理末行。渐进式、分开扫描、特殊采样、直接 RGB 或后续可能出现 APP14 的输入走完整分量路径。工作区准入仍采用完整分量的原有限额。

`loadImages()` 和 `loadGrayImages()` 动态领取文件下标，按输入顺序保存全部结果。`forEachGrayImage()` 由读图线程直接调用消费者。回调返回后，同一线程可将未移走的像素缓冲区复用于等容量的顺序式 JPEG。调用方若要保留图像，须在回调内移走或复制它。工作线程数不超过文件数、硬件线程数和给定上限三者的最小值，未指定时上限为 8。调用方可通过 `ImageBatchOptions` 同时配置单文件解码限额和批次取消。出错后停止继续领取任务，等待在途工作结束，重新抛出已报告错误中下标最小的异常。参见[批量处理实测](SIFT_PIPELINE.md)。

所有公开像点坐标以左上像素中心 `(0,0)` 为原点，x 向右、y 向下；方向为弧度，尺度为原图像素下的 Gaussian sigma。HCT 内部保留旧实现的半像素约定，在输出处减去 0.5；整数降采样和最高档会还原到原图域。

`detectorId` 表示检测点，`sourceId` 是该检测点方向展开后的 canonical 行。HCT 的方向行归并发生在双向匹配与目标唯一性之后。Match 的 first/second 索引属于传入的两份特征集；不能跨算法、重新提取或跨配置随意复用。当前没有持久化 FeatureSetId，宿主适配需要另行设计内容/版本身份。

HCT 描述子固定 64 字节，其中 498 位有效，byte62 的高 6 位及 byte63 清零。SIFT 固定 128 个非负 float，提取结果归一化；RootSIFT 的 schema 由单独标志区分，禁止两者混配。

## 4. 算法行为

### HCT

首层支持 downscale=0/1/2/4/8，0 为 `(2W-1)×(2H-1)` 格点扩展。CPU 的高斯卷积复用临时缓冲区，按卷积核偏移依次处理连续像素，保持每像素累加顺序。水平卷积行写入循环缓冲区，垂直卷积按输出区域大小选择普通写入或 AVX-512 非临时写入。检测按行保留响应，完成后仅保留方向和描述子需要的中间三层高斯影像。Tensor 路径在堆叠 LoG 响应后释放独立响应层，并清理首尾高斯层。

CPU 与 Tensor 都在首次分配空间配额前剔除响应低于 `HctOptions::contrastThreshold` 的候选和掩膜无效的中心，随后选择候选、展开方向，再做最终空间配额。响应为精化后尺度归一化 LoG 绝对值的 3 倍。阈值默认 0。中心检查不保证整个描述子支持域都在掩膜内。两条路径都只为最终入选的方向行计算 MLDB，CPU 通过 detector_id 取回原始组内坐标和尺度，避免坐标往返造成舍入差异。CPU 方向分箱使用按象限索引的查找表，桶边界回到原始角度计算。MLDB 在三个网格之间复用旋转偏移，并按字节写入比较结果。详细数据见[卷积与描述子缓存策略](HCT_CPU_CACHE.md)及[工作区和并发调度](HCT_CPU_CONCURRENT.md)。

每张图独占金字塔工作区。卷积和 Laplacian 检测按阶段共用行缓冲，保留层通过共享所有权维持整个工作区的生命周期。最后一个引用释放后，工作区才能回到有容量上限的空闲缓存。符合条件的 Windows 双 CCD 主机按缩放后像素数控制在途图像，每个阶段按当前同域影像数划分线程额度。异常和取消都归还额度。

每份 HctIndex 拥有特征副本；CPU 两个极性组的索引首次查询时通过 call_once 构建，GPU 匹配不构建 CPU 树。每组 8 棵树、4 分支、叶阈值 200、约 1000 个唯一候选的查询预算。私有 mt19937 用固定 seed，每实例隔离；同 seed/相同行序可重复，不依赖进程 rand。

PlaMatrix 路径按极性分组穷举。公开 64 字节描述子按相邻字节显式打包为 32 个非负 Int64 值，执行 XOR，再经 65536 项 UInt8 popcount 查表与 Int64 归约。每块距离同时用于正反向 top-2，跨块归并留在设备。打包与主机字节序无关，单块最多 128×512×32 个 Int64 元素，不依赖 UInt16 API。有效位以外的 padding 在公开边界要求清零，距离为精确整数。相等距离按组内原行序稳定选择。

每个 HctIndex 懒加载一份不可变的 Tensor 输入，包含坐标、身份、极性分组行与描述子和 popcount 表。实际设备变化时重建。准备阶段只锁当前索引，完整构造后才发布，计算阶段通过共享引用维持生命周期。清理缓存不影响正在计算的像对。每次匹配仍独立应用 ratio、唯一性与局部过滤，缓存不保存像对结果。

两个方向独立执行严格 float ratio，目标方向行在该方向被选择多次时全部剔除。双向取并集，再按检测点对保留最小汉明距离，平局按输入顺序选取。位置行 first/second 归并到 canonical 行，firstDescriptor/secondDescriptor 记录实际胜出的方向行，ratio 对应胜出的搜索方向。MatchOptions.mutual 只用于 SIFT。

局部过滤默认开启，比较两侧空间邻居身份；不超过 7 对时没有足够支持，返回空集。MatchOptions.localConsistency 只用于 HCT。它不等价于 F/E/H 几何内点。

引导 HCT 的接口为 `guided_hct.h`。每个场景由 `GuidedHctBuilder` 按图像顺序建立两层特征。种子按尺度配额选择，细节按响应配额选择，共享金字塔。CPU 构建种子索引时显式维护批次内的随机序列和相等距离的访问顺序。查询使用普通 `matchHct`，至少 10 对种子通过筛选后，由占用网格预测双向位置，缺乏邻域支持时尝试单应变换。扩展查询在目标同极性的 3×3 网格中搜索，至少访问 256 个描述子，执行严格最近邻比值检验。结果按方向行对去重，可继续执行局部一致性过滤。不同方向的相同像素保留各自行号。该路径不执行像对预选。迁移来源见 [算法审阅](ALGORITHM_REVIEW.md)。

[CUDA 路径](GUIDED_HCT_GPU.md)通过 PlaMatrix 在候选和定向后分配混合配额，对保留的方向行计算一次 MLDB。在主机上按原有位置排序规则拆分两层，种子使用设备端精确 Top-2。`tensor_guided.cpp` 从同一张 MLDB 张量选出种子和按极性、目标格排列的细节行。CUDA 复用源格编号和目标偏移，按格寻找四步内最近的非空格，预测目标位置并生成至多三个区间。没有局部支持时按主机拟合的单应矩阵投影。详见[设备网格和预装](GUIDED_HCT_SPATIAL.md)。查询端和目标端共用这一份数据，设备结果在主机映射回原始行号。主机合并双向结果，再由设备执行可选的局部一致性筛选。

[批量接口](GUIDED_HCT_BATCH.md)在每次调用中只校验一次参与的影像。细节特征为公开可变数据，复用前逐字节检查描述子并比较位置及极性。缓存与种子索引同寿命，以互斥锁发布完整快照，释放操作不影响正在读取的像对。后台任务按固定顺序累加种子，在等距时保留原有 AABB 遍历选择，必要时拟合单应矩阵。设备调用、稳定合并和输出仍按提交顺序进行，异常退出时先等待后台任务结束。

HCT 在 CUDA 上每批处理最多 1024 个方向候选，且每批采样位置总数不超过 1048576。圆形支持域与中心边界检查共同保证梯度采样有效。MLDB 每批最多处理 1024 行，保持原有单元格求和顺序。增大批次减少了 Tensor 操作的调用次数，同时增加了单批临时存储。其他后端仍使用原有批次上限。

### SIFT

使用原图大小作为第一八度，假定输入模糊 sigma=0.5，默认初始 sigma=1.6，每八度 3 个尺度间隔。实现 26 邻居 DoG 极值、最多 5 轮三维亚像素定位、对比度与 Hessian 边缘过滤。

方向为 36-bin 加权直方图；描述子为 4×4 空间格、8 方向的三线性投票，L2 归一化、0.2 截断再归一化。可选 RootSIFT 执行 L1 再平方根。它是独立实现，不承诺与 OpenCV 的检测点和描述子逐行兼容。

CPU 只常驻每个八度中方向和描述子会采样的高斯层。默认 3 个尺度间隔且硬件支持 AVX-512F 时，至少 2,097,152 像素、宽至少 768、高至少 512 的八度可使用分块路径。参与卷积的单层半径须 ≤ 16，半径之和须 ≤ 64。工作区或并行资源不足时可缩减工作线程数，无法容纳一组行缓冲时沿用分带实现。

每块拥有最多 256 列种子。第一八度在复制输入行时校验灰度值，后续八度从上一八度中间层隔行隔列取样。横向卷积在行首、行尾各保留 16 个 float。纵向以八度坐标逐行传递卷积结果，三个 DoG 尺度共用高斯行。完整路径为横向预留卷积半径之和与 45 像素检测边界，纵向按层间延迟与 83 行采样窗口选择 128 或 147 行循环缓冲。

当卷积延迟允许时，先在横向 64 像素边界和 80 行循环缓冲内计算。精定位每次迭代先检查相邻采样点是否仍有效。即将碰到人工边界时，撤销本块已写入的候选，按完整窗口重算并覆盖保留层。完整工作区仍按最坏情形预留。这样能减少反复访问的数据量，同时保留最多 40 像素的移动范围。通用分带路径在相邻条带间保留卷积和精定位所需的边界行。

两条路径均按需从相邻高斯层作 float 差，通过 26 邻域检查后用 double 精定位。候选较密时按精定位后的层和整数行分桶，各桶内排序后全局去重，再分配检测点编号。按响应降序、编号升序选择候选，方向按直方图原顺序写入，仅为入选方向并行生成描述子。详见 [高斯与 DoG 对照实验](SIFT_CPU_SCALE.md) 和 [第一轮 CPU SIFT 实测](SIFT_CPU.md)。

方向分配用第一八分圆内的斜率判定最近的 10° 桶，临近分界时保留原始 atan2 和舍入。相同半径平方的像素共用高斯权重。同一检测点的两个方向可共用梯度幅值与角度，分别按原顺序累加到带边界的直方图，取内侧 4×4 格归一化。工作线程动态领取小批候选，输出仍写入固定位置。

CPU 匹配用 double 累加平方 L2，以 ratio² 筛选。默认启用 mutual，精确搜索同时更新正反向最近与次近邻。AVX-512F 路径每批转置最多 32 行查询，复用同一批数据计算两个目标的距离，按原维度顺序累加，最多使用 32 个工作线程。反向只检查可改写次近距离的候选，并按查询行号升序更新。通用路径最多使用 8 个工作线程。各分区按原顺序合并反向 top-2，额外反向缓冲区上限为 32 MiB。Tensor 路径复用同一距离块及其转置，分块合并两个方向的近邻。单向模式跳过反向更新。输出 distance 为 L2，ratio 使用正向的 L2 距离比。相同描述子导致的 0/0 歧义会被严格 ratio 拒绝。

`siftChecks` 为 0 时保持精确搜索。CPU 预算模式在每个需要近似搜索的方向按最大方差轴和中位数构建平衡 KD 树，每个叶子最多 16 行。查询优先访问分割面距离下界较小的分支，最多检查指定数量的描述子。未访问的行可能改变最优结果和 ratio。双向预算为 K 时，完整距离计算最多为 K×(N+M)，另有建树和分支队列开销。预算覆盖某一方向的全部目标时，该方向直接精确搜索。

在 AVX-512F 主机上，查询数量、候选预算和可用空间满足条件时，CPU 将叶节点转置成按维连续的 float 块，按原有次序累加 double 距离。到达预算上限的最后一个叶节点只更新有效候选。每个工作线程复用自己的分支优先队列。双向建树和查询可同时运行，合计最多 24 个计算线程，转置存储合计最多 32 MiB。预算较小、查询太少或索引过大时沿用标量叶节点扫描。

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

`DecodeOptions` 分别限制编码输入、像素数与工作缓冲。默认 512 MiB 输入、1 亿像素、1 GiB 工作空间。JPEG 在分配前计算所有补齐分量平面的样本字节数 S。顺序扫描只需 S 加输出图，RGB8 为每像素 3 字节，灰度为每像素 4 字节。渐进扫描另校验 S 加整图整数系数所需的空间，在分配输出图前释放系数。不同阶段的缓冲区按峰值校验。此限额针对单文件的大块像素和系数缓冲，进程工作集还包括输入文件、线程、已保留的影像和特征提取工作区等。错误信息包含文件路径。

JPEG 熵解码采用 10 位前缀表和 64 位缓冲，预读保留标记边界。长码和扫描尾部沿用逐位校验。顺序扫描按块执行逆变换，渐进扫描等系数更新结束后再重建。像素数达到 200 万时，根据硬件线程数和批次并发文件数分配 1 至 4 个图内工作线程。可并行时，顺序扫描以两组各 2,048 个块交替执行熵解码和逆变换，完成后复用同一内存预算生成输出。颜色转换按互不重叠的行分区。AVX-512F 路径保留双精度乘加顺序和半值舍入，罕见采样比例使用通用双线性插值。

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
