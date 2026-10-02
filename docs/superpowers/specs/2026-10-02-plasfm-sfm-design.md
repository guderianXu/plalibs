# PlaSFM 设计文档

**状态：** 设计稿，等待评审  
**日期：** 2026-10-02  
**目标目录：** `D:/code/metashape_code/对齐照片/plasfm/`

## 1. 目标

PlaSFM 是一个独立的通用稀疏 SfM 库，源自当前 `metalign` 项目的相机重建、轨迹、三角化、增量重建、分层重建和 BA 编排代码。当前“对齐照片”程序将成为 PlaSFM 的一个调用方。

PlaSFM 只处理从已生成的观测和已验证的图像关系到稀疏重建结果的过程。它不负责影像解码、特征检测、描述子生成、特征匹配、GPU 特征提取或特征缓存。

第一版的首要验收条件是：用 PlaSFM 替换当前“对齐照片”程序中的 SfM 调用后，在相同输入、相同参数、相同后端和相同线程策略下，结果与当前实现一致。算法迁移期间不以重写或简化为目标。

## 2. 非目标

以下内容不属于 PlaSFM 核心：

- JPEG、PNG、TIFF 或其他影像格式读取；
- LoG、方向估计、MLDB 或其他特征提取；
- HCTree、GPU Hamming、guided matching 和其他匹配实现；
- Match Photos 的图像对预选；
- Match Photos 的几何验证和 RANSAC；
- Metashape 项目文件解析、GUI 和 CLI 参数解析；
- PLY/XYZ 点云读写和激光/深度图 ICP。

激光点云和深度图对齐以后可以由应用层通过 `plapoint` 完成，不能反向扩大 PlaSFM 的核心职责。

## 3. 依赖和所有权

PlaSFM 直接使用依赖库的公开 API，不设置 `adapters/`、`compatibility/` 或针对依赖库的二次兼容层。OpenCV 和 Eigen 不进入 PlaSFM 的直接公共依赖；它们如果被其他库内部使用，仍然隐藏在对应库的实现边界内。

| 能力 | 所有者 |
| --- | --- |
| 相机定义、投影、线阵、RPC、rig 拓扑和数值相机状态 | `placamera::placamera` |
| BA 问题、约束、参数分组、LM/Schur 编排和质量门控 | `plabundle::plabundle` |
| 矩阵、稀疏求解和 CPU/GPU 数值后端 | `plamatrix::plamatrix` |
| 坐标框架、CRS 和参考坐标转换 | `placoordinate::types/transform` |
| 点云、搜索、过滤和 ICP | `plapoint::plapoint`，仅作为应用层扩展 |
| 图像观测图、Track、相机注册调度、分层重建和 Sim(3) 合并 | `plasfm::plasfm` |

PlaSFM 不重新定义 `CameraModel`、投影模型、BA 求解器或矩阵求解器。SfM 自己拥有的类型只描述图结构、稳定 ID、阶段状态和结果索引。

## 4. 模块结构

```text
plasfm/
├── CMakeLists.txt
├── include/plasfm/
│   ├── problem.hpp          # 输入图、观测和已验证关系
│   ├── options.hpp          # SfM 和阶段选项
│   ├── result.hpp           # 相机、轨迹、点和诊断结果
│   ├── callbacks.hpp        # 进度、日志和取消
│   ├── sfm.hpp              # 稳定高层入口
│   └── version.hpp
├── src/
│   ├── tracks/              # Track 构建、去重和空间选择
│   ├── initialization/      # 初始相机对和初始场景
│   ├── registration/        # PnP/resection 和增量插入
│   ├── triangulation/       # 两视图、多视图和线阵三角化
│   ├── bundle/              # 直接构造 plabundle::Problem
│   ├── hierarchy/           # 相机分组、局部重建和 Sim(3) 合并
│   ├── constraints/         # reference、rig、marker、scalebar 编排
│   ├── pipeline/            # 阶段顺序、取消、事务和结果发布
│   └── diagnostics/
└── tests/
```

源文件可以在迁移初期保留当前实现的内部组织，但安装的公共头文件只能来自 `include/plasfm/`。当前 `metalign` 的 `FeatureSet`、`ProgramOptions`、`ReconstructionResult` 和测试回放结构不能成为 PlaSFM 的公共 API。

## 5. 输入模型

PlaSFM 的输入是已经完成前端处理的观测数据。图像和相机使用 PlaCamera 的公开类型；观测图和稳定索引由 PlaSFM 定义。

### 5.1 图像记录

每个图像记录至少包含：

- 稳定的图像 ID；
- 图像宽度和高度；
- 绑定的 `placamera` 数值相机状态；
- sensor、capture/master/layer 和 rolling-shutter 信息；
- 可选的 reference、RPC 或线阵轨迹信息。

### 5.2 观测和关系

观测必须至少保留图像索引、稳定观测 ID、像素坐标和关键点尺度。尺度仍然是当前空间水位选择、静止轨迹过滤和点过滤 ABI 的一部分。

上游可以提供以下两种输入形式：

1. **已验证图像对：** 图像对、匹配观测索引、几何矩阵和 inlier 顺序。PlaSFM 按当前规则构建 Track。
2. **预构建 Track：** 直接提供多视图观测集合，跳过图像对到 Track 的合并过程。

第一种形式用于无改动替换当前“对齐照片”流程；第二种形式用于其他已经有轨迹系统的项目。

PlaSFM 不读取描述子、颜色缓存、特征缓存路径或原始影像路径。颜色如果需要写入稀疏点结果，应由上游作为观测属性提供。

## 6. 处理流程

高层入口 `plasfm::run` 执行以下固定阶段：

1. 校验图像、相机、sensor、rig 和观测索引；
2. 按兼容规则构建或接收 Track；
3. 应用重复观测、短轨迹、静止轨迹、空间水位和 mask 后处理；
4. 选择初始图像对并使用上游提供的已验证几何；
5. 三角化初始点并执行初始 BA；
6. 按当前 scheduler 选择待注册相机，执行 resection/PnP；
7. 增量三角化、点更新和局部 BA；
8. 对不连通的相机图执行分层重建；
9. 用稳定 Track ID 执行组件间 Sim(3) 合并；
10. 执行全局 BA、reference、rig、marker 和 scalebar 约束；
11. 执行最终点过滤、组件标记和质量统计；
12. 一次性发布 `Result`。

每一个 BA 阶段都通过 `plabundle::Problem`、`plabundle::SolveOptions` 和 `plabundle::Solver` 执行。PlaSFM 负责把活动相机、Track、观测、固定块、共享内参组和约束按照当前算法顺序装入问题；PlaBundle 负责数值求解和结果质量门控。

## 7. 公共接口原则

公共接口采用 C++20，并直接使用依赖库的公开相机和 BA 类型。公共入口应保持窄接口：

```cpp
namespace plasfm {

struct Problem;
struct Options;
struct Callbacks;
struct Result;

Result run(const Problem& problem,
           const Options& options = {},
           const Callbacks& callbacks = {});

} // namespace plasfm
```

`Problem`、`Options` 和 `Result` 的字段应按 SfM 语义分组，不能复制当前 CLI 的全部参数。路径、CSV、调试 dump 和项目状态文件属于调用方或独立 IO 模块。

回调至少支持：

- 阶段开始/结束和进度；
- 诊断信息；
- 取消检查。

库内部不得依赖 `std::cout`、`std::cerr`、`getenv`、`setenv` 或进程级后端选择来完成正常工作。随机种子、线程数、后端和调度开关必须从 `Options` 显式传入。

## 8. 与现有对齐照片的迁移

当前 `align_photos` 继续负责：

1. 读取影像和项目元数据；
2. 特征提取；
3. 图像对预选和特征匹配；
4. 几何验证；
5. 将结果填入 `plasfm::Problem`；
6. 调用 `plasfm::run`；
7. 将 `plasfm::Result` 写成现有输出格式。

迁移顺序如下：

1. 在当前项目中冻结 SFM 输入快照和输出基准；
2. 将重建调度和 Track/SfM 状态代码移动到 PlaSFM；
3. 把 `CameraModel`、`Pose`、`Mat3` 等重复模型替换为 PlaCamera/PlaMatrix 公开类型；
4. 把现有 BA 问题装配改为直接构造 PlaBundle 问题；
5. 让当前 `align_photos` 链接 `plasfm::plasfm`；
6. 通过阶段级差分测试后删除当前项目中的重复 SfM 实现。

这不是运行时兼容层，而是一次性的类型和所有权迁移。迁移完成后，当前应用和其他应用都直接调用同一个 PlaSFM 公共入口。

## 9. 结果一致性契约

结果一致性按以下层级验收：

### 9.1 输入一致性

- 图像索引和稳定 ID 顺序一致；
- 已验证 pair 和 inlier 顺序一致；
- 观测坐标和尺度的浮点转换一致；
- 相机像素约定、坐标系、深度轴和单位一致；
- 随机种子、线程策略和后端一致。

### 9.2 中间状态一致性

比较初始 pair、Track ID、相机注册顺序、每次三角化数量、BA 阶段和组件划分。

### 9.3 最终结果一致性

比较相机位姿、相机内参、点坐标、有效点掩码、Track 观测、组件 ID、RMS、质量门控状态和输出顺序。

相同后端、相同硬件和相同调度条件下，兼容性数据集要求逐字段一致；不同 CPU/GPU 后端只在明确的数值容差内比较，不能宣称逐位一致。

## 10. CMake 和安装

PlaSFM 应作为独立 CMake 项目提供：

```cmake
add_library(plasfm STATIC ...)
add_library(plasfm::plasfm ALIAS plasfm)
target_link_libraries(plasfm
    PUBLIC placamera::placamera
           plabundle::plabundle
           placoordinate::types
    PRIVATE plamatrix::plamatrix)
```

安装包必须导出 `plasfm::plasfm`、公共头文件和版本配置。依赖库使用已安装 package 或同一源码工作区的 CMake target，不通过硬编码源码路径复制依赖源码。

当前项目在迁移期可以使用 `add_subdirectory(plasfm)`，迁移完成后 `align_photos` 应只链接 `plasfm::plasfm` 和自身的前端/IO模块。

## 11. 测试门禁

至少需要以下测试：

- 公共头文件单独编译；
- 外部最小消费者 CMake 示例；
- 已验证 pair 到 Track 的差分测试；
- 初始相机对和注册顺序差分测试；
- 三角化和点过滤差分测试；
- BA 问题快照和 PlaBundle 结果差分测试；
- 多组件和 Sim(3) 合并差分测试；
- rig、reference、marker、scalebar 和线阵路径测试；
- 当前对齐照片数据集的端到端结果回归；
- 同一进程内连续运行多个 Session 的隔离测试。

任何依赖库替换、参数默认值变化、浮点顺序变化或调度变化，都必须先更新差分证据，不能只通过最终 RMS 判断兼容性。

## 12. 当前结论

PlaSFM 不应是当前 `metalign_core` 的简单复制，也不应包含一层针对其他库的 adapters。正确方向是：直接依赖 PlaCamera、PlaBundle、PlaMatrix 和 PlaCoordinate，把当前项目中真正属于 SfM 的流程和状态迁移到 PlaSFM，并让现有“对齐照片”成为第一个调用者。结果一致性通过固定输入边界、保持调度顺序和阶段级差分测试保证。
