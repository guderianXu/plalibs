# PlaSFM 独立库实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **执行说明：** 后续实施时应按任务逐项执行，并在每个任务完成后勾选复选框、运行对应验证。本文档的技术标识、文件路径和 API 名称保留原文。

**目标：** 将当前“对齐照片”项目中的 Structure-from-Motion 算法提取为可复用的 `plasfm` 库，同时保持现有算法顺序、数值约定和可观察结果不变。特征提取、描述子生成、图像解码和特征匹配继续由库外部负责。

**架构：** `plasfm` 负责 SfM 编排和重建状态。它接收已经验证的图像对或预先构建的轨迹，以及相机元数据；直接调用 `placamera` 的相机模型、投影、射线和相机几何；直接调用 `plabundle` 的 BA 问题、约束和求解器；直接调用 `plamatrix` 的数值运算；通过 `placoordinate` 处理带类型的参考坐标变换。库中不增加 OpenCV/Eigen 兼容层，也不暴露当前应用的 `metalign` 类型。`plapoint` 只作为后续点云处理的可选依赖，不属于 SfM 核心依赖。

**技术栈：** C++20、CMake 3.25+、`placamera`、`plabundle`、`plamatrix`、`placoordinate`；使用 GoogleTest 或当前仓库已有的 CTest 测试体系；通过 CMake package config 导出静态库或动态库。

**设计依据：** `plasfm/docs/superpowers/specs/2026-10-02-plasfm-sfm-design.md`

## 全局约束

1. **输入边界：** `plasfm` 接收相机/图像元数据、已验证的图像对或预构建轨迹。它不读取图像像素，也不执行特征提取和特征匹配。
2. **直接依赖 PLA 库：** 直接包含并调用 `placamera`、`plabundle`、`plamatrix`、`placoordinate` 的公开 API。不创建 `adapters`、包装命名空间、Eigen/OpenCV 兼容层，也不重复实现通用相机、BA 或矩阵代码。
3. **算法一致性：** 保持当前图像顺序、图像对和内点顺序、观测坐标/尺度转换、位姿约定、正深度检查、轨迹归属、注册比较器、组件合并顺序、规范自由度、BA 阶段顺序、固定/自由参数掩码、随机种子、求解器后端和停止条件。只有在差分测试证明旧行为是错误且经过明确记录后，才允许改变。
4. **相机模型必须诚实声明：** `placamera` 已提供 SfM 所需的主要相机几何；`plabundle` 当前完整支持的帧式 BA 主要是 perspective、fisheye、equidistant-fisheye 和 equisolid-fisheye，线阵 BA 是独立路径。RPC、球面、柱面以及当前项目中的其他特殊模型必须在迁移前完成能力决策。实现只能扩展真正负责该能力的 PLA 库，或保留明确记录的模型专用路径，不能静默降级到其他投影模型。
5. **禁止依赖应用全局状态：** 核心库必须允许多个独立会话并行运行。不能修改环境变量，不能使用进程级可变重建状态，不能无条件写入 `std::cout`，也不能依赖对齐照片 GUI 的生命周期。
6. **失败和取消：** 返回结构化状态/错误信息；如果当前应用支持，应同时返回部分结果或检查点。回调必须支持进度和取消，而且取消不能改变数值决策。
7. **结果契约：** 成功运行必须发布稳定的相机、位姿、组件、轨迹和点 ID，以及诊断信息。在相同后端、编译器、线程数和确定性设置下要求逐位一致；跨后端比较必须使用明确的容差。

## 审查重点

- RPC、球面/柱面、线阵、推扫等未完全支持或部分支持的相机模型。
- 应用输入转换为 PLA 类型时的稳定顺序和 ID 保留。
- 规范自由度、Sim(3) 合并、参考坐标系和位姿坐标约定。
- BA 问题构造、参数掩码、鲁棒损失阶段和结果发布。
- 线程安全、取消行为、安装后外部项目调用，以及隐藏的应用状态。

---

## 阶段 0：冻结当前行为并关闭能力缺口

### 任务 0.1：记录迁移基线

**需要创建的文件：**

- `plasfm/tests/fixtures/baseline/README.md`
- `plasfm/tests/fixtures/baseline/manifest.json`
- `plasfm/tests/fixtures/baseline/cameras.csv`
- `plasfm/tests/fixtures/baseline/alignment.json`
- `plasfm/tests/fixtures/baseline/tie_points.csv`（或当前稀疏点序列化文件）
- `plasfm/tests/fixtures/baseline/verified_pairs.json`

**需要检查的现有文件：**

- `src/` 中当前的重建、相机、匹配输入、bundle 和线阵编排代码
- `tests/generated/output/` 中已有的相机、对齐和稀疏点结果
- `tests/oracles/` 中已有的差分/黑盒测试脚本

**步骤：**

- [ ] 选择普通帧式数据集、线阵数据集，以及 Align Photos 当前接受的每一种特殊相机模型数据集。
- [ ] 序列化当前匹配结束后送入重建路径的准确输入，包括图像索引、图像对顺序、内点顺序、观测坐标、尺度、相机模型参数和元数据。
- [ ] 记录轨迹构建、初始图像对、第一次三角化、每批注册、每个 BA 阶段、组件合并和最终发布后的检查点。
- [ ] 为每个检查点记录比较规则：逐字节相等、按顺序字段相等，或字段级数值容差。
- [ ] 添加小型脚本/测试：除非明确标记为有意变更并经过审查，否则基线 manifest 发生变化时测试失败。

**验证：** 在确定性设置下连续运行当前程序两次，检查点哈希和有序 ID 必须相同。

### 任务 0.2：发布 PLA 能力矩阵

**需要创建的文件：**

- `plasfm/docs/capability-matrix.md`
- `plasfm/tests/capability_matrix_test.cpp`

**步骤：**

- [ ] 验证 `placamera` 中投影、反投影/射线、位姿状态、三角化、线阵几何、RPC、rig 和相机模型识别等公开 API。
- [ ] 验证 `plabundle` 中帧式 `Problem`、`Track`、约束、求解器选项、`Workspace`/结果发布，以及独立线阵 `Problem`/solver API。
- [ ] 验证 `plamatrix` 是否提供当前初始化和组件合并需要的 SVD、Schur 和优化基础运算。
- [ ] 验证 `placoordinate` 是否提供参考坐标所需的带类型 frame/transform；记录哪些 Sim(3) 拟合操作必须留在 `plasfm`。
- [ ] 将当前每条相机/模型路径标记为“直接支持”“需要扩展所属 PLA 库”或“范围外且必须返回明确诊断”。
- [ ] 能力矩阵中没有具体 API 和差分样例的模型不得迁移。特别是 RPC、球面、柱面 BA 未解决前，不能声称 `plasfm` 已完全替代当前实现。

**验证：** 缺少必需公开符号或能力声明时测试必须失败，不能静默选择备用模型。

### 任务 0.3：决定缺失通用能力的归属

**需要创建/更新的文件：**

- `plasfm/docs/capability-decisions.md`
- 如确有需要，在对应 PLA 库仓库中添加公开头文件和测试（例如 `plabundle` 的通用相机状态支持）

**步骤：**

- [ ] 将 SfM 调度、轨迹图、初始化、注册、层次组件、Sim(3) 和结果发布放在 `plasfm`。
- [ ] 将通用相机残差和 BA 参数化放在 `plabundle`；将通用投影、射线和三角化放在 `placamera`；将数值内核放在 `plamatrix`；将带类型的 CRS 变换放在 `placoordinate`。
- [ ] 对每个缺失能力，要么加入所属 PLA 库并添加直接公开测试，要么记录明确的不支持状态，并停止相应的 `plasfm` 迁移任务。
- [ ] 不能用兼容层或藏在 `plasfm` 中的第二套实现解决依赖缺口。

**验证：** 决策文档必须把当前每条重建路径映射到唯一的负责库，并且不存在未审查的备用路径。

## 阶段 1：建立独立库契约

### 任务 1.1：添加独立 CMake/安装包骨架

**需要创建的文件：**

- `plasfm/CMakeLists.txt`
- `plasfm/cmake/plasfmConfig.cmake.in`
- `plasfm/include/plasfm/version.hpp`
- `plasfm/src/version.cpp`
- `plasfm/tests/CMakeLists.txt`

**步骤：**

- [x] 要求 C++20 和 CMake 3.25 或更新版本，暴露 `BUILD_SHARED_LIBS`，并将所有 PLA 依赖声明为普通 target 依赖。
- [x] 定义 `plasfm` target、include/install 规则、export set、命名空间、版本和 package config。
- [x] 依赖查找全部放在 CMake 中，不能要求调用方设置进程级环境变量。
- [x] 在 `plasfm/tests/consumer/` 添加最小安装后消费者示例，只包含公开 `plasfm` 头文件并链接导出的 target。

**验证：** 在干净构建目录配置、编译并运行测试；再针对 install tree 配置并编译安装后消费者项目。

### 任务 1.2：定义公开输入、选项、回调和结果类型

**需要创建的文件：**

- `plasfm/include/plasfm/problem.hpp`
- `plasfm/include/plasfm/options.hpp`
- `plasfm/include/plasfm/callbacks.hpp`
- `plasfm/include/plasfm/result.hpp`
- `plasfm/include/plasfm/sfm.hpp`
- `plasfm/src/api.cpp`
- `plasfm/tests/api_contract_test.cpp`

**步骤：**

- [x] 定义 image、verified pair、observation、track、camera、component、reconstructed point 的稳定 ID。
- [x] 用 image ID、track ID、x/y、尺度、可选不确定度和确定性的源顺序表示观测。
- [x] 在已经由 PLA 库负责表示的地方直接引用 `placamera` 的相机定义/状态；不能复制成另一套通用相机类。
- [x] 允许调用方提供 verified pairs 或 tracks，并验证重复归属、无效 ID、不一致的图像顺序和混用的坐标约定。
- [ ] 暴露初始化、注册、三角化、BA 调度、层次/合并、参考约束、线程数、确定性模式、取消和检查点回调选项。
- [ ] 定义 `Result`，包含位姿、相机状态、点/轨迹、组件归属、诊断、失败状态和来源/检查点标识。

**验证：** 编译一个只依赖公开 `plasfm` 头文件的最小消费者，能够构造最小问题、调用 `plasfm::run` 并读取结果，且不需要包含应用头文件、OpenCV 或 Eigen 头文件。

## 阶段 2：迁移 SfM 状态和几何编排

### 任务 2.1：实现确定性的轨迹图构建

**需要创建的文件：**

- `plasfm/include/plasfm/tracks/track_graph.hpp`
- `plasfm/src/tracks/track_graph.cpp`
- `plasfm/tests/track_graph_test.cpp`

**步骤：**

- [x] 根据 verified pairs 构建轨迹，使用确定性的 union/merge 顺序并保留源观测顺序。
- [x] 检测冲突的图像/轨迹归属、重复观测和无效图像对引用，并返回结构化诊断。
- [x] 该模块不能包含特征描述子、图像缓冲区或 matcher 状态。
- [x] 生成与基线 fixture 一致的轨迹顺序。

**验证：** 轨迹 ID、观测顺序、冲突诊断和选中轨迹数量与冻结基线一致。

### 任务 2.2：直接接入 `placamera` 几何

**需要创建的文件：**

- `plasfm/include/plasfm/geometry/camera_geometry.hpp`
- `plasfm/src/geometry/camera_geometry.cpp`
- `plasfm/src/geometry/triangulation_geometry.cpp`
- `plasfm/tests/camera_geometry_test.cpp`

**步骤：**

- [x] 所有支持的相机模型统一使用 `placamera` 的投影/反投影/射线 API。
- [ ] 完全保留当前位姿约定、深度规则和正深度检查；在调用点明确写出坐标系转换。
- [x] 当前行为一致时使用 `placamera` 的图像对三角化；只有当前算法需要时才添加多视图/射线交会。
- [ ] Sim(3) 拟合和组件级对齐留在 `plasfm`；参考/CRS 变换使用 `placoordinate` 的带类型接口。

**验证：** 投影、射线、深度和双视图三角化 fixture 在各相机模型对应的记录容差内与当前输出一致。

### 任务 2.3：实现初始图像对选择和初始化

**需要创建的文件：**

- `plasfm/include/plasfm/initialization/initial_pair.hpp`
- `plasfm/src/initialization/initial_pair.cpp`
- `plasfm/src/initialization/two_view_initialize.cpp`
- `plasfm/tests/initialization_test.cpp`

**步骤：**

- [ ] 迁移当前图像对评分、平分处理、verified inlier 筛选、位姿选择和初始尺度/规范自由度选择。
- [ ] 直接调用 `placamera` 几何函数，并保留所有当前阈值和排序。
- [ ] 生成与基线一致的初始化组件和检查点内容。

**验证：** 初始图像对、接受的内点、相机位姿、初始三角化点和失败诊断与基线一致。

**当前进展（2026-10-03）：** 已完成初始 pair 的确定性评分、两视图三角化/BA trial，以及不带 RANSAC 的校准五点本质矩阵路径。`plasfm` 接收上游 verified matches，枚举有限且稳定的五点窗口并按正深度选择位姿；五点多项式求解已直接使用 `plamatrix` 的 SVD。旧程序直接候选 fixture 已接入测试，主样例最大归一化矩阵差约 `1.9e-13`；透视帧相机的 trial accuracy 已切换到直接解析世界点 Jacobian，并恢复旧程序的信息矩阵不加权、scale rounding bound 和正深度判定，其他模型保留数值回退。新增端到端初始 pair fixture，覆盖两个候选的初始化、两视图 BA、重投影/精度评分和完整 tie-break，已验证解析 Jacobian 不改变选中的 pair。旧程序后续 RANSAC 选择模型的约 `1.1e-6` 差异仍需要真实序列化输入才能闭合，因而本任务暂不勾选完成。

### 任务 2.4：实现增量注册和重定位

**需要创建的文件：**

- `plasfm/include/plasfm/registration/resection.hpp`
- `plasfm/src/registration/resection.cpp`
- `plasfm/src/registration/incremental.cpp`
- `plasfm/tests/registration_test.cpp`

**步骤：**

- [ ] 迁移当前候选图像评分、注册比较器、PnP/重定位输入、鲁棒筛选和确定性平分处理。
- [ ] 使用 `placamera` 的相机状态和投影 API；缺少的通用 PnP/重定位内核必须先归属到某个 PLA 库，或在编码前明确记录不支持。
- [ ] 使用共享几何模块三角化新可见轨迹，并保留当前轨迹归属规则。
- [ ] 每批注册后以及取消时输出检查点。

**验证：** 注册图像顺序、接受/拒绝观测、位姿数值和部分结果行为与当前程序一致。

**当前进展（2026-10-03）：** 已完成注册循环的确定性候选重算：每次接受新相机后，使用当前注册集合重新三角化可用轨迹，并尝试一次 `plabundle` 帧式精化；取消检查、部分结果发布、相机 `registered` 标记、完整路径的 `Status::Success` 和注册阶段进度回调也已接入。新增三相机合成夹具，已覆盖初始 pair、第三相机 DLT 重定位和增量阶段。当前实现仍不执行 RANSAC，且尚未用真实四相机序列化基线闭合多相机结果差分，因此本任务暂不勾选完成。

增量诊断补充：帧式 BA 不可用和注册提前停止分别通过 `incremental_bundle_skipped` 与 `incremental_registration_incomplete` 结构化诊断发布。

## 阶段 3：接入 BA、约束和组件层次

### 任务 3.1：使用 `plabundle` 构造帧式和线阵 BA 问题

**需要创建的文件：**

- `plasfm/include/plasfm/bundle/frame_bundle.hpp`
- `plasfm/src/bundle/frame_bundle.cpp`
- `plasfm/include/plasfm/bundle/linescan_bundle.hpp`
- `plasfm/src/bundle/linescan_bundle.cpp`
- `plasfm/tests/bundle_problem_test.cpp`

**步骤：**

- [ ] 将内部轨迹/位姿状态转换为 `plabundle::Problem` 和 `plabundle::Track`，不改变 ID、观测顺序、固定掩码或相机状态参数布局。
- [ ] 直接使用 `plabundle::Solver`、`Workspace`、`Result`、鲁棒损失和约束 API。
- [ ] 线阵数据走独立的 `plabundle::linescan` problem/solver 路径，并保留当前调度。
- [ ] 按阶段 0 的能力决策处理 RPC、球面、柱面和其他特殊模型。需要所属 PLA 库扩展时，必须先完成扩展和测试，再启用对应的 `plasfm` 路径。
- [ ] BA 阶段顺序、求解器参数、尺度归一化、参考约束、控制点、尺度杆和取消语义必须与基线一致。

**验证：** 问题序列化、参数掩码、残差数量、求解器迭代边界和 BA 发布状态与基线检查点一致。

**当前进展（2026-10-03）：** 帧式问题现在同时固定 anchor 和 scale 相机，满足已安装 `plabundle` 的显式 gauge 契约；BA 输出点保留对应轨迹的观测 ID。两视图问题已通过安装版 solver 验证，多相机参数掩码和阶段级差分仍需真实基线数据。

### 任务 3.2：添加参考约束和坐标处理

**需要创建的文件：**

- `plasfm/include/plasfm/constraints/reference_constraints.hpp`
- `plasfm/src/constraints/reference_constraints.cpp`
- `plasfm/tests/reference_constraints_test.cpp`

**步骤：**

- [ ] 在公开边界和参考坐标转换中使用 `placoordinate` 的 frame/transform 类型。
- [ ] 将位姿先验、控制点、尺度杆和激光/参考约束转发给对应的 `plabundle` API。
- [ ] SfM 规范自由度和 Sim(3) 拟合留在 `plasfm`，并明确声明源坐标系、目标坐标系和确定性的对应顺序。

**验证：** 参考坐标变换、规范固定后的位姿、尺度和约束残差与现有输出一致。

### 任务 3.3：实现层次组件和 Sim(3) 合并

**需要创建的文件：**

- `plasfm/include/plasfm/hierarchy/component_graph.hpp`
- `plasfm/src/hierarchy/component_graph.cpp`
- `plasfm/src/hierarchy/component_merge.cpp`
- `plasfm/src/hierarchy/sim3_fit.cpp`
- `plasfm/tests/component_merge_test.cpp`

**步骤：**

- [x] 迁移组件划分、组件对应关系分组、尺度处理和确定性的合并顺序；对应关系由调用方通过 `Problem.componentTies` 提供，RANSAC 仍由上游负责。
- [ ] 可以使用 `plamatrix` 的 SVD/优化基础运算，不能引入第二套数值实现。
- [ ] 合并和最终重新编号过程中保留稳定的组件 ID 和点 ID。
- [x] 合并后重新执行当前应用相同的全局 BA 阶段；合并点作为初值，局部规范相机和 tie 点进入 `plabundle` 的固定参数集合。

**验证：** 组件数量、合并序列、Sim(3) 参数、点/相机变换和最终顺序与基线一致。

**当前进展（2026-10-03）：** 已将确定性的图像组件构建抽成公开 `components::buildImageComponents`，并新增基于 `plamatrix` SVD 的无 RANSAC Sim(3) 拟合核心及独立退化测试。多个断开组件现在会分别执行局部 SfM；`Problem.componentTies` 已完成契约校验，顶层会按组件对拟合并应用 Sim(3)，沿稳定组件图传播到根组件，并在图连通时折叠结果。合并后的点作为初值进入 `plabundle` 全局 BA，固定各组件规范相机和 tie 点以避免 BA 重新引入独立规范自由度；集成测试现在覆盖 `global_bundle_solved`。真实序列化输入的完整阶段级差分仍待补齐。

已增加一个真实数据边界回放：`plasfm_serialized_fixture_test` 从 `adaptive_assembled_ba_target` 的相机/点表切片重建公开观测，验证确定性初始 pair、点身份发布和明确的增量注册不完整状态。它用于锁定当前迁移阶段的行为，不替代完整旧实现差分。

## 阶段 4：让 Align Photos 调用库

### 任务 4.1：添加应用到库的调用边界

**需要修改的文件：**

- 根目录 `CMakeLists.txt`
- `src/` 中当前的 Align Photos 重建入口（修改前先定位并隔离现有编排函数）
- 当前负责匹配和图像元数据的前端/IO 代码

**需要创建的文件：**

- `plasfm/include/plasfm/align_photos_bridge.hpp`，只有在确实需要少量应用侧转换时才创建；它不能进入核心库
- `tests/plasfm_replacement_integration_test.cpp`

**步骤：**

- [ ] 图像加载、特征提取、匹配、GUI 进度和输出序列化继续留在应用中。
- [ ] 只替换重建调用：构造 `plasfm::Problem`、`plasfm::Options` 和回调。
- [ ] 将 `plasfm::Result` 映射回现有应用输出结构，不改变文件格式和 UI 语义。
- [ ] 新路径通过差分测试后，删除旧的重复编排；只保留前端转换或阶段 0 中明确记录的暂不迁移路径。

**验证：** 现有 Align Photos 命令和 GUI 流程生成相同的 `alignment.json`、`cameras.csv`、稀疏点、选中轨迹诊断以及失败/取消行为。

### 任务 4.2：添加差分测试和公开消费者测试

**需要创建的文件：**

- `plasfm/tests/differential/frame_alignment_test.cpp`
- `plasfm/tests/differential/linescan_alignment_test.cpp`
- `plasfm/tests/differential/special_camera_model_test.cpp`
- `plasfm/tests/differential/checkpoint_compare.cpp`
- `plasfm/tests/consumer/CMakeLists.txt`
- `plasfm/tests/consumer/main.cpp`

**步骤：**

- [ ] 新旧实现必须使用同一份序列化 verified input，不能分别生成两套匹配结果。
- [ ] 按顺序比较输入、轨迹、初始化、注册、BA、合并和最终检查点。
- [ ] 测试重复运行、多个会话并行、每个回调阶段的取消，以及失败后的干净析构。
- [ ] 同时测试 build tree 消费者和安装包消费者。

**验证：** 所有支持的 fixture 通过差分测试；不支持的模型返回能力矩阵中声明的诊断；测试不依赖 GUI 状态或进程级环境变量。

## 阶段 5：打包、文档和发布

### 任务 5.1：完成安装导出和开发者文档

**需要创建/更新的文件：**

- `plasfm/README.md`
- `plasfm/docs/api.md`
- `plasfm/docs/input-format.md`
- `plasfm/docs/capability-matrix.md`
- `plasfm/docs/migration-from-align-photos.md`
- `plasfm/include/plasfm/plasfm.hpp` umbrella header
- 阶段 1.1 中的 CMake install/export 文件

**步骤：**

- [ ] 说明匹配由外部负责，并给出使用 verified pairs/tracks 的最小调用示例。
- [ ] 说明支持的相机模型、线阵行为、参考坐标系、结果约定、确定性设置、取消和诊断。
- [ ] 说明结果一致性要求和基线 fixture 更新流程。
- [ ] 确保公开头文件不暴露应用私有类型，也不要求调用方直接依赖 OpenCV/Eigen。

**验证：** 全新检出后可以构建、安装、配置消费者示例并运行文档中的最小示例。

### 任务 5.2：最终一致性门禁和清理

**需要修改的文件：**

- 如果实现决策发生变化，更新 `plasfm/docs/superpowers/specs/2026-10-02-plasfm-sfm-design.md`
- 更新 `plasfm/docs/superpowers/plans/2026-10-03-plasfm-sfm-implementation-plan.md` 中的复选框和偏差记录
- 根目录 `README.md` 或当前 Align Photos 文档，补充新的依赖和调用路径

**步骤：**

- [ ] 运行完整的现有测试、所有 `plasfm` 测试和安装后消费者检查。
- [ ] 使用生成基线时相同的编译器、数值后端、线程数和确定性选项运行差分 fixture。
- [ ] 确认公开头文件没有引入 OpenCV/Eigen 或 `metalign` 类型，特征/匹配代码没有进入库，也没有重复实现 PLA 库已有功能。
- [ ] 对任何有意的数值或顺序偏差记录证据、影响范围和迁移说明。
- [ ] 只有当替代目标所需的能力矩阵项目全部通过后，才将本计划标记为完成。

**验证：** 替代结论必须由可复现的中间检查点比较和干净的安装后消费者构建共同证明。
