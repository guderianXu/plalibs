# PlaSFM 依赖能力矩阵

本文档记录 `plasfm` 的四个核心 PLA 依赖、可选照片入口和当前验证结果。

- **已验证：** 当前公开头文件和 CMake target 可以被 `plasfm` 直接使用；
- **需要扩展：** 需要补充所属 PLA 库的公开 API 或模型实现；
- **属于 PlaSFM：** 不应下沉到依赖库，由 `plasfm` 负责编排和状态管理。

外部像对、无位姿轨迹、相机约束、取消及质量策略的接口和验收口径见[外部匹配指南](external-matches.md)。

## 当前结果

| 能力 | 所属库 | 状态 | 说明 |
| --- | --- | --- | --- |
| 相机模型、投影、射线、帧式/线阵/RPC 基础类型 | `placamera::placamera` | 已验证 | 已通过 `plasfm_dependency_smoke_test` 编译链接 |
| 带类型坐标框架和刚体变换 | `placoordinate::types` | 已验证 | `placamera` 的公开类型直接引用该库 |
| 矩阵、SVD、Schur 和数值后端 | `plamatrix::plamatrix` | 已验证 | 作为 `plasfm` 的私有数值依赖；公共头文件不暴露其实现类型 |
| BA 问题、轨迹、约束和求解器 | `plabundle::plabundle` | 已验证（安装前缀） | 已通过安装前缀的 target 编译链接 |
| 照片解码、HCT 特征与匹配 | `PlaMatch::plamatch` | 可选，已验证 | `plasfm::photos` 支持引导 HCT 和普通 HCT，默认用 CPU，可指定 CUDA 提取和匹配。核心库可单独构建 |
| 照片自动标定 | `plasfm::photos` + PlaMatch + PlaBundle | 可选，已验证 | 稳健基础矩阵、焦距可观测性检查、逆深度精化与分阶段共享标定。可拒绝几何约束不足的输入 |
| 帧式 BA 的 perspective/fisheye/equidistant/equisolid 支持 | `plabundle` | 已验证 | 仍需建立和当前 SfM 阶段的结果差分 |
| 线阵 BA | `plabundle::linescan` | 待加入差分测试 | 依赖库已有独立路径 |
| RPC、球面、柱面等模型的完整 BA | `plabundle` | 需要扩展/能力门禁 | 在启用对应 `plasfm` 路径前必须有公开残差、Jacobian 和结果回写 |
| PnP/resection 和相对位姿求解 | `placamera` + `plasfm` | 已验证（正深度透视帧相机） | 从已验证匹配构建轨迹，采用 DLT、确定性 P3P 候选搜索和位姿精化完成增量注册 |
| 轨迹图、注册调度、分层重建、Sim(3) 合并 | `plasfm` | 属于 PlaSFM | 不下沉到 PLA 依赖库 |
| 点云、ICP、搜索和点云 IO | `plapoint` | 可选 | 不进入 `plasfm` 核心依赖 |

## 当前已实现的 PlaSFM 切片

- [从照片开始](photo-reconstruction.md)的 `runPhotos` 默认仅需同尺寸、同传感器的透视帧，自行构建像对和轨迹，估计焦距，再进行五点初始化、增量注册、结构筛选及 BA。六图自动标定得到 1,794 条轨迹、847 个三维点。使用显式初值 700 px 时得到 877 个点，再启用样例掩膜和自适应标定时得到 597 条轨迹、417 个点。三组均注册六台相机。Metashape 参考解只在独立评测时使用。
- `plasfm::run` 接受 verified pairs 或预构建 tracks，执行输入校验、确定性轨迹图构建和结果发布。所有输入图像注册成功并发布有效三维点时，单组件重建返回 `Status::Success`。完整的多组件重建还需完成 Sim(3) 合并和全局 BA。`Result::succeeded()` 仍只对 `Success` 返回 `true`。
- 已发布有效三维点而重建仍未完成时，`run` 返回 `Status::PartialSuccess`。原先通过 `NotImplemented` 读取部分几何的调用方应改为检查 `PartialSuccess`，并查看 `Result::diagnostics` 中的具体原因。相机模型不受支持且没有可用几何时返回 `UnsupportedCameraModel`，其余无可用几何的重建返回 `Failed`。主动取消返回 `Cancelled`。
- `plasfm::geometry` 直接转发 `placamera::RasterModel` 的投影和反投影射线。帧式双视图三角化直接调用 `FramePinholeNumericState::triangulatePair`，并按观测源顺序尝试发布三维点和组件归属。
- 五点法按稳定观测 ID 组织取样窗口，再做四分支位姿选择和正深度筛选。每个候选像对完成三角化和两视图 BA 后，用优化后的三维点试注册第三幅影像。至少有 6 个独立内点时，`alignedCameraCount` 计为 3，优先于只能注册两幅的候选。其余评分字段仍来自两视图结果。试算位姿不会直接发布。
- trial 的重投影误差已按观测尺度统计；透视帧相机现在使用直接解析的世界点投影 Jacobian，信息矩阵沿用旧程序的不加权规则，观测 scale 只参与 rounding bound，非透视或滚动快门模型保留数值差分回退。五点求解已加入旧程序的直接候选差分 fixture：候选数量和顺序一致，归一化矩阵最大差约 `1.9e-13`；另一个来自后续 RANSAC 选择模型的 fixture 最大差约 `1.1e-6`。新增端到端初始 pair fixture 覆盖两个候选的五点初始化、两视图 BA、重投影/精度评分和完整 tie-break，已验证评分层不会因解析 Jacobian 改变选中的 pair；旧程序后续 RANSAC 选择模型的 `1.1e-6` 差异仍需要真实序列化输入才能闭合。
- 增量注册以已验证的 3D/2D 对应为输入。优先尝试 DLT，若不能解释全部有效对应，则从去畸变射线估计 P3P 位姿。最多 15 个对应时遍历三元组，更多时采用固定种子的 500 次取样。按正深度重投影内点数和像素误差选取位姿，再用解析投影导数精化并重新判定内点。特征匹配和像对几何验证仍由上游负责。
- 图像按有效支持数降序、图像 ID 降序注册。默认要求至少 6 个独立内点，像素阈值为 2。常规候选均失败时，只有 5 个对应的影像可在 5 个全部通过时加入。独立调用 `estimateFramePose` 时可显式把最小支持数设为 4。重复轨迹 ID、重复像素或重复三维坐标不会重复计数。
- `run` 报告初始化、BA 和注册进度。增量 BA 复用上轮已优化的点，新增可见轨迹由 `plabundle` 三角化。注册全部影像后，开启位姿精化时固定锚点和基线长度，允许优化第二台相机的朝向与基线方向。固定内参且使用了特征尺度时，如果有点的所有视线夹角都接近平行或反平行（偏差不超过 0.1°），则从此次 BA 前的位姿与三维点出发，按轨迹残差自由度和相同观测的重复次数重新加权。仅当点 ID 不变、弱视差点减少且整体像素 RMS 降低时才采纳。
- 组件图已抽成公开的确定性 `components::buildImageComponents`；Sim(3) 拟合使用 `plamatrix` SVD 完成。提供 `Problem.componentTies` 后，库会按稳定组件 ID 分组对应点、拟合并应用组件间相似变换，并将连通组件折叠为一个结果组件；该步骤不做 RANSAC，鲁棒对应关系仍由上游负责。
- `CameraResult.registered` 表示相机已注册到所在组件的 SfM 规范。仅使用输入位姿三角化时仍可发布有效三维点，对应相机保留输入状态且 `registered` 为 `false`。未合并组件可能各自使用独立的 Sim(3) 规范。
- 多个断开组件会分别执行局部 SfM 并聚合结果。若 `componentTies` 不足以完成合并，保留局部几何并发布 `component_merge_pending`。合并后的点作为初值送入 `plabundle` 全局 BA，并固定各局部组件的规范相机和 tie 点。全局 BA 成功时发布 `global_bundle_solved`，否则保留合并结果并发布 `global_bundle_skipped`。
- 增量阶段如果 BA 没有产生可用解，或仍有输入图像未注册，会分别发布 `incremental_bundle_skipped`、`incremental_registration_incomplete` 诊断；部分结果不会被静默当作完整重建。
- 注册停滞时可打开 `recoverComponents`，对未注册视图分别求解。优先使用具有双侧深度的共同点拟合 Sim(3)。共同点不足时，可用不同地标的双向后方交会和独立留出检验。两条路径都需通过联合 BA 及平差后的复查。其余局部结果按分量发布。每视图失败依据与每次求解的工作量见[外部匹配指南](external-matches.md)。
- `alignFreeNetwork` 使用单分量自由网和非共线控制点或相机位置拟合带权 Sim(3)，生成带有世界坐标位姿、点初值和约束的 `RefineInput` 问题。
- 显式 `componentTies` 路径与旧实现的完整阶段级差分仍未完成。全局 BA 通过固定每个局部组件的规范相机和 `componentTies` 对应的轨迹点，消除独立规范自由度；后续仍需要真实项目序列化数据验证其与旧实现的阶段级数值一致性。
- [六相机回放](../tests/data/adaptive_assembled_subset/README.md)使用 `adaptive_assembled_ba_target` 的 98 条原始观测。导入校验后将全部位姿重置为单位姿态。MSVC 和 GCC 均注册 6 台相机，重建 30 个点，覆盖 98 条观测，整体重投影 RMS 约 0.403 像素，最大单条误差 1.336 像素。每个点至少有一对观测视线的夹角达到 2.48°。测试还检查正深度、单机误差、点和轨迹身份、基线长度以及倒序输入。
- `bundle::refineFrameStructure` 针对已注册的全局快门透视帧相机，交替执行 BA、多视图三角化和轨迹筛选，允许重新接纳候选轨迹。传入 `adaptiveCalibrationMask` 后按前一轮接受的参数设置共享标定的过渡先验，试算焦距、主点、三项径向畸变与两项切向畸变，逐轮保留通过检验的参数。固定点或控制点被剔除时会报告失败。
- `Options::initializeFromTracks = true` 为全局快门透视帧相机提供无位姿初始化。同一 `calibrationGroupId` 的影像共享兼容标定，可用 `intrinsicGroupMasks` 分组指定允许调整的参数。输入为 `Problem::images` 和 `Problem::tracks`，每条轨迹在同一图像上最多一个观测。至少一对图像需要 10 条共同轨迹。通过五点 RANSAC、正深度和视差检验、第三视图试注册选择初始像对。增量阶段按 P3P 支持度分批注册，随后做局部 BA、全量重新三角化和最终 BA。返回 `initialImageIds`、`assembledTrackIds` 和带原始观测 ID 的最终点。未打开该选项时，预构建轨迹沿用输入位姿。
- [Metashape 最终结果对比](../tests/data/metashape_alignment/README.md)仅用六个相机中心拟合正尺度 Sim(3)，再用同一变换评估相机朝向和同名三维点。共线中心会明确报告退化。独立测试从 597 条原始轨迹、1,343 次观测和零畸变初始标定出发，注册 6/6 台，自行选出 442 条轨迹，最终留下 417 个点和 894 次观测。首轮名单及最终 ID 集合均在求解完成后逐项核对。MSVC 上相机中心、旋转、三维点 RMSE 分别为 4.32e-9、9.87e-8°、2.91e-6。距离为 Metashape 局部坐标单位。保留原有 30 条轨迹回放和已知首轮名单的对照测试。

## 可复现的依赖组合

[cpu-stack.lock](../cpu-stack.lock) 固定 PlaCoordinate、PlaMatrix、PlaCamera
和 PlaBundle 的源码版本。[CPU stack 工作流](../.github/workflows/cpu-stack.yml)
从这些版本一起构建、运行测试并安装，再单独构建安装包消费者。
PlaBundle 0.2 使用 PlaCamera 0.2 的公开相机数值接口，并在自身库内管理求解器的
rig 拓扑。PlaMatrix 的跨库后端接口从 1.1 起通过 `backend/v1` 提供。

## 进入 SfM 迁移前的门禁

1. `placamera` 和 `plabundle` 必须来自同一套可验证版本，不能混用源码树和旧安装包。
2. 所有当前使用的相机模型都要有明确的 BA 支持状态。
3. PnP/resection、相对位姿和三角化的输入输出坐标约定必须写入公开 API 文档。
4. 每个支持的模型必须有至少一个阶段级差分 fixture。
5. 不支持的模型必须返回结构化诊断，不能静默转换模型。
