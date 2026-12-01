# PlaSFM 依赖能力矩阵

本文档记录 `plasfm` 对四个核心 PLA 库的直接依赖，以及当前验证结果。能力状态分为：

- **已验证：** 当前公开头文件和 CMake target 可以被 `plasfm` 直接使用；
- **需要扩展：** 需要补充所属 PLA 库的公开 API 或模型实现；
- **属于 PlaSFM：** 不应下沉到依赖库，由 `plasfm` 负责编排和状态管理。

## 当前结果

| 能力 | 所属库 | 状态 | 说明 |
| --- | --- | --- | --- |
| 相机模型、投影、射线、帧式/线阵/RPC 基础类型 | `placamera::placamera` | 已验证 | 已通过 `plasfm_dependency_smoke_test` 编译链接 |
| 带类型坐标框架和刚体变换 | `placoordinate::types` | 已验证 | `placamera` 的公开类型直接引用该库 |
| 矩阵、SVD、Schur 和数值后端 | `plamatrix::plamatrix` | 已验证 | 作为 `plasfm` 的私有数值依赖；公共头文件不暴露其实现类型 |
| BA 问题、轨迹、约束和求解器 | `plabundle::plabundle` | 已验证（安装前缀） | 已通过安装前缀的 target 编译链接 |
| 帧式 BA 的 perspective/fisheye/equidistant/equisolid 支持 | `plabundle` | 已验证 | 仍需建立和当前 SfM 阶段的结果差分 |
| 线阵 BA | `plabundle::linescan` | 待加入差分测试 | 依赖库已有独立路径 |
| RPC、球面、柱面等模型的完整 BA | `plabundle` | 需要扩展/能力门禁 | 在启用对应 `plasfm` 路径前必须有公开残差、Jacobian 和结果回写 |
| PnP/resection 和相对位姿的通用公开求解 | `placamera` + `plasfm` | 已验证（中心帧初版） | `plasfm` 使用 `plamatrix` DLT + SO(3) 投影做确定性重定位；不含 RANSAC，输入必须是上游已验证的对应关系 |
| 轨迹图、注册调度、分层重建、Sim(3) 合并 | `plasfm` | 属于 PlaSFM | 不下沉到 PLA 依赖库 |
| 点云、ICP、搜索和点云 IO | `plapoint` | 可选 | 不进入 `plasfm` 核心依赖 |

## 当前已实现的 PlaSFM 切片

- `plasfm::run` 接受 verified pairs 或预构建 tracks，执行输入校验、确定性轨迹图构建和结果发布。所有输入图像注册成功并发布有效三维点时，单组件重建返回 `Status::Success`。完整的多组件重建还需完成 Sim(3) 合并和全局 BA。`Result::succeeded()` 仍只对 `Success` 返回 `true`。
- 已发布有效三维点而重建仍未完成时，`run` 返回 `Status::PartialSuccess`。原先通过 `NotImplemented` 读取部分几何的调用方应改为检查 `PartialSuccess`，并查看 `Result::diagnostics` 中的具体原因。相机模型不受支持且没有可用几何时返回 `UnsupportedCameraModel`，其余无可用几何的重建返回 `Failed`。主动取消返回 `Cancelled`。
- `plasfm::geometry` 直接转发 `placamera::RasterModel` 的投影和反投影射线。帧式双视图三角化直接调用 `FramePinholeNumericState::triangulatePair`，并按观测源顺序尝试发布三维点和组件归属。
- 初始化已加入帧式中心相机的确定性五点本质矩阵候选生成、四分支位姿选择和正深度筛选；候选 pair 现在会经过初始化、三角化和两视图 BA 后再按完整字段比较。输入匹配已由上游完成几何验证，`plasfm` 不执行 RANSAC。
- trial 的重投影误差已按观测尺度统计；透视帧相机现在使用直接解析的世界点投影 Jacobian，信息矩阵沿用旧程序的不加权规则，观测 scale 只参与 rounding bound，非透视或滚动快门模型保留数值差分回退。五点求解已加入旧程序的直接候选差分 fixture：候选数量和顺序一致，归一化矩阵最大差约 `1.9e-13`；另一个来自后续 RANSAC 选择模型的 fixture 最大差约 `1.1e-6`。新增端到端初始 pair fixture 覆盖两个候选的五点初始化、两视图 BA、重投影/精度评分和完整 tie-break，已验证评分层不会因解析 Jacobian 改变选中的 pair；旧程序后续 RANSAC 选择模型的 `1.1e-6` 差异仍需要真实序列化输入才能闭合。
- `plabundle` 帧式 BA 已接入两视图初始化后的第一轮和增量注册后的精化，显式固定锚点和尺度基线；`plabundle` 负责 BA 残差、求解器和质量结果。三相机合成夹具已覆盖“初始 pair → DLT 重定位 → 增量 BA”路径。
- 中心帧相机已提供不带 RANSAC 的确定性 DLT resection，以及按“支持数降序、图像 ID 降序”的增量注册调度。每轮注册都会基于当前已注册相机重新计算候选支持、刷新可用轨迹并尝试帧式 BA；RANSAC、特征匹配和几何验证仍由库外部负责。
- `run` 已报告初始化、BA 和注册三个公开进度阶段；帧式 BA 显式固定锚点和尺度相机，并在结果点中保留原始观测 ID。两视图 bootstrap 仍沿用已有专用组装路径，以保持现有初始 pair 数值行为；多相机串行注册的真实基线 fixture 仍待补齐。
- 组件图已抽成公开的确定性 `components::buildImageComponents`；Sim(3) 拟合使用 `plamatrix` SVD 完成。提供 `Problem.componentTies` 后，库会按稳定组件 ID 分组对应点、拟合并应用组件间相似变换，并将连通组件折叠为一个结果组件；该步骤不做 RANSAC，鲁棒对应关系仍由上游负责。
- `CameraResult.registered` 表示相机已注册到所在组件的 SfM 规范。仅使用输入位姿三角化时仍可发布有效三维点，对应相机保留输入状态且 `registered` 为 `false`。未合并组件可能各自使用独立的 Sim(3) 规范。
- 多个断开组件会分别执行局部 SfM 并聚合结果。若 `componentTies` 不足以完成合并，保留局部几何并发布 `component_merge_pending`。合并后的点作为初值送入 `plabundle` 全局 BA，并固定各局部组件的规范相机和 tie 点。全局 BA 成功时发布 `global_bundle_solved`，否则保留合并结果并发布 `global_bundle_skipped`。
- 增量阶段如果 BA 没有产生可用解，或仍有输入图像未注册，会分别发布 `incremental_bundle_skipped`、`incremental_registration_incomplete` 诊断；部分结果不会被静默当作完整重建。
- 组件级失败后的重试策略和与旧实现的完整阶段级差分仍未完成。全局 BA 通过固定每个局部组件的规范相机和 `componentTies` 对应的轨迹点，消除独立规范自由度；后续仍需要真实项目序列化数据验证其与旧实现的阶段级数值一致性。
- `plasfm_serialized_fixture_test` 加载真实 `adaptive_assembled_ba_target` 的相机和点表切片，经公开 `placamera` 重建观测后验证初始 pair、点身份、相机注册标志及对应的结果状态。存在未注册的相机时，回放检查 `PartialSuccess` 和 `incremental_registration_incomplete` 诊断。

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
