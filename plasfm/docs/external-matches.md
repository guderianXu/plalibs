# 外部匹配、无位姿轨迹和已知位姿

使用 `<plasfm/plasfm.hpp>` 并链接 `plasfm::plasfm`。外部匹配入口不运行特征提取或图像匹配。固定内参也不会固定相机的位姿。

## 从已验证像对开始

```cpp
#include <plasfm/plasfm.hpp>

plasfm::Result reconstruct(const plasfm::Problem& problem)
{
    plasfm::Options options;
    options.numericBackend = plasfm::NumericBackend::Cpu;
    options.threadCount = 1;
    options.randomSeed = 0;
    options.bundleMaxIterations = 20;
    options.refineCameraPose = true;
    options.enableBundlePointFilter = true;
    options.intrinsicPolicy = plasfm::IntrinsicPolicy::Fixed;
    options.quality.maximumPointMeanPixels = 1.5;
    options.quality.inlierThresholdPixels = 2.0;
    options.quality.minimumInliersPerCamera = 4;
    return plasfm::run(problem, options);
}
```

为每张影像提供 `ImageInput` 和 PlaCamera 模型。像素中心约定、焦距单位及图像尺寸必须与观测一致。把观测放入 `problem.observations`，以 `verifiedPairs[].inliers` 引用同名点的两个观测 ID。每个匹配的左右顺序与对应像对一致。影像、观测、像对和匹配分别使用稳定的非零 ID。待成轨的观测可用 `trackId = 0`。

首次求解沿用原有的正深度筛选、初始像对评分和基线相机固定方式。完整且通过质量检查时直接返回。未完成或未达标时，`retryVerifiedPairs` 默认允许从原始输入再求解一次。

重试对正深度三角化结果使用 `sum(max(0, 1 - (r/t)^2))`。`r` 是单条匹配的两视图重投影 RMS，`t` 为 `robustPairThresholdPixels`，默认 3 px。初始 BA 固定首相机和基线长度，允许第二台相机旋转、改变基线方向。后续试注册和增量求解使用平差后的相机与点。重试的增量 BA 以像素为单位使用 Huber 损失，阈值取 `inlierThresholdPixels`，避免特征尺度过大掩盖像素误差。

## 如何判定结果

先检查 `Result::status`。`Success` 表示完整注册且通过质量策略。`PartialSuccess` 表示只有部分可用几何，需结合 `components` 和各相机的 `registered` 使用。`QualityRejected` 会保留候选供排查，`succeeded()` 返回 `false`。取消、输入无效和未求得几何分别报告 `Cancelled`、`InvalidInput` 和 `Failed`。

`Result::quality` 在发布的相机模型上重新投影，每项以未加权像素误差计算。`quality.accepted` 只描述可测几何是否达标。即使为真，也要检查注册是否完整、各分量是否已合并。各阈值由调用方按应用场景选择。

| 参数 | 默认值 | 判断方式 |
| --- | --- | --- |
| `maximumPointMeanPixels` | 3 px | 对每个点的欧氏像素误差先取均值，再对点等权平均。上例把上限改为 1.5 px |
| `maximumRmsPixels` | 正无穷 | 全部有效观测的欧氏距离平方均值开方 |
| `maximumP95Pixels` | 正无穷 | 全部有效观测的第 95 百分位 |
| `minimumMedianParallaxDegrees` | 0° | 每点取最大有效三角化夹角，再取中位数。接近 180° 的角按补角处理 |
| `inlierThresholdPixels` | 3 px | 像素距离不超过阈值计为内点 |
| `minimumInliersPerCamera` | 1 | 每台已注册相机必须达到的内点数 |
| `maximumRelativeFocalDrift` | 正无穷 | 每张影像最终与初始水平焦距的相对变化绝对值，0.2 表示 20% |

缺少有效点、投影失败、非正深度和点的有效观测不足都会触发质量拒绝。误差分位数在线性排序位置上插值。中位视差低于 1° 会产生 `weak_parallax` 警告。较小的像素误差无法证明深度精度，要求可靠深度时请同时设置视差门限。

- `quality.cameras` 按影像 ID 给出注册状态、输入观测数、有效观测数、内点数、RMS、中位误差、P95 和视差中位数。相机视差按每点涉及该相机的最佳夹角计算。没有观测时查看计数，零误差不代表良好拟合。
- `quality.rejectionReasons` 给出拒绝原因，如 `point_mean_exceeded`、`insufficient_parallax` 和带影像 ID 的内点不足。
- `attempts` 保留每次求解的方法、状态、初始像对、诊断、误差和掩码。重试独立验收。优先选择完整达标解，再比较部分达标解、注册数、点数和误差。多分量输入的分量尝试带有 `componentId`，`selected` 在对应分量内解释。
- `initialImageIds` 是两张影像的 ID，适用于两种无位姿入口。`initialPairId` 只在具有外部像对编号的入口提供。

### 统计第一次求解和重试的耗时

每个 `AttemptReport::work` 分别给出 `elapsedSeconds` 和 `retry`。前者是该次模型求解的墙钟时间，包含验收，不含解码、特征、匹配和外部像对的共用成轨步骤。后者只标记重新从输入启动的稳健求解。一次求解内部的多轮 BA 和参数回退都记在对应阶段。解读耗时时把同一输入的各次尝试都计入，即使最后只采用了一个解。

| 阶段 | 计数范围 |
| --- | --- |
| `initialPairs` | 实际试算的像对及其匹配数 |
| `resections` | 后方交会调用和送入的候选关联，含选初始像对时的第三视图试算 |
| `structure` | 结构重建与筛选处理的轨迹 |
| `trialBundle` | 两视图及试注册 BA |
| `growthBundle` | 增量注册过程的 BA |
| `localBundle` | 局部结构优化 |
| `finalBundle` | 组装后、已知位姿或分量合并的最终 BA |
| `componentMerges` | 测试过的模型对及扫描的输入轨迹数，耗时扣除后方交会和联合 BA |

各阶段有 `calls`、`items`、`iterations`、`seconds` 和 `longestSeconds`。轨迹或匹配被多次处理时重复计数，迭代数来自 BA 的进度回调。阶段用时扣除了嵌套阶段，另有排序、调度和质量统计等开销。一次分量汇总的时间只统计合并和汇总操作，子模型求解各有自己的记录。比较优化效果时须固定验收线。比如同一组三视图 RootSIFT 在 3 px 下可接受 2.949 px 的原解，设为 1.5 px 时会另做一次求解，得到 0.451 px。这里用的是 `pointMeanPixels`。

### 定位注册停滞

`Result::registrationFailures` 每台待注册影像一条，`attempts[i].registrationFailures` 保留各次尝试的现场。先看 `stage` 和 `reason`，再按阶段解释计数。

- `Initialization` 和 `Triangulation` 记录初始像对的另一端 `seedPartnerId`、`seedMatches`、几何支持与正深度数。特征过于集中、极线模型不成立、正深度不足、视差不足分别报告 `insufficient_image_spread`、`no_epipolar_consensus`、`insufficient_positive_depth`、`insufficient_parallax`。
- `Correspondences` 给出当时的 `rawCorrespondences`、按轨迹、像点和三维坐标去重的 `independentCorrespondences`、所需的 `minimumCorrespondences`。出现 `insufficient_2d_3d` 时优先增加能连接到已有三维点的观测。
- `Resection` 用 `resectionAttempted` 区分是否进入后方交会。检查 `geometricInliers` 和 `positiveDepth`，区分无可用位姿、正深度不足与几何内点不足。没有尝试时不要把空值解读成零内点。
- `BundleAdjustment` 和 `Quality` 对应平差或验收拒绝，结合 `bundleRejections`、`structureHistory` 和 `quality.rejectionReasons` 检查。
- `finalSharedTracks` 单独统计最后保留的点与该视图共用多少输入轨迹。后续重建和筛选会改变它。建议补匹配的 `neighbors` 分已注册和待注册两类，各取共视最多的三张，附带影像 ID 和共享轨迹数。

### 从剩余视图恢复分量

无位姿轨迹或外部像对停滞后，设 `options.recoverComponents = true` 可对剩余影像独立初始化和 BA。默认关闭。仅使用已有匹配和轨迹，不会访问照片或增加未经验证的对应。各局部模型独立验收。含世界约束、比例尺或显式 `componentTies` 的问题沿用各自的求解流程。

先查 `componentMerges`。原始跨区轨迹数 `sharedTracks`、两边都能独立三角化的轨迹数 `reliablePairs` 和最终几何内点数 `inliers` 含义不同。深度检验要求有效三角化夹角至少 1°，若设置了更高的视差门限则从严。自动合并按以下顺序判断。

1. 有至少四对独立三维点时，拟合正尺度 Sim(3)。空间分布需足以约束旋转，至少四对且严格过半的点必须通过双向投影检验。若有足量三维点但几何不一致，不再尝试放宽条件。
2. 独立三维点对不足四对时，可使用两批不同的地标。每个地标在一侧已有可靠深度，在另一侧有二维观测。每侧最多取四个候选视图，每个至少有四个独立关联。一个方向需用至少六个且过半的内点完成后方交会，反方向至少有三个深度内点用于约束尺度。联合精化七个相似变换参数后，总内点也必须严格过半。`forwardImageId` 指目标模型中的相机，观测源模型的点，`reverseImageId` 则相反。
3. 第二种路径还要求独立验证。只用未参与拟合的跨区双视图轨迹，排除与局部模型或交会使用过的像素重复的观测。两个交会视图各须与对面至少两个其他视图构成有效检验，每侧至少六条且严格过半的轨迹满足正深度、视差和两端像素误差要求。不能用这批轨迹挑选变换或做联合 BA。`holdoutTestedBySide`、`holdoutPassedBySide` 的下标 0、1 分别对应正向、反向相机。只有双视图匹配、没有单侧深度时无法据此合并。

两条路径都在副本上做联合位姿与点 BA，沿用目标模型已验收的同组标定。重查整体质量、桥接深度和投影支持，第二种路径还要复查留出轨迹。任一步失败均保留原分量。合并成功后重新检查受影响的模型对，只剩一个模型时再尝试注册新获得足够支持的单张影像。局部筛选和 BA 历史保存在所属 `attempts` 中，汇总结果的 `assembledTrackIds` 按原轨迹 ID 去重。

分量未合并时依然返回 `PartialSuccess`，即使所有相机都在局部注册。自动恢复时各分量的坐标系名带有 `/component_ID` 后缀。用 `CameraResult::componentId` 和 `PointResult::componentId` 识别坐标系，相同轨迹在不同分量可各有一个局部点，按 `(componentId, id)` 索引。跨分量不可直接相减坐标或计算距离。先补跨区多视图匹配，再检查 `componentMerges` 中的可靠桥接点。

## 从预构建轨迹开始

```cpp
auto graph = plasfm::buildTrackGraph(problem.observations, problem.verifiedPairs);
if (!graph.succeeded())
    throw std::runtime_error("invalid correspondence graph");
plasfm::Problem unposed;
unposed.images = problem.images;
unposed.tracks = std::move(graph.tracks);
plasfm::Options options;
options.initializeFromTracks = true;
options.intrinsicPolicy = plasfm::IntrinsicPolicy::Fixed;
options.quality.maximumPointMeanPixels = 1.5;
auto result = plasfm::run(unposed, options);
```

每条轨迹至少有两个不同影像的观测，每张影像最多一次。若调用方还保存未匹配的单点，请在传入轨迹前移除。成轨的稳定 ID 是本轨迹最小观测 ID。无位姿轨迹入口要求全局快门透视相机，同一标定组内使用兼容的图像尺寸、像素约定和标定。至少一对影像需要 10 条共视轨迹。

| `intrinsicPolicy` | 作用 |
| --- | --- |
| `Automatic` | 保留原有阶段开关。轨迹入口在两个旧开关均为 `false` 时仍可能自适应调整畸变 |
| `Fixed` | 初始试算、增量、局部和最终 BA、重试全程锁定。检查所有投影内参和畸变字段 |
| `Adaptive` | 从共享模型允许的参数中自适应选择，在 `effectiveIntrinsicMask` 发布生效参数 |
| `Mask` | 显式指定 `intrinsicMask`，只允许所选共享参数变化。按 `plabundle::IntrinsicParameter` 索引 |

```cpp
options.intrinsicPolicy = plasfm::IntrinsicPolicy::Mask;
options.intrinsicMask = {};
using P = plabundle::IntrinsicParameter;
options.intrinsicMask[static_cast<std::size_t>(P::RadialK1)] = true;
```

PlaBundle 支持空掩码、固定可信焦距时单独优化 K1，以及包含 `FocalLength` 的组合。其他非空组合会以 `invalid_intrinsic_mask` 拒绝，不会自动放开焦距。不同传感器可以有独立的透视标定。照片入口的 `Fixed` 锁定传入的焦距或照片前端先估计出的初值。

### 选择 Adaptive 或 Automatic，检查实际生效的参数

在无位姿轨迹入口，先根据初值来源和几何条件选择策略。外部标定可信且要求保持不变时使用 `Fixed`。焦距较可信而畸变未知时，`Adaptive` 可以限制释放范围。它保留通过显著性检验的参数，可能只调整 K1。若业务要求严格只调 K1，使用上面的 `Mask`。近纯旋转、短基线、近平面或很少的影像都可能使焦距和深度相互补偿。

当焦距只是一项近似初值，且有足够空间分布、视差和视角变化时，可从同样的轨迹试算下列配置。第一项开关允许在增量阶段调整焦距，第二项在重新组装后的最终 BA 尝试同时释放焦距、主点、K1–K3 和 P1–P2。失败时会记录 `track_calibration_retry` 并按上次自适应模型再试。显式 `Adaptive` 不强制进行这次全参数释放。

```cpp
plasfm::Options opt;
opt.poseMode = plasfm::PoseMode::Unposed;
opt.intrinsicPolicy = plasfm::IntrinsicPolicy::Automatic;
opt.refineFocalDuringRegistration = true;
opt.refineSharedIntrinsics = true;
const auto r = plasfm::run(unposed, opt);
using Field = plabundle::IntrinsicParameter;
const auto focal = static_cast<std::size_t>(Field::FocalLength);
const auto k1 = static_cast<std::size_t>(Field::RadialK1);
for (const auto& g : r.calibrationGroups) {
    const bool releasedFocal = g.effectiveIntrinsicMask[focal];
    const bool releasedK1 = g.effectiveIntrinsicMask[k1];
    const double fx = g.finalCalibration.f + g.finalCalibration.b1;
    // Compare with g.initialCalibration and inspect g.confidence and g.reasons.
}
```

同一组 60 张 Ignatius 影像的 20,663 个观测、19,899 条匹配，初始焦距 1069.21 px，参考标定 1164.59 px。下面用相机中心拟合 Sim(3)，将中心 RMSE 除以参考中心的最大间距。数值只描述这组数据，选择参数时应结合独立参考或留出观测。

| 策略 | 生效参数 | 最终焦距 | 相对中心 RMSE |
| --- | --- | ---: | ---: |
| `Adaptive` | K1 | 1069.21 px | 1.106% |
| `Automatic` 且两个开关均开启 | f、cx、cy、K1–K3、P1–P2 | 1167.14 px | 0.065% |

`effectiveIntrinsicMask` 记录已接受的参数自由度。释放的参数可能恰好没有数值变化。顶层掩码是各组的并集，要核实具体镜头，请按 `(componentId, groupId)` 查看 `calibrationGroups`，或读取相机上的同名掩码。用 `initialCalibration` 和 `finalCalibration` 逐项核对数值。`relativeDrift` 为 `finalFocalPixels / initialFocalPixels - 1`。超出上限会拒绝候选，保留诊断，不会裁切焦距。`confidence`、`observability`、`distortionReleased`、`atLimitMask`、`reasons` 的解释见[照片重建](photo-reconstruction.md)。

### 分组共享内参

`ImageInput::calibrationGroupId` 默认 0。为同一标定的影像赋同一个 ID。不同组可使用不同尺寸、主点、焦距和畸变。组 ID 可不连续。下例假定每张影像已按镜头填入 11 或 27。

```cpp
plasfm::Options grouped;
grouped.poseMode = plasfm::PoseMode::Unposed;
grouped.intrinsicPolicy = plasfm::IntrinsicPolicy::Mask;
using Param = plabundle::IntrinsicParameter;
grouped.intrinsicGroupMasks[11][static_cast<std::size_t>(Param::FocalLength)] = true;
grouped.intrinsicGroupMasks[27][static_cast<std::size_t>(Param::RadialK1)] = true;
const auto groupedResult = plasfm::run(unposed, grouped);
```

组内共用一套参数。每个条目覆盖该组的 `intrinsicMask`，未指定组使用全局掩码，默认为全锁。无效组、非法掩码和其他策略下的组掩码会返回 `InvalidInput`。该能力适用于 `run` 的像对、轨迹和输入位姿路径。照片前端 `runPhotos` 仍按单一镜头构造问题。

固定内参的原轨迹解失败、不完整或被拒绝时，`retryFixedTracks` 默认允许用共视轨迹恢复初始像对，再跑轨迹注册与 BA。只用现有轨迹中的对应关系，按共视数量最多尝试 40 个像对。可关闭该开关以单独观察原解。

`structureHistory` 顺序记录局部筛选、重新组装和最终调整，含各阶段质量、掩码和相对上一阶段增删的轨迹 ID。`assembledTrackIds` 保留重新组装后的成员。最终 BA 的质量门或发布门拒绝时，只有独立达标的局部解才能回退使用。`rejectedStructureStage` 指示拒绝阶段，`selected` 指示实际保留的结构。`bundleRejections` 记录 PlaBundle 的原生轨迹 RMS 统计、活动数、总数、筛选轮次和原因。其加权口径与 `quality.rmsPixels` 有别。求解器拒绝且没有发布调整后结构时，不虚构最终像素 RMS。

## 位姿、控制点与尺度

- `PoseMode::Automatic` 保留原入口选择。`PoseMode::Unposed` 忽略输入位姿，按轨迹或像对初始化。
- `PoseMode::Known` 固定全部输入位姿，三角化并调整结构。`PoseMode::RefineInput` 用给定位姿启动 BA，可设置 `problem.constraints.fixedCameraIds`，并用 `posePriors` 为其他影像提供带权位置或姿态先验。`PosePrior::prior` 使用 PlaBundle 的 `CameraPosePrior`，位置标准差以米计，旋转标准差以度计。
- `fixedPoints` 以轨迹 ID 和三维坐标锁定点。`pointConstraints` 以坐标、`sigmaMeters` 和 `weight` 提供软控制。不能同时对同一点施加硬锁和软约束。世界坐标约束要求显式提供已知或待优化的位姿，不能与 `initializeFromTracks` 并用。
- `scaleBars` 使用两个不同轨迹 ID、实测距离、标准差和权重。给定位姿时作为 PlaBundle 的距离残差参与 BA。无位姿单分量求解时，按 `weight / sigmaMeters²` 加权，为全部点和相机中心拟合同一个正比例因子。该操作只确定尺度。端点被筛除或没有可用尺度时报告失败，无法独立定标的多分量输入不能共享此尺度。

### 自由网、世界坐标对齐和带权平差

没有初始位姿时，先用 `Unposed` 在自由坐标系内求解，保留原始输入。用已重建的轨迹 ID 对应实测控制点，用影像 ID 对应世界坐标中的相机位置。以下示例假定 `measurements` 中已填好以上两类位置中的一种或两种，目标坐标是以米为单位的局部直角坐标。

```cpp
plasfm::Result controlled(const plasfm::Problem& input, const plasfm::Constraints& measurements)
{
    plasfm::Options opt;
    opt.poseMode = plasfm::PoseMode::Unposed;
    opt.intrinsicPolicy = plasfm::IntrinsicPolicy::Fixed;
    const auto free = plasfm::run(input, opt);
    if (!free.succeeded())
        throw std::runtime_error("inspect free.status, components and registrationFailures");

    plasfm::WorldAlignmentOptions gate;
    gate.maximumResidualMeters = 0.10; // Example survey tolerance, chosen by the caller.
    auto fit = plasfm::alignFreeNetwork(input, free, measurements,
                                       placamera::FrameId{"site_m"}, gate);
    if (!fit.succeeded())
        throw std::runtime_error(fit.diagnostics.empty() ? "alignment cancelled"
                                                         : fit.diagnostics.back().message);
    opt.poseMode = plasfm::PoseMode::RefineInput;
    return plasfm::run(*fit.aligned, opt);
}
```

- 传给 `alignFreeNetwork` 的必须是同一输入和完整、通过验收的单分量。照片入口使用 `PhotoResult::input` 和 `PhotoResult::reconstruction`。输入轨迹、外部像对和照片均保留最终入选的观测归属。已拒绝的点不会通过这一步重新加入。变换后的点写入 `Problem::pointSeeds`，只作为初值。使用旧开关时，第二次调用要把 `initializeFromTracks` 改回 `false`。
- 软控制点可写成 `measurements.pointConstraints.push_back({trackId, xyz, sigmaMeters, weight})`。实测位置先验把 `prior.components` 设为 `plabundle::PosePriorComponents::Position`，填入 `cameraCenter` 和 `positionSigmaMeters`，再传入 `measurements.posePriors`。若使用位置和旋转联合先验，旋转为相机到世界的旋转。
- 初始 Sim(3) 需要至少三个非共线的点或相机位置。仅有姿态、比例尺或固定影像 ID 无法定位自由网。位置不足返回 `alignment_insufficient_positions`，共线或近共线返回 `alignment_degenerate`。`minimumShapeRatio` 默认 `1e-6`，比较加权互协方差的第二和第一奇异值之比。没有对齐时不会返回可送入世界坐标 BA 的问题。
- 初始拟合用软点的 `weight / sigmaMeters²` 和相机位置的逆方差。矩阵形式的先验先取平移部分的平均方差或平均信息，完整矩阵和旋转项保留到 BA。初始拟合把硬点赋予最大权重，带权 BA 再精确固定硬点。查看 `fit.fit.rms`、`fit.fit.transform` 与 `fit.references` 中的归一化权重及逐项米制残差。`maximumResidualMeters` 默认关闭，任何一个参考位置超限都会返回 `QualityRejected`。根据实测精度设置门限，另留检查点验证外部精度。
- 使用 `RefineInput` 时，至少三处非共线的相机位置、固定点或软控制点可以一起约束相似变换。PlaBundle 检查初始位置和控制位置的空间分布。条件充分时不会额外锁住第一台相机。没有参与多视图成像的位置不能充当控制，同一轨迹的重复测量也只计一个位置。
- `FrameId` 标记调用方提供的坐标系，不执行经纬度投影或高程基准转换。世界坐标下要硬锁整台相机时，请先提供已对齐的真实位姿，再用 `RefineInput` 和 `fixedCameraIds`。

## 取消和进度

`Callbacks::onProgress` 保留阶段进度。`onWork` 返回本轮的 `stage`、`unit`、`completed` 和 `total`，计数单位包括候选像对、后方交会、BA 迭代、注册影像和照片匹配对。搜索可提前退出，BA 可提前收敛，`total` 是该轮预算。回调应尽快返回。

```cpp
std::atomic_bool stop{false};
plasfm::Callbacks callbacks;
callbacks.shouldCancel = [&] { return stop.load(); };
callbacks.onProgress = [&](plasfm::Stage stage, double) {
    if (stage == plasfm::Stage::Initialization)
        stop.store(true);
};
auto cancelled = plasfm::run(problem, options, callbacks);
```

取消为协作式，`run` 会记住一次性的取消信号。检查点覆盖成轨、候选像对、姿态采样、后方交会和 BA 迭代。已经进入的单次数值运算可以先返回，取消后不会再启动下一轮求解。直接成轨也可传第三个 `Callbacks` 参数。

## 复现测试

在 plalibs 根目录使用同一份源码构建 PlaSFM、PlaBundle 与 PlaMatrix。分组优化需要本次 PlaBundle 的 `Problem::calibrationGroupMasks`。独立仓库旧 `cpu-stack.lock` 指向的版本不含此字段。安装包使用方请同步重编两个库和调用方。CPU 构建关闭 CUDA、OpenCL 和 Vulkan，设置 `PLASFM_PLA_ROOT` 指向该根目录。启用 `PLASFM_BUILD_TESTS` 后运行 `ctest --test-dir <build> -R plasfm_external_matches_test --output-on-failure`。该测试完全在内存中生成短、长基线和 40、80、120 点三视图，也检查质量拒绝、固定内参、单参数优化、断图、取消和约束。

直接运行 `plasfm_external_matches_test <geometry.txt>` 可单独测量三次 `run`，按 17 位有效数字输出三视图的相机、点和观测归属。计时不含特征、匹配和文件写出。另可运行以下不依赖真实影像的测试。

- `plasfm_weak_graph_test` 覆盖可合并的双侧深度、仅有跨区双视图匹配、无连接、共线或矛盾桥接、分量级联、合并后补注册、双向后方交会和留出验证。
- `plasfm_calibration_groups_test` 检查双传感器分组、组内共享、组间参数锁及畸变触及边界。
- `plasfm_world_alignment_test` 检查自由网、相机控制、地面控制、带权平差与欠约束拒绝。

照片连接图和诊断表另见[照片入口](photo-reconstruction.md)。
