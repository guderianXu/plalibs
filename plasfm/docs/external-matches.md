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

缺少有效点、投影失败、非正深度和点的有效观测不足都会触发质量拒绝。误差分位数在线性排序位置上插值。中位视差低于 1° 会产生 `weak_parallax` 警告。较小的像素误差无法证明深度精度，要求可靠深度时请同时设置视差门限。

- `quality.cameras` 按影像 ID 给出注册状态、输入观测数、有效观测数、内点数、RMS、中位误差、P95 和视差中位数。相机视差按每点涉及该相机的最佳夹角计算。没有观测时查看计数，零误差不代表良好拟合。
- `quality.rejectionReasons` 给出拒绝原因，如 `point_mean_exceeded`、`insufficient_parallax` 和带影像 ID 的内点不足。
- `attempts` 保留每次求解的方法、状态、初始像对、诊断、误差和掩码。重试独立验收。优先选择完整达标解，再比较部分达标解、注册数、点数和误差。多分量输入的分量尝试带有 `componentId`，`selected` 在对应分量内解释。
- `initialImageIds` 是两张影像的 ID，适用于两种无位姿入口。`initialPairId` 只在具有外部像对编号的入口提供。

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

每条轨迹至少有两个不同影像的观测，每张影像最多一次。若调用方还保存未匹配的单点，请在传入轨迹前移除。成轨的稳定 ID 是本轨迹最小观测 ID。无位姿轨迹入口要求共享标定的全局快门透视相机，至少一对影像有 10 条共视轨迹。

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

PlaBundle 支持空掩码、固定可信焦距时单独优化 K1，以及包含 `FocalLength` 的组合。其他非空组合会以 `invalid_intrinsic_mask` 拒绝，不会自动放开焦距。启用共享参数时，所有影像需要兼容的透视标定。照片入口的 `Fixed` 锁定传入的焦距或照片前端先估计出的初值。

固定内参的原轨迹解失败、不完整或被拒绝时，`retryFixedTracks` 默认允许用共视轨迹恢复初始像对，再跑轨迹注册与 BA。只用现有轨迹中的对应关系，按共视数量最多尝试 40 个像对。可关闭该开关以单独观察原解。

`structureHistory` 顺序记录局部筛选、重新组装和最终调整，含各阶段质量、掩码和相对上一阶段增删的轨迹 ID。`assembledTrackIds` 保留重新组装后的成员。最终 BA 的质量门或发布门拒绝时，只有独立达标的局部解才能回退使用。`rejectedStructureStage` 指示拒绝阶段，`selected` 指示实际保留的结构。`bundleRejections` 记录 PlaBundle 的原生轨迹 RMS 统计、活动数、总数、筛选轮次和原因。其加权口径与 `quality.rmsPixels` 有别。求解器拒绝且没有发布调整后结构时，不虚构最终像素 RMS。

## 位姿、控制点与尺度

- `PoseMode::Automatic` 保留原入口选择。`PoseMode::Unposed` 忽略输入位姿，按轨迹或像对初始化。
- `PoseMode::Known` 固定全部输入位姿，三角化并调整结构。`PoseMode::RefineInput` 用给定位姿启动 BA，可设置 `problem.constraints.fixedCameraIds`，并用 `posePriors` 为其他影像提供带权位置或姿态先验。`PosePrior::prior` 使用 PlaBundle 的 `CameraPosePrior`，位置标准差以米计，旋转标准差以度计。
- `fixedPoints` 以轨迹 ID 和三维坐标锁定点。`pointConstraints` 以坐标、`sigmaMeters` 和 `weight` 提供软控制。不能同时对同一点施加硬锁和软约束。世界坐标约束要求显式提供已知或待优化的位姿，不能与 `initializeFromTracks` 并用。
- `scaleBars` 使用两个不同轨迹 ID、实测距离、标准差和权重。给定位姿时作为 PlaBundle 的距离残差参与 BA。无位姿单分量求解时，按 `weight / sigmaMeters²` 加权，为全部点和相机中心拟合同一个正比例因子。该操作只确定尺度。端点被筛除或没有可用尺度时报告失败，无法独立定标的多分量输入不能共享此尺度。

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

在 plalibs 根目录使用同一份源码构建 PlaSFM 与 PlaMatrix。CPU 构建关闭 CUDA、OpenCL 和 Vulkan，设置 `PLASFM_PLA_ROOT` 指向该根目录。启用 `PLASFM_BUILD_TESTS` 后运行 `ctest --test-dir <build> -R plasfm_external_matches_test --output-on-failure`。该测试完全在内存中生成短、长基线和 40、80、120 点三视图，也检查质量拒绝、固定内参、单参数优化、断图、取消和约束。

直接运行 `plasfm_external_matches_test <geometry.txt>` 可单独测量三次 `run`，按 17 位有效数字输出三视图的相机、点和观测归属。计时不含特征、匹配和文件写出。照片连接图另见[照片入口](photo-reconstruction.md)。
