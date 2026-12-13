# PlaMatch 高层影像匹配接口设计

日期：2026-10-29。状态：设计草案，尚未实现。

更新：2026-10-30，纳入输入预处理、双图有效域和坐标回映射方案。

参数方案已根据后续学习型算法需求修订，详见 [算法参数与深度学习扩展设计](MATCH_PARAMETER_DESIGN.md)：公共配置只管理运行要求，算法参数使用强类型结构体和 variant，结果允许部分属性缺失。

返回值采用对应坐标、可选质量字段和算法专属扩展三层设计，概率事件、分数定义与诊断输出规则见 [匹配结果设计](MATCH_RESULT_DESIGN.md)。

输入校验、掩膜支持域、可选缩小/对比度增强和模型输入变换见 [预处理设计](MATCH_PREPROCESSING_DESIGN.md)。默认不主动缩放或增强，必要转换仍由输入与算法契约决定。

本文约定以 `plamatch::match(影像1, 影像2, 算法)` 完成两图特征提取与匹配。现有提取器、匹配器和索引接口继续保留，供多像对复用特征、精细调参等场景使用。

下文的 `match.h`、`Algorithm`、`ImageMatchOptions` 和 `ImageMatchResult` 均为拟新增接口。代码块用于说明拟议 API，当前版本不能直接编译这些示例；当前可用接口见 [项目结构与接口](PROJECT_ARCHITECTURE.md)。

## 1. 先完成一次两图匹配

拟议调用方式：

```cpp
#include <filesystem>

#include <plamatch/match.h>

// 文件路径输入，内部读取灰度影像、提取特征、构建必要索引并匹配。
const auto result = plamatch::match(
    std::filesystem::path{u8"影像1.tif"},
    std::filesystem::path{u8"影像2.tif"},
    plamatch::Algorithm::Hct);

for (const auto& pair : result.matches)
{
    // pair.first.x / y 和 pair.second.x / y 为对应影像的像素坐标。
    // pair.quality.distance 如存在，包含描述子距离值与度量。
}
```

已经有灰度影像时，直接使用内存重载：

```cpp
// image_a、image_b 为调用者持有的 plamatch::GrayImage。
const auto result = plamatch::match(
    image_a, image_b, plamatch::Algorithm::RootSift);
```

算法由第三个参数显式指定，不设置默认算法。首版支持 HCT、SIFT 和 RootSIFT。

## 2. 调整常用参数

第四个参数是可选配置对象；不设置时沿用所选算法的默认行为：

```cpp
plamatch::SiftMatchParameters sift;
sift.maxKeypoints = 8000;
sift.contrastThreshold = 0.03;
sift.ratio = 0.75F;

plamatch::ImageMatchOptions options;
options.parameters = sift;
options.runtime.device = plamatch::DevicePreference::Gpu;

const auto result = plamatch::match(
    image_a, image_b, plamatch::Algorithm::Sift, options);
```

首版配置由运行要求、算法参数、输入预处理和输出控制组成；下面是组合结构片段，完整类型和默认值见 [参数设计](MATCH_PARAMETER_DESIGN.md)、[预处理设计](MATCH_PREPROCESSING_DESIGN.md) 及 [结果设计](MATCH_RESULT_DESIGN.md)：

```cpp
namespace plamatch
{
    struct ImageMatchOptions
    {
        MatchRuntimeOptions runtime;
        AlgorithmParameters parameters;
        MatchPreprocessOptions preprocess;
        MatchOutputOptions output;
    };
}
```

| 配置位置 | 未指定时的行为 | 显式指定的含义 |
|---|---|---|
| `parameters` | variant 的 monostate，使用所选算法默认配置 | 只允许一套与算法匹配的强类型参数 |
| 算法参数中的 `maxKeypoints` | HCT 40000，SIFT/RootSIFT 4000 | 同一上限分别用于两幅图；0 表示不限数量，正数上限为当前提取器允许的 10000000 |
| 算法参数中的 `ratio` | 0.8 | 传给现有传统匹配器，必须有限且严格位于 `(0,1)` |
| `runtime.device` | 普通 CPU | 统一配置各算法数值阶段的设备要求 |
| `runtime.cancellation` | 无取消请求 | 统一传给可取消的计算阶段 |
| `preprocess` | 不主动缩放或增强；传入掩膜时采用 SupportValid | 按明确规则准备输入、传播有效域并记录坐标变换 |
| `output.includeAlgorithmDetails` | false | 显式请求适配器支持的额外诊断；未实现时明确报能力不足 |

HCT 使用 `HctMatchParameters`，SIFT/RootSIFT 使用 `SiftMatchParameters`。参数结构分别保存自身默认值，不再使用顶层 maxKeypoints 或 ratio。特征上限作用于最终方向展开后的输出行，不保证每幅图恰好返回指定数量。

默认 HCT 的 `downscale=1`、局部一致性过滤开启；默认 SIFT/RootSIFT 的 mutual 开启，尺度空间参数沿用 `SiftOptions`。相应强类型参数允许覆盖这些算法专属值。RootSIFT 由 `Algorithm::RootSift` 决定，不再增加第二个可能冲突的 `rootSift` 开关。

参数类型与第三个算法参数不匹配时，在 IO 和计算前明确拒绝。学习型算法将来加入自身参数类型，内部可继续按提取器、匹配器和模型分组；不在公共配置中预先堆放所有算法的字段。

## 3. 公开入口与输入范围

拟新增 `include/plamatch/match.h`，声明两个便捷重载；另在预处理设计中定义携带每侧掩膜的 ImageMatchInput 包装重载：

```cpp
namespace plamatch
{
    enum class Algorithm
    {
        Hct,
        Sift,
        RootSift
    };

    ImageMatchResult match(
        const GrayImage& first,
        const GrayImage& second,
        Algorithm algorithm,
        const ImageMatchOptions& options = {});

    ImageMatchResult match(
        const std::filesystem::path& first,
        const std::filesystem::path& second,
        Algorithm algorithm,
        const ImageMatchOptions& options = {});
}
```

以上是接口声明片段，实际头文件须先定义结果类型和配置类型，并显式包含所需标准头及现有公开头。

- `GrayImage` 输入保持现有契约：行优先 float，有限且位于 `[0,1]`，尺寸和数组长度一致。HCT 输入至少为 32×32，SIFT/RootSIFT 至少为 16×16。
- 文件输入调用 `loadGrayImage()`，与现有格式、解码限额、16-bit 精度和文件栅格方向保持一致。两幅图不要求同尺寸。
- 首版不增加 RGB、编码字节或文件与内存混用的重载；调用者可使用 `toGray()`、`decodeGrayImage()` 或 `loadGrayImage()` 后调用内存入口。
- 首版文件入口使用现有默认 `DecodeOptions`；需要自定义解码限额时先显式加载，再调用内存入口。
- 每侧有效掩膜通过 ImageMatchInput 包装传入，不放入算法参数；高层 SupportValid 的支持域传播需要实际实现，不能直接将旧中心过滤当作严格掩膜。低层提取器原接口保留。

## 4. 直接读取匹配坐标

高层返回值使用独立类型，避免与当前基于特征行索引的 `MatchResult` 混淆。公共结构片段如下；MatchQualitySchema 和 AlgorithmMatchDetails 的完整定义及含义见 [匹配结果设计](MATCH_RESULT_DESIGN.md)，实际声明时须先定义这些类型：

```cpp
namespace plamatch
{
    struct ImageMatchPoint
    {
        double x = 0.0;
        double y = 0.0;
        std::optional<double> scale;
        std::optional<double> orientation;
        std::optional<double> response;
    };

    enum class DistanceMetric
    {
        Hamming,
        L2
    };

    struct DescriptorDistance
    {
        double value = 0.0;
        DistanceMetric metric = DistanceMetric::L2;
    };

    struct MatchQuality
    {
        std::optional<DescriptorDistance> distance;
        std::optional<double> confidence;
        std::optional<double> probability;
    };

    struct ImageMatchPair
    {
        ImageMatchPoint first;
        ImageMatchPoint second;
        MatchQuality quality;
        AlgorithmMatchDetails details;
    };

    enum class MatchStageStatus
    {
        Completed,
        Skipped
    };

    struct MatchStageReport
    {
        std::string name;
        MatchStageStatus status = MatchStageStatus::Completed;
        std::optional<std::string> execution;
        std::optional<std::string> reason;
    };

    struct ImageMatchResult
    {
        Algorithm algorithm = Algorithm::Hct;
        std::vector<ImageMatchPair> matches;
        std::optional<std::size_t> firstFeatureCount;
        std::optional<std::size_t> secondFeatureCount;
        MatchQualitySchema qualitySchema;
        std::vector<MatchStageReport> stages;
    };
}
```

上述结构需要 `<optional>`、`<vector>`、`<string>` 等标准头。返回值拥有自己的数据，不引用函数内部临时特征、索引或输入影像，函数返回后可独立保存和传递。

结果另外保留两侧轻量 preparation 报告，记录输入/处理尺寸、变换和实际预处理步骤；其具体 C++ 类型随预处理实现确定，完整字段约定见预处理设计。不在返回值中默认保留处理影像和整幅掩膜。

`ImageMatchPoint` 仅复制坐标、尺度、方向和响应，不复制 `Keypoint::sourceId`、`detectorId` 等依赖完整特征集上下文的身份字段，也不输出描述子。需要这些身份或特征复用时，使用现有接口。

结果约定：

- `first` 和 `second` 始终对应第一、第二个输入；默认无掩膜且未开启预处理时，逐项转换现有匹配器结果，不额外排序、去重或过滤。开启预处理或模型 padding 后，按有效域规则过滤并记录数量，其余行保持相对顺序。
- 坐标以各自输入影像左上像素中心 `(0,0)` 为原点，x 向右、y 向下；尺度为输入影像像素单位，方向为弧度。
- 文件重载保持文件栅格坐标，不自动应用 EXIF/TIFF 旋转、地理参考或相机去畸变。
- 传统算法提供 `quality.distance`，对象同时保存数值与度量，分别为 HCT 汉明距离或 SIFT/RootSIFT 欧氏 L2 距离；不同算法的数值不能直接比较。confidence 和 probability 保持为空，不把距离转换成未经定义的置信度或概率。
- 首版传统算法填充尺度、方向、响应和特征计数；后续算法不提供的属性保持 optional 空值。特征计数包含方向展开行；`matches.size()` 为最终返回的匹配对数量。
- 阶段报告使用具名列表，传统链路记录输入准备、firstExtraction、secondExtraction、matching；后续联合网络可记录 jointInference。Completed 必须填实际执行位置；Skipped 填原因且不伪造 execution，不承诺不同阶段一定选择相同 GPU。
- `quality.confidence` 和 `quality.probability` 分开保存。结果级 qualitySchema 声明分数范围、排序方向或概率事件及校准状态；不能因为分数在 `[0,1]` 就将其称为匹配正确概率。
- `details` 通过强类型 variant 保留算法专属信息；首版只有 monostate。原生公共质量默认返回，额外诊断按 output 配置显式请求；大型网络张量不进入默认结果。
- 返回结果未经过 F/H/E 几何验证。HCT 局部一致性不等于几何内点；当前该过滤在匹配对不超过 7 对时可能使结果为空。

## 5. 执行、取消和失败行为

高层按以下顺序同步编排；输入准备中的新增能力需按预处理设计实现：

1. 检查算法枚举、参数类型与数值范围、运行/预处理/输出配置和取消请求。
2. 文件入口读取灰度影像；包装输入读取调用方提供的灰度与掩膜，统一检查数据契约。
3. 执行显式开启的对比度与尺寸处理、有效域传播及模型输入适配，记录变换。全无效输入返回可解释的空结果，不运行算法数值阶段。
4. 转换算法提取配置并映射设备与取消 token；RootSIFT 同时对两侧开启变换。分别提取特征；HCT 构造 HctIndex。
5. 从算法参数构造匹配配置，传入 ratio、专属开关和相同设备要求与取消 token，调用现有匹配器。
6. 解析匹配索引、按有效域过滤并还原输入坐标及可变换属性，复制质量、计数和执行报告。

上述执行顺序针对首版传统算法。学习型适配器可组织提取/匹配或联合推理，按实际输出填写公共质量、分数定义和原生扩展，不强制伪造独立提取阶段。

| 情况 | 拟议行为 |
|---|---|
| 非法算法枚举、参数或影像数据 | 抛出 `std::invalid_argument`，说明参数与原因 |
| 文件不存在、解码失败或超限 | 抛出 `std::runtime_error`，保留失败路径与原因 |
| 当前传统算法未编译 PlaMatrix 却请求 Auto/Gpu | 明确失败，提示构建选项，不回退普通 CPU |
| `DevicePreference::Gpu` 无可用 GPU | 明确失败，不回退 CPU |
| `DevicePreference::Auto` | 当前传统算法映射到 PlaMatrixAuto，允许 PlaMatrix CPU，并报告实际设备 |
| 没有特征或没有有效匹配 | 正常返回空 `matches`，保留成功完成阶段的计数和设备信息 |
| 取消请求 | 抛出沿用现有语义的取消异常，不返回部分结果 |

首版取消粒度沿用现有能力。文件读取和解码、HCT CPU 建树尚不支持中途取消；高层在这些步骤前后检查 token，不宣称随时可中断。结果转换循环也应定期检查取消。

首版不新增异步任务、线程池、进度回调或稳定数字错误码。GUI 从现有 worker/runner 调用；调用期间输入必须存活，调用者不能同时修改输入。异常情况下不返回不完整结果。

## 6. 现有接口与预处理边界

保留 `extractHct()`、`extractSift()`、`HctIndex`、`matchHct()`、`matchSift()` 及其配置与结果类型，维持现有源代码调用方式。高层配置转换在内部完成，不机械复用带有重复 execution 配置的整套低层 options。高层 DevicePreference 与低层 Execution 的映射见参数设计文档；不修改现有低层枚举。

每次高层 `match()` 都独立提取两幅图，不建立隐式全局缓存。多个像对共享影像时，调用方应显式提取一次并复用特征/索引。首版 GPU 高层入口也沿用现有公开主机特征边界，不能把包装入口描述成新增的全链设备驻留或性能优化。

高层输入准备纳入明确校验和掩膜契约，按需支持最大边长缩小与百分位拉伸；默认不开启主动缩放或增强，保证无掩膜默认结果可与现有调用链对照。CLAHE、额外降噪、锐化、显式 ROI 等按实图需求后续设计，不暗中改变输入。

预处理的算子复用、坐标与尺度回映射、模型变换冲突和参数记录见独立预处理设计。相机、辐射定标、光度校正和正射流程仍由上层负责；本草案不自动引入 PlaCV 或其他依赖。

## 7. 实施范围与验收

后续实现建议新增 `include/plamatch/match.h`、`src/match.cpp`，并将实现加入现有 `PlaMatch::plamatch` target。无需新增库 target、插件注册表或外部依赖；GPU 仍仅调用 PlaMatrix 公开能力。以上文件目前尚未创建。

实现时同步更新 README 的入门示例、架构文档中的实际目录和公开接口、安装消费示例；CLI 迁移单独决定，不在本设计阶段改变 CLI 参数或 CSV 格式。

验收应覆盖以下行为，不以简单增加匹配数量作为通过标准：

1. 对 HCT、SIFT、RootSIFT，在无掩膜且可选预处理关闭时，使用相同输入和配置对照高层与手工低层调用链的数量、顺序、坐标、距离、特征计数和设备信息。同一路径要求保持结果，不要求 CPU/GPU 位级一致。
2. 检查缺省特征上限分别保持 HCT 40000、SIFT/RootSIFT 4000；显式值、0、不合法上限和 ratio 的映射正确。
3. 检查文件与等价内存输入、不同尺寸影像、中文路径、16-bit 灰度输入、无特征/无匹配及异常路径。
4. 检查请求取消、无 PlaMatrix 构建、GPU 不可用和实际设备报告；GPU 请求失败时不静默回退。
5. 通过独立安装消费者只包含公开头、链接导出 target 完成调用，确认结果不依赖局部输入或临时特征的生命周期。
6. 在当前原生平台构建受影响 target 并运行相关测试；只有实际执行的 GPU/平台验证才能计为通过。
7. 按结果设计检查质量字段缺失、值为 0、概率语义、算法扩展及行对应关系；当前传统算法不合成概率，诊断开关不改变公共匹配结果。
8. 按预处理设计检查严格支持域、抗混叠、实际 resize 像素中心、全无效输入、常量区域、模型冲突和 preparation 报告。

## 8. 设计依据与后续决策

| 当前依据 | 得出的设计判断 | 落实方式 |
|---|---|---|
| [HCT 公开接口](../include/plamatch/hct.h) 将提取、索引和匹配分开 | 普通两图调用需要多步编排 | 用高层函数封装现有流程，保留索引复用能力 |
| [SIFT 公开接口](../include/plamatch/sift.h) 用 rootSift 区分描述子 | 高层可显式选择算法变体 | 使用 `Algorithm::RootSift`，内部统一设置两侧提取器 |
| [公共匹配类型](../include/plamatch/features.h) 通过行索引引用特征 | 直接复制索引无法让高层结果独立使用 | 返回拥有坐标数据的点对，不保留失去上下文的行身份 |
| [CLI 示例](../examples/match_images.cpp) 已编排读取、提取、匹配并解析坐标 | 高层入口可以复用已存在的职责边界 | 不重复实现检测器或匹配算法 |
| [执行与输入边界](PROJECT_ARCHITECTURE.md) 区分请求模式、实际设备和主机 IO | 单一设备请求不等于所有阶段都在 GPU | 统一传参，分别报告实际执行位置 |

本草案建议先实现便捷入口与掩膜包装、公共运行要求、HCT/SIFT 强类型参数、分阶段输入准备，以及包含坐标、可选质量、定义与扩展槽的结果。预处理按独立文档分步验收；学习算法/推理后端、细粒度诊断和 CLI 迁移留待对应实现任务，不影响最简三参数调用。

本次仅新增设计文档并添加文档导航；未新增上述 C++ API，未修改算法或运行时行为。
