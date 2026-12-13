# PlaMatch 匹配结果与算法扩展信息设计

日期：2026-10-29。状态：设计草案，尚未实现。

更新：2026-10-30，增加输入准备报告、未执行阶段和预处理溯源。

本文补充 [高层匹配入口](HIGH_LEVEL_MATCH_API_DESIGN.md) 和 [算法参数设计](MATCH_PARAMETER_DESIGN.md)，约定 `match()` 返回值如何保留坐标、描述子距离、模型分数、概率和算法专属信息。现有低层 `MatchResult` 保持不变。

设计目标是简单调用与完整表达并存：普通调用者直接遍历坐标；需要质量筛选、评估或模型诊断的调用者读取相应可选字段。下面所有类型均为拟议 API，不表示当前版本已经输出这些信息。

## 1. 将匹配结果分成三层

| 层次 | 内容 | 提供规则 |
|---|---|---|
| 基本对应关系 | 两幅输入影像中的 x/y 坐标 | 每个返回匹配必须提供 |
| 有明确含义的质量信息 | 距离、置信分数、概率；可用的尺度、方向、响应 | 算法确实提供时填写，否则为空 |
| 算法专属信息 | 候选歧义、双向分数、定位不确定性、网络特有标签等 | 使用强类型扩展；额外诊断可以显式请求 |

结果还包含一次调用的算法/模型来源、阶段执行信息、质量字段定义与可选统计。共享的字段定义只记录一次，避免给每个匹配点重复存储模型名或说明字符串。

不把所有算法的返回值压缩成 `(x1,y1,x2,y2,score)`，也不要求算法为了适配统一接口而伪造尺度、方向或置信度。

## 2. 先读取坐标，需要时再读取质量

下面是拟议调用片段，`image_a`、`image_b` 为已有的 GrayImage：

```cpp
const auto result = plamatch::match(
    image_a, image_b, plamatch::Algorithm::Sift);

for (const auto& pair : result.matches)
{
    const auto x1 = pair.first.x;
    const auto y1 = pair.first.y;
    const auto x2 = pair.second.x;
    const auto y2 = pair.second.y;

    if (pair.quality.distance)
    {
        const auto distance = pair.quality.distance->value;
        const auto metric = pair.quality.distance->metric;
        // 同时使用距离值与度量类型，不把不同算法的距离直接比较。
    }
}
```

对于后续真正输出分数或概率的算法，可按字段能力读取：

```cpp
// result 为某次匹配返回的 ImageMatchResult。
for (const auto& pair : result.matches)
{
    if (pair.quality.confidence)
    {
        const double score = *pair.quality.confidence;
        // 含义、范围与排序方向由 result.qualitySchema.confidence 定义。
    }
    if (pair.quality.probability)
    {
        const double probability = *pair.quality.probability;
        // 对应事件与解释由 result.qualitySchema.probability 定义。
    }
}
```

optional 有值与数值为 0 是两种不同状态。不得用 `value_or(0)` 后的值判断某个算法是否支持该字段。

## 3. 公共点对与质量类型

建议公共结构如下，声明需要 `<optional>`，后续结果集合还需要 `<cstddef>`、`<string>` 和 `<vector>`：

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
}
```

`AlgorithmMatchDetails` 是第 6 节定义的扩展类型，须在实际头文件中先声明完整。距离值与度量放进同一对象，避免“有距离却没有度量”这种不完整状态。

本草案暂不把描述子本体放入匹配点。需要单图特征、特征身份或描述子复用时，继续使用低层接口；不能将已释放临时特征集的行索引留给调用者。

## 4. 区分距离、置信分数与概率

| 信息 | 表达的含义 | 公共约束 |
|---|---|---|
| `distance` | 描述子之间的距离 | 有限、非负，附带度量类型；Hamming 还应是有效位范围内的整数值 |
| `confidence` | 模型/算法定义的匹配质量分数 | 有限；范围、越大越好或越小越好必须单独声明 |
| `probability` | 针对明确事件的概率估计或模型概率输出 | 有限且位于 `[0,1]`；必须说明事件、解释和校准状态 |

只有落在 `[0,1]` 并不足以让 confidence 成为概率。不能随意用 `1-distance`、ratio 的倒数或未经定义的归一化生成“匹配正确率”。描述子比值、检测器响应、网络原始 logit、匹配分数和几何内点概率分别保留自身语义。

概率至少需要区分“模型内部的对应分配事件”和“这对坐标符合某个真值/几何准则的正确匹配事件”。前者不能自动解释成后者。若模型只公开一个 confidence score，则只填写 confidence；即使分数范围是 `[0,1]`，probability 也保持为空。

若模型明确输出某种概率，可保留其原生含义，并将校准状态记录为未验证；若称为经过校准的正确匹配概率，则必须记录校准方法、版本、验证域和正确匹配的判据。校准状态不表示对任意行星影像都有效。

distance、confidence、probability 可以同时存在，不能互相覆盖。一次结果内各列语义保持一致；如果某算法有多个不同分数或双向概率，选定并声明公共字段的投影规则，其余值放入算法专属扩展，不平均后丢弃原义。

## 5. 质量定义与来源放在结果级

建议结果级质量定义如下：

```cpp
namespace plamatch
{
    enum class ScoreOrder
    {
        HigherIsBetter,
        LowerIsBetter
    };

    struct ConfidenceDefinition
    {
        std::string name;
        std::string meaning;
        ScoreOrder order = ScoreOrder::HigherIsBetter;
        std::optional<double> minimum;
        std::optional<double> maximum;
    };

    enum class CalibrationStatus
    {
        Unverified,
        Uncalibrated,
        Calibrated
    };

    struct CalibrationInfo
    {
        std::string method;
        std::string version;
        std::string validationDomain;
        std::string validationReference;
    };

    struct ProbabilityDefinition
    {
        std::string event;
        std::string interpretation;
        CalibrationStatus calibration = CalibrationStatus::Unverified;
        std::optional<CalibrationInfo> calibrationInfo;
    };

    struct MatchQualitySchema
    {
        std::optional<ConfidenceDefinition> confidence;
        std::optional<ProbabilityDefinition> probability;
    };
}
```

原生 confidence 的字段名、含义和排序方向来自适配器的明确契约，不由调用方猜测。minimum/maximum 仅在有定义的边界时提供；不假定所有 confidence 都在 `[0,1]`。

不支持某列时，字段定义和所有点对对应值均为空。只要任意点对提供 confidence/probability，就必须有对应的非空定义。支持的列允许部分点对为空，需由定义解释缺失原因；即使结果为空集，已知的字段定义也可保留，不能靠扫描首行推断算法能力。

`Calibrated` 要求 calibrationInfo 完整；`Unverified` 表示未核查校准性质，`Uncalibrated` 表示已知未作所声明的事件校准。模型名、权重版本或内容指纹、算法实现版本和完整生效配置由结果来源记录，不在每行重复。

`ImageMatchResult` 保持 `matches`、`algorithm`、可选特征计数和具名 stages，并用 `MatchQualitySchema qualitySchema` 替换前一草案中的 `confidenceMeaning` 单字符串。来源记录的具体 C++ 类型在模型/配置持久化方案实现时确定，首版至少可追溯算法和生效配置；学习算法接入必须增加实际模型身份。

## 6. 算法专属信息使用强类型扩展

共用质量字段只承载语义已经明确的少量信息，其余数据通过每个点对的 `details` 保存。首版尚未暴露额外诊断时，可定义：

```cpp
// 需要 <variant>。只有实际实现并能提供数据的算法才增加分支。
using AlgorithmMatchDetails = std::variant<std::monostate>;
```

后续增加具体算法的结果结构与 variant 分支；例如对应算法真正实现时，结构可承载：

| 扩展类别 | 可以保留的信息 | 必须说明的约定 |
|---|---|---|
| 候选歧义诊断 | 两个候选距离、实测比值、方向性 | 候选顺序、平方/非平方距离、0/0 情况及对应方向 |
| 学习型匹配诊断 | 双向分数、网络特有标签、多阶段分数 | 每项原生名称、范围、事件和阶段 |
| 点定位不确定性 | 单端 2×2 或联合 4×4 协方差 | 坐标顺序、单位和概率假设；联合项是否包含端间相关性 |
| 算法特定约束 | 局部支持、实际验证状态 | 已检查、未检查、通过、未通过的区分 |

这些是扩展内容类别，当前不定义尚未使用的空壳类型。每个扩展随其算法实现、文档和测试一起加入，公共类型不依赖 Torch、TensorRT、PlaMatrix 内部 Tensor 等实现类型。

不使用 `std::any`、裸 `void*` 或 `map<string,double>` 作为主要扩展机制：它们会丢失类型、单位和可发现性。需要 JSON 等外部表示时，使用带具名算法类型和 schema 版本的显式序列化，而不是按 variant 的索引号保存。

一次结果中扩展类型必须与算法一致，或为空；`monostate` 表示没有返回扩展，不能据此宣称算法没有其他内部信息。新增 variant 分支可能改变布局，首版要求消费者重新编译，不承诺外部插件 ABI。

## 7. 输出开关与大数据边界

坐标、算法原生提供的公共质量字段、质量定义和基本阶段报告默认返回，无需用户为读取一个原生分数再开启诊断。

额外计算或内存成本明显的算法诊断由第四个配置对象中的独立 output 分组控制，避免与算法参数、运行设备混在一起：

```cpp
namespace plamatch
{
    struct MatchOutputOptions
    {
        bool includeAlgorithmDetails = false;
    };

    struct ImageMatchOptions
    {
        MatchRuntimeOptions runtime;
        AlgorithmParameters parameters;
        MatchPreprocessOptions preprocess;
        MatchOutputOptions output;
    };
}
```

includeAlgorithmDetails 为 true 时，返回适配器已明确支持并记录的 details，不表示导出全部网络内部数据。未实现诊断能力的算法收到该请求应明确报能力不足，不能静默忽略；已支持但没有匹配时返回正常空集合。关闭时 details 统一为 monostate。

上面的 MatchPreprocessOptions 先由 [预处理设计](MATCH_PREPROCESSING_DESIGN.md) 定义，与输出诊断开关独立。

首版 HCT/SIFT 无额外诊断输出，默认关闭，不为此修改现有算法计算路径。是否增加具体诊断随实际需求决定。输出开关不得改变匹配筛选、排序或公共分数值，也不影响默认三参数调用。

默认不返回所有未匹配候选、全描述子、N×M 分配矩阵、注意力图或完整设备张量。确需这类数据时另行设计显式诊断接口、大小限额和资源所有权，避免每个匹配结果都承担模型内部状态的内存开销。

## 8. 坐标、身份和几何验证

两端坐标仍以各自输入影像左上像素中心为 `(0,0)`，x 向右、y 向下；尺度如存在，以输入影像像素为单位；方向如存在，以弧度表示。模型内部 resize/crop/padding 的变换由适配器还原。

结果增加与两侧输入对应的轻量 preparation 报告，记录实际尺寸、像素中心变换、有效域、归一化/增强参数与执行步骤，不默认保留处理影像。全无效输入等导致算法阶段未运行时，阶段状态为 Skipped、execution 为空并记录原因；已完成阶段报告真实设备。不得把请求 GPU 写成未执行阶段的实际设备。完整字段约定见预处理设计。

通用预处理和模型适配共享变换链，匹配过滤必须同步保持 quality/details 行对应。增强会改变模型输入分布，来源记录须包含生效预处理与模型契约，概率校准标签的适用条件应一并核对。

不确定性如随坐标输出，也必须转换到同一输入坐标域；协方差应使用相应坐标变换的 Jacobian 传播，不能只还原坐标而保留网络分辨率下的方差。单端质量指标与成对匹配概率分开，不把关键点检测分数直接复制成匹配概率。

返回值拥有所有公开数据，不引用局部提取结果或临时网络张量。每行的质量、details 和两端坐标始终共同移动；若未来改用结果级列数组，必须提供行一致性和筛选后重排保证。

不将结果局部行号当作跨像对、跨重提取的稳定特征身份。跨像对轨迹和完整单图特征身份继续由低层接口及上层管理。

当前高层不执行 F/H/E 几何验证，因此不默认返回 `isInlier=true`、几何误差或几何内点概率。将来验证阶段必须同时记录模型、坐标域、误差定义和阈值；未经检查使用空值，不用 false 冒充检查失败，也不用网络分数替代几何判定。

## 9. 适配与验收规则

传统算法首版从现有公开结果复制坐标、尺度、方向、响应和描述子距离，HCT 标注 Hamming，SIFT/RootSIFT 标注 L2。confidence/probability、相应定义及 details 保持为空，不通过额外运行算法合成质量值。

后续学习算法需为每个公开字段建立原生输出到统一结果的显式映射；不能只复制坐标而丢弃模型已提供、适合公开的匹配质量信息。多个分数的公共投影、保留内容和诊断开关必须写入该适配器文档。

验收至少包括：

1. 对 HCT/SIFT/RootSIFT 检查坐标、距离度量及默认顺序与低层结果一致；未提供字段确实为空，0 与空值不混淆。
2. 对未来模型使用固定输出夹具验证 confidence、probability、原生扩展和坐标的逐行对应；检查默认公共质量信息不会被丢弃。
3. 检查分数定义、排序方向、概率事件、校准状态和实际模型身份；0.9 的普通分数不能在转换时自动变成概率。
4. 检查空集合、部分字段缺失、非法 NaN/Inf、概率越界、Hamming 非整数及量纲错配。原生结果违反适配契约时明确失败，不静默截断、补 0 或丢弃该行。
5. 检查 details 开关的能力报错、诊断与算法类型匹配、开启关闭后公共结果一致；不为未经请求的大型内部数据分配输出缓冲。
6. 检查缩放后的坐标和未来不确定性回映射、返回值生命周期、复制/移动和版本化序列化，保证质量与对应点不发生错行。

本次只形成设计与文档导航，未新增 C++ 类型、实际概率输出或深度学习依赖。配置按 [参数设计](MATCH_PARAMETER_DESIGN.md) 与 [预处理设计](MATCH_PREPROCESSING_DESIGN.md) 的 runtime、parameters、preprocess 和 output 分组组织。
