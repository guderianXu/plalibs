# PlaMatch 算法参数与深度学习扩展设计

日期：2026-10-29。状态：设计草案，尚未实现。

更新：2026-10-30，增加独立 preprocess 配置及有效域约定。

本文补充并修订 [高层匹配接口设计](HIGH_LEVEL_MATCH_API_DESIGN.md) 的参数方案：保留 `match(影像1, 影像2, 算法)`，第四个配置对象包含“公共运行配置”和“一套算法专属参数”，另设独立 output 分组控制额外诊断。`ratio`、`maxKeypoints` 移入算法参数，不再作为所有匹配算法都必须支持的公共字段。输出配置与丰富结果的完整约定见 [匹配结果设计](MATCH_RESULT_DESIGN.md)。

以下类型与调用均为拟议 API，当前代码尚未提供。现有低层接口及行为不变；学习型算法、推理后端和模型文件均不在本次实现范围内。

第四个配置对象还包含独立 preprocess 分组，用于显式尺寸控制、对比度处理和掩膜策略。完整类型及默认值见 [预处理设计](MATCH_PREPROCESSING_DESIGN.md)，不将这些操作隐含在算法参数或模型路径中。

## 1. 默认调用保持简单

```cpp
// image_a、image_b 是 GrayImage；默认使用各算法自己的参数。
const auto result = plamatch::match(
    image_a, image_b, plamatch::Algorithm::Hct);
```

需要调参时只构造所选算法的参数：

```cpp
plamatch::SiftMatchParameters sift;
sift.maxKeypoints = 8000;
sift.contrastThreshold = 0.03;
sift.ratio = 0.75F;
sift.mutual = true;

plamatch::ImageMatchOptions options;
options.parameters = sift;
options.runtime.device = plamatch::DevicePreference::Gpu;

const auto result = plamatch::match(
    image_a, image_b, plamatch::Algorithm::Sift, options);
```

调用者无需接触 `std::get`、`std::visit` 或继承关系。普通用户只传三项，调参用户给第四项赋值；库内部处理参数分派。

## 2. 为什么要分开运行配置与算法参数

| 参数种类 | 例子 | 设计位置 |
|---|---|---|
| 公共运行要求 | CPU/Auto/GPU、取消 token | `options.runtime` |
| 输入准备 | 可选尺寸/对比度处理、掩膜策略 | `options.preprocess`；掩膜数据通过每侧输入传递 |
| 输出控制 | 是否返回算法专属诊断 | `options.output`，不控制算法筛选阈值 |
| HCT 专属 | downscale、局部一致性过滤 | `HctMatchParameters` |
| SIFT 专属 | contrastThreshold、edgeThreshold、尺度间隔 | `SiftMatchParameters` |
| 多个传统算法共用但并非普适 | ratio、maxKeypoints | 各适用算法的参数结构，可复用私有校验函数 |
| 学习型特征提取 | 模型、检测阈值、NMS、特征预算 | 对应提取器参数 |
| 学习型匹配 | 模型、匹配分数阈值、自适应策略 | 对应匹配器参数 |
| 推理实现选项 | 推理引擎、精度、模型格式 | 后续独立的推理配置，按后端能力校验 |

同名参数只有语义一致时才考虑共用。特征点数量上限不等于最终匹配数量上限；ratio 不是网络匹配分数阈值；HCT 局部一致性也不是通用 mutual 或几何验证。

## 3. 用强类型结构体保存算法参数

首版建议定义以下传统算法配置。声明需要 `<cstddef>`、`<stop_token>`、`<variant>`；其中 MatchPreprocessOptions 在预处理设计中定义，实际头文件须先提供完整类型。采用项目现有 C++20 和命名风格：

```cpp
namespace plamatch
{
    struct HctMatchParameters
    {
        std::size_t maxKeypoints = 40000;
        int downscale = 1;
        float ratio = 0.8F;
        bool localConsistency = true;
    };

    struct SiftMatchParameters
    {
        std::size_t maxKeypoints = 4000;
        int maxOctaves = 6;
        int intervals = 3;
        double sigma = 1.6;
        double contrastThreshold = 0.04;
        double edgeThreshold = 10.0;
        float ratio = 0.8F;
        bool mutual = true;
    };

    using AlgorithmParameters = std::variant<
        std::monostate,
        HctMatchParameters,
        SiftMatchParameters>;

    enum class DevicePreference
    {
        Cpu,
        Auto,
        Gpu
    };

    struct MatchRuntimeOptions
    {
        DevicePreference device = DevicePreference::Cpu;
        std::stop_token cancellation;
    };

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

`std::monostate` 表示“未传算法参数，使用第三个参数指定算法的完整默认配置”。HCT 和 SIFT 的特征预算不同，因此不需要再用公共 optional 字段协调两套默认值。显式结构体也自带完整默认值；传统算法 `maxKeypoints=0` 继续表示不限数量。

SIFT 与 RootSIFT 共享 `SiftMatchParameters`。是否使用 RootSIFT 只由 `Algorithm` 决定，不在参数中重复保存 `rootSift`。HCT 参数中不提供 `mutual`，SIFT 参数中不提供 `localConsistency`。

高层配置不直接包含现有 `HctOptions`、`SiftOptions` 或 `MatchOptions`：这些类型混有 execution 和算法选择字段，整套嵌入会出现多个设备来源。适配层显式转换各字段，低层类型保持原样。

## 4. 枚举与参数的校验规则

| 算法 | 未指定参数 | 允许的显式类型 |
|---|---|---|
| `Algorithm::Hct` | `HctMatchParameters{}` | `HctMatchParameters` |
| `Algorithm::Sift` | `SiftMatchParameters{}`，关闭 RootSIFT | `SiftMatchParameters` |
| `Algorithm::RootSift` | `SiftMatchParameters{}`，开启 RootSIFT | `SiftMatchParameters` |

例如第三个参数是 HCT，第四个参数却包含 SIFT 参数，应在文件读取、模型加载或特征提取前抛出 `std::invalid_argument`。错误需同时包含所选算法和收到的参数类型。variant 无有效值、非法枚举和数值越界同样拒绝。

不自动切换算法、不静默忽略参数，也不在类型不匹配时退回默认值。`std::variant` 只允许保存一套参数，避免全量 options 中同时残留 HCT、SIFT、网络配置。

数值校验沿用各算法现有约束；新增学习型参数的范围、禁用值和默认值由具体模型适配器定义。不要为所有阈值统一规定 `[0,1]`，也不要把未提供与显式 0 混为一谈。

保留显式算法枚举是为了支持原定三参数入口、GUI 和配置文件选择。暂不增加第三参数自动推导算法的多组重载；若后续确有需求，可在不改变核心校验的情况下增加便利入口。

## 5. 学习型算法按完整流水线组织

学习方法的输入输出存在差异：LightGlue 接收关键点和描述子，并有与特征类型对应的权重；LoFTR 的官方调用直接接收两幅影像并输出匹配坐标。[LightGlue 官方说明](https://github.com/cvg/LightGlue#readme)、[LoFTR 官方示例](https://github.com/zju3dv/LoFTR#match-image-pairs-with-loftr)。

因此高层 Algorithm 表示“从两幅影像得到对应点的完整流水线”。将来接入时，建议使用 `SuperPointLightGlue`、`SiftLightGlue`、`Loftr` 等明确名称；这些只是候选命名，不代表本项目已支持或已决定采用这些算法。

| 流水线类型 | 参数组成 | 可复用的中间结果 |
|---|---|---|
| 传统局部特征 + 距离匹配 | 检测/描述子参数 + ratio 等匹配参数 | 单图特征；HCT 还可复用索引 |
| 局部特征 + 学习型匹配器 | 提取器参数 + 提取器模型（如需要）+ 匹配器参数及模型 | 兼容 schema 的单图特征，匹配器会联合处理像对 |
| 双图联合网络 | 联合模型 + 输入适配 + 网络输出筛选 | 不假定能得到可独立缓存的单图特征 |

不要把 LightGlue 当成任意描述子都可直接接入的距离匹配替代品。提取器类型、描述子维度、归一化、坐标约定和所加载匹配模型的特征 schema 必须一致；不兼容时明确拒绝。

未来组合参数可以按以下方式分组；此代码仅表示结构关系，类型及字段尚待具体模型接入时定义：

```cpp
namespace plamatch
{
    struct SuperPointLightGlueParameters
    {
        SuperPointParameters extractor;
        LightGlueParameters matcher;
        ModelReference extractorModel;
        ModelReference matcherModel;
        InferenceOptions inference;
    };

    struct LoftrMatchParameters
    {
        ModelReference model;
        LoftrParameters network;
        InferenceOptions inference;
    };
}
```

只有模型真正实现并完成测试后，才向 `Algorithm` 和 `AlgorithmParameters` 增加对应成员。不要先放空壳枚举、万能 modelPath、所有网络共用的 confidenceThreshold 或任意键值字典。

## 6. 模型、推理和输入处理分别约定

`ModelReference` 是模型引用，不等同于一个文件路径。未来至少需要确定：

- 模型标识、版本或内容指纹，以及显式指定的本地模型文件/模型包位置。
- 模型角色与特征 schema，避免提取器权重和匹配器权重混用。
- 输入输出名称、shape、通道、数值类型、动态维度与预处理契约。
- 格式/推理引擎兼容性、允许精度和必要后处理。两阶段流水线可能有两个模型，也可能是联合导出模型包，由对应适配器定义。

默认不下载权重。模型查找顺序须在首个学习算法任务中确定，并向调用方报告解析后的真实路径；显式指定路径无效时直接失败，不偷偷使用其他模型。没有配置或安装可用默认模型时，最简三参数调用也可以明确返回“缺少模型”，简单接口不意味着隐藏外部依赖。

学习模型需要的归一化、通道转换、尺寸对齐和 padding 属于模型契约，应由适配器显式执行并记录。可选的画面对比度增强仍是独立预处理能力。外部缩放、裁剪或 padding 后的匹配坐标必须还原到两幅输入影像的原始像素域，测试包含非整数缩放与半像素约定。

模型输入变换与 preprocess 共同规划实际处理链，避免重复 resize/归一化；显式尺寸上限与模型 shape 不兼容时明确处理冲突。SupportValid 对网络掩膜和感受域的要求不能用输出中心过滤替代，能力不足时拒绝请求；详见预处理设计。

`InferenceOptions` 暂不绑定 ONNX Runtime、TensorRT 或 LibTorch。具体推理引擎、精度、动态输入范围和后端构建开关，在真正选定模型与部署路径后设计；相关设置只有在后端支持并实际生效时才能接受。

高层使用不绑定实现库的 `DevicePreference`，当前传统算法适配关系为：

| 高层请求 | 当前低层配置 | 后续学习型适配器要求 |
|---|---|---|
| `Cpu` | `Execution::Cpu` | 对应推理引擎的 CPU 路径，不支持则失败 |
| `Auto` | `Execution::PlaMatrixAuto` | 由选定引擎选择可用设备，并报告实际执行；当前传统路径仍要求编译 PlaMatrix |
| `Gpu` | `Execution::PlaMatrixGpu` | 要求算法数值阶段使用 GPU，不支持则失败；不能用 GPU 前处理代替 GPU 推理 |

低层 `Execution` 不改名、不扩充成推理引擎列表。高层设备要求仅来自 `runtime.device`，学习型参数只选引擎/精度，不另设冲突的 CPU/GPU 开关。Auto 允许的设备回退属于该模式的明确行为；显式引擎、模型或精度不支持时不能悄悄换配置。

传统 GPU 继续通过 PlaMatrix 公开 API。本草案不授权库内新增 GPU SDK 调用；学习模型若需要其他推理依赖或改变该边界，须在接入任务中明确批准并单独设计可选构建，保证默认 CPU 库不引入该依赖。GPU 序号、多 GPU 分配、异构多引擎组合和异步执行留待后续能力落实，不先承诺。

## 7. 返回值也要容纳不同算法

统一结果的核心是两幅影像中的对应坐标，不应强制每个算法都返回尺度、方向、描述子距离或独立提取统计。

| 字段 | 传统流水线 | 学习型流水线的处理 |
|---|---|---|
| 两端 x/y | 必须提供 | 必须提供，并还原到输入像素域 |
| scale/orientation/response | 从关键点复制 | 不存在时使用 optional 空值，不编造 1 或 0 |
| distance | Hamming 或 L2 | 不存在时为空；同时标明距离度量 |
| confidence | 不把距离改名为置信度 | 模型确实输出时提供，并记录分数语义 |
| probability | 不从距离或 ratio 合成 | 仅在有明确概率事件时提供，附解释与校准状态 |
| 算法专属 details | 暂无附加诊断，返回 monostate | 按适配器提供强类型扩展，额外诊断可显式请求 |
| 单图特征计数 | 记录方向展开后的行数 | 不存在独立提取阶段时为空，不能用匹配数量冒充 |
| 阶段执行信息 | 两次提取和一次匹配 | 支持联合推理等实际阶段，不伪造两次提取 |

因此高层结果草案中的尺度等可缺失属性和质量字段应使用 optional。`pair.quality.distance` 将值与 Hamming/L2 等度量成组保存；confidence 与 probability 分开保存，并在 `result.qualitySchema` 定义分数含义或概率事件。三者可以共存，不将落在 `[0,1]` 的普通分数自动解释成正确匹配概率，不设跨算法通用 confidence 阈值。

算法扩展通过每行 details 的强类型 variant 保存，未实现分支不预建空壳。原生公共分数默认返回，output.includeAlgorithmDetails 只控制额外诊断；未实现诊断的算法收到请求应明确报错，不静默忽略。完整类型、校准信息、缺失值和验收约束以 [匹配结果设计](MATCH_RESULT_DESIGN.md) 为准。

阶段报告从固定三字段扩展为有明确阶段名的列表；设备、引擎和实际精度按阶段报告。结果默认拥有坐标和匹配质量数据，不要求保留全部描述子、网络张量或网络内部特征。

## 8. 内部适配、资源复用和配置持久化

高层内部按“算法选择与参数校验 → 构造生效配置 → 运行算法适配器 → 转换统一结果”分层。传统适配器调用现有公开 API；学习型适配器自行组织提取/匹配或联合推理，不需要伪造 HctIndex、SiftFeatures 或独立提取阶段。

一次性 `match()` 入口保持简单。未来多次调用需要避免重复加载权重时，再提供显式持有模型和执行资源的会话，例如候选 `Matcher` 对象；不依赖隐藏全局模型缓存。会话线程安全、设备绑定和销毁时机在实现时单独约定。

GUI、JSON/YAML 等配置入口可使用带版本的外部 schema：`algorithm`、`runtime`、`parameters`、`preprocess` 和 `output`。外部格式解析后转换为同一套强类型配置；未知字段、重复来源、非法范围和类型不匹配均应给出明确错误。

持久化记录应包含配置 schema 版本、算法/实现版本、完整生效参数、模型指纹与实际执行信息。不要序列化 `variant.index()`、C++ 枚举底层整数、内存布局或仅有用户覆盖值；它们无法可靠重现后续版本的默认行为。

首版采用闭合集合 variant，暂不设计第三方运行时插件 ABI。以后加入新参数成员时，源码消费者需重新编译；如果未来承诺稳定 ABI 或外部插件，再单独设计扩展边界。

## 9. 实施顺序与验收

1. 先实现 HCT、SIFT/RootSIFT 的高层入口及两套强类型参数，验证缺省配置、显式配置和低层链路一致。
2. 对错配参数类型、非法枚举和数值范围做验证；确认错误发生在 IO 或重型计算前，且未显式请求的参数没有隐藏优先级。
3. 验证设备映射、取消、空结果、坐标和结果生命周期；按预处理设计验证输入域/变换，按结果设计验证质量、概率语义、阶段列表和诊断开关。
4. 选定第一个学习型完整流水线，再确定模型契约、推理引擎、构建边界与资源复用方式；不一次预建全部学习算法类型。
5. 接入学习算法时，验证特征/权重兼容性、实际模型加载和推理、输入尺寸处理、坐标回映射、阈值行为、模型缺失及设备失败。文件存在、模型可加载、GPU 可枚举均不能替代一次实际推理验证。

本次仅维护设计文档和导航。未创建上述类型、未修改现有 C++ 接口、未加入模型文件或推理依赖。
