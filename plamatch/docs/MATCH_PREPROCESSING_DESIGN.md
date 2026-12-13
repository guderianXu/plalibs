# PlaMatch 匹配输入与预处理设计

日期：2026-10-30。状态：设计草案，尚未实现。

本文补充 [高层匹配接口](HIGH_LEVEL_MATCH_API_DESIGN.md)、[参数设计](MATCH_PARAMETER_DESIGN.md) 和 [结果设计](MATCH_RESULT_DESIGN.md)。匹配流程需要明确的输入准备阶段，同时保持默认三参数调用简单。本文不修改现有算法、解码器或依赖，也不代表已经支持下述新增操作。

## 1. 预处理分为三类

| 类别 | 主要工作 | 默认策略 |
|---|---|---|
| 输入正确性与有效域 | 尺寸、类型、范围、非有限值检查，灰度转换，有效掩膜及传播 | 校验始终执行；转换遵循输入契约，不猜测数据含义 |
| 计算规模与可选增强 | 按最大边长缩小、百分位拉伸；后续按需要加入降噪、Gamma、CLAHE | 用户显式请求才执行，未设置时保持输入 |
| 模型规定的输入变换 | 通道、数值归一化、尺寸对齐、padding、Tensor 布局 | 由具体模型契约决定，执行内容与实际参数可追溯 |

算法内部的尺度空间高斯滤波不是通用预处理开关；不能因为已有滤波函数就默认在提取前再模糊一次。几何验证、相机去畸变、辐射/光度定标和正射处理保持各自职责，不混入默认预处理。

## 2. 当前已有能力与缺口

依据当前 [image.h](../include/plamatch/image.h)、[image.cpp](../src/image.cpp)、[HCT 提取器](../src/hct/extractor.cpp)、[SIFT 提取器](../src/sift/extractor.cpp) 和私有 [基础算子](../src/image_ops.h)：

- `GrayImage` 要求尺寸及数组长度有效，像素有限且位于 `[0,1]`；非法输入当前会被拒绝。
- 已有 RGB 灰度转换；TIFF/PNM unsigned 高位深样本可直接归一化为 float。PNG 当前仍经 RGB8，不得宣称所有 16-bit 输入都保留原始精度。
- HCT/SIFT 接受同尺寸 GrayImage 掩膜，主要按关键点中心的采样值是否为 0 过滤。现有卷积及描述子流程没有完整的有效支持域传播。
- 私有 Gaussian、整数 decimate、双线性采样服务于既有算法，不等于已经公开任意缩放、抗混叠、NoData 或对比度增强接口。
- 当前解码不自动应用地理参考、方向标签或 NoData 解释，alpha 丢弃后也不能再从 GrayImage 恢复透明区域。

因此后续首先补有效域、明确的尺寸控制和坐标变换，再加入经实图验证有收益的增强。

## 3. 配置独立分组，默认行为明确

建议在第四个配置对象加入 preprocess 分组；以下均为拟议类型，片段需要 `<cstddef>`、`<optional>`：

```cpp
namespace plamatch
{
    enum class MaskPolicy
    {
        CenterOnly,
        SupportValid
    };

    struct PercentileStretchOptions
    {
        double lowerPercentile = 1.0;
        double upperPercentile = 99.0;
    };

    struct MatchPreprocessOptions
    {
        std::optional<std::size_t> maxImageSide;
        std::optional<PercentileStretchOptions> contrast;
        MaskPolicy maskPolicy = MaskPolicy::SupportValid;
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

示例，image_a、image_b 为有效的 GrayImage：

```cpp
plamatch::ImageMatchOptions options;
options.preprocess.maxImageSide = 2400;
options.preprocess.contrast = plamatch::PercentileStretchOptions{};

const auto result = plamatch::match(
    image_a, image_b, plamatch::Algorithm::Hct, options);
```

未指定 maxImageSide 时不主动缩放；显式值必须大于 0，不能用 0 同时表示“禁用”和“无效”。按每幅图自身的长边判断，只缩小、不放大，不把两幅图强行拉成相同大小。

通用 maxImageSide 与 HCT 的 downscale 分属输入准备和算法阶段；两者均显式设置时按顺序生效并分别记录，不偷偷重置其中一个。算法内部坐标先回到准备后的影像域，再组合通用逆变换回到输入域；缩小后的最小尺寸也需按实际链路检查。

未指定 contrast 时不做对比度增强。1/99 只是显式创建该结构体时的一组初始值，不代表对所有行星影像的最优参数。百分位要求有限且满足 `0 <= lower < upper <= 100`，算法选择不偷偷开启增强。

maskPolicy 只有实际传入有效域时才产生作用。SupportValid 为新增高层掩膜路径的默认策略；无掩膜且未开启可选处理时，应保持现有低层链路结果。CenterOnly 用于显式选择与当前中心过滤相近的行为，不承诺描述子支持域完全有效。

## 4. 掩膜属于输入数据

掩膜对应一幅具体影像，不放入 HCT/SIFT 参数或公共设备配置。保留 GrayImage 和文件路径重载，另规划一个双图输入包装重载：

```cpp
namespace plamatch
{
    struct ImageMatchInput
    {
        const GrayImage& image;
        const GrayImage* validMask = nullptr;
    };

    ImageMatchResult match(
        const ImageMatchInput& first,
        const ImageMatchInput& second,
        Algorithm algorithm,
        const ImageMatchOptions& options = {});
}
```

```cpp
// image_a、mask_a、image_b 必须在同步调用期间存活，不得同时修改。
const auto result = plamatch::match(
    plamatch::ImageMatchInput{image_a, &mask_a},
    plamatch::ImageMatchInput{image_b, nullptr},
    plamatch::Algorithm::Sift);
```

高层新增掩膜契约使用同尺寸、单通道且严格为 0/1 的 GrayImage，0 无效、1 有效。它是二值有效域，不是概率或软权重；低层现有掩膜接口保持原语义。无掩膜表示所有输入像素有效，不表示已经自动识别阴影、饱和区域或 NoData。

已有含 NaN/Inf 或任意物理数值的栅格仍不能直接冒充 GrayImage。原始读取/转换阶段应先识别显式 NoData 和非有限值、建立有效域，再将有效样本按声明规则映射到 `[0,1]`，并为无效存储位置写入有限占位值；占位值不参与统计，也不能被当成真实观测值。高层不自动将非法 GrayImage 中的 NaN 改成 0。

当前文件重载继续按现有解码契约读取，不猜测 NoData=0、不把黑色当无效、不从已丢弃 alpha 的 RGB 推断透明度。需要 NoData/alpha 元数据时，由具备相应能力的读取层提供灰度与掩膜，再走包装输入。新增原始浮点/多波段输入类型需另行定义，不在本轮改变 GrayImage 的数值契约。

SupportValid 必须跨实际滤波、导数、方向分配和描述子采样传播有效性。仅在最后检查中心或用固定像素半径简单腐蚀，不足以承诺所有尺度的有效支持域。缩放后的有效性按参与插值及抗混叠核的源样本保守传播；不能把软化掩膜中任意非零值重新判为完全有效。

这需要算法适配与 CPU/Tensor 路径一起验证，不能只写一个预处理包装就算完成。学习网络须声明是否原生消费掩膜，以及 padding 和大感受域如何影响有效性；仅对输出坐标做中心检查不能宣称实现 SupportValid。请求的策略无法实现时明确报能力不足。

## 5. 固定处理顺序，避免重复变换

建议顺序如下：

1. 在 IO 前校验算法、参数类型、预处理选项及已知的能力冲突，检查取消请求。
2. 解码/输入转换，检查灰度数据、掩膜和尺寸；原始数据的 NoData 识别发生在有损转换之前。
3. 在原始有效像素上统计并执行用户显式开启的百分位拉伸。
4. 按最大边长执行可选的通用缩小与抗混叠，同步传播掩膜和几何变换。
5. 执行模型规定的输入适配；传统算法进入自身尺度空间流程。
6. 提取/联合推理和匹配，执行所声明的有效域策略。
7. 将最终坐标和可变换的属性还原到输入域，并保持质量字段与匹配行对应。

模型准备前应先解析模型契约，规划总的几何变换。通用 maxImageSide 是用户的尺寸上限，不意味着模型随后还要机械重复 resize。模型固定尺寸、对齐步长或原生插值与上限冲突时，应给出明确错误或该适配器已文档化的兼容行为，不能静默覆盖用户选项。

不要把传统算法 `[0,1]` 输入归一化和模型 mean/std、`[-1,1]` 等 Tensor 变换混成同一步。模型 Tensor 可以具有不同数值范围，但不能为此更改公共 GrayImage 的约束，也不能重复归一化。

## 6. 缩小、增强和失败边界

通用缩小要明确低通抗混叠和插值规则，不能直接把当前 decimate 当成任意缩放接口。模型原生 resize 如有不同规定，以其已验证的契约实现和记录；不能擅自加入会改变模型输入分布的通用滤波。重复模糊和总输入 sigma 对传统提取器的影响也需在适配时验证。

百分位只使用有效样本，逐幅图统计；采用的精确计算或近似分位数方法、确定性与实际上下界需要记录。常量有效区域或两个分位数相等时，保持该阶段输入值并报告“未执行：动态范围退化”，不除零、不放大数值噪声，也不合成纹理。

合法影像但有效像素为 0 时，返回正常空匹配并在准备报告标明原因；不执行分位数、卷积或推理。此时算法数值阶段应标记为未运行，不能伪造实际设备。输入存储非法、掩膜错位或选项非法仍需报错。

缩小后若不满足传统算法最小输入尺寸，或模型 shape/资源约束不满足，应明确失败，不偷偷放大、改变特征预算或忽略所选模式。取消和工作缓冲上限按阶段检查，不改变解码阶段的既有限额，不用预处理缩小来声称已经实现大图窗口解码。

Gamma、CLAHE、额外降噪、锐化暂不进入首批公共配置；后续只有经固定实图对照验证有效后才添加具名强类型选项。增强关闭与启用都必须记录生效配置，不能依据影像内容隐藏切换算法或自动修改提取阈值。

## 7. 坐标变换和结果报告

每幅图独立记录输入尺寸、通用处理后尺寸、模型输入尺寸及实际组合的坐标变换。输出坐标回到传入 match 的影像域；调用者自己裁剪后传入的影像就是该域，不假定知道其在另一幅大图中的偏移。

必须记录实际整数目标宽高及像素中心映射。若 resize 采用半像素约定，逆映射为 `x_src = (x_dst + 0.5) / sx - 0.5`，y 同理；不能只做 `x / scale`。sx、sy 由实际尺寸计算，不用名义最大边长推断。当前算法内部 decimate/最高档扩展沿用自身已定义坐标规则，不将其误套为半像素 resize。

模型 padding、未来显式 ROI 和模型内部 resize 按顺序组合；候选落在 padding 或原输入域之外时按适配器规则剔除，不通过坐标夹紧伪造边界匹配。质量、扩展和坐标一起筛选，报告剔除数量，保留其余行的相对顺序。

纯等比例变换下按实际比例还原尺度；非等比例或更一般变换下，方向、尺度和协方差必须按各自数学含义转换。无法用单一 Gaussian sigma 表达的尺度保持 optional 空值并记录原因，不用平均比例冒充。概率和匹配分数保持原生定义，不因坐标还原而重算或归一化。

`ImageMatchResult` 拟新增固定对应两端的轻量 preparation 报告，每侧包含：

- 输入、处理和模型尺寸，输入到处理域及其逆变换。
- 请求与实际执行的步骤、值域策略、分位数实际上下界、有效像素数和跳过原因。
- 通用处理与模型契约的版本/指纹、实际阶段设备、时间及必要的过滤计数。

具体 C++ 类型和变换表示随实现确定，不在报告中默认附带整幅处理影像、掩膜、金字塔或 Tensor。报告默认返回，便于诊断和复现；它与按需的 per-match 算法诊断不同。预处理改变输入分布时，原有模型概率校准的适用条件也必须重新核对，不能沿用已验证标签却不记录增强策略。

## 8. 基础算子与库边界

当前相邻 `../placv` 已提供影像存储、类型转换、灰度转换、带可选 mask/NoData 的统计和归一化、resize、Gaussian 等公开 CPU 接口。其 `include/placv/imgproc.h` 明确：resize 缩小不含抗混叠，处理视图不自动应用元数据，部分浮点归一化会在无效位置返回 NaN。不能未经适配就认为满足 PlaMatch 有效域和 GrayImage 契约。

实现前优先评估由 PlaCV 提供通用基础算子，PlaMatch 保存处理编排、算法有效域和坐标契约；避免长期在匹配库维护第二套通用影像处理框架。尚缺的分位数、抗混叠和支持域传播不能据 README 中“已有 resize/normalize”就计为完成。

本草案不添加 PlaCV 依赖、不移动解码源码，也不改变现有公开头中的类型。决定复用时，另行明确 CMake target、安装依赖、存储精度、传输/复制成本和最小标准库构建约束；不能靠编译时自动发现相邻目录静默切换实现。

CPU 输入准备与 GPU 数值阶段可以并存，但实际执行必须按阶段报告。请求算法 GPU 不等于解码和全部预处理都在 GPU；如果未来承诺 GPU 预处理，仍需遵守项目公开后端边界并完成实际验证。

## 9. 实施顺序与验收

1. 先加入高层输入校验、双图掩膜包装和有效域契约，验证无掩膜默认链路不变；SupportValid 要实现支持域传播再提供能力声明。
2. 实现带坐标记录的最大边长缩小和明确的抗混叠，验证角点、非整数比例、奇数尺寸、不同宽高比以及属性回映射。
3. 实现可选百分位拉伸，验证 16-bit 有效精度、有效样本统计、常量区域、全无效输入及 CPU/Tensor 数值边界。
4. 接入首个学习模型时确定通道、输入值域、resize、padding、掩膜支持和概率校准条件，避免两套预处理相互覆盖。
5. 每个阶段验证非法参数、有限占位值、掩膜边界污染、最小尺寸、取消和资源限制。默认关闭增强时与原低层调用链对照；带严格掩膜或显式缩放时按新增契约验收，不要求与旧中心过滤逐位一致。
6. 在固定实图与真值下比较几何内点率、空间覆盖、定位误差、耗时和内存；不能仅以匹配数量增加作为增强有效的证据。性能记录包含 IO、预处理和上传下载，不隐去前处理成本。

本次仅维护设计文档与导航，未实现上述新接口、算子或模型适配，未创建实验数据或环境。
