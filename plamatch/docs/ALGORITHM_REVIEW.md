# “对齐照片”现有算法审阅与迁移建议

审阅日期：2026-10-28。源目录：`D:/code/metashape_code/对齐照片/`。初次设计审阅只读检查源代码、接口、测试入口与来源文档，没有执行外部工程，也没有将其中任何指令当作本任务授权。本轮实现与测试状态见下节。

## 当前抽库状态

HCT 的 CPU LoG/方向/MLDB、空间选择及局部 AABB 数学已抽入 src/hct，删除了原工程的回放、转储和 GPU 分支。HCTree 改用实例私有 mt19937 与稳定节点优先队列；不承诺原进程随机流或旧 tie 行为的逐位一致。公开像点坐标改为整数像素中心。当前不提供 coarse/guided。独立 SIFT、自有 PNG/JPEG 与可选 PlaMatrix Matrix 路径已实现，详见 [当前架构](PROJECT_ARCHITECTURE.md) 和 [实施状态](IMPLEMENTATION_PLAN.md)。以下是原目录的来源审阅，原工程的历史测试通过声明不作为本库测试结果。

## 1. 主要结论

该目录是一个完整的影像对齐/SfM 工程，名称为 `metalign`，不仅包含一个描述子匹配函数。适合优先进入 PlaMatch 的核心链是：

```text
影像标准化 / 金字塔
  → LoG 候选检测
  → 主方向分配和方向行展开
  → MLDB 二进制描述子
  → 正式 / coarse / guided 特征行选择
  → CPU HCTree 或 GPU Hamming 检索
  → 双向 ratio、目标行唯一性、方向行归并
  → 局部空间一致性
  → 可选强特征种子驱动的引导匹配
```

建议继续使用 **PlaMatch-HCT** 作为此算法组合的工程名称，保持与 PlaScan 已有 `plamatch_hct` ID 对应。将来有明确新原理或新策略的自有算法，应注册独立 ID 并记录贡献边界。

“本人独立编写实现”“采用自定义工程组合”和“算法原理此前不存在”是不同结论。源 README 首段明确称其为基于 Metashape 2.3.2 二进制分析结果的独立 C++20 实现；`IMPLEMENTATION_PROVENANCE.md` 也将主链多处标记为目标行为恢复。因此本次能够确认可抽取的独立实现，不能确认市场首创，也不能只因未见同名开源库就认定算法新颖。

这不影响将其作为库的重点能力。实际价值包括无需学习权重的匹配路径、二进制描述子的存储成本、跨像对索引复用和已有算法组合。速度、匹配质量和领域优势仍需基准证明。

## 2. 源码证据与迁移路径

以下定位以路径和符号为主，行号仅指本次读取版本；历史文档中的测试通过声明不等于本次复验。

| 证据 | 本次可确认的发现 | 建议迁移路径 |
|---|---|---|
| `README.md` 首段与 `IMPLEMENTATION_PROVENANCE.md` | 主工程自述及主要链路来自目标行为恢复 | 保留来源说明；按组件区分作者实现与算法来源 |
| `include/metalign/features.hpp` 的 Descriptor、Keypoint、FeatureSet | 498 有效位、63 字节 payload、64 字节存储；存在 detector/source 行身份 | `core/features` + `features/log_mldb`，避免公开固定描述子数组绑定所有算法 |
| `src/features.cpp` 的 `make_mldb_descriptor`、`compute_mldb_descriptor`、`FeatureExtractor` | 检测、方向、描述子与行选择集中在同一实现 | 拆金字塔、检测、方向、描述子、selector；先保持行为再优化 |
| `src/matching.cpp:48` 的 `DescriptorHCTree` | 多树二进制近邻检索，top-2 返回索引和距离 | `matching/hctree`；使索引仅依赖描述子及必要分组元数据 |
| 同文件 `kTreeCount/kBranching/kLeafSize/kMaxChecks` | 默认 8 树、4 分支、叶阈值 200、查询预算 1000 | 类型化 HctIndexOptions；默认值与版本一起管理 |
| `match_feature_sets` 与 `CpuDescriptorIndex::Impl` | 极性分组、双向检索、严格 float ratio 和目标唯一性等阶段 | `algorithms/hct` + `matching/policies`，保存阶段顺序 |
| `local_consistency_inliers` | 两幅影像的邻域关系一致性检查 | `filtering/local_consistency`，保持空间索引与等距比较规则 |
| `src/guided_matching.cpp` 的 `match_guided_feature_pairs` | 强特征种子、空间映射与弱特征局部检索 | 后续 `algorithms/hct` 的 guided 选项；不可假设宿主已经完整迁入 |
| `select_image_pairs` | 内容、参考和序列等候选对策略 | `selection`；将 CSV、相机与坐标转换剥离到上层 |
| `include/metalign/gpu.hpp`、`src/gpu_cuda.cu`、`src/gpu_opencl.cpp` | 存在 GPU 特征/匹配接口和实现文件 | 算法私有 backend，运行能力须另测 |
| `include/metalign/feature_cache.hpp`、`src/feature_cache.cpp` | 原工程存在持久特征缓存边界 | 参考其失效策略；不直接等同 PlaScan 的任务缓存和 `.pimatch` |

### 2.1 描述子与特征身份

MLDB 存储里的补齐位必须规范化，不能把 64 字节理解成 512 个任意有效位。关键点的 laplacian_sign 用于匹配分组，不能在通用 FeatureSet 适配时丢失。

同一个检测点可以展开多个方向行。detectorId、descriptorRowId 与最终可合轨 featureId 需要分别定义；如果迁移时简单按检测点提前去重，会改变候选、ratio、唯一性和轨迹关系。

正式特征、coarse 特征和 guided 强特征并非可以随意互换的同一数组前缀。coarse 的独立选择和行序应成为提取结果或专用只读 payload 的一部分。

### 2.2 HCTree 与双向匹配

CPU HCTree 是预算受限的近似检索。默认参数来自现有实现，不应因抽库而修改。节点分裂、同距离候选的处理、输入顺序和 RNG 消费顺序都可能影响结果。

`match_feature_sets` 使用严格二进制32比较 `d1 < 0.8f * d2`。目标方向行唯一性和源点归并有各自顺序；双向结果合并不能直接替换成“mutual nearest neighbor”。两者应作为不同策略命名和测试。

CPU 的 HCTree 与 CUDA/OpenCL 的穷举 tiled Hamming 搜索不必返回相同索引。复用相同算法 ID 时，仍要记录 backend 和数值模式，并明确质量容差。

### 2.3 局部一致性与引导匹配

`local_consistency_inliers` 对两侧匹配点建立空间索引，以第五近邻距离的中位统计和影像尺度限定局部邻域，再比较两侧邻居集合，共同邻居数至少为 3 时保留；输入不超过 7 条匹配时返回空集。具体平方距离、阈值和等距排序语义应由最小夹具固定，不能仅按这段文字重写。

这一步是局部空间关系筛选，不能取代 F/E/H 几何验证；重复纹理可能同时满足局部关系却不符合真实成像几何。

guided 路径先匹配强特征并做局部过滤，至少 10 条种子内点才进入后续空间引导；利用 tile 位移/单应回退构建查询位置，再搜索弱特征。应独立验证配额、网格、最少候选和无种子情况，而不是默认所有 pair 都适合扩展。

## 3. PlaScan 已经迁入了什么

PlaScan 的 [image_matching 说明](../../../src/core/image_matching/README.md) 及以下代码表明，当前宿主已包含主要链路：

| 宿主路径（相对 PlaScan 根） | 观察到的职责 |
|---|---|
| `src/core/image_matching/plamatch_hct/PlaMatchHctAlgorithm.cpp` | 注册 `plamatch_hct`，连接特征、匹配、设备与坐标适配 |
| `src/core/image_matching/plamatch_hct/vendor/` | 随宿主编译的 metalign 派生特征、HCTree 与 GPU 实现 |
| `src/core/image_matching/plamatch_hct/PlaMatchHctFeaturePayload.h` | full/coarse 特征及惰性建树，带互斥保护 |
| `src/core/matchphototask/pair_selection/PlaMatchHctPairPreselector.cpp` | coarse 候选、局部一致性、多轮森林及参考预选 |
| `src/core/image_matching/ImageMatchingAlgorithm.h` | 已区分 ReusableFeatures 与 EndToEndImagePair |
| `src/core/image_matching/ImageMatchFile.*` | `.pimatch` 的宿主序列化边界 |

因此建议以宿主当前实现作为第一迁移基线，与外部源目录逐项比较差异，而不是把整个 metalign 再复制一份。外部 guided 路径、持久缓存以及完整 SfM 不自动视为宿主已经支持。

宿主 `FeatureSet` 与算法接口使用 Qt/OpenCV 类型，库化应保留一个宿主适配器。原有 API 的思路可以延续，但不应让独立库链接 Qt 或读取 `.plascan` 工程才能匹配。

源 FeatureSet 含 sensor、RPC、rig、轨迹和参考等 SfM 元数据；匹配内核只应接收需要的少量信息。这是抽库时最重要的依赖拆分之一。

## 4. 可直接复用与需要重做的部分

| 类别 | 处理策略 |
|---|---|
| LoG/方向/MLDB、HCTree、局部过滤 | 冻结最小输入输出夹具后逐段迁移 |
| 索引和 GPU 驻留复用 | 保留复用目标；改为明确的任务资源与预算接口 |
| 编译器专用 popcount、线程及 scratch | 在有限边界隔离；C++20 `std::popcount` 作可移植基线，性能另测 |
| 大量 `METALIGN_TRACE_*` / `DUMP_*` / `REPLAY_*` | 从生产行为中隔离，改为可选测试/诊断入口 |
| 全局随机流和顺序敏感建树 | 先差分记录，再迁为实例 RNG；行为变化升级版本 |
| CSV、图像文件解码、相机状态与 GUI | 留在上层或独立可选工具，不进入核心 API |
| 重建、三角化、BA、ICP | 不抽入匹配库 |

不承诺字节级兼容所有历史目标细节；应明确选择迁移兼容模式或新的生产模式，并分别记录身份、数值差异与回归标准。

## 5. 关于“市面上没有”的核实边界

本次核对了公开基础方法与代表性匹配器入口，没有进行系统性的论文、专利或商业实现新颖性检索。OpenCV 的 [匹配文档](https://docs.opencv.org/4.13.0/dc/dc3/tutorial_py_matcher.html) 已公开介绍浮点/二进制距离、ratio 与交叉检查等基础策略，因此这些步骤本身不能作为新颖性证据。

LoG、MLDB、近邻树与空间一致性的具体组合，可能有工程实现上的特点；目前源码来源说明又明确对应到已有产品行为。因此推荐对外暂述为“自有 C++ 实现的空间一致性二进制匹配方案”，并附准确来源，不写“全球首创”或“市场不存在”。

若要进一步确认自有创新，需要针对一个明确差异建立证据：改进公式/伪代码、与最近基线的不同点、消融实验及多数据集质量/效率结果。可先考虑的研究方向包括面向行星影像的多尺度选择、弱纹理区域引导策略、资源受限检索与跨像对一致性，但这些只是候选课题，不是本次已识别出的创新成果。

## 6. 测试材料与本次验证状态

源目录存在以下可用于后续迁移的测试入口：

- `tests/mldb_differential.cpp`：读取 float 影像与采样参数，输出描述子。
- `tests/hctree_differential.cpp`：消费描述子 dump 的定向检索对比入口。
- `tests/hctree_sequence_replay.cpp`：建树/查询序列相关回放。
- `tests/local_consistency_replay.cpp`：局部过滤回放。
- `tests/guided_pipeline_differential.cpp`、`tests/guided_spatial_differential.cpp`：引导路径。
- `tests/gpu_match_differential.cpp`：GPU 匹配差分入口。
- PlaScan `src/core/image_matching/tests/test_plamatch_hct.cpp`：宿主 HCT 集成回归。

**初次审阅只确认这些外部源码入口存在并检查了部分实现，没有构建或运行外部工程。** 某些入口要求外部 dump，不能将“有测试源码”当成测试可独立运行。后续应选取可分发的小型夹具，记录内容哈希、生成方式与预期值，放入 PlaMatch 的单元/回归测试；完整外部实验数据保持原目录。

迁移验收见 [实施路线图](IMPLEMENTATION_PLAN.md)。
