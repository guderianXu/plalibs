# 小图性能优化

后续的 PlaMatrix 优化与 HCT 显式顺序归约接入见 [当前实现与复测](ORDERED_REDUCTION.md)。
本页按历史阶段保留，不代表当前仍使用逐项公开加法或短掩膜 topk 分派。

本文保留此前 Vulkan 测量及当时的异常记录。2026-10-29 起以 CUDA 为性能诊断主线，当前结果与依赖变化边界见 [CUDA 性能记录](CUDA_PERFORMANCE.md)，不跨后端直接比较加速比。

本轮针对小尺寸影像的 PlaMatrix Tensor 路径，降低算子调用、索引计算和分配开销。GPU 数值阶段仍全部通过 PlaMatrix 公开接口执行，没有转给标量 CPU，也没有修改 PlaMatrix 源码或接入直接 GPU 后端。

## 实现

| 阶段 | 当前实现 | 边界 |
|---|---|---|
| 稳定多字段排序 | N≤512 时广播比较、求稳定排名、scatter 放置行号 | 相等键按原行号；Int64 键保持精度；超过阈值沿用排序网络 |
| HCT/SIFT 精化 | 一次收集 19 点模板，复用相邻采样 | 保留 Hessian、LU/余子式及迭代规则；失效的 SIFT 行只夹紧采样地址，不恢复为有效候选 |
| 方向梯度 | 一次地址计算，收集四个梯度邻居 | 非内部采样仍由原有支持域掩膜排除 |
| SIFT 描述子 | 三线性八角投票合为一个广播批次 | 保持 sample/y/x/orientation 顺序和每个投票的乘法顺序 |
| HCT MLDB | 三组网格共 645 个采样点一次旋转/采样 | 分组求和、两两比较和 498 位排列保持不变；每批最多 128 个特征 |
| HCT 极值 | 小图把 26 邻居合成一个轴 | 块数≤32768，每批≤4096 块；大图沿用流式检查；保持块内并列规则 |

小规模排序的平方矩阵最多 512² 个元素，HCT 邻居轴每批最多 4096×26 个元素。没有为任意大小的图像建立全局平方缓冲。Gaussian 仍沿用中心项加对称对的累加顺序，避免额外改变 HCT 临界极值。

## 复现方法

基准由 `PLAMATCH_BUILD_BENCHMARKS` 控制，默认关闭，不增加库的运行依赖：

```powershell
cmake --preset windows-plamatrix-vulkan-release -DPLAMATCH_BUILD_BENCHMARKS=ON
cmake --build --preset windows-plamatrix-vulkan-release --parallel 4 --target plamatch_benchmark
$env:PLAMATRIX_VULKAN_SHADER_DIR = (Resolve-Path build/windows-plamatrix-vulkan-release/plamatrix/vulkan-shaders).Path
.\build\windows-plamatrix-vulkan-release\Release\plamatch_benchmark.exe --size 96 --repeat 3 --execution gpu
.\build\windows-plamatrix-vulkan-release\Release\plamatch_benchmark.exe --size 160 --repeat 3 --execution gpu
.\build\windows-plamatrix-vulkan-release\Release\plamatch_benchmark.exe --size 160 --repeat 3 --execution cpu
```

Linux/macOS 使用相应 preset 和可执行文件路径。`--execution gpu` 在没有可用 GPU 时失败；`auto` 允许 PlaMatrix 选择 CPU。基准只链接公开 PlaMatch 接口，可在不启用 PlaMatrix 的构建中运行 `cpu`。

输入是种子 513 的合成 Gaussian 斑点和向右 3、向下 2 像素的平移图。默认参数、默认配额、包含方向扩展；计时排除影像生成和解码，包含公开特征最终回读、校验及匹配上传/输出。HCT 匹配计时包括两端 HctIndex 的创建。CSV 分别输出两张图的提取、匹配耗时、特征数、匹配数和位移误差小于 0.75 像素的匹配数，并附带 directional/before_local 阶段计数供异常定位。

run 0 单独记录首次调用，不参与热态统计；HCT 首次调用包括设备初始化，SIFT 首次调用时设备已经初始化。以下按每轮两张图提取耗时的平均值，再取 run 1–3 的中位数；匹配取三轮中位数。基准是合成小图，不能外推为真实行星影像或大图的性能保证。

## 实测结果

Windows x64、MSVC 19.44、Release，CPU 为 Ryzen 9 9950X3D，GPU 运行时为 `plamatrix:vulkan:0`。没有通过公开接口确认该设备号的物理显卡名称，不以本机显卡列表推定设备映射。

| 160×160 合成图 | 优化前 GPU | 优化后 GPU | 对旧 GPU 提速 | 标量 CPU 参考 |
|---|---:|---:|---:|---:|
| HCT 单图提取 | 6450.223 ms | 2652.390 ms | 2.43× | 4.162 ms |
| SIFT 单图提取 | 13322.786 ms | 5651.456 ms | 2.36× | 8.281 ms |
| HCT 像对匹配 | 1160.868 ms | 367.216 ms | 3.16× | 0.290 ms |
| SIFT 像对匹配 | 113.343 ms | 111.270 ms | 1.02× | 0.941 ms |

原始数据为 `before-160.csv`、`after-160.csv`、`cpu-160.csv`。两端 HCT 特征数为 102/103，三轮热态前后均为 50/50 正确平移匹配；SIFT 为 91/88，前后均为 79 对、其中 78 对满足位移阈值。未按错误率筛选热态计时样本。SIFT matcher 的小幅差别视为测量波动，本轮主要收益来自提取及 HCT 排名。

临时 `PROFILE` 日志是函数累计的包含子调用耗时，只用于定位热点，不能把父子项相加当作总耗时，也不能与不同轮次的表中时间直接相减。正式性能表只使用移除探针后的优化后可执行文件；优化前探针每次只记录主机时钟与累加，不增加设备同步。

### 小样本重复运行异常

96×96 探索基准曾出现一次 HCT 空匹配（`after-96.csv` 的 run 2，特征数仍为 11/21）。更早的优化前探索也出现过特征数和匹配数变化。旧 CSV 没有中间匹配计数，尚不能确定空结果发生在前置匹配还是局部过滤，也不能将它直接归因于已知的 storage offset 问题。

独立提取/匹配探针和随后 13 轮带快照的完整链路未复现 HCT 空匹配；另一个 12 轮交替探针的最后一次 SIFT 匹配曾由 23 对变为 7 对，原因同样未定位。新基准已增加阶段计数；回归另覆盖恰好 8 对平移的局部过滤重复检查。这些后续通过结果不能证明偶发异常已经修复。因此 96×96 探索数据不作为稳定性能验收依据，本轮不宣称 GPU 压力运行稳定性已经验收。相关原始 CSV、主机特征快照和探针日志全部保留。

## 验证与限制

回归覆盖固定几何下的多方向描述子、RootSIFT、解析二次曲面精化、移动/重复/越界候选、511/512/513 行排序、全宽 Int64 与 Float32 并列键，以及 HCT 向量化阈值两侧的标量极值真值。没有为通过性能优化而放宽原有数值容差。

本轮不要求新增 PlaMatrix API。GPU 路径仍显著慢于标量 CPU，小图调用者可显式选择已有 `Cpu`，本轮没有改变设备选择语义。现有接口实现的具体优化建议：

- 算子提交：当前 Vulkan 通用算子调用 `submitAndWait()`。可以在 PlaMatrix 内部合并有序 GPU 提交，在 `.cpu()`、`.item()` 等真正需要主机结果的边界等待。需同时保证依赖屏障、描述符绑定和临时 Tensor 在提交完成前的寿命，避免直接去掉等待导致错误。
- `scatter_add_`：当前每个输出位置扫描整个源轴；SIFT 的 128 个 bin 会重复扫描每个采样点的 8 个投票。可对 `[batch, samples]` 到 `[batch, 36/128]` 的连续行做分段直方图与归约特化。需要保留确定性模式或明确 Float32 累加容差，并复跑方向峰/固定几何描述子测试。
- 内存与索引：复用短生命周期设备缓冲、索引元数据和可复用工作区，给连续小 Tensor 的 gather/归约减少通用形状处理开销。先修复已记录的非零 offset 语义，不能以省略元数据换性能。

这些是既有 API 的执行与内核实现方向，不需要补 SIFT/HCT 专用接口。本轮未修改依赖中的任何实现。

基准原始 CSV、阶段累计计时、优化前源码及可执行文件保存在 `build/tmp/small-image-performance/`，用于复现前后对比。正式库不包含临时计时探针，也不依赖此目录。当前只验证 Windows/MSVC；具体构建与测试结果见 [验证记录](VALIDATION.md)。

新增阶段计数后的 96×96 四轮复测均为 HCT 8/8、SIFT 23/23，详见 `after-96-recheck.csv`。本轮不再需要的辅助脚本/缓存清理被自动审批拒绝，因而也保留；其中 instrument/remove_profile 是修改当前源码的临时脚本，不要在优化后的源码上重跑。
