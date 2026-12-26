# PlaMatrix 优化清单

适用版本为 PlaMatrix `85be213`，与 PlaLibs `902b0cf` 中的 `plamatrix/` 源码树一致。本文按摄影测量、影像匹配和点云处理的需求排序。依据是源码、接口说明和已有实验记录，本轮没有重跑性能测试。勾选表示已通过验收，所有项目初始均未勾选。

**建议先做 01–05。** 如果近期主要解决影像匹配，完成 01、02 后优先走 21–26。如果以光束法平差（BA）为主，先做 08–14。如果以点云为主，先做 06、07、18。不同路线可以独立推进。

## P0 · 确认版本、建立基准、修复高风险路径

- [ ] **01　明确 Tensor 的交付版本。** [PlaMatch](plamatch/src/compute/tensor_backend.h) 和 [PlaCV](placv/src/gpu/storage.h) 的可选加速路径引用 `plamatrix/tensor.h`，当前 [PlaMatrix 头文件目录](plamatrix/include/plamatrix/) 没有该文件。PlaMatch 还依赖 `linalg.h` 和 `nn/functional.h`。先核对历史快照来源及与现有 `backend/v1` 的兼容性，再选择正式合入或固定独立依赖。保留纯 CPU 构建。**验收**　在没有旧安装目录和构建缓存的环境中，分别验证 CPU、PlaMatch Tensor、PlaCV CUDA 的配置、安装、链接和最小运行样例。缺少能力时在 CMake 配置阶段指出缺项，避免编译到一半才报错。
- [ ] **02　建立可复现的端到端基线。** 在[现有基准](plamatrix/benchmark/CMakeLists.txt)上记录源码版本、编译参数、硬件、线程数、实际后端和精度。分别计时冷启动、热运行、传输、分配、计算、等待与完整调用。**验收**　同输入交错运行新旧版本，输出中位数、P95、峰值内存和数值误差。阶段可能重叠，整链时间单独测量。记录 CPU 回退及原因。
- [ ] **03　让 CUDA 分解的临时内存具备异常安全性。** [decomposition.cu](plamatrix/src/ops/decomposition.cu) 的 `qrGpuImpl` 和 `eighGpuImpl` 仍逐个申请、释放裸指针，若中途申请或库调用失败，有泄漏风险。改为有作用域的资源对象，再评估按设备和流复用工作区。**验收**　逐个注入分配及求解失败，检查资源归还、调用者设备状态及下一次求解。预热后同尺寸循环不再反复申请同一工作区。
- [ ] **04　降低显存池回收开销。** [allocator.h](plamatrix/include/plamatrix/internal/core/allocator.h) 按设备和精确字节数分桶，释放时在锁内通过 `cachedBytesLocked()` 遍历缓存块。优先增量维护缓存字节数，避免未命中查询生成长期空桶。再实测是否值得按容量分档和分设备拆锁。**验收**　固定尺寸、交替尺寸、多线程及多设备压力测试中，统计命中率、锁等待、实际申请量、缓存上限和碎片。清空、异常和跨设备释放后计数正确。
- [ ] **05　给 CUDA 同步点分类。** [elementwise.cu](plamatrix/src/dense/elementwise.cu)、[grouping.cu](plamatrix/src/ops/grouping.cu) 和 [sparse_ops.cu](plamatrix/src/sparse/sparse_ops.cu) 都有显式等待。区分同步接口承诺、错误检查、主机读数及内部多余等待。内部链路优先复用异步入口，保留同步 API 的返回语义。**验收**　报告每次业务调用的同步次数和总等待时间，覆盖跨流依赖、提前释放、异步错误及取消。不能只统计提交耗时。

## P1 · CUDA 数值分解和数据移动

- [ ] **06　消除仅求特征值时的主机排序。** [eighGpuImpl](plamatrix/src/ops/decomposition.cu) 把已升序的特征值拷回 CPU，做二次复杂度选择排序，再传回 GPU。改为设备端线性逆序，保留原降序约定。**验收**　除必要的求解状态外，排序阶段没有主机传输。测试负值、重根、零和奇偶长度。另一个同时返回向量的接口独立验证，不能错配特征向量。
- [ ] **07　减少 QR 的整矩阵传输和逐列复制。** [qrGpuImpl](plamatrix/src/ops/decomposition.cu) 在主机构造完整单位阵并上传，再逐列复制 Householder 数据和 R。评估设备端初始化、连续区域一次复制、上三角提取内核。薄 Q 只在调用方确实需要时单独支持。**验收**　覆盖高瘦、方阵、宽矩阵和秩亏输入，比较 Q 的正交误差、QR 重建误差、输出形状、峰值显存和拷贝次数。

## P1 · 稀疏求解、Schur 消元和 BA

- [ ] **08　复用 CUDA 常驻 PCG 的资源。** [iterative_solver_resident.cu](plamatrix/src/sparse/iterative_solver_resident.cu) 在求解入口创建四个临时向量及 cuBLAS 句柄。按上下文、设备、流和容量复用，隔离并发求解。**验收**　固定稀疏结构、变化右端项连续求解，预热后不再重复创建句柄和同尺寸工作向量。检查并发及切换设备后的结果。
- [ ] **09　减少 CUDA 常驻 PCG 的标量回读。** 当前 cuBLAS 指针模式为主机端，迭代多次点积返回主机标量。参考[已有批量路径](plamatrix/src/sparse/iterative_solver.cu)，在设备保存迭代状态，按批报告收敛。**验收**　比较检查间隔 1、4、8、16 下的时间、首次收敛迭代、真实残差和异常。保留逐步记录历史的语义，收敛后不能继续修改解。
- [ ] **10　为 CUDA 常驻 SpMV 选择合适的核函数。** [residentSpmv](plamatrix/src/sparse/iterative_solver_resident.cu) 当前每线程处理一行。对比短行、长行、行长高度不均的 CSR 与现有 cuSPARSE 路径。**验收**　报告每秒处理非零元数、选择与初始化成本及完整求解时间。覆盖空行、重复结构及固定拓扑换值。
- [ ] **11　CPU 稀疏矩阵乘法并行化。** [sparse_ops_cpu.cpp](plamatrix/src/sparse/sparse_ops_cpu.cpp) 的通用 SpMV、SpMM 核心循环为串行。按非零元数量划分连续行段，对多右端项测试分块，保留小矩阵串行路径。**验收**　测单线程及多线程、1/4/16 个右端项、均匀和长尾行分布。行内运算顺序、别名检查及空矩阵语义保持一致。
- [ ] **12　复用 CPU 矩阵自由 Schur 求解的向量。** [block_schur_cpu_solver.h](plamatrix/src/optimization/block_schur_cpu_solver.h) 每次求解新建乘积、残差、预条件残差和方向向量。复用已有求解工作区，评估将残差更新和范数计算合并。**验收**　按同一 BA 问题的多轮阻尼重试统计分配量，检查初值已收敛、非正定退出和近零残差。
- [ ] **13　加速 BA 的小块消元与装配。** [block_schur.cpp](plamatrix/src/optimization/block_schur.cpp) 已包含 3 维消元块特化。先分开测量消元、约化右端项、预条件器构造、矩阵乘法和回代。优先并行独立块，存在共享相机写入时分区并按固定顺序合并。**验收**　测试短轨迹、长轨迹、高共享相机和退化场景。核对参数增量、代价变化、重投影误差和求解报告。
- [ ] **14　明确不同 Schur 求解器的适用范围。** [优化接口说明](plamatrix/docs/api/optimization.md) 已有矩阵自由、稠密、稀疏直接和 GPU 路径及部分拓扑缓存。比较相机数、连接度、填充量、拓扑复用率和显存预算对选型的影响。**验收**　输出可复现的选择表，分开测首次求解、仅数值变化、拓扑变化。显式指定后端时不得静默切换。
- [ ] **15　减少 Vulkan 常驻 PCG 的提交等待。** [iterative_solver_resident.cpp](plamatrix/src/vulkan/iterative_solver_resident.cpp) 的点积会提交等待并读取标量。评估复用[另一条 Vulkan 求解路径](plamatrix/src/vulkan/iterative_solver.cpp)的设备状态和命令批处理。**验收**　报告每轮提交、等待、状态读取次数与真实残差。分别验证 FP32、混合精度入口和设备不支持时的行为。
## P1–P2 · 稠密运算与点云

- [ ] **16　按矩阵形状调优 CPU GEMM。** [gemm_cpu.cpp](plamatrix/src/ops/gemm_cpu.cpp) 已有打包和 AVX2 路径，当前线程选择包含固定工作量门槛和 16 线程上限。测量瘦长、方阵、小批量重复调用和尾块，评估复用右矩阵打包缓冲区。**验收**　分别报告打包与计算时间、线程扩展性、标量与 AVX2 误差；仅在收益稳定时调整默认策略。
- [ ] **17　复用稠密输出并融合常见表达式。** [矩阵 API](plamatrix/docs/api/dense-matrix.md) 说明 CUDA 的 `noalias()` 乘法仍会分配结果，表达式逐节点执行。先复用同形、同设备、无重叠的目标，再测试 `a+b+c+d` 和带缩放的加法。**验收**　核对临时矩阵数量、启动次数、CPU 往返、端到端时间及舍入误差，测试视图、别名、跨设备和非连续布局。
- [ ] **18　点云批量小矩阵分解。** [small_matrix_dispatch.cu](plamatrix/src/ops/small_matrix_dispatch.cu) 和 [small_matrix_workspace.cu](plamatrix/src/ops/small_matrix_workspace.cu) 已支持部分批处理与工作区。用 PlaPoint 的法向估计及配准实际调用检查是否充分复用，测 3×3 协方差、小矩阵 SVD 和批量状态检查。**验收**　测每秒矩阵数、状态回读、法向角误差和 ICP 位姿误差。重根按子空间或重建验证，禁止逐元素强求唯一特征向量。
- [ ] **19　优化归约、分组和压缩的结果交接。** [grouping.cu](plamatrix/src/ops/grouping.cu) 的部分结果整理路径先读取有效长度，再分配紧凑输出并复制。对后续消费者支持容量与有效长度分离的写法，已有异步输出优先复用。**验收**　覆盖全空、全相同、全唯一和偏斜分布。结果顺序、实际长度、稳定性与错误传播不变。
- [ ] **20　校准后端选择和回退开销。** 依据[稠密后端基准](plamatrix/benchmark/dense_backend_benchmark.cpp)区分输入在主机、输入已驻留、输出需立即下载三种情况，测量结构化表达式、RowMajor 和轴向归约进入 CPU 的成本。**验收**　记录实际后端和传输字节，找出跨设备往返的具体调用链。仅为高频路径增加实现。

## 条件任务 · Tensor 依赖确定后再实施

[历史大图报告](plamatch/docs/SCALE_OPTIMIZATION.md) 与 [PlaMatrix 建议](plamatch/docs/PLAMATRIX_SCALE_RECOMMENDATIONS.md) 使用了包含 Tensor 的快照。以下是待复测的候选任务，不能据此推断当前主分支具备相同接口或耗时。

- [ ] **21　拆分匹配计时。** 在 [PlaMatch 匹配入口](plamatch/src/hct/plamatrix_matching.cpp) 分别计时准备、距离、前两名选择、互检或去重、局部过滤与结果回读。固定描述子，测试每图 2,000、4,000、10,000、40,000 行及不对称输入。**验收**　记录实际分组行数、过滤前后匹配数、峰值显存，并独立测完整像对。结合真实影像复核，不能用小图结果外推大图。
- [ ] **22　融合精确汉明距离与前两名选择。** [tensor_matching.cpp](plamatch/src/compute/tensor_matching.cpp) 已分块并可共用正反向距离。评估按块计算 XOR、位计数并在线保留两个最优项，减少中间张量。**验收**　与独立标量真值比对距离、索引、并列次序和双向结果，覆盖块边界及尾批。精确路径保持精确。
- [ ] **23　融合精确 L2 距离与前两名选择。** 以 128 维 SIFT 为主，避免展开完整三维差分张量。先比较直接差分累加和当前实现，再评估其他计算公式的数值影响。**验收**　重点检查极近邻、相同描述子、次近邻并列、比值阈值附近和双向一致性。近似索引单列召回率及几何内点，不能拿近似结果替代精确基准。
- [ ] **24　给局部一致性过滤提供通用近邻能力。** [tensor_local_filter.cpp](plamatch/src/hct/tensor_local_filter.cpp) 目前分块扫描两组二维点并取最多 10 个近邻。由 PlaMatch 定义过滤、邻域和几何规则；PlaMatrix 仅承担可复用的距离与选择运算。比较精确分块、空间索引和已有点云近邻能力。**验收**　统计建索引加查询总耗时，验证重复坐标、边界、稀疏与密集区域下的邻居集合、顺序和最终保留点。
- [ ] **25　优化长行有序直方图。** 以 8×32,768 和 8×80,000 输入、128 个桶为起点，对比长行与短行、均匀与热点桶。评估稳定分组后按桶保序累加。**验收**　对要求顺序的路径使用独立标量左折叠真值，覆盖重复桶、负数及抵消。短行已有快路径必须保留并复测。
- [ ] **26　评估 Tensor 视图、缓存和批处理。** 对实际选择的版本重新统计 `clone`、连续化、临时张量、短传输和主机等待；按调用频率选择融合链。**验收**　交替输入尺寸、尾批和多流下记录缓存命中、保留显存、活跃峰值和整链耗时。验证非连续视图、快照寿命、取消、异常及跨流读取。

## 怎么验收

| 场景 | 建议输入 | 性能指标 | 正确性指标 |
| --- | --- | --- | --- |
| 稠密分解与 GEMM | 3×3、9×9 小块，64–2048 方阵，高瘦和宽矩阵 | 时间、分配、传输、吞吐 | 相对重建误差、正交性、秩、异常 |
| 稀疏求解与 BA | 均匀及长尾 CSR，固定拓扑换值，增量改变拓扑 | 首求与复求、迭代数、装配、回代、显存 | 用原矩阵重算残差，核对终止原因、代价和重投影误差 |
| 点云 | 平面、近共线、重合点、真实点云 | 点每秒、工作区及同步次数 | 法向、位姿、配准误差 |
| 匹配 | 合成平移与噪声、真实航测及遥感影像 | 提取、匹配、完整像对、峰值显存 | 精确匹配索引与距离、几何内点、有真值时的召回率 |

**建议的起始验收规则**　同一机器和功耗设置下做 Release 对照，预热后交错采样。短任务建议每版至少 30 次，长任务先跑 5 次探索，样本不足时只列原始数据和中位数。以当前测试容差为底线。可以把目标场景中位耗时降低 10% 且其他关键场景回退不超过 5% 作为初筛标准，实际门槛应结合基线波动确定。资源安全和可复现性修复单独验收，无需承诺提速。

**现有入口**　通用基准用 `plamatrix_benchmark`，表达式用 `plamatrix_expression_benchmark`，稠密后端用 `plamatrix_dense_backend_benchmark`。可选 Eigen 对照需要启用对应选项及双精度。当前 `plamatrix_backend_compare` 和 `plamatrix_schur_backend_benchmark` 依赖启用 Vulkan，建议把通用 CPU/CUDA 场景拆出，让无 Vulkan 环境也可复测。具体选项见 [benchmark/CMakeLists.txt](plamatrix/benchmark/CMakeLists.txt) 和 [编译说明](plamatrix/docs/build.md)。
