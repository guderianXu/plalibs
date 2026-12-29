# Tensor 通用运算 API

本组接口对应 P0/P1/P2 的通用数学能力，供图像、体数据、特征描述等上层算法组合使用。
不引入特定特征检测流程。入口为 `<plamatrix/tensor.h>`、`<plamatrix/nn/functional.h>`，
线性求解使用 `<plamatrix/linalg.h>`。可运行示例见 [tensor-primitives.cpp](../examples/tensor-primitives.cpp)。

默认设备保持 CUDA → OpenCL → Vulkan → CPU；所有输入须在同一具体设备，结果留在该设备。
本组操作均同步返回，不提供 autograd 和 out 参数；`gather` 的 sparse_grad 参数仅为接口对齐，
不会改变前向结果。

未指定浮点类型时，Tensor 工厂、`defaultDevice()` 和 `isAvailable(device)` 使用
`kDefaultFloat`。启用 Float32 时默认为 Float32，仅启用 Float64 时默认为 Float64。
显式指定已禁用类型会在创建时被拒绝。安装包能力检查见[构建说明](../build.md#安装包能力和最低版本)。

## 接口与目录

| 优先级 | 已提供接口 | 公开位置 |
| --- | --- | --- |
| P0 | `nn::functional::pad`，constant/replicate/reflect/circular | `nn/{options,functional}/padding.h` |
| P0 | `Tensor::slice/narrow/select/unfold` | `tensor/tensor.h` |
| P0 | `stack/cat/arange` | `tensor/ops/indexing.h` |
| P0 | `add/sub/mul/div/neg/abs/clamp`，广播与算术运算符 | `tensor/ops/elementwise.h` |
| P0 | `sum/max/min` | `tensor/ops/reduction.h` |
| P0 | `where/isfinite/masked_fill`、`masked_fill_` | `tensor/ops/elementwise.h` |
| P1 | `index_select/gather`、`Tensor::scatter_add_` | `tensor/ops/indexing.h` |
| P1 | `sqrt/exp/sin/cos/atan2/floor/round/remainder` | `tensor/ops/elementwise.h` |
| P1 | `matmul` | `tensor/ops/matmul.h` |
| P1 | `kUInt8`/`kByte`、`kUInt16`，bitwise_xor/and/left_shift/right_shift | `core/scalar_type.h`、`tensor/ops/elementwise.h` |
| P2 | `linalg::solve_ex`，批量矩阵与逐矩阵 Int32 info | `linalg/solve.h` |

除 stack/cat/arange、where、all_in_range、nn functional 和 linalg 外，数值/索引操作均提供同名 Tensor 方法；
算术支持 Tensor/Tensor、Tensor/Scalar、Scalar/Tensor 的 `+ - * /` 及一元负号。
`add/sub` 的 alpha 默认为 1，整数结果要求 alpha 为整数。两个数值 Tensor 先确定共同类型，
再按该类型缩放第二项。例如 Int64 的 0 加上 UInt8 的 200 乘以 2，结果为 Int64 的 400。
相同宽度的整数运算仍按该宽度环绕。

## 切片、视图与窗口

```cpp
auto scale = volume.select(0, scale_index);   // 删除被选择的轴
auto region = image.narrow(-1, 8, 16);        // 保留轴，连续选取 16 个位置
auto even = image.slice(-1, 0, std::nullopt, 2);
auto blocks = image.unfold(-2, 4, 4).unfold(-2, 4, 4);
```

四种操作共享源存储；对非重叠视图的修改会反映到源 Tensor。维度支持负数，select/narrow 的起点支持
从末尾计数。slice 起止位置会截断到合法范围，end 不包含在结果中，省略 start/end 表示轴边界。
step 必须正，不实现负步长。非法维度、越界 select/narrow 抛出 `out_of_range`。
视图步长、偏移或窗口数超出 Index 表示范围时抛出 `overflow_error`。
空视图仍共享存储，类型匹配的 `data_ptr<T>()` 返回 `nullptr`，包括有步长切片末端的零长 narrow。

unfold 在被选轴位置放入窗口数 `(length-size)/step+1`，把窗口大小追加为最后一轴；窗口可重叠，
size 允许 0。标量 unfold(0,1,step) 得到一维长度 1，size=0 得到空一维 Tensor。
`clone/contiguous/to(copy=true)` 对重叠或有间隔布局物化为独立连续存储；稠密转置布局仍保留 stride。
`copy_`、scatter 和 masked_fill_ 的目标存在内部重叠时拒绝写入；常量 fill_/zero_ 可用于重叠窗口。

## 边界填充

```cpp
namespace F = plamatrix::nn::functional;
auto extended = F::pad(image, F::PadFuncOptions({2,2,2,2}).mode(plamatrix::kReplicate));
```

pad 按最后一轴开始解释 `(left,right,top,bottom,front,back)`。负数裁掉对应边，不能裁出输入范围。
constant 为默认模式，value 默认为 0，可处理任意 rank 的最后若干轴。
replicate 复制最近的有效边界值；reflect 镜像且不重复边界，正 padding 必须小于输入轴长度；
circular 循环取值，正 padding 不超过原轴长度。后两种模式同样独立可用。

非 constant 模式对应 1/2/3 个空间轴，输入 rank 为空间轴数+1 或+2，空间轴及其输出须非空。
只有 constant 接受非零 value。选项的 mode 同时接受 `kReplicate` 等枚举标签和字符串。
命名和参数顺序参考 [PyTorch pad](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.pad.html)。

CUDA 连续 CHW/NCHW 的二维 replicate 使用专用矩形分块内核，支持非零 offset、正填充和负裁剪，
按原 dtype 直接复制边界值。非连续布局、其他空间 rank/模式及超出内部快路径索引范围的输入
使用通用实现，公开尺寸和异常规则不变。首次调用前设置 `PLAMATRIX_TENSOR_DISABLE_FAST_PAD=1`
可用于性能/正确性对照；两条路径都同步返回。

## 组装、数值类型与广播

`cat(tensors, dim=0)` 拼接已有轴；`stack(tensors, dim=0)` 插入新轴。列表不能为空；stack 要求形状一致，
cat 要求除拼接轴以外一致，允许忽略长度为 0 的一维输入。输出是独立连续存储。

`arange(end, options)`、`arange(start,end,options)`、`arange(start,end,step,options)` 使用半开区间。
全整数参数默认 Int64，包含浮点参数时使用启用的默认浮点类型；显式 dtype 优先。
step 必须非零且方向与边界一致，整数 dtype 会先按整数解释三个参数；超大计数抛出 overflow_error。
整数标量与整数 arange 保留 2^53 以上精度，不经 double 计算计数。

广播按尾轴对齐，轴长度相同或其中之一为 1；0 与 1 广播仍为 0。
Tensor 混合类型按 Bool → UInt8 → UInt16 → Int32 → Int64 → Float32 → Float64 提升。
包裹的整数标量通常保持数值 Tensor 类型；浮点标量保持浮点输入类型，对整数输入使用默认浮点类型。
Bool 标量保持 Bool，普通整数标量与 Bool 输入运算会提升到 Int64。
`Scalar` 保存完整 Int64 或 double，不接受超出 Int64 范围的无符号整数。

CUDA 连续输入的同类型标量算术、位运算和非 Bool clamp 按值传入标量/边界，
不创建临时标量 Tensor；保留非零 offset、完整 Int64 精度、NaN 和整数环绕语义。
add/sub 的此路径要求 alpha 为合法的 1；整数 remainder、需要类型提升或非连续输入继续使用通用实现。
各算子仍同步返回、分配独立结果，连续调用不会自动合并为一个内核。
首次标量调用前设置 `PLAMATRIX_TENSOR_DISABLE_INLINE_SCALARS=1` 可对照原标量 Tensor 路径。

`div` 对整数输入进行浮点真除；sqrt/exp/sin/cos/atan2 的整数输入提升到默认浮点类型。
floor/round 保留输入数值类型。round 最接近的两个整数等距时取偶数，不依赖调用线程的舍入模式。
浮点 neg 翻转零的符号，abs 将两种零都转为正零。因此 `atan2(neg(+0), -1)` 返回 −π。
浮点 remainder 先求截断商对应的余数，非零时调整为与除数同号，零保留被除数的符号。
整数 remainder 的零除数报错，浮点除零按 IEEE 浮点规则产生 Inf/NaN。
clamp 支持只给 min 或 max，二者至少给一个；min>max 时有限输入均为 max，NaN 输入或边界传播 NaN。
Bool 不接受 sub/neg/abs 和移位；浮点不接受 bitwise 系列。

UInt8/UInt16 支持创建、from_blob、data_ptr、item、视图、拷贝和类型转换，元素分别为一字节/两字节。
UInt16 通过 `ScalarType::UInt16` / `kUInt16` 指定，不受浮点实例化开关控制。
UInt8/UInt16 整数写入/整数算术分别按低八位/低十六位截断，Int32/Int64 整数算术按相应位宽环绕；
浮点转换到 UInt8/UInt16 先向零截断再取相应低位，NaN/Inf 或无法安全转为 Int64 的浮点值报错。
Int32 同时作为 solve_ex 的 info 类型，别名为 kInt；Int64 的 kLong 别名保持。
这些整数类型与 Bool 一样不受浮点实例化开关控制。卷积/池化仍只接受浮点输入。

## 范围检查

`plamatrix::all_in_range(input, lower, upper)` 同步返回主机端 `bool`。
输入须是 CPU 或 CUDA 上的 Float32 或 Float64。上下界为有限的 double，端点包含在内，允许相等。
所有元素满足区间才返回 true。空张量返回 true，NaN 和无穷值使检查失败。
输入未定义、设备或类型不受支持、界限非有限或下界大于上界时抛出 `std::invalid_argument`。

```cpp
auto roi = image.narrow(0, 2, 32).narrow(1, 3, 64);
if (!plamatrix::all_in_range(roi, 0.0, 1.0))
    throw std::invalid_argument("expected normalized pixels");
```

二维输入支持非零偏移、行间距和转置。其余非连续输入可能在原设备整理。
CUDA 只读回一个 4 字节状态，接口能力宏为 `PLAMATRIX_TENSOR_RANGE_API`。

## 条件、归约与索引

```cpp
auto valid = input.isfinite().logical_and(input.gt(0));
auto safe = plamatrix::where(valid, input, 0);
auto [values, indices] = safe.max(-1, true);
auto energy = (safe * safe).sum(std::vector<plamatrix::Index>{-2,-1}, true);
```

where 的条件必须 Bool；条件与两分支共同广播，两分支允许 Tensor 或 Scalar。
masked_fill 的 mask 必须能广播到输入形状，结果保留输入 dtype；masked_fill_ 修改自身。
isfinite 返回同形状 Bool，整数/Bool 元素均为有限值。

sum 提供全局、单轴及多轴重载，可指定 dtype 和 keepdim；默认整数/Bool 输入累加到 Int64。
空 dims 表示所有轴；重复维度报错。空轴的 sum 是 0。
max/min 无维度时返回标量；指定 dim 时返回 `(values, Int64 indices)`，keepdim 默认 false。
索引相对于归约轴，相同值选首个，遇到 NaN 返回首个 NaN 的值和位置。空轴的 max/min 报错。
CPU 使用分块归约，CUDA 使用并行树形归约。浮点求和的结合顺序可能随后端、形状和并行划分变化，
结果不保证与串行逐项求和逐位相同；整数环绕、极值首索引和首个 NaN 的规则保持不变。
CUDA 归约工作区按上下文复用，最多保留 16 MiB；更大请求使用临时工作区。

### 可选顺序求和

`ordered_sum(input, dim, keepdim=false, initial=0.0)` 是独立的 PlaMatrix 扩展，自由函数入口位于
`tensor/ops/reduction.h`，也由 `<plamatrix/tensor.h>` 聚合。另有
`ordered_sum(input, dim, initial_tensor, keepdim=false)`，支持逐输出初值。

- 仅接受 Float32/Float64，输出同 dtype/设备；单个轴按逻辑索引 0、1、… 依次累加，支持负轴和非连续输入。
- 每个输出计算 `s = initial; s = round_dtype(s + x[j])`，不重排、不改用 double 累加，不并行拆分同一行。
  输出之间可并行；以默认的 round-to-nearest/ties-to-even 浮点环境为前提。
- 标量初值转换为输入 dtype；Tensor 初值必须同 dtype/设备，且为单元素或精确匹配输出 shape。
  无隐式 dtype 转换或一般广播。初值不会被修改；空轴原样返回初值，包括负零。
- NaN 参与加法时传播 NaN，payload/sign 不承诺一致；相反无穷相加产生 NaN。
  有符号零按逐次标量加法处理，例如初值 -0 与全 -0 项得到 -0，默认 +0 初值加 -0 得到 +0。
- 次正规数的保留/flush 行为沿用设备浮点能力，不承诺所有输入在所有设备间逐位一致。
  普通 `sum/matmul` 不获得该顺序保证；此接口只做加法，不融合调用方的乘法或改变 FMA 策略。
- 非法轴抛出 `out_of_range`，dtype/初值形状/设备错误抛出 `invalid_argument`；保持同步返回，无 autograd。

```cpp
auto totals = plamatrix::ordered_sum(cell_values, -1); // 每行从 +0 开始
auto terms = (left_samples + right_samples) * weights;
auto center = image * center_weight;
auto filtered = plamatrix::ordered_sum(terms, -1, center);
```

高斯例子中 terms 的最后一轴必须已按 k=1、2、… 排列；先左右相加再乘权重，中心项单独作为初值，
保留原表达式的舍入边界。它不是将任意卷积替换为 sum 的许可；调用方还需保留采样、边界与轴顺序。
可运行示例见 [tensor-ordered-sum.cpp](../examples/tensor-ordered-sum.cpp)。

CUDA 通用 stride/broadcast 路径对 rank≤8、至多 64 个 Index 的描述按 kernel 参数传递，
省去独立元数据 H2D；高 rank/大描述及 scatter 继续使用原路径。诊断环境变量
`PLAMATRIX_TENSOR_DISABLE_INLINE_METADATA=1` 在新进程强制上传路径，便于追踪与数值对照。
这不消除 kernel 参数传递，不改变完成、异常或临时张量生命周期契约。

index_select 使用一维或标量 Int64 index，在指定轴选择位置；输出替换该轴长度。
gather 使用同 rank 的 Int64 index，输出形状等于 index；非选择轴的 index 大小不得超过输入。
空 index 返回对应空输出。索引不广播，负索引和越界索引报错；select 与 slice 的负数规则不适用于 gather。
标量 index_select 要求恰好一个 0 索引并返回独立标量；标量 gather 接受标量或一维 index，输出遵循 index 形状。
CPU/CUDA 的连续输入使用专用 gather/index_select 路径：当 gather 的 index 连续且非索引轴大小与输入相等时，
按外层、索引轴、内层直接寻址，免去逐元素通用 stride 遍历和 CUDA 元数据上传。
index_select 的索引向量可有步长；所有连续视图保留存储偏移。其他布局仍走通用路径，索引校验不省略。
CUDA 的上述公开快路径把范围检查合进读取内核：非法项不会读取源地址，调用完成时检查错误状态并抛错，
只在校验成功后返回新输出；空输出继续单独检查索引。输入和已有目标不受失败调用影响。
支持主机映射和 UVA 时，CUDA 索引检查使用最多 4096 个独占状态槽（16 KiB 固定页主机内存）：
CPU 在启动前清活动槽，非法项在块内汇总，由该块唯一线程写自己的槽并执行系统 fence。
CPU 等待流完成后才读活动槽，不与 GPU 并发访问，不在映射主机内存上使用原子操作；有效调用无需状态 D2H。
不支持映射时保留 4 byte 设备状态及 D2H 检查。首次索引检查前设置
`PLAMATRIX_TENSOR_DISABLE_MAPPED_STATUS=1` 可验证复制状态路径，不关闭范围检查。
页锁定的物理粒度由驱动决定，不更改调用方的 CUDA device flags。
同步规则参考 [NVIDIA 映射主机内存](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html)。

scatter_add_ 要求 self/src 同 dtype、同 rank，index 为同 rank Int64；index 各轴大小不超过 src，
非累加轴不超过 self。每个 src 位置按 index 映射并累加，重复索引不会覆盖。
空 index 直接返回自身。src 与 self 共享存储时，计算完独立结果后再写回，避免读取被覆盖的数据。
CPU 按分组单次遍历源项；CUDA 在最多 256 桶时按 warp 的相等索引分组，其他 GPU 路径逐目标扫描。
所有路径均保持重复索引的源顺序，包括跨 warp tile 的浮点舍入顺序；GPU 长 index 仍可能较慢，
没有使用浮点原子散射。规则参考 [scatter_add_](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.scatter_add_.html)。
CPU 范围校验使用单次扫描；CUDA 单独扫描或与连续索引读取合并，按上述映射状态或 4 byte 复制状态检查，
不下载完整索引，发现非法索引时不写回 self。
最多 256 桶时，若 index 连续且 self 与 src/index 分别属于不同的自有分配，CUDA 先在设备完整校验
Int64 索引，再在同 stream 上由全局错误标志控制直方图内核原位更新 self；有错则整个内核不写入。
该路径省去临时结果及复制，保留非重叠目标的 offset/stride。连续末轴且非累加轴大小全部相等时，
直接按行寻址，不上传通用元数据；完整校验后，桶编号才可安全转为 32 位匹配键。
稠密原位调用也不构造未用的 stride 元数据；连续目标省去重叠检查中的轴排序，直接引用目标避免一次形状/步长副本。
原位路径在每个 Context 中复用独立的 4 byte 设备错误字和主机调用代次，只在首次及代次回绕时清零设备错误字。
索引校验写入本次失败代次，后续内核仅在错误字等于本次代次时禁止写入；设备错误字与 gather/类型转换状态分开。
独立结果及条件写回路径继续逐次清零 0/1 状态。完整校验、同步返回、源顺序及失败时目标不变的语义保持。
首次调用前设置 `PLAMATRIX_TENSOR_DISABLE_SCATTER_EPOCH=1` 可验证逐次清零路径，
`PLAMATRIX_TENSOR_DISABLE_SCATTER_FRONTEND=1` 可验证原通用元数据构造和重叠检查。
上述连续末轴原位路径在每行 256–1024 项、16–256 桶时优先使用块内稳定计数分桶。
行长超过 512 时，8 字节 dtype 限制至 64 桶，其余 dtype 限制至 128 桶；此时桶数超过 64 还要求至少 32 行。
warp 内相同桶的成员掩码、各 tile 的计数前缀及桶间前缀共同确定每个源项的稳定位置，
把值原样排入连续共享内存，再由每桶按原始源顺序逐项加上 self；仅索引计数并行，不改变浮点舍入次序。
工作区为固定块内暂存，加上 `sizeof(unsigned) * bins * ceil(length / 32)` 字节的共享计数表，
不分配全局分桶输出缓冲，不传回主机操作数；完整索引校验和末尾状态检查保持。
不满足计数路径条件时，每行 512–1024 项、16–256 桶可使用 CUB 块内稳定基数排序，其余使用 warp 分组。
两种分桶路径都原样移动 NaN/Inf 等源值，填充项不参与累加。
首次适用调用前设置 `PLAMATRIX_TENSOR_DISABLE_COUNTING_SCATTER=1` 可保留原稳定排序或 warp 路径；
再设置 `PLAMATRIX_TENSOR_DISABLE_SORTED_SCATTER=1` 可保留原位 warp 路径。
基数排序的稳定性说明见 [CUB BlockRadixSort](https://nvidia.github.io/cccl/unstable/cub/api/classcub_1_1BlockRadixSort.html#stability)。
其他布局、共享存储或 borrowed 包装继续在直方图中合并索引校验、写独立结果，再接续条件写回内核。
两条路径都在计算阶段末尾同步并检查状态；非法索引不会造成部分 self 更新，输入别名保留原始读取语义。
首次小桶调用前设置 `PLAMATRIX_TENSOR_DISABLE_DIRECT_SCATTER=1` 可验证独立结果路径；
首次使用该路径前设置 `PLAMATRIX_TENSOR_DISABLE_FUSED_SCATTER=1` 可验证原分阶段实现，校验与累加顺序相同。

UInt8 的 popcount 可组合查表与归约：`lut.index_select(0, bitwise_xor(a,b).to(kInt64)).sum()`。
bitwise_xor/and 支持 Bool 和整数，移位要求整数。对于越界或负移位量，本库明确返回 0；
有符号负数右移返回 -1。PyTorch 对这类非法移位量不保证可移植结果。
参考 [bitwise_xor](https://docs.pytorch.org/docs/stable/generated/torch.bitwise_xor.html)。

## 矩阵乘法与批量求解

`matmul(input, other)` / `input.matmul(other)` 接受同 dtype 的非 Bool 数值 Tensor。
支持向量点积、矩阵×向量、向量×矩阵以及矩阵乘法；前导 batch 轴广播，收缩轴必须相等。
点积返回标量，空收缩轴输出零。不自动提升不同 dtype。
CPU 和 CUDA 的浮点路径把步长固定的连续批次合并处理，部分广播会拆成多段。
矩阵轴非连续时先在原设备打包，零步长的批次轴只需打包一次。CUDA 使用 cuBLAS strided-batched。
CPU 复用每个工作线程的打包缓冲区。按行主序计算 `C=A*B` 时，底层以列主序计算 `Cᵀ=Bᵀ*Aᵀ`，
所以广播的 A 可以共享一份只读打包数据。批次工作量较大时采用 OpenMP 静态调度，
在已有 OpenMP 并行区内保持串行。整数及 portable 路径继续使用通用 stride 内核。

```cpp
auto [result, info] = plamatrix::linalg::solve_ex(A, B, true, false);
// info.shape == 广播后的 batch 形状，info.dtype == kInt32。
```

A 为 `(*,n,n)` 的浮点方阵，B 同 dtype；B 为一维 `(n)` 或矩阵 `(*,n,nrhs)`，batch 轴广播。
left=false 求 `X*A=B`，B 须为 `(*,nrhs,n)` 矩阵。支持批量 3×3，也支持一般 n 和多 RHS。
使用带部分选主元的 LU/消元；每个矩阵独立返回 info：0 成功，正数 k 表示第 k 个 U 对角元为零。
奇异系统的 result 不保证有效，应根据 info 屏蔽；输入非有限时应先用 isfinite 检查。
check_errors=true 会检查 info 并在失败时抛出 runtime_error，false 保留逐矩阵状态。
本节常规 Tensor 操作仍同步返回，与 [PyTorch solve_ex](https://docs.pytorch.org/docs/stable/generated/torch.linalg.solve_ex.html)
在 check_errors=false 下的异步 CUDA 行为存在差异。

- CUDA 在 n ≤ 8 时保留每个系统一个工作项的消元路径，包括 PlaMatch 精定位的 3×3 系统。
  9 至 64 阶使用 cuBLAS 批量 LU，更大的系统在同一流上复用 cuSOLVER 的 LU 工作区。
  两者都用 cuBLAS 批量回代，每批至多 65535 个系统。右端列数超出库接口范围时使用通用内核。
- CPU 对较大批次的独立系统使用 OpenMP。CPU 和 CUDA 在 n ≥ 9 且 A 只有一个矩阵、
  合并后的右端列数可用 Int32 表示时，将广播批次的右端拼接起来，只分解一次，再展开 info。
  部分广播按独立系统处理。即使右端有零列，仍进行分解以返回奇异状态。
- 求解使用私有副本，保留传入的 A 和 B。不同后端的浮点消元顺序可能不同，请用残差评估解的精度。

## CUDA 内存与并发统计

包含 `<plamatrix/tensor/cuda_retention.h>` 后可用 `plamatrix::ScopedCudaRetention keep(device, bytes)` 临时提高该设备私有 Tensor 池的空闲页释放阈值。它不会预分配或限制活动张量。并发或嵌套请求取最大值，下限为默认 128 MiB。作用域结束后恢复阈值，超额空闲页在下次同步时可回收。池被禁用时无效果。参数须为可用 CUDA 设备，非 CUDA 设备抛出 `invalid_argument`。

```cpp
const plamatrix::Device device(plamatrix::kCUDA, 0);
auto stats = plamatrix::cudaMemoryStats(device);
const double hit_rate = stats.cacheHitRate();
plamatrix::trimCudaMemory(device);
```

两个接口都要求具体的 CUDA 设备，省略参数时使用 0 号卡。统计按 Tensor 设备上下文累计，
在上下文锁内取得一致快照。首次创建池前 `poolEnabled` 为 false。无 CUDA 时调用会报告后端不可用。

- `activeBytes` 和 `peakActiveBytes` 是存活的自有存储请求字节及历史峰值，含原有对齐填充，不计容量分桶产生的额外空间。
  视图共享存储只计一次，借用内存、算子临时工作区和外部 CUDA 分配不计入。
- `cachedBytes` 是可复用缓存保留的块大小总和，部分块可能仍在等待事件。
  `reservedBytes` 是 CUDA 私有池保留的页，包含部分活动和缓存空间，三项不能相加。
- `allocations` 记录成功的非空自有分配请求，`cacheHits` 记录直接复用缓存块的次数。
  `cacheHitRate()` 在无请求时返回 0。`evictions` 统计移出缓存的块，包括手动清理。
  `trims` 记录执行的池清理，`retries` 统计分配失败后清理并重试的次数。
- `lockContentions` 和 `lockWaitNanoseconds` 只记录存储与算子争用 Tensor 上下文锁的次数和累计等待时间。
  读取统计本身不会增加计数。多线程等待允许重叠，累计时间可能大于墙钟时间。

`trimCudaMemory` 等待上下文工作完成、清理缓存并请求驱动释放空闲页，保留活动存储和历史统计。
诊断显存增长时建议对比多个循环结束时的活动量和缓存量，再在批次边界按需清理。

## 后端、构建和验证

CPU、CUDA、OpenCL 与 Vulkan 均有设备实现；Float64 适用于启用且支持该精度的 CPU/CUDA/OpenCL，
Vulkan 保持 Float32 浮点限制。广播和非连续的同设备/同 dtype 物化使用 stride 内核，
不下载操作数；同设备跨 dtype 的 to()/copy_ 使用 CUDA/OpenCL/Vulkan 转换内核，保留广播和视图语义。
浮点转 Int64/Int32/UInt8/UInt16 先在设备校验有限性及范围；失败抛出 out_of_range，目标保持原值。
CUDA 的 copy_ 将完整校验和条件转换排入同一 stream，仅在末尾同步；转换内核在任何写入前检查设备错误标志。
CUDA to() 的新分配输出尚未对调用方可见，可用单个内核逐元素校验并转换；发现非法值时同步抛错并丢弃新输出，
输入保持不变。非法值不执行整数转换，失败后的状态缓冲可继续复用，不改变 copy_ 的目标原子性。
范围边界是源类型可精确表示的 2^31/2^63；检查使用源浮点精度的有序比较，同时排除 NaN/Inf。
支持映射主机内存时复用每块独占的状态槽，否则回读四字节状态；OpenCL/Vulkan 仍先回读状态再提交转换。
CUDA 按源/目标 dtype 专门化转换；匹配的紧凑 stride 排列直接遍历物理存储，保留非零 offset，
广播或其他布局使用通用 stride 寻址。无需范围校验的转换不分配或清零错误状态。
首次转换前设置 `PLAMATRIX_TENSOR_DISABLE_FAST_CAST=1` 可对照原分阶段 CUDA 实现。
设置 `PLAMATRIX_TENSOR_DISABLE_FRESH_CAST=1` 只关闭新输出的融合校验转换，保留其他快速转换路径。
Bool 转换按非零判断，NaN 为 true。
显式跨设备转换仍可能通过主机中转；non_blocking 仍允许同步完成。
OpenCL/Vulkan 索引合法性通过设备 min/max 归约检查并读取两个标量；CPU/CUDA 使用上述扫描/合并检查，
不会下载完整索引表。

Vulkan 按 shaderInt64 能力选择原生 Int64 或双 uint32 运算，后者保持完整 64 位整数精度，
包含进位、乘法、符号比较、移位和余数；Int64 转 Float32 使用最近偶数舍入，不先转低精度中间值。
转换 shader 不依赖 shaderInt64。缺少特性时不会下载操作数或在 CPU 计算。
原生通用路径保留 uint32 字节偏移检查；兼容路径和转换路径还要求元素数、元数据、
参数及按输出坐标计算的各槽地址上界不超过 INT32_MAX/4（536870911），预留坐标差/反射计算空间。
超出范围明确抛出 overflow_error，不静默窄化或回退主机。Vulkan Float64 仍不支持。
需部署 `ops_tensor_0/2/3/4/5/6.spv`、`ops_tensor_32_0/2/3/4/5/6.spv` 与 `ops_tensor_cast.spv`。
不增加构建开关；变更了 Tensor/运行时内部布局，消费目标需要一起重编译。

```bash
cmake --build build --target plamatrix_tensor_tests tensor_primitives_example
ctest --test-dir build --output-on-failure -R Primitives
```

单测为 `test/unit/tensor/primitives_test.cpp`，覆盖别名、重叠窗口、非连续物化、广播、空输入、
半值取偶、NaN、重复索引、字节位运算、2^53 以上整数、batch matmul 和逐矩阵 info。
`generate_primitives_reference.py` 使用 PyTorch seed 173 生成 5×5 多 RHS 求解参考，
只写同目录的 `primitives_reference.h`，无需改动 `test/reference/*.bin`；普通构建无需安装 PyTorch。

`residency_test.cpp` 对照 CPU 验证启用的 dtype 两两转换、非连续广播目标、空视图、越界原子性、
随机 Int64 算术/位运算和浮点舍入；内部 Context 的 host_download_bytes 记录 Storage 数据下载，
断言执行阶段没有操作数下载。设备校验状态使用独立小缓冲；remainder 零除检查仍读取八字节计数。
`cuda_cast_test.cpp` 另外覆盖紧凑转置、源/目标 offset，以及超过状态块数的大输入末尾越界；
连续/有间隔目标均保持全量原值，失败后可复用状态缓冲继续转换。
CTest 的 `TensorVulkanNoInt64` 在新进程中设置 PLAMATRIX_VULKAN_DISABLE_SHADER_INT64=1，
同时检查实际设备特性已关闭，覆盖不依赖 Int64 capability 的 shader。

## 二维图像算子

单独包含 `<plamatrix/tensor/ops/image_filters.h>`，见[使用示例](../examples/image-filters.cpp)。输入为 CPU 或 CUDA 上的 Float32 或 Float64 二维图像，支持非连续视图。

- `symmetric_filter2d(image, weights)` 先沿 X 再沿 Y 滤波，边界复制。传入 1 至 33 个有限系数，首项对应中心，后续按距离递增分别乘左右或上下像素之和。调用者负责归一化。结果与输入同形。
- `symmetric_filter2d_chain(image, weights)` 的 `weights` 为系数表，每一组系数作用于前一层的输出。返回按滤波顺序排列的所有结果，不含输入。空表返回空向量。每层的类型、舍入顺序、边界及异常条件与单次 `symmetric_filter2d` 一致。CUDA 在返回前统一等待。可用 `PLAMATRIX_TENSOR_FILTER_CHAIN_API` 检测支持情况。
- `gradient_histogram36(image, frames, multiplier, max_radius)` 接受与图像同设备、同类型的 [N,3] 数据，每行是 x、y、尺度。中心向下取整，标准差为尺度乘正系数 multiplier，圆形半径为标准差的三倍四舍五入后截到 max_radius（0 至 20）。中心差分以向上为正 Y，角度加 π 后取最近的 10° 桶并循环。输出 [N,36] 为按高斯权重累加的梯度幅值。无效点或窗口超出差分边界时对应行全零。

## 多层响应和二进制描述子

包含 `<plamatrix/tensor/ops/image_descriptors.h>`。两个接口支持 CPU 和 CUDA Float32，允许非连续视图，输入须在同一设备。

- `laplacian_stack(images, gains)` 对 1 到 8 张同形二维图像分别计算增益乘以四倍中心值依次减去左、右、上、下像素后的差值。增益必须有限且每层一个。返回 [层数, 高, 宽]，最外圈为零。
- `mldb498(image, frames)` 每行输入为 x、y、尺度、弧度角。按负角旋转，以 1.1 倍尺度采样，按四舍五入的尺度取差分间距。比较 5、9、16 个区域的强度和两路旋转梯度之和，按层、通道、区域对排列。返回 UInt8 [N,64]，低位优先，末尾 14 位补零。中心超界、尺度无效、梯度间距过大或角度非有限时返回零行。

## 方向峰和极值精定位

包含 `<plamatrix/tensor/ops/image_keypoints.h>`，支持 CPU、CUDA Float32 和非连续视图。

- `orientation_peaks36(histogram)` 对 [N,36] 方向直方图执行两次环形平滑。只保留正值、严格高于左右相邻桶且达到行最大值 80% 的峰，按桶序最多保留 10 个。返回同形 Bool 掩码和 Float32 弧度角。二次插值后按 36 桶循环并减去 π，未选位置为零。
- `hct_extrema(volume, octave)` 接受 [5,H,W] 响应体和非负组号。按 2×2×2 块选极值，保留通过三维二次拟合、曲率和边界检查的点。输出 [N,9] 按列为 x、y、尺度、方向、响应、层、组、极性、方向桶。方向和方向桶初值为零，坐标包括半像素中心偏移。
- `hct_laplacian_extrema(images, gains, octave)` 接受五张同形、同设备的 Float32 图像、五个有限增益和非负组号。结果等同于 `hct_extrema(laplacian_stack(images, gains), octave)`，CUDA 按图块生成响应并直接提取候选。可用 `PLAMATRIX_TENSOR_HCT_LAPLACIAN_API` 检测支持情况。

## HCT 空间筛选和跨层计算

以下接口均支持 CPU 和 CUDA Float32，接受非连续视图。`points` 采用上文 `hct_extrema` 的 [N,9] 布局。见[可运行示例](../examples/image-filters.cpp)。

- 包含 `<plamatrix/tensor/ops/hct_selection.h>` 后可调用 `hct_spatial_indices(points, limit, width, height, source_scale, oriented)`。返回按输入行号递增排列的 Int64 一维索引。上限为零或不少于 N 时直接返回全部行。其余情况将点映射到原图网格，各格平分配额，用不完的名额分给未满的格子，余数按行优先分配。格内依次按响应、原图尺度、正极性、组、层、y、x 降序比较，`oriented` 为真时再比较角度，最终按输入行号打破并列。无效组号、非有限的几何或排序字段及无效网格索引在筛选时被忽略。上限须非负，原图宽高及源尺度须为正，源尺度放大 32 倍后须有限。实际筛选超过 Int32 行数上限时抛出 `overflow_error`。
- 包含 `<plamatrix/tensor/ops/hct_pyramid.h>` 后可调用 `hct_pyramid_histogram36(planes, points)` 及 `hct_pyramid_mldb498(planes, points)`。传入 1 到 6 组非空二维图像，每组依次放入第 1、2、3 层。同组尺寸一致，所有输入设备相同。按每行的组号和层号选取图像，返回原行序的 Float32 [N,36] 方向直方图或 UInt8 [N,64] 描述子，组号或层号无效时该行全零。直方图的高斯标准差为 1.5 倍尺度，最大半径为 20。描述子的方向取自第 4 列。

## 引导 HCT

包含 `<plamatrix/tensor/ops/hct_guided.h>`。支持 CPU 和 CUDA，同一调用的所有输入须在同一设备上，允许非连续视图。见[图像算子示例](../examples/image-filters.cpp)。

- `hct_guided_spatial_indices(points, response_limit, scale_limit, width, height, source_scale, oriented)` 沿用 `hct_spatial_indices` 的 Float32 [N,9] 布局、网格配额和输出行序。两项上限都必须为正，总和溢出抛出 `overflow_error`。每格先按响应选取 `floor(格配额 × 响应占比)` 行，再按尺度从未入选行中补足配额。比例和乘法均使用 Float32。返回 Int64 一维行号。
- `hct_guided_search(queries, targets, ranges, ratio)` 接受 UInt8 [N,64]、UInt8 [M,64] 和 Int32 [N,6]。每个查询的六个整数依次给出三个有序、不相交的半开区间，空区间忽略。返回 Int32 [N,3]，依次为目标行号、最近和次近汉明距离。区间非法、候选少于 256 或未通过 `best < ratio * second` 时返回 `(-1,513,513)`。比值须在 (0,1) 内。形状、类型、设备或比值不合法时抛出 `invalid_argument`，目标行数超过 Int32 范围时抛出 `overflow_error`。

- `hct_guided_grid_search(queries, targets, codes, offsets, sums, grid, ratio)` 复用上述描述子、比值和返回格式。`HctGuidedGrid` 指定源列数和步长、目标列数、行数、步长、目标影像宽高及行主序单应矩阵。两端网格行优先，每端最多一千万格。Int32 [N] 的查询编码为源格号 × 2 加极性位（正为 1）。Int32 [2T+1] 是先负后正的 T 个目标格的两组连续行偏移，末值为目标行数。Float32 [C,4] 是每个源格的目标横纵坐标之和、种子数和等距偏好。偏好为从 1 开始的源格号，0 表示行序优先。每格先找半径 4 格内最近的非空源格，以均值预测。没有邻格时将源格中心按单应矩阵投影，全零矩阵关闭该回退。越界投影、编码非法、区间无效或不足 256 个候选均不匹配。无效网格和张量参数抛出 `invalid_argument`。

- `hct_guided_grid_pair(first, second, ratio)` 使用两份 `HctGuidedSide`，依次给出本图描述子、源格编码、本图目标偏移、指向另一图的种子统计与网格参数。结果为 Int32 [N+M,3]，前 N 行为正向，其余为反向。参数检查和单方向相同。CUDA 在同一条流上复用窗口工作区，双向查询完成后同步一次。

## HCT 匹配与邻域筛选

单独包含 `<plamatrix/tensor/ops/hct_matching.h>`。所有张量放在同一 CPU 或 CUDA 设备上，支持非连续视图。见[使用示例](../examples/image-filters.cpp)。

- `hct_match_candidates(detector_a, source_a, detector_b, source_b, groups, ratio)` 读取两端的 Int64 一维检测点标识和规范行号。每个 `HctMatchGroup` 依次提供两端的原始行号映射、正向距离与索引、反向距离与索引。映射各至少两行。后四个张量对应 `TensorStream::nearest2(..., DistanceMetric::Hamming, true).wait()` 的四个 Int64 双列结果。近邻索引按各自组内行号解释。
- 最多输入两个极性组。各方向独立执行 Float32 严格比值检验 `best < next * ratio`，仅保留恰好被一个通过检验的查询选中的目标。`directional_count` 为此时的总行数。按检测点对去重时优先较小距离，再依次按组的输入顺序、正向优先、查询行号破除并列。输出按两端规范行号排序。Int64 `pairs[M,4]` 的前两列为规范行号，后两列为获胜描述子行号。Float32 `quality[M,2]` 给出获胜方向的距离及比值。
- 空组列表返回空结果。比值必须严格介于 0 和 1，距离非负且按升序排列，组内近邻索引、行号映射及映射用到的规范行号须在界内。非法输入抛出 `invalid_argument`。各组两端行数之和超过 `INT_MAX` 时抛出 `overflow_error`。
- `hct_local_mask(da, ia, db, ib, ra2, rb2)` 接受两端分别通过 `nearest_xy(xy, xy, min(10, N))` 得到的 Float32 平方距离和 Int64 行号，形状均为 [N,min(10,N)]。前五名的距离上限取本侧第 5 名平方距离的上中位数乘 4，余下名次分别使用非负平方半径 `ra2` 和 `rb2`。等于上限也接受。返回 Bool [N]，保留至少三个共同邻居的行，N 不超过 7 时全为假。形状、类型、设备或半径不合法时抛出 `invalid_argument`。

## CPU 与 CUDA 间的连续传输

对无偏移、覆盖整个存储的连续 Tensor，保持 dtype 的 `to()` 直接在主机和设备存储之间同步复制。返回的 Tensor 拥有独立存储，调用结束后可复用源缓冲区。局部视图及类型转换继续按逻辑元素复制。
