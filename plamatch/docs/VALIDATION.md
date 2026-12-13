# 本轮实现与验证记录

2026-10-29 后续：顺序归约接入的 CPU/CUDA/Vulkan 测试、重复性和产物位置见
[PlaMatrix 顺序归约接入](ORDERED_REDUCTION.md#已验证范围)。此前轮次结果按历史保留。

日期：2026-10-28。原生环境：Windows x64、MSVC 19.44、VS2022 生成器、C++20。只报告实际执行结果。

**当前大图优化见第 15 节，PlaMatrix 前轮优化复核见第 14 节，前轮 CUDA 诊断/优化见第 12–13 节，Tensor 数值阶段迁移见第 10 节，此前 Vulkan 小图优化见第 11 节。** 各节按原验证阶段保留，不将历史构建或性能结论当作当前状态。

## 1. 构建和测试

以下命令均在 PlaMatch 根目录执行，配置、构建和测试通过：

```powershell
cmake --preset windows-msvc-release
cmake --build --preset windows-msvc-release --parallel 3
ctest --preset windows-msvc-release

cmake --preset windows-plamatrix-release
cmake --build --preset windows-plamatrix-release --parallel 3
ctest --preset windows-plamatrix-release

cmake --preset windows-msvc-asan
cmake --build --preset windows-msvc-asan --parallel 3
ctest --preset windows-msvc-asan
```

| 配置 | 构建 | CTest | 边界 |
|---|---|---|---|
| Windows MSVC Release | 通过 | 4/4 通过 | CPU 独立库与 CLI |
| Windows PlaMatrix Release | 通过 | 4/4 通过 | PlaMatrix 公开 Matrix API，关闭所有 GPU 后端 |
| Windows MSVC AddressSanitizer | 通过 | 4/4 通过 | RelWithDebInfo，未报告内存访问错误 |

四个 CTest 分别为 PlaMatchAlgorithms、PlaMatchBoundaries、PlaMatchCodecs、PlaMatchCommonFormats。PlaMatrix 本身已有的 OpenMP 选项覆盖/子句提示（D9025/C4849）以及 Matrix 模板的 C4127 警告可在集成构建出现；本次未修改 PlaMatrix 源码来消除它们。

## 2. 具体结果

| 测试 | 结果 |
|---|---|
| HCT 合成平移 | 特征 188；104/104 对位移误差小于 1 px |
| SIFT 合成平移 | 特征 213；175/177 对位移误差小于 1 px |
| SIFT 90° 旋转 | 181/182 对坐标误差小于 1 px |
| SIFT 缩小 2 倍 | 110/110 对映射回原图误差小于 2 px |
| PlaMatrix SIFT matcher | 与 CPU 合成平移夹具的最终匹配行身份一致 |
| PlaMatrix HCT matcher | 1030 行、双极性、128/512 跨块；与整数汉明距离穷举真值一致，验证 ratio/歧义与目标唯一性 |
| PNG | 156 组基础/交错/过滤/DEFLATE 组合逐字节一致，另验证中文路径 |
| JPEG | 64 组与 Pillow/libjpeg 对照；最差平均绝对通道误差 0.3425（RGB8） |
| CLI PNG → JPEG 匹配 | HCT 106/107、SIFT 176/178 对位移误差小于 1.5 px |
| TIFF | 47 个正常编码/布局用例；Pillow/libtiff 与 tifffile/独立手工字节流对照，包含 LZW/Deflate/PackBits/JPEG、16-bit、大小端、Classic/BigTIFF、tile/strip、planar、整数 predictor、首页选择 |
| BMP | 11 个正常用例；常见像素深度、上下方向、CORE DIB、565 bitfields、RLE4/RLE8 |
| PBM/PGM/PPM | 19 个正常用例；P1–P6、maxval 15/255/4095/65535、CRLF/注释、二进制 raster 以空白/# 起始 |
| 16-bit 灰度 | TIFF/PGM/PPM 直接 float 对照；503/504 等会落在同一个 RGB8 灰度的样本仍能区分 |
| CLI TIFF → BMP/PGM 匹配 | HCT/SIFT 均通过已知平移正确率门槛，同像素不同容器输出匹配行完全一致 |
| 失败与边界 | CRC/Adler、解压长度、非法 filter、截断、随机输入、不支持 CMYK、解码限额、取消、非法 GPU 请求等拒绝用例通过 |
| 依赖门禁 | 40 个库源/头文件检查通过，无外部解码器（含 libtiff）、OpenCV、直接 GPU SDK 或 PlaMatrix 私有头 |

以上是固定合成输入和解码夹具，不是性能基准或真实行星影像精度结论。JPEG 允许与参考解码器存在舍入和上采样差异，不宣称逐像素相同。

## 3. 安装与外部消费者

CPU 和可选 PlaMatrix 两套安装均成功，`tests/consumer` 使用安装后的 `find_package(PlaMatch CONFIG REQUIRED)` 编译链接，覆盖 HCT/SIFT 与新增 `decodeGrayImage()`，InstalledConsumer 测试均为 1/1 通过。CPU 复验方式：

```powershell
cmake --install build/windows-msvc-release --config Release --prefix build/tmp/hct-sift/install
cmake --preset windows-msvc-release -S tests/consumer
Push-Location tests/consumer
cmake --build --preset windows-msvc-release --parallel 2
ctest --preset windows-msvc-release
Pop-Location
```

PlaMatrix 安装使用 `build/windows-plamatrix-release` 和 `build/tmp/hct-sift/install-matrix`，消费者使用同目录的 `windows-plamatrix-release` preset。该安装包含本地构建的 PlaMatrix 依赖及其 CMake 包。

## 4. 静态和文档检查

- 所有新增 C++ 源/头按上层 `.clang-format` 格式化，`clang-format --dry-run --Werror` 通过。
- 本轮修改的 `test_common_formats.py`、`test_boundaries.py` 通过仓库 `.venv` 的 `python -m py_compile`；字节码临时输出指定到本任务 build/tmp 路径。`test_codecs.py` 延用上一轮已通过检查的版本。
- 新文件逐个用 `git diff --no-index --check` 检查，上层架构补充用 `git diff --check` 检查；内部文档链接检查通过。

## 5. 未验证与后续

Linux/GCC、Apple Clang、动态库分发以及真实 GPU 执行没有验证。HCT/SIFT matcher 已有公开 Matrix Auto 路径，但实际设备无法由公开接口确认；显式 GPU 请求会失败，提取阶段也仍在 CPU。具体扩展要求见 [PlaMatrix 需求](PLAMATRIX_REQUIREMENTS.md)。

没有运行原“对齐照片”工程的全量回放，也没有执行 PlaScan 全工程测试：本次库未接入宿主生产构建。后续替换宿主前仍需原算法差分、`.pimatch` 身份/缓存测试、真实数据评估和对应平台门禁。

未执行 commit、push、分支、tag 或 Release 操作。正式构建与 CTest 日志保留在 `build/<preset>/`。

本次清理命令被自动审批拒绝，工具只返回 `blocked by policy`，未提供更具体原因。因此一次性抽取脚本、测试安装/消费者和 Python cache 保留在 `build/tmp/hct-sift/`，另有本次生成的 `tests/__pycache__/test_codecs.cpython-312.pyc`。解码夹具的运行子目录已由测试脚本自动清理。保留内容不是发布资源，未绕过审批换工具删除。

普通格式扩展这一轮的独立清理也被自动审批以 `blocked by policy` 拦截。`build/tmp/common-formats/` 保留四个 BMP 方向排查输入/输出、Python 编译缓存及空的 codec-tests 父目录；测试生成的逐用例目录已自动清理。已核对无匹配、编译或测试进程占用，但没有绕过拒绝删除该目录。安装消费者沿用并刷新前轮 `build/tmp/hct-sift/` 的安装与构建树。

## 6. PlaMatrix 新 Tensor API 独立复核

后续在当前 PlaMatrix 工作区源码上独立构建公共 API 探针与相关 Tensor 单测，验证 CPU 和 Vulkan 设备路径。探针覆盖 26 邻域正负极性、稳定候选收集、top-2，并复现复制/零填充边界与 HCT 源块 tie 的差异；相关单测 243 例中 88 通过、155 按后端/类型条件跳过、0 失败。CUDA/OpenCL 在该验证构建中关闭，未实测；这不是 SIFT/HCT 全流程 GPU 验收。

本段记录新增基础 Tensor 接口后、P0/P1/P2 完整通用 API 补齐前的验证；当前结果见下节及 [PlaMatrix 能力复核](PLAMATRIX_REQUIREMENTS.md#2-本轮组合验证结果)。`build/tmp/plamatrix-audit/` 的探针源码、preset、构建与日志用于保留复现证据，本轮不清理。PlaMatrix 源码/指针和 PlaMatch 算法代码未修改，未执行提交或推送。

## 7. P0/P1/P2 补齐后的组合复核

使用当前源码重新构建同一独立项目，增加 `match_primitives_audit`，仅调用公开 Tensor/nn/linalg API。CPU/Vulkan:0 均通过复制边界高斯与 DoG 组装、HCT 2×2×2 源块候选顺序、SIFT 距离/top-2、498-bit MLDB 汉明距离、批量 3×3/奇异 info、重复直方图投票及归一化检查。HCT 初筛的 70 个候选身份/顺序与标量穷举完全一致。

相关当前源码单测 `*Primitives*:*Candidates*:*Topk*:*Conv2d*` 共 507 例：179 通过、328 按后端/类型条件跳过、0 失败。本轮 CUDA/OpenCL 关闭，没有完整算法 GPU/性能验收。跨 dtype 的 to 仍走主机，Vulkan 不支持 shaderInt64 时有主机镜像回退；数值通过不等于全流程设备驻留。

探针 `primitives_probe.cpp`、构建、命令和 `primitives-*.log/json` 保留在 `build/tmp/plamatrix-audit/` 以复现，详见能力复核文档。README、实施状态与能力需求已同步；未修改依赖或生产算法代码，未提交/推送。

## 8. 同设备转换与无 shaderInt64 驻留复核

当前源码独立构建通过。正常模式筛选 Primitives/Candidates/Topk/Conv2d/TensorResidency：519 例中 183 通过、336 条件跳过、0 失败。新进程设置 `PLAMATRIX_VULKAN_DISABLE_SHADER_INT64=1` 后筛选 Primitives/TensorResidency：276 例中 95 通过、181 条件跳过、0 失败。

两种模式各有 4 个 Vulkan 驻留用例通过，包含可用 dtype 两两转换、非连续广播目标、非法转换原子性、宽 Int64 算术与精度；被测操作数的 Storage 下载计数断言通过，强制禁用模式还检查实际设备特性已关闭。校验状态等少量标量仍允许回读，不将结果表述为完全无同步/无传输。

正常和强制无 shaderInt64 模式均复跑 SIFT/HCT 组合探针并通过。此前第 7 节的跨 dtype 主机转换与 Vulkan 主机回退已解决；第 7 节保留历史测试记录，当前以本节及能力复核为准。CUDA/OpenCL 仍在此构建中关闭，未做完整算法迁移或吞吐测试。

`build/tmp/plamatrix-audit/residency-*.log/json`、`no-int64-*.log/json`、探针和构建保留用于复现。仅更新文档，没有修改 PlaMatrix 或 PlaMatch 生产算法，没有提交/推送。

## 9. PlaMatch 第一阶段 Tensor 迁移

当前源码使用公开 Tensor API 实现尺度空间、HCT/SIFT 候选扫描和分块匹配；精化、方向、描述子与后处理仍 CPU。执行边界与命令见 [迁移记录](TENSOR_MIGRATION.md)。

### 实际构建和测试

原生 Windows/MSVC 三种 Release 配置构建均通过。纯 CPU 使用 `windows-msvc-release`；PlaMatrix CPU 使用 `windows-plamatrix-release`；GPU 使用新增 `windows-plamatrix-vulkan-release`，关闭依赖的 CUDA/OpenCL。

本机 Vulkan configure 除 preset 外传入现有工具链位置：

```powershell
cmake --preset windows-plamatrix-vulkan-release `
  -DVulkan_INCLUDE_DIR=E:/code/plascan/3rdparty/qt/qtwebengine/src/3rdparty/chromium/third_party/vulkan-headers/src/include `
  -DVulkan_LIBRARY=E:/code/plascan/3rdparty/plamatrix/build-portable-review/toolchain/vulkan-1.lib `
  -DPLAMATRIX_GLSLANG_VALIDATOR=C:/Users/13122/.cache/root-vocab-android-sdk/emulator/lib64/vulkan/glslangValidator.exe
cmake --build --preset windows-plamatrix-vulkan-release --parallel 4 --target plamatch_tensor_tests plamatch_tests plamatch_cli
ctest --preset windows-plamatrix-vulkan-release -R 'PlaMatchAlgorithms|PlaMatchTensor' -V
ctest --preset windows-plamatrix-vulkan-release -R 'PlaMatchBoundaries|PlaMatchCodecs|PlaMatchCommonFormats' -V
```

这些位置只记录本机复现环境，没有写入源码或正式 preset。GPU SDK、shader 编译与链接均由 PlaMatrix 负责。CPU 两种配置使用相应 preset configure/build，`--parallel 4` 构建及 CTest；PlaMatrix 最后一次距离读取简化后，又复跑 Algorithms/Tensor 定向测试。

| 配置 | 当前已执行测试 | 结果 |
|---|---|---|
| MSVC 纯 CPU | Algorithms、Boundaries、Codecs、CommonFormats | 4/4 通过 |
| PlaMatrix CPU | 上述四项及 TensorPipeline | 5/5 通过；后续定向复跑 2/2 通过 |
| PlaMatrix Vulkan:0 | 四个基础项、TensorPipeline、TensorNoShaderInt64；分两组执行 | 6/6 通过，无跳过 |
| 安装后 CPU 消费者 | find_package、解码与 CPU HCT/SIFT | 1/1 通过 |
| 安装后 Tensor 消费者 | 另启用 PLAMATCH_CONSUMER_TEST_TENSOR，实际执行 Auto 提取/匹配 | 1/1 通过 |

安装在本任务 `build/tmp/tensor-migration/install-cpu` / `install-tensor`，消费者配置沿用 `tests/consumer` 的同名 preset，以 `-B` 和 `CMAKE_PREFIX_PATH` 指向任务目录；consumer-tensor 使用 preset 中开启的 Tensor 验证选项。消费者构建使用 `--config Release --parallel 4`，CTest 使用 `-C Release --output-on-failure`。

### 具体结果

- Tensor 设备明确报告 `plamatrix:cpu:0` / `plamatrix:vulkan:0`；GPU preset 的用例要求 GPU，不会在设备缺失时跳过或静默转 CPU。
- Gaussian 非常量图与 CPU 对照误差小于 2e-6；最高档 2W-1 扩展与整数降采样符合标量结果。
- HCT 奇/偶宽高源块扫描与独立标量穷举的候选身份、顺序完全一致，包含正负相等峰和边界；SIFT 极性、严格并列峰拒绝和扫描顺序通过。
- 合成图 CPU/Tensor：HCT 106/106、SIFT 75/75 个特征，全部找到位置/尺度/方向容差内对应点。对应点 HCT 描述子汉明差不超过 8 位，SIFT 描述子 L2 差小于 0.005；这是测试容差，不是旧产品逐位复现声明。
- Tensor 提取再匹配：HCT 已知平移 51/51 正确，SIFT 75/75 正确；正常和无 shaderInt64 模式均通过。RootSIFT、零掩膜、常量、下采样 0/1/2/4/8、尺度间隔 1/8 与取消检查通过。
- 1030 行双极性 HCT 匹配与整数汉明穷举真值一致，跨查询/目标块及尾块通过；SIFT CPU 合成平移匹配身份对照通过。513 行 SIFT 包含近似相同描述子、跨块相等最小值、单行尾块和不足两候选的 ratio 检查。
- CLI 单独生成 PGM 平移输入：Auto 与兼容别名输出一致；GPU 模式 HCT 74/74、SIFT 103/103 正确。纯 CPU 构建、PlaMatrix CPU 构建的强制 GPU 请求均明确失败；非法执行参数拒绝。夹具由 TemporaryDirectory 自动清理。
- 原解码回归通过：PNG 156 组、JPEG 64 组（最差 MAE 0.3425）、TIFF 47/BMP 11/PNM 19 组，native 16-bit 与跨格式匹配保持通过。
- 46 个库 C++ 源/头的依赖边界检查通过。修改的 C++ 文件 `clang-format --dry-run --Werror` 通过，新增/修改文件逐个 `git diff --no-index --check` 及上层 `git diff --check` 通过。

### 限制与产物

首次迁移测试表明小图 GPU 路径明显慢于 CPU，同步调用/临时分配和主机边界仍有优化空间；CTest 耗时不是受控吞吐基准，不据此给出加速比。没有验收完整 GPU 驻留、真实行星影像性能或原工程全量差分。CUDA/OpenCL、Linux/GCC、macOS、本轮 ASan 和宿主 PlaScan 全量测试均未执行：本轮验证集中在独立库的 Windows 原生 Release 路径，宿主尚未接入。

构建包含依赖已有 OpenMP D9025/C4849、Bool 模板 C4804 提示；没有为消除提示修改 PlaMatrix。

`build/tmp/tensor-migration/` 保留构建、CTest、安装消费者和 CLI 日志供复现。正式构建树在 `build/<preset>/`。确认消费者没有运行并校验绝对路径后，清理本轮 `install-cpu`、`install-tensor`、`consumer-cpu`、`consumer-tensor` 的操作仍被自动审批以 `blocked by policy` 拒绝，工具未提供其他原因；因此这些一次性目录也保留，没有换工具绕过删除。旧任务的 `hct-sift`、`common-formats` 与 `plamatrix-audit` 内容没有删除。未执行 commit、push、分支、tag 或 Release。


## 10. 精化、方向、描述子和后处理的设备迁移

本轮使用现有公开 Tensor/nn/linalg API 接通剩余数值阶段；没有新增 PlaMatrix API、修改依赖源码或子模块指针。独立库 CPU 路径继续保留；宿主 PlaScan 尚未切换。

### 实际构建与验证

环境为 Windows x64、MSVC 19.44。Vulkan preset 沿用第 9 节已配置的本机 SDK/loader/glslang 路径，未将这些路径加入源码或正式 preset。

```powershell
cmake --build --preset windows-msvc-release --parallel 4
ctest --preset windows-msvc-release -V
cmake --build --preset windows-plamatrix-release --parallel 4 --target plamatch_tensor_tests plamatch_tests plamatch_tensor_stages plamatch_tensor_postprocess plamatch_cli
ctest --preset windows-plamatrix-release -V
cmake --build --preset windows-plamatrix-vulkan-release --parallel 4 --target plamatch_tensor_tests plamatch_tests plamatch_tensor_stages plamatch_tensor_postprocess plamatch_cli
ctest --preset windows-plamatrix-vulkan-release -R 'PlaMatchAlgorithms|PlaMatchTensor' -V
ctest --preset windows-plamatrix-vulkan-release -R 'PlaMatchBoundaries|PlaMatchCodecs|PlaMatchCommonFormats' -V
cmake --preset windows-msvc-asan
cmake --build --preset windows-msvc-asan --parallel 4
ctest --preset windows-msvc-asan -V
```

| 配置 | 结果 | 范围 |
|---|---|---|
| 原生 CPU Release | 构建通过，4/4 通过 | 原 CPU 算法、所有解码和 CLI 回归 |
| PlaMatrix CPU Release | 构建通过，7/7 通过 | 增加完整 Tensor 流水线、阶段真值、后处理真值 |
| PlaMatrix Vulkan:0 Release | 构建通过，9/9 通过，无跳过；分两组执行 | 正常 GPU，以及无 shaderInt64 流水线/后处理新进程 |
| 原生 CPU ASan RelWithDebInfo | 构建通过，4/4 通过 | 纯 CPU 路径；不是 GPU 或全部 Tensor 源码的 sanitizer 验收 |
| CPU 安装消费者 | 1/1 通过 | 新 Threads::Threads 安装依赖可解析 |
| PlaMatrix CPU 安装消费者 | 1/1 通过 | 包导出、Auto 提取/匹配和新设备数值流水线可用 |

两套安装使用 `build/tmp/tensor-completion/install-cpu` / `install-tensor`，消费者沿用 `tests/consumer` 的同名 preset，使用 -B 与 CMAKE_PREFIX_PATH 指向同任务目录。构建为 --config Release --parallel 4，CTest 为 -C Release --output-on-failure。Tensor 消费者启用现有 PLAMATCH_CONSUMER_TEST_TENSOR 选项。

### 阶段真值与变换结果

- 固定位置/尺度/方向、同一张输入图的独立标量描述子：Vulkan SIFT L2 误差 2.52397e-7，RootSIFT 1.85892e-7；HCT 498-bit MLDB 位差 0。测试门槛分别为 L2 小于 1e-4、汉明差不超过 2 位。
- 解析三维二次曲面的 HCT/SIFT 精化正确恢复预设亚像素位置、尺度与响应；奇异系统被拒绝。单候选坐标保留正确，相关 GPU 视图边界用独立设备缓冲处理。
- 稳定字典序排序覆盖空/单行、非二次幂长度、重复主次键；canonical 行身份、超过 32 位的整数前缀和通过。
- 173 行空间配额与现有 CPU 选择器对照，8/64/128/512 配额的行身份及输出顺序一致；覆盖多字段并列与不同八度几何。
- 局部过滤与独立标量两两距离/邻居交集真值一致；匹配不超过 7 对时按原规则返回空集。此 GPU 真值使用距离/行号并列规则，与 CPU AABB 的遍历并列规则区别见迁移文档。
- 8 个方向匹配正确归并为 2 个 canonical 匹配，包含 size_t 全宽高位 detectorId。正常和无 shaderInt64 的后处理均通过。
- 合成提取对照：CPU HCT 106 行，Vulkan 106 行，全部位置/尺度/方向对应。CPU SIFT 75 行，Vulkan 74 行；原 75 行均能找到几何容差内对应，72 行还能找到方向差小于 0.02 rad 的对应，不表示一对一行身份完全相同。PlaMatrix CPU 的对应方向数为 73。
- Tensor 路径现在也计算方向，SIFT Float32 的方向峰差会改变描述子的投票坐标系。因此流水线分别检查几何（0.05 px、尺度 0.02、至少 95%）、方向（0.02 rad，SIFT 至少 90%、HCT 至少 95%）和包含方向差的描述子容差；固定几何描述子另有上述紧容差检查，没有把方向差混称为描述子计算错误。
- 完整 GPU 提取再匹配：HCT 平移 51/51、SIFT 74/74 正确，正常/无 shaderInt64 模式均通过。原 CPU 变换结果、1030 行 HCT 精确汉明真值和 SIFT 近零/跨块/重复/单候选匹配边界保持通过。
- CLI 独立 PGM 已知平移：GPU HCT 74/74、SIFT 103/103 正确；Auto 和 --plamatrix 兼容别名输出一致，报告完整设备阶段，没有旧 CPU 阶段标签。临时输入由 TemporaryDirectory 自动清理。
- PNG 156、JPEG 64（最差 MAE 0.3425）、TIFF 47/BMP 11/PNM 19 对照、native 16-bit 和跨格式匹配回归通过。
- 56 个库 C++ 源/头依赖门禁通过，无 OpenCV、外部解码库、GPU SDK/内核或 PlaMatrix internal include。修改文件格式、逐文件空白及文档链接检查通过。

### 已发现的依赖缺陷与当前边界

GPU 候选比较没有正确应用连续视图的非零 storage offset。最小复现输出 `view.ge(5)=false`、`view.clone().ge(5)=true`；CPU 均为 true。显式 clone 后，单候选精化及相邻 ID 归并的数值测试通过。源码定位与建议见 [PlaMatrix GPU 视图问题](PLAMATRIX_GPU_VIEW_ISSUE.md)，没有在本项目引入私有内核或 CPU 回退。

当前 GPU 数值采用 Float32，SIFT 临界候选/方向、极近距离 ratio 与完全并列的选择可能和 CPU double 路径不同。公开输入输出、解码、校验与调度仍在主机；中间图像和描述子不再交给 CPU 算法，少量动态计数允许同步。

功能通过不代表取得加速。通用同步调用、scatter_add_、排序网络、复制/分配和 O(M²) 局部邻域仍需性能优化；未做真实行星影像或大型数据吞吐/显存验收。CUDA/OpenCL、Linux/GCC、macOS、GPU/Tensor ASan 与宿主 PlaScan 全量测试未执行，本轮范围是独立库 Windows 原生验证。

构建仍有依赖的 OpenMP D9025/C4849、Bool 模板 C4804 提示，未修改 PlaMatrix 消除提示。未执行 commit、push、分支、tag 或 Release。

本任务日志位于 `build/tmp/tensor-completion/`，`baseline/` 保存本轮修改前的少量源文件，用于这个尚未独立纳入 Git 的库复核迁移差异；正式构建树在 build/<preset>。旧任务的 tensor-migration、plamatrix-audit、hct-sift 与 common-formats 保留物未删除。

验证后尝试清理本轮 `install-cpu`、`install-tensor`、`consumer-cpu`、`consumer-tensor`，删除命令在执行前被自动审批以 `blocked by policy` 拒绝，未提供更具体原因。因此这四个一次性目录也保留在任务目录，没有更换工具绕过删除限制。

## 11. 小图性能优化

本轮只调整 PlaMatch 的公开 Tensor API 组合，增加可选 `plamatch_benchmark`，没有修改 PlaMatrix 源码或子模块指针。优化包含 N≤512 的稳定排名、19 点精化采样、共享方向梯度、SIFT 八角批量投票、HCT 三组网格采样和有界的 26 邻居检查。

实际命令与结果：

```powershell
cmake --preset windows-msvc-release -DPLAMATCH_BUILD_BENCHMARKS=ON
cmake --build --preset windows-msvc-release --parallel 4
ctest --preset windows-msvc-release
# 4/4 通过，11.89 s
cmake --preset windows-plamatrix-release -DPLAMATCH_BUILD_BENCHMARKS=ON
cmake --build --preset windows-plamatrix-release --parallel 4
ctest --preset windows-plamatrix-release -V
# 7/7 通过，12.65 s
cmake --preset windows-plamatrix-vulkan-release -DPLAMATCH_BUILD_BENCHMARKS=ON
cmake --build --preset windows-plamatrix-vulkan-release --parallel 4
ctest --preset windows-plamatrix-vulkan-release -V
# 9/9 通过，90.36 s，含正常及无 shaderInt64 流水线/后处理
```

全量测试后补充“恰好 8 对平移”的重复局部过滤断言，并分别重建后处理目标、运行 `ctest --preset windows-plamatrix-vulkan-release -R 'PlaMatchTensorPostprocess' -V`（2/2 通过）及对应 PlaMatrix CPU 后处理（1/1 通过）。最后补齐显式标准头文件、重建三个配置的受影响目标和基准。

新增或扩充的正确性检查：

- 排序 511/512/513 行，跨小规模排名/排序网络边界；Int64 键大于 2⁴⁰、负浮点键及稳定并列，与独立 `std::stable_sort` 真值一致。
- HCT 极值 260×260/262×262，跨 32768 块阈值，与原标量块扫描的结果和次序一致。
- 三组固定位置、尺度、方向下的描述子：HCT 位误差均为 0；SIFT L2 最大 3.6467×10⁻⁷，RootSIFT 最大 1.97097×10⁻⁷；原紧容差未放宽。
- SIFT 二次曲面同时包含需要移动、重复收敛和越界的种子，保留一个正确的 50.2 像素极值；原奇异 Hessian 拒绝与单元素视图物化测试通过。
- 既有端到端 CPU 对照保持：HCT 106/106，SIFT 75/74，SIFT 几何对应 75、方向对应 72；GPU 平移匹配 HCT 51/51、SIFT 74/74。

160×160 的热态三轮中位数：HCT 单图提取 6450.223→2652.390 ms（2.43×），SIFT 13322.786→5651.456 ms（2.36×），HCT 匹配 1160.868→367.216 ms（3.16×）。SIFT 匹配 113.343→111.270 ms，视为波动，未声称提速。标量 CPU 对应提取只有约 4.16/8.28 ms，GPU 仍远慢于 CPU。输入、统计和剩余 PlaMatrix 优化建议见 [小图性能记录](SMALL_IMAGE_PERFORMANCE.md)。

96×96 探索曾出现偶发空匹配，另一个交替探针曾有 SIFT 匹配数变化；尚未定位或确认修复。带快照的后续 13 轮及新增阶段计数后的 4 轮没有复现 HCT 空结果，不能由此推定压力稳定性通过。这些探索数据不作为稳定性能验收依据，详见小图性能记录中的异常说明。

11 个修改的 C++ 源码/头文件通过 clang-format `--dry-run --Werror`；18 个修改文件逐文件通过 whitespace 检查，修改文档的本地链接有效，生产源码不依赖临时计时探针。原生 CPU、PlaMatrix CPU 与 Vulkan 的构建和全量日志，以及前后 CSV、阶段探针、异常快照均保留在 `build/tmp/small-image-performance/` 供复现。没有运行本轮的 Linux/GCC、macOS、CUDA/OpenCL 或新增 ASan 验证，也没有执行 commit、push、tag 或 Release。

显式标准头文件补齐并重建后，阶段/后处理再次定向验证：GPU 3/3、PlaMatrix CPU 2/2 通过。基准 `--help`、无效尺寸拒绝、纯 CPU 构建拒绝 GPU、32×32 CPU 运行均通过；新增阶段计数后的 96×96 冷/热四轮均为 HCT 8/8、SIFT 23/23 正确平移匹配。

任务结束时尝试删除本轮不再需要的计时辅助脚本、头文件、备份与 Python 缓存，整个删除命令在执行前被自动审批以 `blocked by policy` 拒绝，没有给出更具体原因。因此这些辅助文件也保留在 `build/tmp/small-image-performance/`，未更换工具重试删除；不要在当前优化源码上重新运行临时 instrument/remove_profile 脚本。

## 12. CUDA 性能诊断与优化

日期：2026-10-29。Windows/MSVC 19.44、RTX 5080、驱动 591.86、CUDA 13.1.115。CUDA 是本轮主后端；没有用 Vulkan 的结果推定 CUDA 性能。新增 preset、重复性工具、算子微基准、失败快照与 Nsight 记录，完整说明见 [CUDA 性能记录](CUDA_PERFORMANCE.md)。

实际执行并通过：

```powershell
cmake --preset windows-plamatrix-cuda-release
cmake --build --preset windows-plamatrix-cuda-release --clean-first --parallel 8
cmake --build --preset windows-plamatrix-cuda-release --parallel 8
ctest --preset windows-plamatrix-cuda-release -V
cmake --build --preset windows-plamatrix-release --clean-first --parallel 8
ctest --preset windows-plamatrix-release -V
ctest --preset windows-msvc-release -V
```

| 验证 | 最终结果 | 日志（相对于 build/tmp/cuda-performance/） |
|---|---|---|
| CUDA 全量 CTest | 8/8，59.33 s | tests-accepted-cuda.log |
| PlaMatrix CPU 全量 CTest | 7/7，13.02 s | tests-current-cpu-tensor.log |
| 独立 CPU 全量 CTest | 4/4，9.59 s | tests-accepted-native.log |
| CUDA 96×96 固定特征与整链重复性 | 20 轮，无字段/描述子/匹配顺序差异 | current-repeat96.csv/log |
| CUDA 160×160 固定特征与整链重复性 | 10 轮，无字段/描述子/匹配顺序差异 | current-repeat160.csv/log |
| CUDA 基础算子独立真值 | 通过，含长索引与非零 offset 视图 | accepted-primitives.csv/log |
| PlaMatrix CPU 基础算子独立真值 | 通过 | current-primitives-cpu.csv/log |
| CUDA 高斯矩阵 | 5 个尺寸 × 5 个 sigma，与流式误差 <2e-6 | current-gaussian.csv/log |

重复性及微基准命令见 CUDA 性能记录。CUDA 流水线对照：HCT CPU/Tensor 特征 106/106，几何和方向均对应 106；SIFT 75/74，几何对应 75、方向对应 72。平移匹配 HCT 51/51、SIFT 74/74 正确。固定几何的 3 个 HCT 描述子位差为 0；固定几何 SIFT 非 Root 最大 L2 误差约 2.30e-7，Root 约 1.30e-7。合成小图基准使用另一组共享夹具，不能混用特征数。

本轮相邻 PlaMatrix 为 `e8192ed-dirty`，诊断期间其内部结构、并行归约与线性逐元素路径发生变化。早期增量产物出现异常退出，完整重建后不再复现；没有把这一现象判为已定位的 GPU 随机错误。更新后的并行求和还暴露了 PlaMatch 对旧累加顺序的依赖：HCT 高斯与 MLDB 单元改用设备上的原顺序累加，原 HCT 描述子验收阈值没有放宽；SIFT 小图高斯使用明确的 Float32 误差限。此前失败日志及参考快照保留，最终结果以上表为准。

最终无 Nsight 的每项 6 个热态样本中，160×160 HCT/SIFT 单图提取中位数为 301.83/520.37 ms，仍明显慢于此前标量 CPU 结果。当前依赖与 PlaMatch 同时变化，不声明独立的 PlaMatch 加速比。新 Nsight 追踪显示通用 Int64 内核占比已降至 5.9%，接下来优先处理同步、临时分配、元数据与顺序累加融合，详见性能记录。

14 个修改的 C++ 文件通过 clang-format `--dry-run --Werror`，23 个修改文件逐文件通过 whitespace 检查，修改文档的本地路径有效，preset JSON 可解析；3 个临时分析脚本通过 py_compile。全量 CTest 中依赖边界检查通过，生产代码没有 GPU SDK 或 PlaMatrix internal include。

数据、基线、分析脚本、Nsight 追踪和失败快照保留于 `build/tmp/cuda-performance/`，用于复现不同依赖实现的结果；其中 `dependency-files.json` 记录收尾时 6 个相关 PlaMatrix 文件的内容哈希，不是完整依赖锁定清单。仅清理本轮生成的 Python 编译缓存。没有修改 PlaMatrix 源码/指针，没有执行 commit、push、分支、tag 或 Release。本轮最终版本未重跑 Vulkan/OpenCL、Linux/GCC、macOS、CUDA ASan、真实影像或峰值显存验证。

## 13. CUDA 调用开销优化

日期：2026-10-29。按用户明确要求只修改 PlaMatch，PlaMatrix 内部改进仅提供建议。固定相邻依赖的 539 个原样文件并保存 SHA-256 清单，基线与优化后程序使用同一副本；命令与缓存切回说明见 [CUDA 调用开销优化](CUDA_CALL_REDUCTION.md)。此前第 12 节各依赖阶段的数字不用于本轮独立加速比。

修改包括 CUDA 短 Bool 掩膜的 topk 压缩分派、SIFT 单标志停止与跳过加零更新、HCT 极性分组复用和 CUDA 小集合 canonical 还原；HCT 的高斯/MLDB 累加顺序及数值阈值没有改变。新增 compaction 诊断模式和独立标量真值覆盖。

实际执行：

```powershell
$snapshot = (Resolve-Path build/tmp/cuda-call-reduction/plamatrix-source).Path
cmake --preset windows-plamatrix-cuda-release "-DPLAMATCH_PLAMATRIX_SOURCE_DIR=$snapshot"
cmake --build --preset windows-plamatrix-cuda-release --parallel 8
ctest --preset windows-plamatrix-cuda-release -V
cmake --preset windows-plamatrix-release "-DPLAMATCH_PLAMATRIX_SOURCE_DIR=$snapshot"
cmake --build --preset windows-plamatrix-release --clean-first --parallel 8
ctest --preset windows-plamatrix-release -V
cmake --build --preset windows-msvc-release --parallel 8
ctest --preset windows-msvc-release -V
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode stability --iterations 20 --size 96 --require-cuda --output-dir build/tmp/cuda-call-reduction/repeat96
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode stability --iterations 10 --size 160 --require-cuda --output-dir build/tmp/cuda-call-reduction/repeat160
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode compaction --iterations 10 --require-cuda
.\build\windows-plamatrix-release\Release\plamatch_tensor_diagnostics.exe --mode compaction --iterations 3 --execution cpu
```

| 验证 | 结果 | 日志（相对于 build/tmp/cuda-call-reduction/） |
|---|---|---|
| 固定依赖、修改前 Tensor 基线 | 3/3 通过 | tests-baseline.log |
| 修改后定向算法/Tensor/重复性 | 5/5 通过 | tests-optimized.log |
| 最终 CUDA 全量 CTest | 8/8 通过，104.20 s | tests-cuda.log |
| 最终 PlaMatrix CPU 全量 CTest | 7/7 通过，18.84 s | tests-cpu.log |
| 最终独立 CPU 全量 CTest | 4/4 通过，22.70 s | tests-native.log |
| CUDA 96×96 / 160×160 重复性 | 20 / 10 轮通过 | repeat96.csv/log、repeat160.csv/log |
| CUDA / CPU 压缩真值与偏移视图 | 均通过 | compaction-final.csv/log、compaction-cpu.csv/log |

全量测试期间并行运行了 CPU 构建，因此测试墙钟时间不用于性能比较。提取几何/方向、固定几何描述子及已知平移结果保持第 12 节对应测试结果；压缩测试还覆盖 127/128/129 分界、二维掩膜、空/全选/稀疏与非法 dtype，canonical 测试覆盖宽 Int64 重复 ID 和 512/513 分界。

扩展诊断工具期间，首次构建的旧生成工程未包含新增源文件，出现 `runCompaction` 的 LNK2019；重新生成并构建后修复，日志保留于 build-baseline.log / build-probe.log。最终门禁不存在该失败。构建仍有相邻依赖已有的 OpenMP 选项提示及部分 MSVC 警告，未修改依赖消除它们。

ABBA 前后每项 10 个热样本，匹配计数和正确数均一致。160×160 HCT 提取 297.92→262.83 ms，匹配 40.73→23.24 ms；SIFT 提取 454.41→376.22 ms，匹配 4.44→2.79 ms。96×96 HCT 提取的 1.05× 小幅差异不声明统计显著；完整范围、其他尺寸和限制见性能记录。Nsight 同工作量下 Compact 558→298 次，但同步 115785→116591 次，未宣称全局同步或分配次数下降。

7 个受检 C++ 文件通过 clang-format `--dry-run --Werror`；本轮文件通过逐文件 whitespace、本地链接和 preset JSON 检查；3 个临时 Python 脚本通过 py_compile，539 个依赖文件哈希与构建缓存路径检查通过。全量 CTest 的依赖边界检查通过，没有引入 GPU SDK 或 PlaMatrix internal include。

`build/tmp/cuda-call-reduction/` 保留固定依赖、基线程序、CSV、日志、Nsight 原始/SQLite 数据及分析脚本，以复现这轮同依赖比较；仅删除本轮生成的 Python 编译缓存。没有修改原 PlaMatrix 或子模块指针，没有执行 commit、push、分支、tag 或 Release。未运行本轮 Vulkan/OpenCL、Linux/GCC、macOS、ASan、真实行星影像或峰值显存验证。

## 14. PlaMatrix 优化后复核

日期：2026-10-29。复核时已存在 ordered_sum 高斯/MLDB 接入与 nonzero 还原；本轮保留这些改动，没有修改算法实现或 PlaMatrix。CUDA/CPU 标准构建缓存均恢复相邻源码 `../plamatrix`，不再使用旧固定副本。API 范围、基准方法和剩余热点见 [复核报告](PLAMATRIX_RECHECK.md)，接入规则见 [顺序归约接入](ORDERED_REDUCTION.md)。

实际执行：

```powershell
cmake --preset windows-plamatrix-cuda-release
cmake --build --preset windows-plamatrix-cuda-release --clean-first --parallel 8
cmake --preset windows-plamatrix-cuda-release
cmake --build --preset windows-plamatrix-cuda-release --parallel 8
ctest --preset windows-plamatrix-cuda-release -V
cmake --preset windows-plamatrix-release
cmake --build --preset windows-plamatrix-release --clean-first --parallel 8
ctest --preset windows-plamatrix-release -V
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode stability --iterations 20 --size 96 --require-cuda --output-dir build/tmp/plamatrix-recheck/repeat96
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode stability --iterations 10 --size 160 --require-cuda --output-dir build/tmp/plamatrix-recheck/repeat160
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode compaction --iterations 10 --require-cuda
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode gaussian --iterations 10 --require-cuda
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode primitives --iterations 10 --require-cuda
```

首次 clean 构建过程中，相邻压缩/坐标源码继续变化，哈希检查检出，旧生成工程缺少 compactCountCuda / coordinatesCuda 导致 LNK2019。重新生成并构建后，645 个相关源文件的测量版通过门禁，性能/快照/重复性结束时哈希稳定；没有用首次混合状态给出结论。收尾又检测到新增 2D pooling 实现，更新为 647 文件清单，再次配置/增量构建和完整回归。该快路径不在当前算法的 3D 候选调用中；追加回归不等于新增 2D pooling 的专项 API 验收。

测量版清单为 measured-source-manifest.json，当前收尾版为 source-manifest.json。初始 manifest 与 build-cuda.log 保留；测量版构建为 rebuild-cuda.log，收尾版为 build-cuda-final.log / build-cpu-final.log。性能数字和 accepted/ 二进制始终对应测量版，不混用两个状态。

| 项目 | 最终结果 | 日志（相对于 build/tmp/plamatrix-recheck/） |
|---|---|---|
| 测量版 CUDA 全量 CTest | 8/8，50.33 s | tests-cuda.log |
| 测量版 PlaMatrix CPU 全量 CTest | 7/7，10.43 s | tests-cpu.log |
| 收尾版 CUDA 全量 CTest | 8/8，54.16 s | tests-cuda-final.log |
| 收尾版 PlaMatrix CPU 全量 CTest | 7/7，15.20 s | tests-cpu-final.log |
| CUDA 96 / 160 重复性 | 20 / 10 轮通过 | repeat96.csv/log、repeat160.csv/log |
| CUDA 压缩 / 基础原语独立真值 | 均通过 | after-compaction.csv/log、after-primitives.csv/log |
| 高斯参考与容差 | 25 组 ordered 与逐项公开组合相等，自动路径误差 <2e-6 | after-gaussian.csv/log |
| 额外参考快照 | 12 份 SHA-256 一致 | snapshot-comparison.json、snapshot96/、snapshot160/ |

高斯单元测试还用独立 volatile Float32 参考逐位检查有符号输入、复制边界及横/纵分块。固定几何 HCT 3 个描述子位差为 0，SIFT 非 Root 最大 L2 约 2.30e-7、Root 约 1.30e-7。流水线 HCT CPU/Tensor 106/106，SIFT 75/74；已知平移 HCT 51/51、SIFT 74/74 正确。

快照额外执行 `--mode stability --iterations 1 --snapshot`，分别使用 size=96/160。96 的 6 份当前文件与已有 `build/tmp/ordered-integration/before/` 相等，160 的与该轮 `final160/` 相等，覆盖这两组夹具的关键点、描述子、匹配身份/距离与顺序。没有泛化为全部影像或跨设备逐位保证。

保留旧程序并在本轮重新做 ABBA，各版本每项 10 个热样本，特征/匹配计数一致。160×160 单图提取 HCT 154.64→60.61 ms（2.55×）、SIFT 232.30→100.31 ms（2.32×）；匹配为 14.53→5.10 ms 和 2.00→1.15 ms。这是本次库和已有接入改动的组合效果，不能全部归因于单个后端优化，也没有拿前轮不同负载的绝对耗时计算倍数。

Nsight 每份追踪包含 8 次提取/4 次匹配。旧/新同步计数 116591→73018、MemcpyAsync 34716→4516、MallocAsync 298→1；当前 GPU 内核热点转向 float histogram。详见复核报告。带 profiler 时间与全量测试时间均不用于上述热运行性能数字。

本轮文档和临时分析脚本通过 whitespace、本地链接与 Python 编译检查；源码哈希、保存的二进制哈希和两个构建缓存路径复核通过。原始新旧程序、CSV、快照、源码清单、追踪/SQLite 和日志保留在 `build/tmp/plamatrix-recheck/` 用于复现；仅清理本轮 Python 编译缓存。

未运行本轮全库所有 API、Vulkan/OpenCL、Linux/GCC、macOS、ASan、真实行星影像或峰值显存验证，没有用已有其他轮次结果冒充本轮验证。没有改动子模块指针，没有执行 commit、push、分支、tag 或 Release。

## 15. 2026-10-30 大图、实图与默认 HCT 负载

本轮只修改 PlaMatch；运行方法与数据边界见 [大图基准](SCALE_BENCHMARK.md)，最终数据见
[优化报告](SCALE_OPTIMIZATION.md)。相邻 PlaMatrix 在过程中持续有外部修改，因此固定 577 源文件副本，
参考变体和当前程序链接同一个已安装的静态库，不用跨依赖版本的结果计算 PlaMatch 加速比。

实际 MSVC Release 验证入口（路径相对于 PlaMatch）：

```powershell
cmake --preset windows-plamatrix-cuda-release -B build/tmp/scale-optimization/packed-cuda -DPLAMATCH_PLAMATRIX_SOURCE_DIR= -DCMAKE_PREFIX_PATH=E:/code/plascan/3rdparty/plamatch/build/tmp/scale-optimization/frozen-install
cmake --build build/tmp/scale-optimization/packed-cuda --config Release --parallel 2
ctest --test-dir build/tmp/scale-optimization/packed-cuda -C Release --output-on-failure
cmake --preset windows-plamatrix-release -B build/tmp/scale-optimization/frozen-cpu -DPLAMATCH_PLAMATRIX_SOURCE_DIR=E:/code/plascan/3rdparty/plamatch/build/tmp/scale-optimization/plamatrix-source
cmake --build build/tmp/scale-optimization/frozen-cpu --config Release --parallel 2
ctest --test-dir build/tmp/scale-optimization/frozen-cpu -C Release --output-on-failure
```

- 最后一次 CUDA 全量 8/8，101.39 s；CPU 全量 7/7，68.96 s。测试时间不是性能基准。
- 新增独立标量 Hamming 真值，129×513 跨分块并列和字节序检查；上中位数对照独立 nth_element，
  覆盖 511/512/513/4097、次正规数、重复值、零、正无穷。旧局部过滤真值继续通过。
- Gaussian 独立 volatile Float32 左折叠逐位检查覆盖 513×521 和 1×262150；HCT 方向界检查边缘坐标和尺度偏移 ±1。
- CUDA 96/160 重复性 20/10 轮、12 份此前验收快照 SHA-256 一致。
- 长行 scatter 替代组合先验收顺序再计时；较慢的连续分块和按 bin 展开没有进入生产。
- 1024/2048/4096 加两组原尺寸实图使用 ABBA 对照；HCT 默认 40000 上限另跑压力测试，
  校验码覆盖关键点/描述子/匹配身份、距离、顺序及统计，不代替实图几何真值。
- Nsight Systems 2025.5.2 启用 CUDA event tracing 的大图轮次出现 0xC0000005；禁用后一份中间探针成功，但最终新旧程序仍失败，根因未定位。最终只报告独立整卡显存采样，未取得可靠的内部活跃分配峰值。显存采样独立于 profiler 和普通耗时对照；失败追踪不进入报告表。
- 初次新 helper 编译调用了库未提供的 all()；已改用公开 Int64 sum 计数并重新完成上述回归。

最新建议包括 TensorBatch 的实际操作覆盖、长行有序 scatter、topk 大 k / kthvalue 和缓存统计，见
[PlaMatrix 改进建议](PLAMATRIX_SCALE_RECOMMENDATIONS.md)。未修改 PlaMatrix、子模块指针或 testData；
没有运行本轮 Linux/GCC、macOS、Vulkan/OpenCL 验证，没有执行 commit/push/tag/Release。

本轮源码快照、保存程序、原始 CSV、哈希、追踪和日志保留在 `build/tmp/scale-optimization/`，用于复现及回退分析；
仅清理自己的 Python 编译缓存，未删除其他任务目录。
