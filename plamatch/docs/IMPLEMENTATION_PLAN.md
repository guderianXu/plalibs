# PlaMatch 实施状态与后续计划

更新：2026-10-28。本轮遵循用户新增约束：只优先实现 HCT 和 SIFT，自写图像解码，不用 OpenCV，GPU 统一通过 PlaMatrix。

## 1. 当前完成

| 能力 | 状态 | 说明 |
|---|---|---|
| 独立 C++20 库与安装导出 | 已实现 | 默认只有标准库依赖，公开 PlaMatch::plamatch |
| HCT CPU | 已实现 | 复用用户现有数学链，实例 RNG、可复用索引；无 coarse/guided |
| SIFT/RootSIFT CPU | 已实现 | DoG、亚像素、方向、128 维描述子和穷举 matcher |
| 自有 PNG/JPEG/TIFF/BMP/PNM 解码 | 已实现并做参考对照 | TIFF/PGM/PPM unsigned 16-bit 可直接输入 float 灰度；具体子格式与限制见架构文档 |
| HCT/SIFT Tensor 数值流水线 | 已实现 | 尺度、精化、方向、描述子、配额、匹配后处理均在设备；主机负责 IO/校验与调度 |
| GPU 性能与大型数据验收 | 待做 | 数值阶段已迁移，现有同步操作、排序/投票和邻域成本仍需实测优化 |
| PlaScan 生产替换 | 未实施 | 原有宿主代码与 .pimatch 保持现状 |
| 几何验证、预选、guided、学习模型 | 后续范围 | 本轮不实现 |

## 2. 本地验证入口

本目录执行：

```powershell
cmake --preset windows-msvc-release
cmake --build --preset windows-msvc-release --parallel 4
ctest --preset windows-msvc-release
cmake --preset windows-plamatrix-release
cmake --build --preset windows-plamatrix-release --parallel 4
ctest --preset windows-plamatrix-release
```

基础四个测试入口分别覆盖：

- PlaMatchAlgorithms：HCT/SIFT 已知变换、描述子/ratio 边界、掩膜、常量图、非法输入、取消与不支持执行请求；native 16-bit 精度。启用 PlaMatrix 后增加 SIFT CPU 身份对照、HCT 1030 行整数穷举真值和跨块验证。
- PlaMatchCodecs：PNG 所有合法颜色/bit depth 组合、五种过滤、Adam7、小尺寸、存储/固定/动态 DEFLATE；JPEG 顺序/渐进、restart、灰度/常见色度采样，与 Pillow/libjpeg 比较；坏 CRC、截断、随机输入和不支持模式拒绝。
- PlaMatchBoundaries：检查库头文件和实现，不允许 OpenCV、外部 PNG/JPEG/zlib 解码器、GPU SDK 或 PlaMatrix 私有头。
- PlaMatchCommonFormats：TIFF 压缩/布局/端序、BMP/RLE、P1–P6 与 16-bit 灰度对照；非法输入拒绝；TIFF→BMP/PGM 的 HCT/SIFT 匹配身份一致。

Pillow、NumPy、tifffile 只参与测试。测试图片/输出由脚本在 build/tmp/hct-sift/codec-tests 或 build/tmp/common-formats/codec-tests 下生成并自动删除；失败时 CTest 日志保留在对应正式构建树。无外部绝对测试数据依赖，不改写 testData。

安装消费验证：

```powershell
cmake --install build/windows-msvc-release --config Release --prefix build/tmp/hct-sift/install
cmake --preset windows-msvc-release -S tests/consumer
Push-Location tests/consumer
cmake --build --preset windows-msvc-release
ctest --preset windows-msvc-release
Pop-Location
```

新增 PlaMatchTensorPipeline、PlaMatchTensorStages、PlaMatchTensorPostprocess，分别覆盖完整数值流水线、固定几何/解析真值，以及配额/邻域/身份的独立对照。Vulkan preset 另有强制无 shaderInt64 的流水线与后处理用例。

本机原生平台为 Windows/MSVC，已执行 PlaMatrix CPU 与 Vulkan:0 集成验证，详见 [迁移记录](TENSOR_MIGRATION.md) 与 [验证记录](VALIDATION.md)。Linux/GCC 与 Apple Clang 没有实际构建结果。合成匹配和解码对照不等于真实行星影像基准或原工程全部差分通过。

## 3. 下一阶段顺序

1. 数值阶段已完成 Tensor 接入，接下来分阶段测量性能、显存及主机同步，再优化工作区、直方图、排序和邻域索引。公开 std::vector 边界和当前数值约定见 [Tensor 迁移记录](TENSOR_MIGRATION.md)。API、同设备 dtype 转换及无 shaderInt64 驻留路径均已通过复核；融合距离等可后续优化，不再作为新增 API 门槛。具体 GPU 后端只存在于 PlaMatrix。
2. 收集经授权的真实影像对，固定内容哈希、变换/标定真值、特征预算和计时边界，对 HCT/SIFT 作质量与资源评估。
3. 建立与宿主当前 HCT 的最小差分基线，明确私有 RNG、坐标和 tie 规则变动；再接入 PlaScan 适配器与 .pimatch 版本/指纹。
4. 之后按实际需要补 coarse/guided、几何验证或其他算法。ORB/AKAZE 等若加入也不能借助 OpenCV；学习模型与推理库需另行确定范围。
5. 目前按用户确认先支持普通影像；多光谱、浮点 DEM、PDS/IMG、FITS、JPEG2000、相机 RAW 等在出现实际数据需求时再加入，不通过隐藏第三方解码器补齐。

## 4. 验收原则

公开接口与数值变化需有真实边界/变换用例，不以匹配点数量代替正确率。性能对照固定输入、参数、线程、硬件和首次/热启动边界，计入上传下载、索引构建及内存峰值。

GPU 验收必须记录实际设备、驻留/传输和每阶段执行位置；仅编译、枚举设备、链接 PlaMatrix 或在 CPU 运行 Matrix 均不算 GPU 加速通过。

本轮不创建新分支、不 commit/push、不变更子模块指针。正式 build/<preset> 可供复验。临时目录的清理被自动审批拦截，build/tmp/hct-sift 与本轮 build/tmp/common-formats 的保留内容和原因见 [验证记录](VALIDATION.md)。
