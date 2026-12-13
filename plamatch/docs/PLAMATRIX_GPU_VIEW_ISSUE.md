# PlaMatrix GPU 比较对非零偏移连续视图的处理

更新：2026-10-28。这是接口实现的边界缺陷，不是新增 API 需求。PlaMatch 已使用公开 `clone()` 在相关边界物化独立缓冲，没有修改 PlaMatrix 或增加 GPU 后端。

## 已复现行为

Windows/MSVC、当前 PlaMatrix Vulkan:0、正常 shaderInt64 模式：

```cpp
namespace pm = plamatrix;
std::int64_t values[] = {2, 48, 50};
auto matrix = pm::from_blob(values, {1, 3},
    pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64)).to(pm::Device(pm::kVulkan));
auto view = matrix.select(1, 2).contiguous();
auto copied = view.clone();
// view 的逻辑值是 50；singleton 的 contiguous() 可以保留非零 storage offset。
bool actual = view.ge(5).item<bool>();   // 本机得到 false，期望 true。
bool control = copied.ge(5).item<bool>(); // 本机得到 true。
```

CPU 两者均为 true。对应常驻测试位于 `tests/test_tensor_stages.cpp` 的 `singletonView()`，会记录两种结果，并要求生产路径使用的物化版本正确。这个测试没有把原视图的错误结果当成期望语义，也没有声称依赖缺陷已经修复。

另一个实际触发点是连续数组相邻切片的比较：HCT 方向归并需要比较 `ids[1:]` 与 `ids[:-1]`。前一个切片非零 offset，GPU 路径曾错误地只保留一个检测点组；比较前对该切片 `clone()` 后，8 个方向匹配正确归并为 2 个 canonical 匹配。

## 源码定位与修复建议

- `plamatrix/src/ops/candidates/masking.cpp` 的 `expanded()` 在尺寸已匹配或单元素输入时返回 `x.contiguous()`，不能据此保证 offset 为零。
- `plamatrix/src/ops/candidates/vulkan.cpp` 绑定的是底层 Storage buffer；对应 `vulkan.comp` 的谓词读取从 buffer 起点计算索引，没有传入 Tensor 的 storage offset。
- 建议在该内部边界保证零偏移物化，或给谓词内核传递并正确应用每个输入的 offset。后者可以避免额外复制。检查其他共用候选内核的路径，但不要简单禁止合法视图或退到 CPU。
- 添加 Float32/Int64/Bool、标量/单元素/多元素非零 offset、广播、正常/无 shaderInt64 的语义与驻留测试。CUDA/OpenCL 是否有同样问题尚未验证。

PlaMatch 当前在候选索引、单行属性列与相邻检测点 ID 比较边界显式物化，数据仍在选定设备。这个适配会产生额外设备复制，待 PlaMatrix 修复后可以在通过同样测试的前提下移除。
