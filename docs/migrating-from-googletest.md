# 从 GoogleTest 迁移到 PlaTest

## 浮点比较

将 `EXPECT_FLOAT_EQ`、`ASSERT_FLOAT_EQ`、`EXPECT_DOUBLE_EQ` 和
`ASSERT_DOUBLE_EQ` 分别换成带 `PT_` 前缀的对应宏。它们按指定类型比较
IEEE-754 binary32 或 binary64 值，最多允许相差 4 ULP。两个有符号零的距离为零，
跨零的次正规数按两边的距离相加。同号的最大有限值和无穷相差 1 ULP，
NaN 总是失败。需要绝对容差时，用 `PT_EXPECT_NEAR` 或 `PT_ASSERT_NEAR`。
[GoogleTest 浮点断言](https://google.github.io/googletest/reference/assertions.html#floating-point)

## 参数化 fixture

```cpp
#include <platest/platest.hpp>

enum class Device { Cpu, Cuda, OpenCl };
class Backend : public platest::TestWithParam<Device> {};

PT_TEST_P(Backend, renders) {
    const Device device = GetParam();
    if (!device_available(device)) PT_SKIP("Device unavailable");
    PT_EXPECT_TRUE(render(device));
}

PT_INSTANTIATE_TEST(Backend, renders, cpu, Device::Cpu)
PT_INSTANTIATE_TEST(Backend, renders, cuda, Device::Cuda)
PT_INSTANTIATE_TEST(Backend, renders, opencl, Device::OpenCl)
```

`device_available` 和 `render` 由被测项目提供。将测试体和实例声明放在同一个源文件，
并把实例声明写在测试体之后。每个实例创建自己的 fixture，值在运行该实例时求值。
`GetParam()` 可在 `SetUp`、测试体和 `TearDown` 中调用。

实例名是普通的 `suite.name`。启用 `platest_discover_tests` 后，可以用
`ctest -R '^Backend[.]renders_cpu$'` 只运行 CPU 用例，也可用
`ctest --rerun-failed` 重跑失败实例。各实例的耗时、结果和 JUnit 报告独立记录。

## 致命断言与线程

GoogleTest 的致命断言从断言所在函数返回。PlaTest 在 C++ 中抛出内部控制异常，
结束当前测试阶段并运行 RAII 清理。下面的辅助函数断言失败时，`verify_output()` 不会执行。
[GoogleTest 断言语义](https://google.github.io/googletest/reference/assertions.html)

```cpp
void require_ready(bool ready) { PT_ASSERT_TRUE(ready); }

PT_TEST(Pipeline, output) {
    require_ready(prepare());
    verify_output();
}
```

异常测试优先使用 `PT_EXPECT_THROW` 或 `PT_ASSERT_THROW`。自己捕获时，尽量捕获明确类型。
已有的 `catch (...)` 若用于清理，应在清理后用 `throw;` 继续传播。

```cpp
try {
    require_ready(prepare());
} catch (...) {
    release_external_resource();
    throw;
}
```

会执行致命断言或 `PT_SKIP` 的调用链应允许异常传播。让 `noexcept` 辅助函数返回结果，
再由测试调用点断言，避免控制异常触发 `std::terminate`。

```cpp
const bool ready = prepare_noexcept();
PT_ASSERT_TRUE(ready);
```

后台线程和框架回调通过线程安全的队列、promise 或 future 返回结果。等待完成后，
在运行测试的线程执行断言。用 `PT_SCOPED_TRACE` 附加索引和输入信息，
它会进入该作用域内的失败诊断。

```cpp
auto result = std::async(std::launch::async, [&] { return compute(input); });
PT_SCOPED_TRACE("backend=cpu, input=" << input_id);
PT_EXPECT_DOUBLE_EQ(expected, result.get());
```

## CI 报告与 Windows 路径

通过 `ctest --output-junit` 保存本次 CTest 结果，再用 `platest_ctest_html` 转换。
即使用例失败，仍应在 CI 的后续步骤转换已生成的 XML，并让 CI 保留原 CTest 结论。
工具会保留 CTest 记录的超时、崩溃、跳过和失败输出。直接运行调试时仍可用
`--pt_html`。详情见 [HTML 报告用法](../README.md#html-报告)。

Windows 默认入口读取 UTF-16 命令行。HTML 和 JUnit 文件均通过宽字符路径打开。
自定义 Windows 入口可以从 `wmain` 调用 `pt_run_all_w(argc, argv)`。
调用窄字符 C API 时，报告路径使用 UTF-8。
[Windows Unicode 命令行](https://learn.microsoft.com/en-us/windows/win32/api/shellapi/nf-shellapi-commandlinetoargvw)
[Windows 宽字符文件路径](https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/fopen-wfopen)
