# platest

一个以 C99 为核心、为 C 和 C++ 项目提供测试接口的轻量测试框架库。
C++ 接口要求 C++11 和异常支持。核心库仅依赖 C 标准库，纯 C 项目不需要 C++ 编译器。

当前版本：0.3.0。已实现自动注册、断言、fixture、筛选、跳过、JUnit XML 和 CMake 安装包。

迁移 GoogleTest 用例时，可参考[迁移指南](docs/migrating-from-googletest.md)。

## 快速开始

将仓库作为子目录引入：

```cmake
add_subdirectory(third_party/platest)
add_executable(my_tests test_math.c test_vector.cpp)
target_compile_features(my_tests PRIVATE cxx_std_11)
target_link_libraries(my_tests PRIVATE platest::main)
enable_testing()
add_test(NAME my_tests COMMAND my_tests)
```

纯 C 测试：

```c
#include <platest/platest.h>

PT_TEST(math, addition) {
    PT_EXPECT_EQ_INT(5, 2 + 3);
}
```

C++ 测试：

```cpp
#include <platest/platest.hpp>
#include <vector>

PT_TEST(vector, append) {
    std::vector<int> values;
    values.push_back(42);
    PT_ASSERT_EQ(std::size_t(1), values.size());
    PT_EXPECT_EQ(42, values.front());
}
```

`platest::main` 提供默认 `main()`。自定义入口时，链接 `platest::platest`：

```c
#include <platest/platest.h>
int main(int argc, char **argv) {
    /* 在这里初始化被测系统。 */
    return pt_run_all(argc, argv);
}
```

测试源文件应直接加入可执行文件或 OBJECT 库。放进静态库时，链接器可能不抽取只含注册代码的目标文件，需使用工具链对应的 whole-archive 设置。

## 直接配置运行与读取结果

需要程序内调用时，不必构造命令行参数：

```c
pt_run_options options = PT_RUN_OPTIONS_INIT;
pt_run_result result;
options.filter = "math.*";
options.junit_path = "results.xml";
int status = pt_run(&options, &result);
/* result.selected / passed / failed / skipped / assertion_failures */
```

`pt_run(NULL, &result)` 使用默认选项；结果指针也可为 NULL。返回值与 `result.status` 一致，错误时结果也会初始化。
`registered` 是全部注册用例数，`selected` 是筛选匹配数；失败用例数 `failed` 与失败断言数 `assertion_failures` 分开统计。
`list_only=1` 只列出匹配项，执行统计均为 0。配置和结果不会创建独立运行器，当前仍只能串行调用。
完整可执行示例见 [examples/custom_runner.c](examples/custom_runner.c)。

## 手动注册

宏会自动注册。需要显式定义时，使用没有内部链表字段的描述符：

```c
static void addition(void) { PT_EXPECT_EQ_INT(5, 2 + 3); }
static const pt_test_spec test = {"math", "addition", addition, NULL, NULL};

/* 在 main 中调用，然后执行 pt_run 或 pt_run_all。 */
/* if (!pt_register_test(&test)) return 2; */
```

定义及其字符串应保持不变并存活到进程结束。同一个定义重复注册成功；不同定义使用相同套件与名字会报配置错误。
核心自行管理注册节点。旧的 `pt_test` / `pt_register()` 入口仍可用，旧结构的 `next` 字段已忽略；新代码优先使用 `pt_test_spec`。

## 断言

| 接口 | 含义 |
| --- | --- |
| `PT_EXPECT_TRUE(x)` / `PT_ASSERT_TRUE(x)` | 条件为真 |
| `PT_EXPECT_FALSE(x)` / `PT_ASSERT_FALSE(x)` | 条件为假 |
| `PT_EXPECT_EQ_INT(e, a)` / `PT_ASSERT_EQ_INT(e, a)` | 有符号整数相等 |
| `PT_EXPECT_EQ_UINT(e, a)` / `PT_ASSERT_EQ_UINT(e, a)` | 无符号整数相等 |
| `PT_EXPECT_STREQ(e, a)` / `PT_ASSERT_STREQ(e, a)` | C 字符串内容相等，允许 NULL |
| `PT_EXPECT_NEAR(e, a, tolerance)` / `PT_ASSERT_NEAR(e, a, tolerance)` | 浮点数绝对误差在容差内 |
| `PT_EXPECT_EQ(e, a)` / `PT_ASSERT_EQ(e, a)` | C++ 类型比较，使用 `operator==` |
| `PT_EXPECT_THROW(stmt, Exception)` / `PT_ASSERT_THROW(stmt, Exception)` | C++ 抛出指定类型或其派生类型 |
| `PT_EXPECT_NO_THROW(stmt)` / `PT_ASSERT_NO_THROW(stmt)` | C++ 不抛出异常 |
| `PT_EXPECT_THROW_CHECK(stmt, Exception, check)` / `PT_ASSERT_THROW_CHECK(stmt, Exception, check)` | C++ 检查异常类型，并调用检查回调 |
| `PT_FAIL(message)` | 记录失败并终止当前执行路径 |
| `PT_SKIP(reason)` | 跳过当前用例 |

`EXPECT` 失败后继续；`ASSERT` 失败后终止。每个参数只求值一次，参数之间的求值顺序遵循 C/C++ 语言规则。
C++ 的 `EQ/NE/LT/LE/GT/GE` 比较均处理整数有符号与无符号混用；不可输出的对象仍可比较，失败时显示 `<unprintable>`。
除 EQ 保留 expected/actual 标签外，关系断言显示左右操作数及实际值。

```cpp
PT_EXPECT_NE(actual, unexpected);
PT_ASSERT_LT(index, size);
PT_EXPECT_LE(-1, 0u);
PT_EXPECT_GT(size, 0u);
PT_EXPECT_GE(value, minimum);
```

C 对应提供 `_INT` 和 `_UINT` 后缀，例如 `PT_EXPECT_LT_INT(left, right)`、`PT_ASSERT_GE_UINT(left, right)`。
默认 C99 接口遵循 C 的参数转换规则，`_INT` 用于有符号整数、`_UINT` 用于无符号整数。
可选 C11 严格模式在包含头文件前定义：

```c
#define PT_STRICT_C_INTEGERS 1
#include <platest/platest.h>
/* PT_EXPECT_EQ_INT(UINTMAX_MAX, -1); 会在编译时拒绝。 */
```

严格模式拒绝符号类别混用、浮点和指针；类型检查不重复求值。C++ 优先使用无后缀的通用比较接口。
C 字符串内容比较请使用 `STREQ`，C++ 的 `EQ` 对指针使用指针比较。
浮点容差必须有限且非负；NaN 总是失败，同号无穷与自身比较成功。

**C 中的致命断言通过 `return` 退出所在的 void 函数。** 如果放进辅助函数，只退出辅助函数；调用方应检查 `pt_has_failure()` / `pt_is_skipped()` 并返回。
C++ 中通过内部异常终止测试，正常展开对象栈；不要用 `catch (...)` 吞掉框架的控制异常。

## 异常与失败上下文

```cpp
PT_TEST(errors, invalid_index) {
    std::vector<int> values;
    PT_EXPECT_THROW(values.at(1), std::out_of_range);
    PT_ASSERT_NO_THROW(values.push_back(42));
    PT_ASSERT_THROW_CHECK(values.at(2), std::out_of_range,
        [](const std::out_of_range &error) {
            PT_EXPECT_TRUE(error.what()[0] != '\0');
        });
}
```

检查回调接受 `const Exception&`，可使用普通断言验证错误码、类别等字段。
被检查语句或回调产生新的断言失败，整项检查即为失败：`EXPECT_THROW_CHECK` 继续后续代码，`ASSERT_THROW_CHECK` 在回调结束后终止当前测试阶段。
回调中的多个 EXPECT 可以收集多个字段错误；需要在回调内部立即退出时使用 ASSERT。先前已经记录的失败不会使一个正确的新检查提前终止。
异常断言不会吞掉框架的致命断言或跳过信号；不会为回调中的失败再添加一条重复失败记录。
`pt_failure_count()` 返回当前用例累计的失败断言数，测试执行范围之外返回 0。

未捕获异常会报告测试定义的文件行号和执行阶段（测试体、SetUp、TearDown、构造）。该位置是定位入口，不是实际抛出异常的语句位置。

```cpp
PT_TEST(pixels, example) {
    const int x = 3, y = 2;
    PT_SCOPED_TRACE("pixel x=" << x << ", y=" << y);
    PT_EXPECT_EQ(42, 42);
}
```

`PT_SCOPED_TRACE` 支持嵌套；活动上下文同时进入终端和 JUnit 失败消息，离开作用域时自动清理，包括异常展开。若未捕获异常在测试边界报告，已展开退出的内层上下文不再活动。普通 C 代码可保存 `pt_context_depth()`，调用 `pt_push_context(file, line, message)`，再通过 `pt_restore_context(depth)` 显式恢复；字符串由核心复制，用例结束时会清理剩余上下文。

值诊断优先使用类型的 `operator<<`（支持 ADL）。枚举在没有输出运算符时显示底层数值，字符/字节显示数值。自定义图像布局等类型可在测试辅助头中提供输出运算符，核心不依赖被测项目。

## Fixture

C 的初始化与清理使用 `void (*)(void)` 回调：

```c
static int value;
static void setup(void) { value = 42; }
static void teardown(void) { value = 0; }

PT_TEST_WITH_FIXTURE(resource, value, setup, teardown) {
    PT_ASSERT_EQ_INT(42, value);
}
```

C++ fixture 继承 `platest::Test`，每个用例创建一个新对象：

```cpp
class Resource : public platest::Test {
protected:
    int value = 0;
    void SetUp() override { value = 42; }
    void TearDown() override { value = 0; }
};

PT_TEST_F(Resource, value) {
    PT_ASSERT_EQ(42, value);
}
```

初始化失败或跳过时不执行测试体，仍执行清理。C++ 初始化或测试体抛出异常时，清理也会执行；构造失败时不调用 `TearDown()`。析构函数不得抛出异常。
fixture 名和测试名应为简单标识符；命名空间中的 fixture 可先通过别名使用。套件与测试名组合必须唯一。

## 命令行与 CI

```sh
./my_tests
./my_tests --pt_list_tests
./my_tests '--pt_filter=math.*'
./my_tests '--pt_filter=vector.app?nd' --pt_junit=results.xml
```

筛选匹配完整的 `suite.name`，支持 `*` 与 `?`，请使用 shell 引号。用例按套件名、用例名字典序运行；不要让测试依赖执行顺序。

退出码：`0` 全部通过或跳过；`1` 存在失败；`2` 参数错误、重复注册、零匹配或报告写入失败等框架错误。
JUnit 的失败数量按用例计数，每次断言失败单独记录一个 `<failure>`。已失败的用例随后调用 `PT_SKIP`，仍按失败处理。
报告路径的父目录必须已经存在，文件会被覆盖；失败信息中的文本应为 UTF-8。

## 浮点和参数化测试

`PT_EXPECT_FLOAT_EQ`、`PT_EXPECT_DOUBLE_EQ` 及其 `ASSERT` 变体按 4 ULP 比较，
适合替换 GoogleTest 对应断言。绝对容差仍可使用 `PT_EXPECT_NEAR`。

C++ 可用 `platest::TestWithParam<T>`、`PT_TEST_P` 和 `PT_INSTANTIATE_TEST`
定义具名实例。实例会被 `platest_discover_tests` 注册为可单独运行的 CTest 项。

## HTML 报告

```sh
./my_tests --pt_html=report.html
./my_tests --pt_html=report.html --pt_junit=results.xml \
  '--pt_report_title=My project' "--pt_source_root=$PWD"
```

报告可以离线打开。JUnit 写入失败等运行错误会在页首显示为 `Run error`，已执行用例保留各自的结果与计数。失败摘要排在前面，可直接展开完整诊断。套件在折叠时显示总数及各状态计数，展开后可从失败用例跳转到对应摘要。`--pt_source_root` 将该目录下的诊断位置显示为相对路径。C API 可调用 `pt_run_with_html(&options, "report.html", &result)`。HTML 和 JUnit 指向同一文件时返回 `2`，保留已有报告。Windows 默认入口支持 Unicode 路径，自定义入口可用 `pt_run_all_w`。窄字符 C API 使用 UTF-8 路径。

使用 CMake 3.21+ 并开启 `PLATEST_BUILD_TESTS` 后，可以运行完整自测并生成 `build/ctest-results.html`。

```sh
cmake --build build --target platest_self_test_html --parallel 1
```

其他项目可以开启 `PLATEST_BUILD_CTEST_REPORT` 构建并安装转换工具。先让 CTest 导出本次结果，再生成 HTML。CTest 返回非零时也可以转换已生成的 XML。

```sh
ctest --test-dir build --parallel 1 --output-junit "$PWD/ctest-results.xml"
platest_ctest_html ctest-results.xml report.html "My project"
```

汇总包含安装检查、超时、崩溃及其他 CTest 条目。转换工具的退出码表示报告是否生成成功，请使用 CTest 的退出码判断测试结果。

## 原生 Benchmark（C++11）

启用 `PLATEST_BUILD_BENCHMARK` 后，C++ 可执行文件可链接 `platest::benchmark` 和
`platest::main`，并包含 `<platest/benchmark.hpp>`。自定义入口继续调用
`pt_run_all`。普通 `PT_TEST` 和 CTest 列表保持原有行为。Benchmark 需要显式
传入 `--pt_benchmark`，可同时传入 `--pt_list_tests` 和 `--pt_filter=GLOB`。

```cpp
#include <platest/benchmark.hpp>

PT_BENCHMARK(Example, process_items) {
    auto input = make_input(10000);
    state.input_fingerprint(input_fingerprint(input));
    state.parameter("backend", "cpu");
    state.items_per_iteration(10000);
    state.measure([&] {
        auto result = process_items(input);
        state.consume(result);
    });
    PT_EXPECT_TRUE(is_input_unchanged(input));
}
```

用 `PT_BENCHMARK_INSTANCE(Example, process_items, large)` 声明独立的
`Example.process_items.large`。各实例可共享被测函数，通过 `state.parameter`
记录规模、后端和线程数。测试由运行器在调用线程串行执行。被测操作可以启动自己的
线程。每个用例调用一个测量方法：

- `state.measure(operation)` 以 `steady_clock` 计量整批墙钟时间。批次以外的
  输入构造、最终校验和作用域清理在计时之外。长任务可选每批一次。
- `state.measure_each(prepare, operation, verify)` 在每次操作前准备或重置，
  计时结束后校验或清理。每次操作都有独立读钟开销，短操作优先整批计时。
- `state.measure(operation, complete)` 每批执行 `complete` 后再停止墙钟。
  异步调用方在该回调等待整批完成。需要设备时间时，用
  `state.measure_device(batch)`，由回调接收批次迭代数，等待完成并返回该批的
  设备耗时（纳秒）。PlaTest 不推测设备是否同步。

`--pt_bench_warmup`、`--pt_bench_iterations`、`--pt_bench_samples` 分别设置
预热批数、每批操作数和测量批数，框架默认是 2、100、9。每个用例可以在计时前
用 `state.configure(config)` 设置自己的默认值。同一次运行可以混合短算子和
长任务。命令行只覆盖显式指定的字段，`state.config()` 返回最终生效的配置。

```cpp
platest::BenchmarkConfig config;
config.warmup_batches = 1;
config.iterations_per_sample = 1;
config.samples = 5;
state.configure(config);
```

预热执行相同的回调，耗时不进入结果。测量原始批次耗时按采集顺序保留。统计按每次操作计算中位数、
最小值和最大值，单位为 `ns/op`。配置每次操作的处理量后报告中位吞吐量
`items/s`。用例可在运行线程上使用普通的 `PT_EXPECT_*`、`PT_ASSERT_*` 和
`PT_SCOPED_TRACE`，建议在计时结束后校验，或把逐次校验放进
`measure_each` 的第三个回调。非致命断言允许当前回调继续，但会停止后续采样。
断言失败即使用例标为失败，报告保留源文件、行号、消息、上下文及已采集的原始样本，
统计和吞吐量留空。后续跳过不会覆盖已经发生的失败。每个用例最多保留
128 条诊断及上下文记录，超出时报告会注明。`PT_SKIP` 或 `state.skip("原因")`
可跳过当前实例。异常或无效样本也标为失败，保留此前采集的原始样本。
退出码 `0` 表示全部有效或跳过，`1` 表示存在
测量失败，`2` 表示参数、选择或报告错误。

开启 `PLATEST_BUILD_EXAMPLES` 后，下面的目标串行运行示例，并在
`build/benchmark-examples/Release/` 生成两个原生 HTML 和对应 JSON：

```sh
cmake -S . -B build -DPLATEST_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target platest_benchmark_example_reports --parallel 1
```

示例可分别按 `Example.sum_items.small` 和 `Example.sort_reset` 运行。
单配置生成器下也可直接调用：

```sh
build/platest_example_benchmark --pt_benchmark --pt_filter=Example.sort_reset \
  --pt_bench_warmup=2 --pt_bench_iterations=32 --pt_bench_samples=9 \
  --pt_html=sort-reset.html --pt_bench_json=sort-reset.json
```

HTML 和 JSON 都记录运行器的构建配置、编译器、CMake 目标系统与处理器，以及
可取得的逻辑 CPU 数。被测程序的提交、构建选项、硬件型号和驱动版本可通过
可重复的 `--pt_bench_meta=KEY=VALUE` 附加到运行，`runner.` 前缀留给 PlaTest。
每个用例用 `state.input_fingerprint("sha256:…")` 记录调用方计算的输入摘要，
也可以记录包含版本和规模的确定性输入配方。

```sh
build/platest_example_benchmark --pt_benchmark --pt_filter='Example.*' \
  --pt_bench_meta=build.revision=abc123 --pt_bench_meta=hardware.cpu='CPU 型号' \
  --pt_html=benchmarks.html --pt_bench_json=benchmarks.json
```

JSON 的 `schema_version` 为 2。顶层 `config` 记录运行默认配置，比较样本时
应读取各实例的 `config`。顶层 `metadata` 记录运行信息，各实例包含
`input_fingerprint`、`diagnostics`、参数、状态、原始 `batch_ns`、统计和吞吐量。
HTML 的 `Benchmarks` 区也显示各实例的采样配置和输入指纹，并可展开原始批次值。

## 按用例接入 CTest

```cmake
enable_testing()
platest_discover_tests(my_tests
    TEST_PREFIX my_tests.
    XML_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-results"
    PROPERTIES TIMEOUT 30)
```

安装包和 `add_subdirectory` 都提供此函数。CTest 在运行/列出测试时调用 `--pt_list_tests`，每个用例单独启动进程，并把筛选参数传给运行器。可通过 `ctest -R` 筛选、`--rerun-failed` 重跑；`TIMEOUT` 由 CTest 执行，崩溃不会阻止其他用例运行。每个用例需独立，不能依赖另一用例留下的全局状态。

`EXTRA_ARGS` 传递自定义入口参数；`PROPERTIES` 传递 CTest 属性，例如 `RESOURCE_LOCK` 防止文件夹具并发冲突。`XML_OUTPUT_DIR` 下的文件名形如 `suite.name-<id>.xml`，标识包含目标、配置和 CTest 前缀。多个目标可共用报告目录。适配器自动传入 `--pt_ctest`，使用专用退出码 `77` 映射 CTest 的 Skipped 状态，不解析终端摘要。
只有单个匹配用例正常跳过且报告写入成功时才返回 `77`；JUnit 写入失败仍返回 `2`，CTest 将其视为失败。
直接运行且未指定 `--pt_ctest` 时，跳过仍返回 `0`；`pt_run()` 的状态约定不变。

未构建的目标登记为 `<前缀><目标>.not_built`。已构建但无法列出用例的目标登记为 `<前缀><目标>.discovery_failed`，选中该项时会报告列表命令失败的原因。CTest 在筛选前仍会尝试发现各目标。用 `ctest -R '^b[.]'` 选中 B 的前缀，能覆盖 B 的用例和这两类故障项。筛选单个用例时可加 `--no-tests=error`，避免发现失败后选中零项却得到成功退出码。

支持由宏产生的简单标识符 `suite.name`；手动注册的名字若包含通配符等特殊字符，会拒绝发现。请在 `EXTRA_ARGS` 中只传入自定义入口参数。多配置生成器需要 `ctest -C <configuration>`；交叉编译需要配置目标的 `CROSSCOMPILING_EMULATOR`。

## 构建、验证与安装

```sh
cmake -S . -B build -DPLATEST_BUILD_TESTS=ON -DPLATEST_BUILD_EXAMPLES=ON
cmake --build build --parallel 1
ctest --test-dir build --parallel 1 --output-on-failure
cmake --install build --prefix /path/to/platest
```

默认只构建 C 库。开启自测需要 C99/C11、C++11 编译器和 CMake/CTest；构建、示例、完整自测及安装包验证均不依赖 Python 或第三方测试库。

自测由 C/C++ 用例及 CMake 脚本组成：命令行行为、退出码、安装接入和编译期类型拒绝由 CMake 驱动，JUnit 结构、实体转义与统计由 C++ 校验器检查。XML 校验器仅支持本项目输出的 JUnit 子集，不作为通用 XML 库。子构建显式使用单任务运行。
安装后可用：

```cmake
find_package(platest 0.3 REQUIRED CONFIG)
target_link_libraries(my_tests PRIVATE platest::main)
```

独立验证：

```sh
cc -std=c99 -Iinclude src/platest.c src/main.c examples/basic.c -o example_c
./example_c
```

## 当前边界

- 单进程、串行执行；注册、执行和断言不支持并发调用。工作线程应将结果交回测试线程再断言。
- 尚无崩溃隔离和超时控制，段错误、`abort()`、`exit()` 会影响整个测试进程。
- C++ 异常在 C++ 包装层内捕获，禁止让异常穿过 C 核心回调边界；禁用异常的 C++ 构建暂不支持。
- GCC/Clang 的 C 用例使用 constructor 属性自动注册；MSVC 使用 CRT 启动段自动注册，已通过 Visual Studio 2022 x64 的 Debug 和 Release 自测。其他 C 编译器需在入口调用 `PT_REGISTER(suite, name)`。
- C++ 使用静态对象自动注册，跨翻译单元注册顺序不会影响执行顺序。
- 0.x 阶段 API/ABI 可能调整，暂不承诺二进制兼容。

设计与后续扩展见 [docs/architecture.md](docs/architecture.md)。
