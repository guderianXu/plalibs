#ifndef PLATEST_H
#define PLATEST_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PT_VERSION "0.3.0"
typedef void (*pt_callback)(void);
/* Preferred immutable definition. Keep the definition and strings alive until exit. */
typedef struct pt_test_spec {
    const char *suite;
    const char *name;
    pt_callback run;
    pt_callback setup;
    pt_callback teardown;
} pt_test_spec;
/* Returns 1 on success (including repeated registration of the same definition). */
int pt_register_test(const pt_test_spec *test);

/* Legacy descriptor: retained for source compatibility. next is ignored. */
typedef struct pt_test {
    const char *suite;
    const char *name;
    pt_callback run;
    pt_callback setup;
    pt_callback teardown;
    struct pt_test *next;
} pt_test;

void pt_register(pt_test *test);
typedef struct pt_run_options {
    const char *filter;       /* NULL matches all tests. */
    const char *junit_path;   /* NULL disables XML output. */
    int list_only;            /* 0 executes; 1 only lists matching tests. */
} pt_run_options;
#define PT_RUN_OPTIONS_INIT {NULL, NULL, 0}

typedef struct pt_run_result {
    size_t registered;
    size_t selected;
    size_t passed;
    size_t failed;
    size_t skipped;
    size_t assertion_failures;
    int status;
} pt_run_result;

/* 0: success, 1: test failures, 2: configuration or infrastructure error.
 * options/result may be NULL. A supplied result is initialized on every call.
 * In list_only mode selected is populated and execution counters remain zero. */
int pt_run(const pt_run_options *options, pt_run_result *result);
/* Same as pt_run, with an optional HTML output path distinct from junit_path. */
int pt_run_with_html(const pt_run_options *options, const char *html_path, pt_run_result *result);
/* CLI wrapper: --pt_ctest additionally returns 77 for one successfully skipped
 * test, after all report I/O succeeds. pt_run() always uses statuses 0/1/2. */
int pt_run_all(int argc, char **argv);
#ifdef _WIN32
/* For custom wmain runners. Narrow report paths in all APIs are UTF-8. */
int pt_run_all_w(int argc, wchar_t **argv);
#endif
void pt_fail(const char *file, int line, const char *message);
void pt_skip(const char *file, int line, const char *reason);
/* Context strings are copied. Restore the saved depth when leaving a scope. */
size_t pt_context_depth(void);
int pt_push_context(const char *file, int line, const char *message);
void pt_restore_context(size_t depth);
size_t pt_failure_count(void); /* Failures recorded in the current test or benchmark. */
int pt_has_failure(void);
int pt_is_skipped(void);
typedef enum pt_comparison {
    PT_COMPARE_EQ, PT_COMPARE_NE, PT_COMPARE_LT,
    PT_COMPARE_LE, PT_COMPARE_GT, PT_COMPARE_GE
} pt_comparison;
int pt_check_int_op(intmax_t left, intmax_t right, pt_comparison op,
                    const char *expr, const char *file, int line);
int pt_check_uint_op(uintmax_t left, uintmax_t right, pt_comparison op,
                     const char *expr, const char *file, int line);
int pt_check_int(intmax_t expected, intmax_t actual, const char *expr,
                 const char *file, int line);
int pt_check_uint(uintmax_t expected, uintmax_t actual, const char *expr,
                  const char *file, int line);
int pt_check_str(const char *expected, const char *actual, const char *expr,
                 const char *file, int line);
int pt_check_near(double expected, double actual, double tolerance,
                  const char *expr, const char *file, int line);
int pt_check_float(float expected, float actual, const char *expr, const char *file, int line);
int pt_check_double(double expected, double actual, const char *expr, const char *file, int line);

#ifdef __cplusplus
}
#endif

#define PT_DETAIL_NAME(s, n) pt_test_##s##_##n
#define PT_DETAIL_DESC(s, n) pt_descriptor_##s##_##n
#define PT_DETAIL_REGISTER(s, n) pt_register_##s##_##n

/* Explicit registration is available for toolchains without startup hooks. */
#define PT_REGISTER(s, n) pt_register_test(&PT_DETAIL_DESC(s, n))

#if defined(__cplusplus)
#define PT_DETAIL_AUTO(s, n) \
    namespace { struct PT_DETAIL_REGISTER(s, n) { \
        PT_DETAIL_REGISTER(s, n)() { PT_REGISTER(s, n); } \
    } pt_registration_##s##_##n; }
#elif defined(__GNUC__) || defined(__clang__)
#define PT_DETAIL_AUTO(s, n) \
    static void PT_DETAIL_REGISTER(s, n)(void) __attribute__((constructor)); \
    static void PT_DETAIL_REGISTER(s, n)(void) { PT_REGISTER(s, n); }
#elif defined(_MSC_VER)
#pragma section(".CRT$XCV", read)
#if defined(_M_IX86)
#define PT_DETAIL_MSVC_SYMBOL_PREFIX "_"
#else
#define PT_DETAIL_MSVC_SYMBOL_PREFIX ""
#endif
#define PT_DETAIL_MSVC_STRINGIZE_IMPL(symbol) #symbol
#define PT_DETAIL_MSVC_STRINGIZE(symbol) PT_DETAIL_MSVC_STRINGIZE_IMPL(symbol)
/* Keep suite and name distinct when both can contain underscores. */
#define PT_DETAIL_MSVC_REGISTRATION(s, n) pt_registration_##s##$##n
/* External linkage survives /Zc:inline; /include keeps the CRT entry under /OPT:REF. */
#define PT_DETAIL_AUTO(s, n) \
    static void __cdecl PT_DETAIL_REGISTER(s, n)(void); \
    __pragma(comment(linker, "/include:" PT_DETAIL_MSVC_SYMBOL_PREFIX \
                             PT_DETAIL_MSVC_STRINGIZE(PT_DETAIL_MSVC_REGISTRATION(s, n)))) \
    __declspec(allocate(".CRT$XCV")) \
    void (__cdecl * const PT_DETAIL_MSVC_REGISTRATION(s, n))(void) = PT_DETAIL_REGISTER(s, n); \
    static void __cdecl PT_DETAIL_REGISTER(s, n)(void) { PT_REGISTER(s, n); }
#else
#define PT_DETAIL_AUTO(s, n)
#endif

#ifndef __cplusplus
#define PT_TEST_WITH_FIXTURE(s, n, before, after) \
    static void PT_DETAIL_NAME(s, n)(void); \
    static const pt_test_spec PT_DETAIL_DESC(s, n) = {#s, #n, PT_DETAIL_NAME(s, n), before, after}; \
    PT_DETAIL_AUTO(s, n) \
    static void PT_DETAIL_NAME(s, n)(void)
#define PT_TEST(s, n) PT_TEST_WITH_FIXTURE(s, n, NULL, NULL)
#define PT_DETAIL_ABORT() return
#endif

#define PT_EXPECT_TRUE(expr) do { \
    if (!(expr)) pt_fail(__FILE__, __LINE__, "Expected true: " #expr); \
} while (0)
#define PT_ASSERT_TRUE(expr) do { \
    if (!(expr)) { pt_fail(__FILE__, __LINE__, "Expected true: " #expr); PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_FALSE(expr) PT_EXPECT_TRUE(!(expr))
#define PT_ASSERT_FALSE(expr) PT_ASSERT_TRUE(!(expr))
#define PT_DETAIL_CHECK(kind, expected, actual) \
    pt_check_##kind((expected), (actual), #expected " == " #actual, __FILE__, __LINE__)
/* Optional strict C11 operand categories. sizeof/_Generic do not evaluate v. */
#if !defined(__cplusplus) && defined(PT_STRICT_C_INTEGERS) && PT_STRICT_C_INTEGERS
#if !defined(__STDC_VERSION__) || __STDC_VERSION__ < 201112L
#error "PT_STRICT_C_INTEGERS requires C11 or newer"
#endif
#include <limits.h>
#define PT_DETAIL_TYPE_int(v) ((void)sizeof(char[_Generic((v), \
    signed char: 1, short: 1, int: 1, long: 1, long long: 1, \
    char: (CHAR_MIN < 0 ? 1 : -1), _Bool: 1, default: -1)]))
#define PT_DETAIL_TYPE_uint(v) ((void)sizeof(char[_Generic((v), \
    unsigned char: 1, unsigned short: 1, unsigned int: 1, unsigned long: 1, unsigned long long: 1, \
    char: (CHAR_MIN >= 0 ? 1 : -1), _Bool: 1, default: -1)]))
#else
#define PT_DETAIL_TYPE_int(v) ((void)0)
#define PT_DETAIL_TYPE_uint(v) ((void)0)
#endif
#define PT_DETAIL_INTEGER_CHECK(kind, op, left, right, symbol) \
    (PT_DETAIL_TYPE_##kind(left), PT_DETAIL_TYPE_##kind(right), \
     pt_check_##kind##_op((left), (right), PT_COMPARE_##op, #left " " symbol " " #right, __FILE__, __LINE__))
#define PT_EXPECT_EQ_INT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(int, EQ, l, r, "=="))
#define PT_ASSERT_EQ_INT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(int, EQ, l, r, "==")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_EQ_UINT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(uint, EQ, l, r, "=="))
#define PT_ASSERT_EQ_UINT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(uint, EQ, l, r, "==")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_NE_INT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(int, NE, l, r, "!="))
#define PT_ASSERT_NE_INT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(int, NE, l, r, "!=")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_NE_UINT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(uint, NE, l, r, "!="))
#define PT_ASSERT_NE_UINT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(uint, NE, l, r, "!=")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_LT_INT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(int, LT, l, r, "<"))
#define PT_ASSERT_LT_INT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(int, LT, l, r, "<")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_LT_UINT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(uint, LT, l, r, "<"))
#define PT_ASSERT_LT_UINT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(uint, LT, l, r, "<")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_LE_INT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(int, LE, l, r, "<="))
#define PT_ASSERT_LE_INT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(int, LE, l, r, "<=")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_LE_UINT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(uint, LE, l, r, "<="))
#define PT_ASSERT_LE_UINT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(uint, LE, l, r, "<=")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_GT_INT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(int, GT, l, r, ">"))
#define PT_ASSERT_GT_INT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(int, GT, l, r, ">")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_GT_UINT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(uint, GT, l, r, ">"))
#define PT_ASSERT_GT_UINT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(uint, GT, l, r, ">")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_GE_INT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(int, GE, l, r, ">="))
#define PT_ASSERT_GE_INT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(int, GE, l, r, ">=")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_GE_UINT(l, r) ((void)PT_DETAIL_INTEGER_CHECK(uint, GE, l, r, ">="))
#define PT_ASSERT_GE_UINT(l, r) do { \
    if (!PT_DETAIL_INTEGER_CHECK(uint, GE, l, r, ">=")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_STREQ(e, a) ((void)PT_DETAIL_CHECK(str, e, a))
#define PT_ASSERT_STREQ(e, a) do { if (!PT_DETAIL_CHECK(str, e, a)) { PT_DETAIL_ABORT(); } } while (0)
#define PT_EXPECT_NEAR(e, a, t) ((void)pt_check_near((e), (a), (t), #e " ~= " #a, __FILE__, __LINE__))
#define PT_ASSERT_NEAR(e, a, t) do { \
    if (!pt_check_near((e), (a), (t), #e " ~= " #a, __FILE__, __LINE__)) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_DETAIL_FLOAT_CHECK(kind, e, a) \
    pt_check_##kind((e), (a), #e " ~= " #a, __FILE__, __LINE__)
#define PT_EXPECT_FLOAT_EQ(e, a) ((void)PT_DETAIL_FLOAT_CHECK(float, e, a))
#define PT_ASSERT_FLOAT_EQ(e, a) do { \
    if (!PT_DETAIL_FLOAT_CHECK(float, e, a)) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_DOUBLE_EQ(e, a) ((void)PT_DETAIL_FLOAT_CHECK(double, e, a))
#define PT_ASSERT_DOUBLE_EQ(e, a) do { \
    if (!PT_DETAIL_FLOAT_CHECK(double, e, a)) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_FAIL(message) do { pt_fail(__FILE__, __LINE__, (message)); PT_DETAIL_ABORT(); } while (0)
#define PT_SKIP(reason) do { pt_skip(__FILE__, __LINE__, (reason)); PT_DETAIL_ABORT(); } while (0)

#endif
