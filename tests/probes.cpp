#include <cmath>
#include <platest/platest.hpp>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

PT_TEST(expect, continues) {
    PT_EXPECT_EQ(1, 2);
    std::puts("CONTINUED");
    PT_EXPECT_STREQ(nullptr, "value");
}
struct Guard { ~Guard() { std::puts("DESTROYED"); } };
static void fatal_helper() { PT_ASSERT_TRUE(false); }
PT_TEST(fatal, unwinds) {
    Guard guard;
    fatal_helper();
    std::puts("UNREACHABLE");
}
PT_TEST(skip, reason) { PT_SKIP("later <&\"'>"); }
PT_TEST(exception, standard) { throw std::runtime_error("unexpected <&>"); }
PT_TEST(exception, unknown) { throw 42; }
PT_TEST(print, unprintable) { PT_EXPECT_EQ(std::vector<int>{1}, std::vector<int>{2}); }
PT_TEST(integer, signed_unsigned) { PT_EXPECT_EQ(-1, UINTMAX_MAX); }
PT_TEST(near, nan) { PT_EXPECT_NEAR(0, std::numeric_limits<double>::quiet_NaN(), 1); }
PT_TEST(near, invalid_tolerance) { PT_EXPECT_NEAR(1, 1, -1); }
PT_TEST(near, infinite_tolerance) {
    PT_EXPECT_NEAR(1, 2, std::numeric_limits<double>::infinity());
}
PT_TEST(escape, control) { PT_FAIL("bad <&\"'>\x01"); }
class BadSetup : public platest::Test {
protected:
    void SetUp() override { PT_ASSERT_TRUE(false); }
    void TearDown() override { std::puts("TEARDOWN"); }
    ~BadSetup() override { std::puts("FIXTURE_DESTROYED"); }
};
PT_TEST_F(BadSetup, suppressed) { std::puts("UNREACHABLE"); }
class ThrowSetup : public platest::Test {
protected:
    void SetUp() override { throw std::runtime_error("setup error"); }
    void TearDown() override { std::puts("TEARDOWN"); }
};
PT_TEST_F(ThrowSetup, suppressed) { std::puts("UNREACHABLE"); }

PT_TEST(throws, missing) {
    PT_EXPECT_THROW((void)0, std::runtime_error);
    std::puts("CONTINUED");
}
PT_TEST(throws, wrong_standard) { PT_EXPECT_THROW(throw std::logic_error("wrong detail"), std::runtime_error); }
PT_TEST(throws, wrong_unknown) { PT_EXPECT_THROW(throw 7, std::runtime_error); }
PT_TEST(throws, no_throw_standard) { PT_EXPECT_NO_THROW(throw std::runtime_error("unexpected")); }
PT_TEST(throws, no_throw_unknown) { PT_EXPECT_NO_THROW(throw 42); }
PT_TEST(throws, fatal) {
    Guard guard;
    PT_ASSERT_THROW((void)0, std::runtime_error);
    std::puts("UNREACHABLE");
}
PT_TEST(throws, fatal_no_throw) {
    PT_ASSERT_NO_THROW(throw 42);
    std::puts("UNREACHABLE");
}
PT_TEST(throws, preserves_fatal) {
    PT_EXPECT_THROW(PT_ASSERT_TRUE(false), std::exception);
    std::puts("UNREACHABLE");
}
PT_TEST(throws, preserves_fatal_no_throw) {
    PT_EXPECT_NO_THROW(PT_FAIL("original failure"));
    std::puts("UNREACHABLE");
}
PT_TEST(throws, preserves_skip) {
    PT_EXPECT_THROW(PT_SKIP("original skip"), std::exception);
    std::puts("UNREACHABLE");
}
PT_TEST(throws, check_failure) {
    PT_ASSERT_THROW_CHECK(throw std::runtime_error("actual"), std::runtime_error,
        [](const std::runtime_error &error) { PT_ASSERT_STREQ("expected", error.what()); });
    std::puts("UNREACHABLE");
}
PT_TEST(trace, nested) {
    PT_SCOPED_TRACE("layout <&> width=" << 3);
    {
        PT_SCOPED_TRACE("pixel x=" << 1 << ", y=" << 2);
        PT_EXPECT_EQ(1, 2);
    }
    PT_EXPECT_EQ(3, 4);
}
PT_TEST(trace, after_unwind) {
    try {
        PT_SCOPED_TRACE("STALE_CONTEXT");
        throw 1;
    } catch (int) {}
    PT_EXPECT_TRUE(false);
}
PT_TEST(trace, fatal) {
    PT_SCOPED_TRACE("fatal context");
    PT_ASSERT_TRUE(false);
}
PT_TEST(trace, z_no_leak) { PT_EXPECT_EQ(std::size_t(0), pt_context_depth()); }
enum class DiagnosticEnum : unsigned char { value = 200 };
PT_TEST(print, enum_value) { PT_EXPECT_EQ(DiagnosticEnum::value, static_cast<DiagnosticEnum>(201)); }
PT_TEST(print, byte_values) { PT_EXPECT_EQ(static_cast<unsigned char>(0), static_cast<unsigned char>(255)); }
class ThrowConstructor : public platest::Test {
public:
    ThrowConstructor() { throw std::runtime_error("constructor detail"); }
};
PT_TEST_F(ThrowConstructor, suppressed) { std::puts("UNREACHABLE"); }
class ThrowTeardown : public platest::Test {
    void TearDown() override { throw std::runtime_error("teardown detail"); }
};
PT_TEST_F(ThrowTeardown, recorded) {}

PT_TEST(throws, callback_expect_fatal) {
    PT_ASSERT_THROW_CHECK(throw std::runtime_error("error"), std::runtime_error,
        [](const std::runtime_error &) { PT_EXPECT_EQ(1, 2); });
    std::puts("UNREACHABLE");
}
PT_TEST(throws, callback_expect_continues) {
    PT_EXPECT_THROW_CHECK(throw std::runtime_error("error"), std::runtime_error,
        [](const std::runtime_error &) { PT_EXPECT_EQ(1, 2); });
    std::puts("CONTINUED");
}
PT_TEST(throws, prior_failure) {
    PT_EXPECT_EQ(1, 2);
    PT_ASSERT_THROW_CHECK(throw std::runtime_error("error"), std::runtime_error,
        [](const std::runtime_error &) {});
    std::puts("CONTINUED");
}
PT_TEST(throws, body_expect_fatal) {
    PT_ASSERT_THROW(PT_EXPECT_EQ(1, 2); throw std::runtime_error("expected"), std::runtime_error);
    std::puts("UNREACHABLE");
}
PT_TEST(compare, ne) { PT_EXPECT_NE(2, 2); }
PT_TEST(compare, lt) { PT_EXPECT_LT(UINTMAX_MAX, -1); }
PT_TEST(compare, le) { PT_EXPECT_LE(3, 2); }
PT_TEST(compare, gt) { PT_EXPECT_GT(-1, UINTMAX_MAX); }
PT_TEST(compare, ge) { PT_EXPECT_GE(2, 3); }
PT_TEST(compare, fatal) { PT_ASSERT_LT(2, 1); std::puts("UNREACHABLE"); }

PT_TEST(ulp, float_five) {
    float actual = 1.0f;
    for (int i = 0; i < 5; ++i) actual = std::nextafter(actual, 2.0f);
    PT_EXPECT_FLOAT_EQ(1.0f, actual);
    std::puts("CONTINUED");
}
PT_TEST(ulp, double_five) {
    double actual = -1e200;
    for (int i = 0; i < 5; ++i) actual = std::nextafter(actual, 0.0);
    PT_ASSERT_DOUBLE_EQ(-1e200, actual);
    std::puts("UNREACHABLE");
}
PT_TEST(ulp, boundaries) {
    const float fs = std::numeric_limits<float>::denorm_min();
    const double ds = std::numeric_limits<double>::denorm_min();
    const float fi = std::numeric_limits<float>::infinity();
    const double di = std::numeric_limits<double>::infinity();
    float far_float = fi;
    double far_double = -di;
    for (int i = 0; i < 5; ++i) {
        far_float = std::nextafter(far_float, 0.0f);
        far_double = std::nextafter(far_double, 0.0);
    }
    PT_EXPECT_FLOAT_EQ(-2 * fs, 3 * fs);
    PT_EXPECT_DOUBLE_EQ(-2 * ds, 3 * ds);
    PT_EXPECT_FLOAT_EQ(fi, far_float);
    PT_EXPECT_DOUBLE_EQ(-di, far_double);
    PT_EXPECT_FLOAT_EQ(-fi, fi);
    PT_EXPECT_DOUBLE_EQ(0.0, std::numeric_limits<double>::quiet_NaN());
    const float nan = std::numeric_limits<float>::quiet_NaN();
    PT_EXPECT_FLOAT_EQ(nan, nan);
}
