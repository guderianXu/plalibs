#include <cmath>
#include <limits>
#include <platest/platest.hpp>
#include <string>
#include <vector>

PT_TEST(cpp, strings) { PT_EXPECT_EQ(std::string("same"), std::string("same")); }
PT_TEST(cpp, vectors) {
    std::vector<int> a{1, 2}, b{1, 2};
    PT_ASSERT_EQ(a, b);
}
PT_TEST(cpp, once) {
    int expected = 1, actual = 1;
    PT_EXPECT_EQ(expected++, actual++);
    PT_ASSERT_EQ(2, actual);
    PT_EXPECT_EQ(2u, actual);
    PT_EXPECT_EQ(true, true);
    PT_ASSERT_EQ(2, expected);
}
static int destroyed, torn_down;
class Resource : public platest::Test {
protected:
    int value = 0;
    void SetUp() override { value = 42; }
    void TearDown() override { ++torn_down; }
    ~Resource() override { ++destroyed; }
};
PT_TEST_F(Resource, value) { PT_ASSERT_EQ(42, value); }
PT_TEST(zz, fixture_cleanup) {
    PT_EXPECT_EQ(1, destroyed);
    PT_EXPECT_EQ(1, torn_down);
}

#include <stdexcept>
PT_TEST(cpp, exception_assertions) {
    int calls = 0;
    PT_ASSERT_THROW(++calls; throw std::runtime_error("expected"), std::runtime_error);
    PT_EXPECT_EQ(1, calls);
    PT_EXPECT_THROW(throw std::runtime_error("derived"), std::exception);
    PT_EXPECT_THROW(throw 7, int);
    PT_ASSERT_NO_THROW(++calls);
    PT_EXPECT_NO_THROW(++calls);
    PT_EXPECT_EQ(3, calls);
    PT_ASSERT_THROW_CHECK(throw std::runtime_error("detail"), std::runtime_error,
        [](const std::runtime_error &error) { PT_EXPECT_STREQ("detail", error.what()); });
}
PT_TEST(cpp, scoped_context_cleanup) {
    const size_t depth = pt_context_depth();
    {
        PT_SCOPED_TRACE("outer " << 42);
        PT_ASSERT_EQ(depth + 1, pt_context_depth());
        {
            PT_SCOPED_TRACE("inner");
            PT_EXPECT_EQ(depth + 2, pt_context_depth());
        }
        PT_EXPECT_EQ(depth + 1, pt_context_depth());
        try {
            PT_SCOPED_TRACE("caught locally");
            throw std::runtime_error("handled");
        } catch (const std::runtime_error &) {}
        PT_EXPECT_EQ(depth + 1, pt_context_depth());
    }
    PT_EXPECT_EQ(depth, pt_context_depth());
}

struct OrderedOnly {
    int value;
    bool operator<(const OrderedOnly &other) const { return value < other.value; }
};
PT_TEST(cpp, comparisons) {
    int left = 1, right = 2;
    PT_ASSERT_LT(left++, right++);
    PT_EXPECT_EQ(2, left);
    PT_EXPECT_EQ(3, right);
    PT_EXPECT_NE(-1, UINTMAX_MAX);
    PT_EXPECT_LT(-1, 0u);
    PT_EXPECT_LE(INTMAX_MIN, INTMAX_MIN);
    PT_EXPECT_GT(UINTMAX_MAX, -1);
    PT_EXPECT_GE(2u, 2);
    PT_ASSERT_LT(OrderedOnly{1}, OrderedOnly{2});
    PT_EXPECT_LT(std::string("a"), std::string("b"));
}

template<class T> static T advance_ulps(T value, T toward, unsigned steps) {
    for (unsigned i = 0; i < steps; ++i) value = std::nextafter(value, toward);
    return value;
}

PT_TEST(cpp, float_ulps) {
    const float fi = std::numeric_limits<float>::infinity();
    const double di = std::numeric_limits<double>::infinity();
    const float fs = std::numeric_limits<float>::denorm_min();
    const double ds = std::numeric_limits<double>::denorm_min();
    PT_EXPECT_FLOAT_EQ(1.0f, advance_ulps(1.0f, fi, 4));
    PT_ASSERT_DOUBLE_EQ(1e200, advance_ulps(1e200, di, 4));
    PT_ASSERT_FLOAT_EQ(-1.0f, advance_ulps(-1.0f, -fi, 4));
    PT_EXPECT_DOUBLE_EQ(-1.0, advance_ulps(-1.0, -di, 4));
    PT_EXPECT_FLOAT_EQ(-0.0f, 0.0f);
    PT_EXPECT_DOUBLE_EQ(0.0, -0.0);
    PT_EXPECT_FLOAT_EQ(-2 * fs, 2 * fs);
    PT_EXPECT_DOUBLE_EQ(-2 * ds, 2 * ds);
    PT_EXPECT_FLOAT_EQ(fi, advance_ulps(fi, 0.0f, 4));
    PT_EXPECT_DOUBLE_EQ(-di, advance_ulps(-di, 0.0, 4));
    PT_EXPECT_FLOAT_EQ(fi, fi);
    PT_EXPECT_DOUBLE_EQ(-di, -di);
    int calls = 0;
    const auto actual = [&] { ++calls; return 1.0; };
    PT_EXPECT_DOUBLE_EQ(1.0, actual());
    PT_EXPECT_EQ_INT(1, calls);
}
