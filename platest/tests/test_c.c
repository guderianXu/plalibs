#include <platest/platest.h>
#include <math.h>
#include <stdint.h>

PT_TEST(c, integers) {
    int count = 0;
    PT_EXPECT_EQ_INT(0, count++);
    PT_ASSERT_EQ_INT(1, count);
    PT_EXPECT_EQ_INT(INTMAX_MIN, INTMAX_MIN);
    PT_EXPECT_EQ_UINT(UINTMAX_MAX, UINTMAX_MAX);
}
PT_TEST(c, strings) {
    char actual[] = "same";
    PT_EXPECT_STREQ("same", actual);
    PT_EXPECT_STREQ(NULL, NULL);
}
PT_TEST(c, floating) {
    PT_EXPECT_NEAR(0.3, 0.1 + 0.2, 1e-12);
    PT_EXPECT_NEAR(INFINITY, INFINITY, 0);
}
PT_TEST(c, boolean) {
    int count = 0;
    PT_EXPECT_FALSE(count++);
    PT_ASSERT_TRUE(count == 1);
}
static int resource;
static void setup(void) { resource = 42; }
static void teardown(void) { resource = 0; }
PT_TEST_WITH_FIXTURE(fixture, a_use, setup, teardown) { PT_ASSERT_EQ_INT(42, resource); }
PT_TEST(fixture, b_cleanup) { PT_EXPECT_EQ_INT(0, resource); }
PT_TEST(c, comparisons) {
    int left = 1, right = 2;
    PT_EXPECT_LT_INT(left++, right++);
    PT_EXPECT_EQ_INT(2, left);
    PT_EXPECT_EQ_INT(3, right);
    PT_ASSERT_NE_INT(INTMAX_MIN, INTMAX_MAX);
    PT_ASSERT_LE_INT(INTMAX_MIN, INTMAX_MIN);
    PT_EXPECT_GT_INT(0, -1);
    PT_EXPECT_GE_INT(INTMAX_MAX, INTMAX_MAX);
    PT_EXPECT_NE_UINT((uintmax_t)0, UINTMAX_MAX);
    PT_EXPECT_LT_UINT((uintmax_t)0, UINTMAX_MAX);
    PT_EXPECT_LE_UINT(UINTMAX_MAX, UINTMAX_MAX);
    PT_ASSERT_GT_UINT(UINTMAX_MAX, (uintmax_t)0);
    PT_ASSERT_GE_UINT(UINTMAX_MAX, UINTMAX_MAX);
}
