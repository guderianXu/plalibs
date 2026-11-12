#include <platest/platest.h>
static int add(int a, int b) { return a + b; }
PT_TEST(math, addition) { PT_EXPECT_EQ_INT(5, add(2, 3)); }
PT_TEST(strings, equality) { PT_EXPECT_STREQ("hello", "hello"); }
