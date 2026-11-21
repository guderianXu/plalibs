#include <platest/platest.h>

PT_TEST(shared, sanity) {
#ifdef SHOULD_SKIP
    PT_SKIP("Backend unavailable");
#else
    PT_EXPECT_TRUE(1);
#endif
}
