#include <platest/platest.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef SHOULD_SKIP
int main(int argc, char **argv) {
    const char *ready = getenv("PLATEST_DISCOVERY_BACKEND_B_READY");
    if (!ready || !*ready) {
        fputs("PLATEST_DISCOVERY_BACKEND_B_READY is missing; set it before running backend B\n", stderr);
        return 2;
    }
    if (strcmp(ready, "invalid-list") == 0 && argc > 1 && strcmp(argv[1], "--pt_list_tests") == 0) {
        puts("shared.sanity");
        puts("invalid listing row");
        return 0;
    }
    return pt_run_all(argc, argv);
}
#endif

PT_TEST(shared, sanity) {
#ifdef SHOULD_SKIP
    PT_SKIP("Backend unavailable");
#else
    PT_EXPECT_TRUE(1);
#endif
}
