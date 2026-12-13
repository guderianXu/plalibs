#include <platest/platest.h>

static void report_test(void) { PT_EXPECT_TRUE(1); }
static const pt_test_spec definition = {"api", "unicode_reports", report_test, NULL, NULL};

int main(void) {
    pt_run_options options = PT_RUN_OPTIONS_INIT;
    pt_run_result result;
    if (!pt_register_test(&definition)) return 2;
    options.junit_path = "api-\xf0\x9f\x9a\x80.xml";
    if (pt_run_with_html(&options, "api-\xf0\x9f\x9a\x80.html", &result) != 0) return 2;
    return result.passed == 1 ? 0 : 1;
}
