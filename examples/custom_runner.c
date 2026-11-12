#include <platest/platest.h>
#include <stdio.h>

static void addition(void) { PT_EXPECT_EQ_INT(5, 2 + 3); }
static const pt_test_spec definition = {"math", "addition", addition, NULL, NULL};

int main(void) {
    pt_run_options options = PT_RUN_OPTIONS_INIT;
    pt_run_result result;
    int status;
    if (!pt_register_test(&definition)) return 2;
    options.filter = "math.*";
    status = pt_run(&options, &result);
    printf("API result: selected=%zu, passed=%zu, failed=%zu\n",
           result.selected, result.passed, result.failed);
    return status;
}
