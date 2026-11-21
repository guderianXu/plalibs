#include <platest/platest.h>
#include <stdio.h>

static int calls, cleaned;
static void setup_fail(void) { PT_ASSERT_TRUE(0); }
static void cleanup(void) { ++cleaned; }
static void body(void) { ++calls; }
static void fatal(void) { PT_ASSERT_EQ_INT(1, 2); ++calls; }
static void multiple(void) { PT_EXPECT_EQ_INT(1, 2); PT_EXPECT_EQ_INT(3, 4); }
static void skip(void) { PT_SKIP("runtime skip"); }
static pt_test a = {"runtime", "a", body, NULL, NULL, NULL};
static pt_test b = {"runtime", "b", body, setup_fail, cleanup, NULL};
static pt_test c = {"runtime", "c", fatal, NULL, NULL, NULL};
static pt_test duplicate = {"runtime", "a", body, NULL, NULL, NULL};
static const pt_test_spec modern = {"modern", "multiple", multiple, NULL, NULL};
static const pt_test_spec skipped_test = {"modern", "skipped", skip, NULL, NULL};
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "runtime check failed: %s\n", #expr); return 1; } } while (0)
int main(int argc, char **argv) {
    char program[] = "runtime", filter[] = "--pt_filter=runtime.a";
    char *args[] = {program, filter};
    pt_run_options options = PT_RUN_OPTIONS_INIT;
    pt_run_result result;
    a.next = &a; /* Legacy linkage is not read or modified by the library. */
    pt_register(&a);
    pt_register(&a);
    options.filter = "runtime.a";
    CHECK(pt_run(&options, &result) == 0);
    CHECK(result.status == 0 && result.registered == 1 && result.selected == 1);
    CHECK(result.passed == 1 && result.failed == 0 && result.skipped == 0 && result.assertion_failures == 0);
    CHECK(pt_run_all(2, args) == 0);
    CHECK(calls == 2 && a.next == &a);
    options.list_only = 1;
    CHECK(pt_run(&options, &result) == 0 && result.selected == 1 && result.passed == 0);
    CHECK(calls == 2);
    options.list_only = 0;
    options.filter = "absent.*";
    CHECK(pt_run(&options, &result) == 2 && result.status == 2 && result.selected == 0);
    options.list_only = 2;
    CHECK(pt_run(&options, &result) == 2 && result.registered == 1 && result.selected == 0);
    options.list_only = 0;
    options.junit_path = "";
    CHECK(pt_run(&options, &result) == 2 && result.status == 2);
    options.junit_path = NULL;
    pt_register(&b);
    pt_register(&c);
    CHECK(pt_run(NULL, &result) == 1);
    CHECK(result.registered == 3 && result.selected == 3 && result.passed == 1 && result.failed == 2);
    CHECK(result.assertion_failures == 2 && result.skipped == 0);
    CHECK(!pt_has_failure() && pt_failure_count() == 0);
    CHECK(calls == 3 && cleaned == 1);
    CHECK(pt_register_test(&modern) == 1);
    CHECK(pt_register_test(&modern) == 1);
    CHECK(pt_register_test(&skipped_test) == 1);
    options.filter = "modern.*";
    CHECK(pt_run(&options, &result) == 1 && result.status == 1);
    CHECK(result.registered == 5 && result.selected == 2 && result.failed == 1 && result.skipped == 1);
    CHECK(result.assertion_failures == 2 && result.passed == 0);
    CHECK(pt_failure_count() == 0 && !pt_has_failure() && !pt_is_skipped());
    if (argc > 1) {
        options.junit_path = argv[1];
        CHECK(pt_run(&options, &result) == 1 && result.selected == 2 && result.assertion_failures == 2);
        {
            char invalid_path[4096];
            int length = snprintf(invalid_path, sizeof(invalid_path), "%s/child.xml", argv[1]);
            CHECK(length >= 0 && (size_t)length < sizeof(invalid_path));
            options.filter = "runtime.a";
            options.junit_path = invalid_path;
            CHECK(pt_run(&options, &result) == 2 && result.status == 2);
            CHECK(result.selected == 1 && result.passed == 1 && result.failed == 0 && result.assertion_failures == 0);
        }
        options.junit_path = NULL;
    }
    if (argc > 2) {
        options.filter = NULL;
        CHECK(pt_run_with_html(&options, argv[2], &result) == 1);
        CHECK(result.selected == 5 && result.passed == 1 && result.failed == 3 && result.skipped == 1);
        options.filter = "runtime.a";
        CHECK(pt_run(&options, &result) == 0 && result.passed == 1);
    }
    CHECK(pt_run_all(0, NULL) == 2);
    pt_register(&duplicate);
    CHECK(pt_run_all(1, args) == 2);
    CHECK(pt_run(NULL, &result) == 2 && result.registered == 5 && result.selected == 0);
    return 0;
}
