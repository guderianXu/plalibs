#include <platest/platest.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <inttypes.h>

typedef struct pt_registry_entry {
    pt_test_spec test;
    const void *identity;
    struct pt_registry_entry *next;
} pt_registry_entry;
static pt_registry_entry *registry;
static size_t registered_count;
static int registration_error;
static int running;
static size_t failures;
static int skipped;
static char skip_reason[1024];
static int infrastructure_error;
static FILE *xml;

typedef struct pt_context_node {
    struct pt_context_node *previous;
    const char *file;
    const char *message;
    int line;
    char text[];
} pt_context_node;
static pt_context_node *contexts;
static size_t context_count;

size_t pt_context_depth(void) { return context_count; }
int pt_push_context(const char *file, int line, const char *message) {
    size_t file_size, message_size;
    pt_context_node *node;
    if (!running) {
        fprintf(stderr, "platest: context outside test execution\n");
        registration_error = 1;
        return 0;
    }
    if (!file) file = "?";
    if (!message) message = "(null)";
    file_size = strlen(file) + 1;
    message_size = strlen(message) + 1;
    if (file_size > SIZE_MAX - sizeof(*node) ||
        message_size > SIZE_MAX - sizeof(*node) - file_size) {
        infrastructure_error = 1;
        return 0;
    }
    node = (pt_context_node *)malloc(sizeof(*node) + file_size + message_size);
    if (!node) {
        fprintf(stderr, "platest: cannot allocate assertion context\n");
        infrastructure_error = 1;
        return 0;
    }
    memcpy(node->text, file, file_size);
    memcpy(node->text + file_size, message, message_size);
    node->file = node->text;
    node->message = node->text + file_size;
    node->line = line;
    node->previous = contexts;
    contexts = node;
    ++context_count;
    return 1;
}
void pt_restore_context(size_t depth) {
    while (context_count > depth) {
        pt_context_node *node = contexts;
        contexts = node->previous;
        free(node);
        --context_count;
    }
}

static int compare_tests(const pt_test_spec *a, const pt_test_spec *b) {
    int result = strcmp(a->suite, b->suite);
    return result ? result : strcmp(a->name, b->name);
}

static int register_definition(const void *identity, const pt_test_spec *test) {
    pt_registry_entry *entry, **position = &registry;
    if (running || !test || !test->suite || !test->name || !*test->suite || !*test->name || !test->run) {
        fprintf(stderr, "platest: invalid registration or registration during execution\n");
        registration_error = 1;
        return 0;
    }
    for (entry = registry; entry; entry = entry->next) {
        if (entry->identity == identity) {
            if (!compare_tests(&entry->test, test) && entry->test.run == test->run &&
                entry->test.setup == test->setup && entry->test.teardown == test->teardown) return 1;
            fprintf(stderr, "platest: a registered definition was modified\n");
            registration_error = 1;
            return 0;
        }
    }
    while (*position) {
        int order = compare_tests(&(*position)->test, test);
        if (!order) {
            fprintf(stderr, "platest: duplicate test %s.%s\n", test->suite, test->name);
            registration_error = 1;
            return 0;
        }
        if (order > 0) break;
        position = &(*position)->next;
    }
    entry = (pt_registry_entry *)malloc(sizeof(*entry));
    if (!entry) {
        fprintf(stderr, "platest: cannot allocate registration entry\n");
        registration_error = 1;
        return 0;
    }
    entry->test = *test;
    entry->identity = identity;
    entry->next = *position;
    *position = entry;
    ++registered_count;
    return 1;
}

int pt_register_test(const pt_test_spec *test) { return register_definition(test, test); }
void pt_register(pt_test *test) {
    pt_test_spec definition;
    if (!test) { (void)register_definition(NULL, NULL); return; }
    definition.suite = test->suite;
    definition.name = test->name;
    definition.run = test->run;
    definition.setup = test->setup;
    definition.teardown = test->teardown;
    (void)register_definition(test, &definition);
}

static void escape_xml(FILE *out, const char *value) {
    const unsigned char *p = (const unsigned char *)(value ? value : "(null)");
    for (; *p; ++p) {
        switch (*p) {
        case '&': fputs("&amp;", out); break;
        case '<': fputs("&lt;", out); break;
        case '>': fputs("&gt;", out); break;
        case '"': fputs("&quot;", out); break;
        case '\'': fputs("&apos;", out); break;
        default:
            if (*p < 32 && *p != '\n' && *p != '\r' && *p != '\t') fputc('?', out);
            else fputc(*p, out);
        }
    }
}

void pt_fail(const char *file, int line, const char *message) {
    const pt_context_node *context;
    if (!running) {
        fprintf(stderr, "platest: assertion outside test execution\n");
        registration_error = 1;
        return;
    }
    ++failures;
    printf("%s:%d: failure: %s\n", file ? file : "?", line, message ? message : "(null)");
    for (context = contexts; context; context = context->previous)
        printf("  context %s:%d: %s\n", context->file, context->line, context->message);
    if (xml) {
        fputs("<failure message=\"assertion failed\">", xml);
        escape_xml(xml, file);
        fprintf(xml, ":%d: ", line);
        escape_xml(xml, message);
        for (context = contexts; context; context = context->previous) {
            fputs("\n  context ", xml);
            escape_xml(xml, context->file);
            fprintf(xml, ":%d: ", context->line);
            escape_xml(xml, context->message);
        }
        fputs("</failure>\n", xml);
    }
}

void pt_skip(const char *file, int line, const char *reason) {
    if (!running) {
        fprintf(stderr, "platest: skip outside test execution\n");
        registration_error = 1;
        return;
    }
    if (!skipped) {
        printf("%s:%d: skip: %s\n", file ? file : "?", line, reason ? reason : "(null)");
        snprintf(skip_reason, sizeof(skip_reason), "%s", reason ? reason : "(null)");
    }
    skipped = 1;
}
size_t pt_failure_count(void) { return running ? failures : 0; }
int pt_has_failure(void) { return pt_failure_count() != 0; }
int pt_is_skipped(void) { return running && skipped; }

static int comparison_matches(int order, pt_comparison op) {
    switch (op) {
    case PT_COMPARE_EQ: return order == 0;
    case PT_COMPARE_NE: return order != 0;
    case PT_COMPARE_LT: return order < 0;
    case PT_COMPARE_LE: return order <= 0;
    case PT_COMPARE_GT: return order > 0;
    case PT_COMPARE_GE: return order >= 0;
    default: return 0;
    }
}
int pt_check_int_op(intmax_t left, intmax_t right, pt_comparison op,
                    const char *expr, const char *file, int line) {
    char message[1024];
    int order = (left > right) - (left < right);
    if (comparison_matches(order, op)) return 1;
    snprintf(message, sizeof(message), "%s\n  %s: %" PRIdMAX "\n    %s: %" PRIdMAX,
             expr ? expr : "?", op == PT_COMPARE_EQ ? "expected" : "left", left,
             op == PT_COMPARE_EQ ? "actual" : "right", right);
    pt_fail(file, line, message);
    return 0;
}
int pt_check_uint_op(uintmax_t left, uintmax_t right, pt_comparison op,
                     const char *expr, const char *file, int line) {
    char message[1024];
    int order = (left > right) - (left < right);
    if (comparison_matches(order, op)) return 1;
    snprintf(message, sizeof(message), "%s\n  %s: %" PRIuMAX "\n    %s: %" PRIuMAX,
             expr ? expr : "?", op == PT_COMPARE_EQ ? "expected" : "left", left,
             op == PT_COMPARE_EQ ? "actual" : "right", right);
    pt_fail(file, line, message);
    return 0;
}
int pt_check_int(intmax_t expected, intmax_t actual, const char *expr, const char *file, int line) {
    return pt_check_int_op(expected, actual, PT_COMPARE_EQ, expr, file, line);
}
int pt_check_uint(uintmax_t expected, uintmax_t actual, const char *expr, const char *file, int line) {
    return pt_check_uint_op(expected, actual, PT_COMPARE_EQ, expr, file, line);
}
int pt_check_str(const char *expected, const char *actual, const char *expr, const char *file, int line) {
    char message[2048];
    if (expected == actual || (expected && actual && strcmp(expected, actual) == 0)) return 1;
    snprintf(message, sizeof(message), "%s\n  expected: %s\n    actual: %s", expr,
             expected ? expected : "(null)", actual ? actual : "(null)");
    pt_fail(file, line, message);
    return 0;
}
int pt_check_near(double expected, double actual, double tolerance,
                  const char *expr, const char *file, int line) {
    char message[1024];
    double delta = expected - actual;
    if (isfinite(tolerance) && tolerance >= 0 &&
        (expected == actual || (isfinite(expected) && isfinite(actual) &&
         (delta < 0 ? -delta : delta) <= tolerance))) return 1;
    snprintf(message, sizeof(message), "%s\n  expected: %.17g\n    actual: %.17g\n tolerance: %.17g",
             expr, expected, actual, tolerance);
    pt_fail(file, line, message);
    return 0;
}

/* Iterative glob matching, with bounded stack usage even for adversarial patterns. */
static int matches(const char *pattern, const char *value) {
    const char *star = NULL, *retry = NULL;
    while (*value) {
        if (*pattern == '?' || (*pattern && *pattern == *value)) { ++pattern; ++value; }
        else if (*pattern == '*') { star = pattern++; retry = value; }
        else if (star) { pattern = star + 1; value = ++retry; }
        else return 0;
    }
    while (*pattern == '*') ++pattern;
    return !*pattern;
}
static int selected(const pt_test_spec *test, const char *filter) {
    size_t size = strlen(test->suite) + strlen(test->name) + 2;
    char *name = (char *)malloc(size);
    int result;
    if (!name) { infrastructure_error = 1; return 0; }
    snprintf(name, size, "%s.%s", test->suite, test->name);
    result = matches(filter, name);
    free(name);
    return result;
}

static int write_report(const char *path, FILE *spool, size_t total, size_t failed, size_t skip_count) {
    FILE *output = fopen(path, "wb");
    char buffer[4096];
    size_t count;
    int error = 0;
    if (!output) return 0;
    fprintf(output, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
            "<testsuites tests=\"%zu\" failures=\"%zu\" skipped=\"%zu\">\n"
            "<testsuite name=\"platest\" tests=\"%zu\" failures=\"%zu\" skipped=\"%zu\">\n",
            total, failed, skip_count, total, failed, skip_count);
    if (fflush(spool) != 0 || fseek(spool, 0, SEEK_SET) != 0) error = 1;
    while (!error && (count = fread(buffer, 1, sizeof(buffer), spool)) != 0) {
        if (fwrite(buffer, 1, count, output) != count) error = 1;
    }
    if (ferror(spool)) error = 1;
    fputs("</testsuite>\n</testsuites>\n", output);
    if (ferror(output)) error = 1;
    if (fclose(output) != 0) error = 1;
    return !error;
}

int pt_run(const pt_run_options *options, pt_run_result *result) {
    const pt_run_options defaults = PT_RUN_OPTIONS_INIT;
    pt_run_result stats = {0, 0, 0, 0, 0, 0, 2};
    const char *filter;
    pt_registry_entry *entry;
    stats.registered = registered_count;
    if (result) *result = stats;
    if (running) {
        pt_fail("<runner>", 0, "Recursive test execution is unsupported");
        return 2;
    }
    if (!options) options = &defaults;
    if ((options->list_only != 0 && options->list_only != 1) ||
        (options->junit_path && !*options->junit_path)) {
        fprintf(stderr, "platest: invalid run options\n");
        return 2;
    }
    filter = options->filter ? options->filter : "*";
    infrastructure_error = 0;
    if (registration_error) return 2;
    if (options->junit_path && !options->list_only) {
        xml = tmpfile();
        if (!xml) { fprintf(stderr, "platest: cannot create report spool\n"); return 2; }
    }
    for (entry = registry; entry; entry = entry->next) {
        const pt_test_spec *test = &entry->test;
        if (!selected(test, filter)) continue;
        ++stats.selected;
        if (options->list_only) { printf("%s.%s\n", test->suite, test->name); continue; }
        failures = 0;
        skipped = 0;
        printf("[ RUN      ] %s.%s\n", test->suite, test->name);
        if (xml) {
            fputs("<testcase classname=\"", xml); escape_xml(xml, test->suite);
            fputs("\" name=\"", xml); escape_xml(xml, test->name); fputs("\">\n", xml);
        }
        running = 1;
        if (test->setup) test->setup();
        if (!failures && !skipped) test->run();
        if (test->teardown) test->teardown();
        pt_restore_context(0);
        running = 0;
        if (xml) {
            if (skipped && !failures) {
                fputs("<skipped message=\"", xml);
                escape_xml(xml, skip_reason);
                fputs("\"/>\n", xml);
            }
            fputs("</testcase>\n", xml);
        }
        stats.assertion_failures += failures;
        if (failures) ++stats.failed;
        else if (skipped) ++stats.skipped;
        else ++stats.passed;
        printf("[ %s ] %s.%s\n", failures ? "  FAILED" : skipped ? " SKIPPED" : "      OK",
               test->suite, test->name);
    }
    if (!options->list_only) printf("[ SUMMARY  ] %zu tests, %zu passed, %zu failed, %zu skipped\n",
                                   stats.selected, stats.passed, stats.failed, stats.skipped);
    if (xml) {
        if (!write_report(options->junit_path, xml, stats.selected, stats.failed, stats.skipped)) {
            fprintf(stderr, "platest: cannot write report: %s\n", options->junit_path);
            infrastructure_error = 1;
        }
        if (fclose(xml) != 0) infrastructure_error = 1;
        xml = NULL;
    }
    if (!stats.selected) fprintf(stderr, "platest: no tests matched\n");
    stats.status = registration_error || infrastructure_error || !stats.selected ? 2 : stats.failed ? 1 : 0;
    if (result) *result = stats;
    return stats.status;
}

int pt_run_all(int argc, char **argv) {
    pt_run_options options = PT_RUN_OPTIONS_INIT;
    int i, ctest_mode = 0, status;
    pt_run_result result;
    if (running) {
        pt_fail("<runner>", 0, "Recursive test execution is unsupported");
        return 2;
    }
    if (argc < 1 || !argv || !argv[0]) {
        fprintf(stderr, "platest: invalid argument vector\n");
        return 2;
    }
    for (i = 1; i < argc; ++i) {
        if (!argv[i]) { fprintf(stderr, "platest: null command-line argument\n"); return 2; }
        if (!strncmp(argv[i], "--pt_filter=", 12)) options.filter = argv[i] + 12;
        else if (!strncmp(argv[i], "--pt_junit=", 11) && argv[i][11]) options.junit_path = argv[i] + 11;
        else if (!strcmp(argv[i], "--pt_list_tests")) options.list_only = 1;
        else if (!strcmp(argv[i], "--pt_ctest")) ctest_mode = 1;
        else if (!strcmp(argv[i], "--help")) {
            puts("platest " PT_VERSION "\n  --pt_filter=GLOB  Match suite.name (* and ?)\n"
                 "  --pt_list_tests   List matching tests\n  --pt_junit=PATH   Write JUnit XML\n"
                 "  --pt_ctest        Return 77 for one successfully skipped test");
            return 0;
        } else {
            fprintf(stderr, "platest: unknown or invalid argument: %s\n", argv[i]);
            return 2;
        }
    }
    status = pt_run(&options, &result);
    /* Only the final successful result may become a CTest skip. In particular,
     * report failures must retain status 2 even when the body called PT_SKIP. */
    if (ctest_mode && status == 0 && !options.list_only &&
        result.selected == 1 && result.skipped == 1) return 77;
    return status;
}
