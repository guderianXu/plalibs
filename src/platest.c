#if (defined(__unix__) || defined(__APPLE__)) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <platest/platest.h>
#include "report_html.h"
#include "benchmark_bridge.h"
#include "windows_args.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <inttypes.h>
#include <time.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

typedef struct pt_registry_entry {
    pt_test_spec test;
    const void *identity;
    struct pt_registry_entry *next;
} pt_registry_entry;
static pt_registry_entry *registry;
static size_t registered_count;
static int registration_error;
static int running;
static int benchmark_running;
static int (*benchmark_runner)(int, char **);
static pt_benchmark_diagnostic_sink benchmark_diagnostic;
static void *benchmark_diagnostic_data;
static size_t failures;
static int skipped;
static char skip_reason[1024];
static int infrastructure_error;
static FILE *xml;
static pt_html_report html;
static const pt_test_spec *html_case;
static const char *html_source_root;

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
    if (!running && !benchmark_diagnostic) {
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

static int path_separator(char c) {
#ifdef _WIN32
    if (c == '\\') return 1;
#endif
    return c == '/';
}

static const char *report_path(const char *file, const char *root) {
    size_t length, i;
    if (!file || !root || !*root) return file;
    length = strlen(root);
    while (length > 0 && path_separator(root[length - 1])) --length;
    for (i = 0; i < length && file[i]; ++i) {
        char a = file[i], b = root[i];
#ifdef _WIN32
        if (path_separator(a) && path_separator(b)) continue;
        if (i == 0 && file[1] == ':' && root[1] == ':') {
            if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
        }
#endif
        if (a != b) return file;
    }
    if (i == length && path_separator(file[length]) && file[length + 1]) return file + length + 1;
    return file;
}

static void write_diagnostic(FILE *out, const char *file, int line, const char *message, const char *root) {
    const pt_context_node *context;
    escape_markup(out, report_path(file, root));
    fprintf(out, ":%d: ", line);
    escape_markup(out, message);
    for (context = contexts; context; context = context->previous) {
        fputs("\n  context ", out);
        escape_markup(out, report_path(context->file, root));
        fprintf(out, ":%d: ", context->line);
        escape_markup(out, context->message);
    }
}

void pt_fail(const char *file, int line, const char *message) {
    const pt_context_node *context;
    if (!running && !benchmark_diagnostic) {
        fprintf(stderr, "platest: assertion outside test execution\n");
        registration_error = 1;
        return;
    }
    ++failures;
    printf("%s:%d: failure: %s\n", file ? file : "?", line, message ? message : "(null)");
    for (context = contexts; context; context = context->previous)
        printf("  context %s:%d: %s\n", context->file, context->line, context->message);
    if (benchmark_diagnostic) {
        benchmark_diagnostic(benchmark_diagnostic_data, file ? file : "?", line,
                             message ? message : "(null)", 0);
        for (context = contexts; context; context = context->previous)
            benchmark_diagnostic(benchmark_diagnostic_data, context->file, context->line, context->message, 1);
        return;
    }
    if (xml) {
        fputs("<failure message=\"assertion failed\">", xml);
        write_diagnostic(xml, file, line, message, NULL);
        fputs("</failure>\n", xml);
    }
    if (html_case) {
        if (failures == 1) {
            pt_html_failure_begin(&html, html_case->suite, html_case->name, "Assertion failure", message, 1);
        }
        fputs("<pre>", html.failures);
        write_diagnostic(html.failures, file, line, message, html_source_root);
        fputs("</pre>", html.failures);
    }
}

void pt_skip(const char *file, int line, const char *reason) {
    if (!running && !benchmark_diagnostic) {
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
size_t pt_failure_count(void) { return (running || benchmark_diagnostic) ? failures : 0; }
int pt_has_failure(void) { return pt_failure_count() != 0; }
int pt_is_skipped(void) { return (running || benchmark_diagnostic) && skipped; }

void pt_begin_benchmark_assertions(pt_benchmark_diagnostic_sink sink, void *data) {
    failures = 0;
    skipped = 0;
    infrastructure_error = 0;
    benchmark_diagnostic = sink;
    benchmark_diagnostic_data = data;
}

const char *pt_benchmark_skip_reason(void) { return skip_reason; }

int pt_end_benchmark_assertions(void) {
    const int error = infrastructure_error;
    pt_restore_context(0);
    benchmark_diagnostic = NULL;
    benchmark_diagnostic_data = NULL;
    infrastructure_error = 0;
    return error;
}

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

/* IEEE-754 sign/magnitude encodings are consecutive within each sign.
 * Collapse the two zeros before measuring across signs. */
static int check_ulps(double expected, double actual, uint64_t left, uint64_t right,
                      uint64_t sign_bit, uint64_t infinity, int precision,
                      const char *expr, const char *file, int line) {
    const uint64_t a = left & (sign_bit - 1), b = right & (sign_bit - 1);
    const unsigned limit = 4;
    char distance[32], message[1024];
    if (a > infinity || b > infinity) {
        strcpy(distance, "undefined (NaN)");
    } else {
        uint64_t difference = ((left ^ right) & sign_bit) ? a + b : a >= b ? a - b : b - a;
        if (difference <= limit) return 1;
        snprintf(distance, sizeof(distance), "%" PRIu64, difference);
    }
    snprintf(message, sizeof(message),
             "%s\n  expected: %.*g\n    actual: %.*g\n  ULP distance: %s\n  allowed ULP distance: %u",
             expr, precision, expected, precision, actual, distance, limit);
    pt_fail(file, line, message);
    return 0;
}

int pt_check_float(float expected, float actual, const char *expr, const char *file, int line) {
    uint32_t a, b, layout;
    const float one = 1.0f;
    if (FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 && sizeof(expected) == sizeof(a)) {
        memcpy(&layout, &one, sizeof(layout));
        if (layout == UINT32_C(0x3f800000)) {
            memcpy(&a, &expected, sizeof(a));
            memcpy(&b, &actual, sizeof(b));
            return check_ulps(expected, actual, a, b, UINT32_C(0x80000000), UINT32_C(0x7f800000),
                              9, expr, file, line);
        }
    }
    pt_fail(file, line, "4-ULP float comparison requires IEEE-754 binary32");
    return 0;
}

int pt_check_double(double expected, double actual, const char *expr, const char *file, int line) {
    uint64_t a, b, layout;
    const double one = 1.0;
    if (FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 && sizeof(expected) == sizeof(a)) {
        memcpy(&layout, &one, sizeof(layout));
        if (layout == UINT64_C(0x3ff0000000000000)) {
            memcpy(&a, &expected, sizeof(a));
            memcpy(&b, &actual, sizeof(b));
            return check_ulps(expected, actual, a, b, UINT64_C(0x8000000000000000),
                              UINT64_C(0x7ff0000000000000), 17, expr, file, line);
        }
    }
    pt_fail(file, line, "4-ULP double comparison requires IEEE-754 binary64");
    return 0;
}

/* Iterative glob matching, with bounded stack usage even for adversarial patterns. */
int pt_match_name(const char *pattern, const char *value) {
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
    result = pt_match_name(filter, name);
    free(name);
    return result;
}

static double now_seconds(void) {
#if defined(_WIN32)
    LARGE_INTEGER counter, frequency;
    if (QueryPerformanceFrequency(&frequency) && QueryPerformanceCounter(&counter))
        return (double)counter.QuadPart / (double)frequency.QuadPart;
#elif defined(CLOCK_MONOTONIC)
    struct timespec tick;
    if (clock_gettime(CLOCK_MONOTONIC, &tick) == 0)
        return (double)tick.tv_sec + (double)tick.tv_nsec / 1e9;
#endif
    return difftime(time(NULL), (time_t)0);
}

static double elapsed_ms(double start) {
    double elapsed = now_seconds() - start;
    return elapsed > 0 ? elapsed * 1000 : 0;
}

static void write_junit_header(FILE *out, const pt_run_result *stats) {
    fprintf(out, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
            "<testsuites tests=\"%zu\" failures=\"%zu\" skipped=\"%zu\">\n"
            "<testsuite name=\"platest\" tests=\"%zu\" failures=\"%zu\" skipped=\"%zu\">\n",
            stats->selected, stats->failed, stats->skipped, stats->selected, stats->failed, stats->skipped);
}

static int write_junit(const char *path, const pt_run_result *stats) {
    FILE *out = pt_open_path(path, "wb");
    int ok = 0;
    if (out) {
        write_junit_header(out, stats);
        ok = copy_spool(out, xml);
        fputs("</testsuite>\n</testsuites>\n", out);
        if (ferror(out)) ok = 0;
        if (fclose(out) != 0) ok = 0;
    }
    if (fclose(xml) != 0) ok = 0;
    xml = NULL;
    return ok;
}

static int validate_report_paths(const char *junit_path, const char *html_path) {
    pt_path_relation relation;
    if (!junit_path || !html_path) return 1;
    relation = pt_compare_paths(junit_path, html_path);
    if (relation == PT_PATH_DISTINCT) return 1;
    fprintf(stderr, "platest: %s (JUnit: %s, HTML: %s)\n",
            relation == PT_PATH_SAME ? "HTML and JUnit must target different files"
                                     : "cannot verify that HTML and JUnit target different files",
            junit_path, html_path);
    return 0;
}

static int run_tests(const pt_run_options *options, const char *html_path,
                     const char *title, const char *source_root, pt_run_result *result) {
    const pt_run_options defaults = PT_RUN_OPTIONS_INIT;
    pt_run_result stats = {0, 0, 0, 0, 0, 0, 2};
    const char *filter;
    pt_registry_entry *entry;
    pt_html_summary summary = {0};
    char timestamp[40] = "";
    double run_start = 0;
    int junit_written = 0;
    stats.registered = registered_count;
    if (result) *result = stats;
    if (benchmark_running) {
        fputs("platest: tests cannot run inside a benchmark\n", stderr);
        return 2;
    }
    if (running) {
        pt_fail("<runner>", 0, "Recursive test execution is unsupported");
        return 2;
    }
    if (!options) options = &defaults;
    if ((options->list_only != 0 && options->list_only != 1) ||
        (options->junit_path && !*options->junit_path) ||
        (html_path && !*html_path)) {
        fprintf(stderr, "platest: invalid run options\n");
        return 2;
    }
    if (!options->list_only && !validate_report_paths(options->junit_path, html_path)) return 2;
    filter = options->filter ? options->filter : "*";
    infrastructure_error = 0;
    if (registration_error) return 2;
    if (options->junit_path && !options->list_only) {
        xml = tmpfile();
        if (!xml) { fprintf(stderr, "platest: cannot create report spool\n"); return 2; }
    }
    if (html_path && !options->list_only) {
        time_t started_at;
        struct tm *utc;
        if (!pt_html_open(&html)) {
            if (xml) fclose(xml);
            xml = NULL;
            fprintf(stderr, "platest: cannot create HTML report spool\n");
            return 2;
        }
        started_at = time(NULL);
        utc = started_at == (time_t)-1 ? NULL : gmtime(&started_at);
        if (utc && !strftime(timestamp, sizeof(timestamp), "%Y-%m-%d %H:%M:%S UTC", utc))
            timestamp[0] = '\0';
        html_source_root = source_root;
        run_start = now_seconds();
    }
    for (entry = registry; entry; entry = entry->next) {
        const pt_test_spec *test = &entry->test;
        double case_start = 0, case_duration = 0;
        if (!selected(test, filter)) continue;
        ++stats.selected;
        if (options->list_only) { printf("%s.%s\n", test->suite, test->name); continue; }
        failures = 0;
        skipped = 0;
        printf("[ RUN      ] %s.%s\n", test->suite, test->name);
        if (xml) {
            fputs("<testcase classname=\"", xml); escape_markup(xml, test->suite);
            fputs("\" name=\"", xml); escape_markup(xml, test->name); fputs("\">\n", xml);
        }
        if (html.failures) {
            html_case = test;
            case_start = now_seconds();
        }
        running = 1;
        if (test->setup) test->setup();
        if (!failures && !skipped) test->run();
        if (test->teardown) test->teardown();
        if (html_case) case_duration = elapsed_ms(case_start);
        pt_restore_context(0);
        running = 0;
        if (xml) {
            if (skipped && !failures) {
                fputs("<skipped message=\"", xml);
                escape_markup(xml, skip_reason);
                fputs("\"/>\n", xml);
            }
            fputs("</testcase>\n", xml);
        }
        if (html_case) {
            if (failures) pt_html_failure_end(&html, case_duration);
            pt_html_case(&html, test->suite, test->name,
                         failures ? PT_HTML_FAILED : skipped ? PT_HTML_SKIPPED : PT_HTML_PASSED,
                         skipped && !failures ? skip_reason : NULL, case_duration);
            html_case = NULL;
        }
        stats.assertion_failures += failures;
        if (failures) ++stats.failed;
        else if (skipped) ++stats.skipped;
        else ++stats.passed;
        printf("[ %s ] %s.%s\n", failures ? "  FAILED" : skipped ? " SKIPPED" : "      OK",
               test->suite, test->name);
    }
    if (html.failures) summary.duration_ms = elapsed_ms(run_start);
    if (!options->list_only) printf("[ SUMMARY  ] %zu tests, %zu passed, %zu failed, %zu skipped\n",
                                   stats.selected, stats.passed, stats.failed, stats.skipped);
    /* A fixture may have changed the current directory or filesystem. */
    if (xml && html.failures && !validate_report_paths(options->junit_path, html_path)) {
        fclose(xml);
        xml = NULL;
        pt_html_close(&html);
        html_source_root = NULL;
        if (result) *result = stats;
        return 2;
    }
    if (xml) {
        junit_written = write_junit(options->junit_path, &stats);
        if (!junit_written) {
            fprintf(stderr, "platest: cannot write report: %s\n", options->junit_path);
            infrastructure_error = 1;
            summary.error = "Could not write JUnit report";
            summary.error_path = options->junit_path;
        }
    }
    /* On filesystems with case folding or aliases, creating the JUnit file
     * can make a previously absent alias visible to the identity check. */
    if (html.failures && junit_written &&
        !validate_report_paths(options->junit_path, html_path)) {
        pt_html_close(&html);
        html_source_root = NULL;
        infrastructure_error = 1;
    }
    if (!stats.selected) fprintf(stderr, "platest: no tests matched\n");
    stats.status = registration_error || infrastructure_error || !stats.selected ? 2 : stats.failed ? 1 : 0;
    if (html.failures) {
        int written;
        summary.title = title;
        summary.origin = "platest " PT_VERSION;
        summary.timestamp = timestamp;
        summary.filter = filter;
        summary.passed = stats.passed;
        summary.failed = stats.failed;
        summary.skipped = stats.skipped;
        /* The run result takes precedence over the per-case counts. Preserve
         * a specific report error when one was already captured. */
        if (stats.status == 2 && !summary.error) {
            if (registration_error) summary.error = "Invalid registration during execution";
            else if (infrastructure_error) summary.error = "Could not record test results";
            else summary.error = "No tests matched";
        }
        written = pt_html_write(&html, html_path, &summary);
        if (!pt_html_close(&html) || !written) {
            fprintf(stderr, "platest: cannot write report: %s\n", html_path);
            stats.status = 2;
        }
        html_source_root = NULL;
    }
    if (result) *result = stats;
    return stats.status;
}

int pt_run_with_html(const pt_run_options *options, const char *html_path, pt_run_result *result) {
    return run_tests(options, html_path, "Test report", NULL, result);
}

int pt_run(const pt_run_options *options, pt_run_result *result) {
    return run_tests(options, NULL, NULL, NULL, result);
}

void pt_bind_benchmark_runner(int (*runner)(int, char **)) {
    benchmark_runner = runner;
}

int pt_run_all(int argc, char **argv) {
    pt_run_options options = PT_RUN_OPTIONS_INIT;
    const char *html_path = NULL, *title = NULL, *source_root = NULL;
    int i, ctest_mode = 0, benchmark_mode = 0, status;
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
        if (!strcmp(argv[i], "--pt_benchmark")) benchmark_mode = 1;
    }
    if (benchmark_running) {
        fputs("platest: recursive execution inside a benchmark is unsupported\n", stderr);
        return 2;
    }
    if (benchmark_mode) {
        if (!benchmark_runner) {
            fputs("platest: no benchmark cases registered in this executable\n", stderr);
            return 2;
        }
        benchmark_running = 1;
        status = benchmark_runner(argc, argv);
        benchmark_running = 0;
        return status;
    }
    for (i = 1; i < argc; ++i) {
        if (!strncmp(argv[i], "--pt_filter=", 12)) options.filter = argv[i] + 12;
        else if (!strncmp(argv[i], "--pt_junit=", 11) && argv[i][11]) options.junit_path = argv[i] + 11;
        else if (!strncmp(argv[i], "--pt_html=", 10) && argv[i][10]) html_path = argv[i] + 10;
        else if (!strncmp(argv[i], "--pt_report_title=", 18) && argv[i][18]) title = argv[i] + 18;
        else if (!strncmp(argv[i], "--pt_source_root=", 17) && argv[i][17]) source_root = argv[i] + 17;
        else if (!strcmp(argv[i], "--pt_list_tests")) options.list_only = 1;
        else if (!strcmp(argv[i], "--pt_ctest")) ctest_mode = 1;
        else if (!strcmp(argv[i], "--help")) {
            puts("platest " PT_VERSION "\n  --pt_filter=GLOB  Match suite.name (* and ?)\n"
                 "  --pt_list_tests   List matching tests\n  --pt_junit=PATH   Write JUnit XML\n"
                 "  --pt_html=PATH    Write an HTML test report\n"
                 "  --pt_report_title=NAME  Set the HTML heading\n"
                 "  --pt_source_root=PATH   Shorten HTML diagnostic paths under PATH\n"
                 "  --pt_ctest        Return 77 for one successfully skipped test\n"
                 "  --pt_benchmark    Run registered C++ benchmarks (use with --help for options)");
            return 0;
        } else {
            fprintf(stderr, "platest: unknown or invalid argument: %s\n", argv[i]);
            return 2;
        }
    }
    if (!title) {
        const char *p;
        title = argv[0];
        for (p = argv[0]; *p; ++p) if (*p == '/' || *p == '\\') title = p + 1;
        if (!*title) title = "Test report";
    }
    status = run_tests(&options, html_path, title, source_root, &result);
    /* Only the final successful result may become a CTest skip. In particular,
     * report failures must retain status 2 even when the body called PT_SKIP. */
    if (ctest_mode && status == 0 && !options.list_only &&
        result.selected == 1 && result.skipped == 1) return 77;
    return status;
}

#ifdef _WIN32
int pt_run_all_w(int argc, wchar_t **argv) {
    return pt_with_utf8_args(argc, argv, pt_run_all);
}
#endif
