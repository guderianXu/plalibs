#if (defined(__unix__) || defined(__APPLE__)) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <platest/platest.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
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
static size_t failures;
static int skipped;
static char skip_reason[1024];
static int infrastructure_error;
static FILE *xml;
static FILE *html;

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

static void escape_markup(FILE *out, const char *value) {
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

static void write_diagnostic(FILE *out, const char *file, int line, const char *message) {
    const pt_context_node *context;
    escape_markup(out, file);
    fprintf(out, ":%d: ", line);
    escape_markup(out, message);
    for (context = contexts; context; context = context->previous) {
        fputs("\n  context ", out);
        escape_markup(out, context->file);
        fprintf(out, ":%d: ", context->line);
        escape_markup(out, context->message);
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
        write_diagnostic(xml, file, line, message);
        fputs("</failure>\n", xml);
    }
    if (html) {
        if (failures == 1) fputs("<details><summary>Failure details</summary>", html);
        fputs("<pre>", html);
        write_diagnostic(html, file, line, message);
        fputs("</pre>", html);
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

static int copy_spool(FILE *output, FILE *spool) {
    char buffer[4096];
    size_t count;
    if (fflush(spool) != 0 || fseek(spool, 0, SEEK_SET) != 0) return 0;
    while ((count = fread(buffer, 1, sizeof(buffer), spool)) != 0) {
        if (fwrite(buffer, 1, count, output) != count) return 0;
    }
    return !ferror(spool);
}

static void write_junit_header(FILE *out, const pt_run_result *stats) {
    fprintf(out, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
            "<testsuites tests=\"%zu\" failures=\"%zu\" skipped=\"%zu\">\n"
            "<testsuite name=\"platest\" tests=\"%zu\" failures=\"%zu\" skipped=\"%zu\">\n",
            stats->selected, stats->failed, stats->skipped, stats->selected, stats->failed, stats->skipped);
}

static void write_html_header(FILE *out, const pt_run_result *stats, const char *filter,
                              time_t started_at, double duration) {
    char timestamp[40] = "";
    struct tm *utc = started_at == (time_t)-1 ? NULL : gmtime(&started_at);
    fputs("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
          "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
          "<title>platest test report</title>\n<style>\n"
          ":root{color-scheme:light;font:16px/1.5 system-ui,sans-serif;color:#222b38;background:#fff}"
          "main{max-width:64rem;margin:3rem auto;padding:0 1.25rem}"
          "h1{margin:0;font-size:1.8rem;letter-spacing:-.025em}"
          ".meta{color:#4f5d70;margin:.4rem 0 1.75rem;overflow-wrap:anywhere}"
          "dl{display:flex;flex-wrap:wrap;gap:.75rem 2rem;margin:0 0 1.5rem}"
          "dt{color:#4f5d70;font-size:.875rem}dd{margin:0;font-size:1.25rem;font-weight:600}"
          "table{width:100%;border-collapse:collapse;text-align:left}"
          "th,td{padding:.65rem .75rem;border-bottom:1px solid #dce2e9;vertical-align:top}"
          "th{background:#f4f6f8;font-size:.875rem}td:first-child{width:100%;overflow-wrap:anywhere}"
          ".number,td:last-child{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}"
          ".status{white-space:nowrap;font-weight:600}.passed{color:#186743}"
          ".failed{color:#a22838}.skipped{color:#69511a}"
          "details,.reason{margin-top:.35rem;color:#4f5d70;font-size:.875rem}"
          "summary{cursor:pointer;width:fit-content}"
          "pre{margin:.5rem 0;white-space:pre-wrap;overflow-wrap:anywhere}"
          "@media(max-width:38rem){main{margin:1.5rem auto}th,td{padding:.5rem .35rem}}"
          "\n</style></head><body><main><h1>Test report</h1>\n"
          "<p class=\"meta\">platest " PT_VERSION, out);
    if (utc && strftime(timestamp, sizeof(timestamp), "%Y-%m-%d %H:%M:%S UTC", utc))
        fprintf(out, " &middot; %s", timestamp);
    if (strcmp(filter, "*") != 0) {
        fputs(" &middot; Filter <code>", out);
        escape_markup(out, filter);
        fputs("</code>", out);
    }
    fprintf(out, "</p>\n<dl><div><dt>Tests</dt><dd>%zu</dd></div>"
                 "<div><dt>Passed</dt><dd>%zu</dd></div><div><dt>Failed</dt><dd>%zu</dd></div>"
                 "<div><dt>Skipped</dt><dd>%zu</dd></div><div><dt>Duration</dt><dd>%.3f ms</dd></div></dl>\n",
            stats->selected, stats->passed, stats->failed, stats->skipped, duration);
    if (stats->status == 2)
        fputs(stats->selected ? "<p class=\"failed\">Run error</p>\n" : "<p>No tests matched</p>\n", out);
    fputs("<table><thead><tr><th scope=\"col\">Test</th><th scope=\"col\">Status</th>"
          "<th scope=\"col\" class=\"number\">Duration</th></tr></thead><tbody>\n", out);
}

static void finish_report(FILE *spool, const char *path, const pt_run_result *stats,
                          const char *html_filter, time_t started_at, double duration) {
    FILE *out = fopen(path, "wb");
    int ok = 0;
    if (out) {
        if (html_filter) write_html_header(out, stats, html_filter, started_at, duration);
        else write_junit_header(out, stats);
        ok = copy_spool(out, spool);
        fputs(html_filter ? "</tbody></table></main></body></html>\n" : "</testsuite>\n</testsuites>\n", out);
        if (ferror(out)) ok = 0;
        if (fclose(out) != 0) ok = 0;
    }
    if (fclose(spool) != 0) ok = 0;
    if (!ok) {
        fprintf(stderr, "platest: cannot write report: %s\n", path);
        infrastructure_error = 1;
    }
}

int pt_run_with_html(const pt_run_options *options, const char *html_path, pt_run_result *result) {
    const pt_run_options defaults = PT_RUN_OPTIONS_INIT;
    pt_run_result stats = {0, 0, 0, 0, 0, 0, 2};
    const char *filter;
    pt_registry_entry *entry;
    time_t started_at = (time_t)-1;
    double run_start = 0, duration = 0;
    stats.registered = registered_count;
    if (result) *result = stats;
    if (running) {
        pt_fail("<runner>", 0, "Recursive test execution is unsupported");
        return 2;
    }
    if (!options) options = &defaults;
    if ((options->list_only != 0 && options->list_only != 1) ||
        (options->junit_path && !*options->junit_path) ||
        (html_path && !*html_path) ||
        (!options->list_only && options->junit_path && html_path &&
         strcmp(options->junit_path, html_path) == 0)) {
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
    if (html_path && !options->list_only) {
        html = tmpfile();
        if (!html) {
            if (xml) fclose(xml);
            xml = NULL;
            fprintf(stderr, "platest: cannot create HTML report spool\n");
            return 2;
        }
        started_at = time(NULL);
        run_start = now_seconds();
    }
    for (entry = registry; entry; entry = entry->next) {
        const pt_test_spec *test = &entry->test;
        double case_start = 0, case_duration = 0;
        const char *status;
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
        if (html) {
            fputs("<tr><td>", html);
            escape_markup(html, test->suite);
            fputc('.', html);
            escape_markup(html, test->name);
            case_start = now_seconds();
        }
        running = 1;
        if (test->setup) test->setup();
        if (!failures && !skipped) test->run();
        if (test->teardown) test->teardown();
        if (html) case_duration = elapsed_ms(case_start);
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
        status = failures ? "Failed" : skipped ? "Skipped" : "Passed";
        if (html) {
            if (failures) fputs("</details>", html);
            else if (skipped) {
                fputs("<div class=\"reason\">", html);
                escape_markup(html, skip_reason);
                fputs("</div>", html);
            }
            fprintf(html, "</td><td class=\"status %s\">%s</td><td>%.3f ms</td></tr>\n",
                    failures ? "failed" : skipped ? "skipped" : "passed", status, case_duration);
        }
        stats.assertion_failures += failures;
        if (failures) ++stats.failed;
        else if (skipped) ++stats.skipped;
        else ++stats.passed;
        printf("[ %s ] %s.%s\n", failures ? "  FAILED" : skipped ? " SKIPPED" : "      OK",
               test->suite, test->name);
    }
    if (html) duration = elapsed_ms(run_start);
    if (!options->list_only) printf("[ SUMMARY  ] %zu tests, %zu passed, %zu failed, %zu skipped\n",
                                   stats.selected, stats.passed, stats.failed, stats.skipped);
    if (xml) {
        finish_report(xml, options->junit_path, &stats, NULL, (time_t)-1, 0);
        xml = NULL;
    }
    if (!stats.selected) fprintf(stderr, "platest: no tests matched\n");
    stats.status = registration_error || infrastructure_error || !stats.selected ? 2 : stats.failed ? 1 : 0;
    if (html) {
        finish_report(html, html_path, &stats, filter, started_at, duration);
        html = NULL;
        if (infrastructure_error) stats.status = 2;
    }
    if (result) *result = stats;
    return stats.status;
}

int pt_run(const pt_run_options *options, pt_run_result *result) {
    return pt_run_with_html(options, NULL, result);
}

int pt_run_all(int argc, char **argv) {
    pt_run_options options = PT_RUN_OPTIONS_INIT;
    const char *html_path = NULL;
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
        else if (!strncmp(argv[i], "--pt_html=", 10) && argv[i][10]) html_path = argv[i] + 10;
        else if (!strcmp(argv[i], "--pt_list_tests")) options.list_only = 1;
        else if (!strcmp(argv[i], "--pt_ctest")) ctest_mode = 1;
        else if (!strcmp(argv[i], "--help")) {
            puts("platest " PT_VERSION "\n  --pt_filter=GLOB  Match suite.name (* and ?)\n"
                 "  --pt_list_tests   List matching tests\n  --pt_junit=PATH   Write JUnit XML\n"
                 "  --pt_html=PATH    Write an HTML test report\n"
                 "  --pt_ctest        Return 77 for one successfully skipped test");
            return 0;
        } else {
            fprintf(stderr, "platest: unknown or invalid argument: %s\n", argv[i]);
            return 2;
        }
    }
    status = pt_run_with_html(&options, html_path, &result);
    /* Only the final successful result may become a CTest skip. In particular,
     * report failures must retain status 2 even when the body called PT_SKIP. */
    if (ctest_mode && status == 0 && !options.list_only &&
        result.selected == 1 && result.skipped == 1) return 77;
    return status;
}
