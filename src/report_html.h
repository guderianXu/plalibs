#ifndef PLATEST_REPORT_HTML_H
#define PLATEST_REPORT_HTML_H

#include "report_path.h"
#include <string.h>

/* Both writers receive plain text, including diagnostics and runner output. */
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

static int copy_spool(FILE *output, FILE *spool) {
    char buffer[4096];
    size_t count;
    if (fflush(spool) != 0 || fseek(spool, 0, SEEK_SET) != 0) return 0;
    while ((count = fread(buffer, 1, sizeof(buffer), spool)) != 0) {
        if (fwrite(buffer, 1, count, output) != count) return 0;
    }
    return !ferror(spool);
}

typedef enum pt_html_status {
    PT_HTML_PASSED, PT_HTML_FAILED, PT_HTML_SKIPPED, PT_HTML_NOT_RUN
} pt_html_status;

typedef struct pt_html_report {
    FILE *failures;
    FILE *suites;
    const char *open_suite;
    fpos_t suite_counts_position;
    size_t suite_counts[PT_HTML_NOT_RUN + 1];
    size_t failure_number;
    int suite_error;
    int failure_has_details;
} pt_html_report;

typedef struct pt_html_summary {
    const char *title;
    const char *origin;
    const char *timestamp;
    const char *filter;
    const char *error;
    const char *error_path;
    size_t passed, failed, skipped, not_run;
    double duration_ms;
    int coarse_duration;
} pt_html_summary;

static int pt_html_close(pt_html_report *report) {
    int ok = 1;
    if (report->failures && fclose(report->failures) != 0) ok = 0;
    if (report->suites && fclose(report->suites) != 0) ok = 0;
    report->failures = NULL;
    report->suites = NULL;
    report->open_suite = NULL;
    report->failure_number = 0;
    report->suite_error = 0;
    return ok;
}

static int pt_html_open(pt_html_report *report) {
    report->failures = tmpfile();
    report->suites = tmpfile();
    if (report->failures && report->suites) return 1;
    pt_html_close(report);
    return 0;
}

static void pt_html_duration(FILE *out, double ms) {
    if (ms < 0) fputs("&mdash;", out);
    else if (ms < .001) fputs("&lt; 1 &micro;s", out);
    else if (ms < 1) fprintf(out, "%.0f &micro;s", ms * 1000);
    else if (ms < 1000) fprintf(out, "%.1f ms", ms);
    else fprintf(out, "%.2f s", ms / 1000);
}

static void pt_html_failure_begin(pt_html_report *report, const char *suite, const char *name,
                                  const char *kind, const char *message, int has_details) {
    FILE *out = report->failures;
    size_t length = message ? strcspn(message, "\r\n") : 0;
    fprintf(out, "<li class=\"failure\" id=\"failure-%zu\" tabindex=\"-1\"><h3>",
            ++report->failure_number);
    if (suite) { escape_markup(out, suite); fputc('.', out); }
    escape_markup(out, name);
    fputs("</h3><div class=\"failure-summary\"><span class=\"failure-kind negative\">", out);
    escape_markup(out, kind);
    fputs("</span>", out);
    if (length) {
        char preview[241];
        size_t displayed = length < sizeof(preview) ? length : sizeof(preview) - 1;
        if (displayed < length) {
            while (displayed && ((unsigned char)message[displayed] & 0xc0) == 0x80) --displayed;
        }
        memcpy(preview, message, displayed);
        preview[displayed] = '\0';
        fputs("<p class=\"preview\">", out);
        escape_markup(out, preview);
        if (displayed < length) fputs("&hellip;", out);
        fputs("</p>", out);
    }
    fputs("</div>", out);
    report->failure_has_details = has_details;
    if (has_details) fputs("<details><summary>Failure details</summary>", out);
}

static void pt_html_failure_end(pt_html_report *report, double ms) {
    if (report->failure_has_details) fputs("</details>", report->failures);
    fputs("<span class=\"case-time\">", report->failures);
    pt_html_duration(report->failures, ms);
    fputs("</span></li>\n", report->failures);
}

/* Reserve room for counts so case details can stay in a streamed file. */
#define PT_SUITE_COUNTS_WIDTH (100 + 15 * (int)sizeof(size_t))
static void pt_html_finish_suite(pt_html_report *report) {
    FILE *out = report->suites;
    const size_t *counts = report->suite_counts;
    const size_t total = counts[PT_HTML_PASSED] + counts[PT_HTML_FAILED] +
                         counts[PT_HTML_SKIPPED] + counts[PT_HTML_NOT_RUN];
    char text[PT_SUITE_COUNTS_WIDTH + 1];
    fpos_t end;
    int length;
    if (!report->open_suite || report->suite_error) return;
    length = snprintf(text, sizeof(text), "%zu total &middot; %zu passed &middot; %zu failed &middot; %zu skipped",
                      total, counts[PT_HTML_PASSED], counts[PT_HTML_FAILED], counts[PT_HTML_SKIPPED]);
    if (length < 0 || (size_t)length >= sizeof(text)) {
        report->suite_error = 1;
        return;
    }
    if (counts[PT_HTML_NOT_RUN]) {
        const size_t remaining = sizeof(text) - (size_t)length;
        const int added = snprintf(text + length, remaining, " &middot; %zu not run", counts[PT_HTML_NOT_RUN]);
        if (added < 0 || (size_t)added >= remaining) {
            report->suite_error = 1;
            return;
        }
    }
    fputs("</ul></details>\n", out);
    if (fgetpos(out, &end) != 0 || fsetpos(out, &report->suite_counts_position) != 0 ||
        fprintf(out, "%-*s", PT_SUITE_COUNTS_WIDTH, text) < 0 ||
        fsetpos(out, &end) != 0) report->suite_error = 1;
}

/* Suite strings must remain valid until the report is closed. Rows arrive in suite order. */
/* Write a failed row immediately after its failure card so it can link to that card. */
static void pt_html_case(pt_html_report *report, const char *suite, const char *name,
                         pt_html_status status, const char *reason, double ms) {
    static const char *const labels[] = {"Passed", "Failed", "Skipped", "Not run"};
    FILE *out = report->suites;
    if (report->suite_error) return;
    if (!report->open_suite || strcmp(report->open_suite, suite) != 0) {
        pt_html_finish_suite(report);
        if (report->suite_error) return;
        report->open_suite = suite;
        memset(report->suite_counts, 0, sizeof(report->suite_counts));
        fputs("<details class=\"suite\"><summary><span class=\"suite-name\">", out);
        escape_markup(out, suite);
        fputs("</span><span class=\"suite-counts\">", out);
        if (fgetpos(out, &report->suite_counts_position) != 0) {
            report->suite_error = 1;
            return;
        }
        fprintf(out, "%*s", PT_SUITE_COUNTS_WIDTH, "");
        fputs("</span></summary><ul>", out);
    }
    ++report->suite_counts[status];
    fputs("<li class=\"case\"><span class=\"case-name\">", out);
    if (status == PT_HTML_FAILED) fprintf(out, "<a href=\"#failure-%zu\">", report->failure_number);
    escape_markup(out, name);
    if (status == PT_HTML_FAILED) fputs("</a>", out);
    fputs("</span><span class=\"case-status\">", out);
    fputs(labels[status], out);
    fputs("</span><span class=\"case-time\">", out);
    pt_html_duration(out, ms);
    fputs("</span>", out);
    if (reason && *reason) {
        fputs("<span class=\"reason\">", out);
        escape_markup(out, reason);
        fputs("</span>", out);
    }
    fputs("</li>\n", out);
}

static void pt_html_header(FILE *out, const pt_html_summary *info) {
    const size_t total = info->passed + info->failed + info->skipped + info->not_run;
    const char *result = info->error ? "Run error" : info->failed ? "Tests failed" : info->passed ? "Tests passed" :
                         info->skipped ? "All tests skipped" : info->not_run ? "No tests ran" : "No tests matched";
    const char *tone = info->error || info->failed ? " negative" : info->passed ? " positive" : "";
    fputs("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n"
          "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>", out);
    escape_markup(out, info->title);
    fputs(" &middot; Test report</title>\n<style>\n"
          ":root{color-scheme:light;--ink:#152b30;--muted:#486169;--line:#d8e5e4;"
          "--accent:#07655e;--failure:#a52b43;--surface:#fff;"
          "font:16px/1.55 system-ui,sans-serif;color:var(--ink);background:#f0f6f5}\n"
          "*{box-sizing:border-box}main{max-width:66rem;margin:0 auto;padding:2rem 2rem 3rem}\n"
          "h1,h2,h3,p{margin:0}h1{font-size:clamp(1.125rem,2.5vw,1.5rem);"
          "line-height:1.2;letter-spacing:-.025em;overflow-wrap:anywhere;min-width:0}"
          "h2{font-size:1.15rem;letter-spacing:-.02em}\n"
          "header{border-top:3px solid var(--line);padding-top:.85rem}\n"
          ".heading{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.35rem 1rem}\n"
          ".run-status{min-width:0}\n"
          ".outcome{font-size:.9375rem;color:var(--muted);white-space:nowrap}"
          ".positive{color:var(--accent)}.negative{color:var(--failure)}\n"
          ".overview{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(0,1fr);"
          "margin:.8rem 0 .45rem;border-block:1px solid var(--line);background:var(--surface)}\n"
          ".metric{padding:.45rem .8rem;min-width:0}.metric+.metric{border-left:1px solid var(--line)}"
          ".metric dt{font-size:.8125rem;color:var(--muted);overflow-wrap:anywhere}"
          ".metric dd{margin:0;font-size:1.875rem;font-weight:650;line-height:1.2;"
          "font-variant-numeric:tabular-nums;overflow-wrap:anywhere}\n"
          ".meta{color:var(--muted);font-size:.8125rem;overflow-wrap:anywhere}"
          ".issue{font-size:.875rem;overflow-wrap:anywhere}.issue code{display:block;color:var(--muted)}\n"
          "section{margin-top:1.1rem}ul{list-style:none;margin:.45rem 0 0;padding:0}\n", out);
    fputs(".failure{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:.25rem .7rem;"
          "background:var(--surface);border:1px solid var(--line);padding:.75rem .9rem;margin:0 0 .5rem}\n"
          ".failure h3{grid-area:1/1;font-size:1rem;overflow-wrap:anywhere}"
          ".failure .case-time{grid-area:1/2;font-size:.875rem;white-space:normal;max-width:8rem;overflow-wrap:anywhere}\n"
          ".failure-summary,.failure details{grid-column:1/-1;min-width:0}"
          ".failure-summary{display:flex;flex-wrap:wrap;align-items:baseline;gap:.15rem .6rem}"
          ".failure-kind{font-size:.8125rem;font-weight:650}"
          ".failure:target{outline:2px solid var(--line);outline-offset:2px}\n"
          ".preview,.reason{color:var(--muted);overflow-wrap:anywhere;font-size:.875rem;min-width:0}\n"
          "summary{cursor:pointer}summary:focus-visible{outline:2px solid var(--accent);outline-offset:3px}"
          ".failure summary{font-size:.875rem;color:var(--accent);width:fit-content}\n"
          "pre{background:#eaf2f2;margin:.55rem 0 0;padding:.75rem;white-space:pre-wrap;"
          "overflow-wrap:anywhere;font: .8rem/1.55 ui-monospace,monospace}\n"
          ".suite{border-bottom:1px solid var(--line)}.suite summary{display:grid;"
          "grid-template-columns:.85rem minmax(0,1fr) auto;align-items:baseline;gap:.15rem .5rem;"
          "padding:.55rem 0;font-weight:600;list-style:none}"
          ".suite summary::-webkit-details-marker{display:none}"
          ".suite summary::before{content:'+';color:var(--accent)}"
          ".suite[open] summary::before{content:'\\2212'}"
          ".suite-name{min-width:0;overflow-wrap:anywhere}"
          ".suite-counts{color:var(--muted);font-size:.8125rem;font-weight:500;"
          "font-variant-numeric:tabular-nums;overflow-wrap:anywhere}"
          ".suite ul{margin:0 0 .4rem .85rem}\n"
          ".case{display:grid;grid-template-columns:minmax(0,1fr) 5rem 6rem;gap:.15rem .7rem;"
          "padding:.4rem 0;border-top:1px solid var(--line);font-size:.875rem}"
          ".case-name{overflow-wrap:anywhere}.case-name a{color:var(--accent)}.reason{grid-column:1/-1}"
          ".case-time{text-align:right;font-variant-numeric:tabular-nums;color:var(--muted);white-space:nowrap}\n"
          "@media(max-width:35rem){main{padding:1rem .875rem 2rem}.metric{padding:.4rem .45rem}"
          ".metric dd{font-size:1.5rem}.failure{padding:.65rem .7rem}"
          ".suite summary{grid-template-columns:.85rem minmax(0,1fr)}.suite-counts{grid-column:2}"
          ".case{grid-template-columns:minmax(0,1fr) auto minmax(0,auto)}"
          ".case-time{white-space:normal;max-width:6rem;overflow-wrap:anywhere}}\n"
          "</style></head><body><main><header><div class=\"heading\"><h1>", out);
    escape_markup(out, info->title);
    fprintf(out, "</h1><div class=\"run-status\"><strong class=\"outcome%s\">%s</strong>", tone, result);
    if (info->error) {
        fputs("<p class=\"issue\">", out);
        escape_markup(out, info->error);
        if (info->error_path) {
            fputs(" <code>", out);
            escape_markup(out, info->error_path);
            fputs("</code>", out);
        }
        fputs("</p>", out);
    }
    fputs("</div></div>\n", out);
    fprintf(out, "<dl class=\"overview\"><div class=\"metric\"><dt>Total</dt><dd>%zu</dd></div>"
                 "<div class=\"metric\"><dt>Passed</dt><dd>%zu</dd></div>"
                 "<div class=\"metric\"><dt>Failed</dt><dd>%zu</dd></div>"
                 "<div class=\"metric\"><dt>Skipped</dt><dd>%zu</dd></div>",
            total, info->passed, info->failed, info->skipped);
    if (info->not_run) fprintf(out, "<div class=\"metric\"><dt>Not run</dt><dd>%zu</dd></div>", info->not_run);
    fputs("</dl>\n<p class=\"meta\">", out);
    escape_markup(out, info->origin);
    if (info->timestamp && *info->timestamp) {
        fputs(" &middot; ", out);
        escape_markup(out, info->timestamp);
    }
    fputs(" &middot; ", out);
    if (info->coarse_duration && info->duration_ms == 0) fputs("&lt; 1 s", out);
    else pt_html_duration(out, info->duration_ms);
    if (info->filter && strcmp(info->filter, "*") != 0) {
        fputs(" &middot; Filter <code>", out);
        escape_markup(out, info->filter);
        fputs("</code>", out);
    }
    fputs("</p>\n</header>\n", out);
}

static int pt_html_write(pt_html_report *report, const char *path, const pt_html_summary *info) {
    FILE *out;
    int ok = 1;
    pt_html_finish_suite(report);
    if (report->suite_error) return 0;
    out = pt_open_path(path, "wb");
    if (!out) return 0;
    pt_html_header(out, info);
    if (info->failed) {
        fputs("<section><h2>Failures</h2><ul>\n", out);
        ok = copy_spool(out, report->failures);
        fputs("</ul></section>\n", out);
    }
    if (report->open_suite) {
        fputs("<section><h2>Suites</h2>\n", out);
        if (!copy_spool(out, report->suites)) ok = 0;
        fputs("</section>\n", out);
    }
    fputs("</main></body></html>\n", out);
    if (ferror(out)) ok = 0;
    if (fclose(out) != 0) ok = 0;
    return ok;
}

#endif
