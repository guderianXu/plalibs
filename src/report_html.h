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

typedef struct pt_html_report {
    FILE *failures;
    FILE *suites;
    const char *open_suite;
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
                                  const char *message, int has_details) {
    FILE *out = report->failures;
    size_t length = message ? strcspn(message, "\r\n") : 0;
    fputs("<li class=\"failure\"><h3>", out);
    if (suite) { escape_markup(out, suite); fputc('.', out); }
    escape_markup(out, name);
    fputs("</h3>", out);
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
    report->failure_has_details = has_details;
    if (has_details) fputs("<details><summary>Failure details</summary>", out);
}

static void pt_html_failure_end(pt_html_report *report, double ms) {
    if (report->failure_has_details) fputs("</details>", report->failures);
    fputs("<span class=\"case-time\">", report->failures);
    pt_html_duration(report->failures, ms);
    fputs("</span></li>\n", report->failures);
}

/* Suite strings must remain valid until the report is closed. Rows arrive in suite order. */
static void pt_html_case(pt_html_report *report, const char *suite, const char *name,
                         const char *status, const char *reason, double ms) {
    FILE *out = report->suites;
    if (!report->open_suite || strcmp(report->open_suite, suite) != 0) {
        if (report->open_suite) fputs("</ul></details>\n", out);
        report->open_suite = suite;
        fputs("<details class=\"suite\"><summary>", out);
        escape_markup(out, suite);
        fputs("</summary><ul>", out);
    }
    fputs("<li class=\"case\"><span class=\"case-name\">", out);
    escape_markup(out, name);
    fputs("</span><span class=\"case-status\">", out);
    escape_markup(out, status);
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
    const char *result = info->failed ? "Tests failed" : info->passed ? "Tests passed" :
                         info->skipped ? "All tests skipped" : info->not_run ? "No tests ran" : "No tests matched";
    fputs("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n"
          "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>", out);
    escape_markup(out, info->title);
    fputs(" &middot; Test report</title>\n<style>\n"
          ":root{color-scheme:light;--ink:#152b30;--muted:#486169;--line:#d8e5e4;"
          "--accent:#07655e;--failure:#a52b43;--surface:#fff;"
          "font:16px/1.55 system-ui,sans-serif;color:var(--ink);background:#f0f6f5}\n"
          "*{box-sizing:border-box}main{max-width:66rem;margin:0 auto;padding:3.5rem 2rem 4rem}\n"
          "h1,h2,h3,p{margin:0}h1{font-size:clamp(2.25rem,7vw,4.75rem);"
          "line-height:1.05;letter-spacing:-.055em;overflow-wrap:anywhere}h2{font-size:1.2rem;letter-spacing:-.02em}\n"
          "header{border-top:.35rem solid var(--accent);padding-top:1.4rem;margin-bottom:2rem}\n"
          ".meta{margin:.85rem 0 1.5rem;color:var(--muted);font-size:.875rem;overflow-wrap:anywhere}\n"
          ".overview{display:flex;gap:.5rem 1.1rem;align-items:baseline;flex-wrap:wrap;padding:.8rem 0;"
          "border-block:1px solid var(--line);font-size:.875rem;color:var(--muted)}\n"
          ".outcome{color:var(--accent);font-size:1rem}.negative{color:var(--failure)}"
          ".issue{margin-top:.7rem;color:var(--failure);overflow-wrap:anywhere}\n"
          "section{margin-top:1.75rem}ul{list-style:none;margin:.6rem 0 0;padding:0}\n"
          ".failure{position:relative;background:var(--surface);border-left:3px solid var(--failure);"
          "border-bottom:1px solid var(--line);padding:.85rem 1rem;margin:0 0 .5rem}\n"
          ".failure h3{font-size:1rem;padding-right:6rem;overflow-wrap:anywhere}"
          ".failure .case-time{position:absolute;top:.85rem;right:1rem}\n"
          ".preview,.reason{color:var(--muted);overflow-wrap:anywhere;font-size:.875rem}.preview{margin:.25rem 0}\n"
          "summary{cursor:pointer}summary:focus-visible{outline:2px solid var(--accent);outline-offset:3px}"
          ".failure summary{font-size:.875rem;color:var(--accent);width:fit-content}\n"
          "pre{background:#eaf2f2;margin:.55rem 0 0;padding:.75rem;white-space:pre-wrap;"
          "overflow-wrap:anywhere;font: .8rem/1.55 ui-monospace,monospace}\n"
          ".suite{border-bottom:1px solid var(--line)}.suite summary{padding:.6rem 0;font-weight:600;overflow-wrap:anywhere}"
          ".suite ul{margin:0 0 .4rem .85rem}\n"
          ".case{display:grid;grid-template-columns:minmax(0,1fr) 5rem 6rem;gap:.15rem .7rem;"
          "padding:.4rem 0;border-top:1px solid var(--line);font-size:.875rem}"
          ".case-name{overflow-wrap:anywhere}.reason{grid-column:1/-1}"
          ".case-time{text-align:right;font-variant-numeric:tabular-nums;color:var(--muted);white-space:nowrap}\n"
          "@media(max-width:35rem){main{padding:1.5rem 1rem}.failure{padding:.75rem}"
          ".failure .case-time{right:.75rem;top:.75rem}.case{grid-template-columns:minmax(0,1fr) auto auto}}\n"
          "</style></head><body><main><header><h1>", out);
    escape_markup(out, info->title);
    fputs("</h1>\n<p class=\"meta\">", out);
    escape_markup(out, info->origin);
    if (info->timestamp && *info->timestamp) {
        fputs(" &middot; ", out);
        escape_markup(out, info->timestamp);
    }
    if (info->filter && strcmp(info->filter, "*") != 0) {
        fputs(" &middot; Filter <code>", out);
        escape_markup(out, info->filter);
        fputs("</code>", out);
    }
    fprintf(out, "</p>\n<div class=\"overview\"><strong class=\"outcome%s\">%s</strong>"
                 "<span>%zu %s</span><span>%zu passed</span><span>%zu failed</span><span>%zu skipped</span>",
            info->failed ? " negative" : "", result, total, total == 1 ? "test" : "tests",
            info->passed, info->failed, info->skipped);
    if (info->not_run) fprintf(out, "<span>%zu not run</span>", info->not_run);
    fputs("<span>", out);
    if (info->coarse_duration && info->duration_ms == 0) fputs("&lt; 1 s", out);
    else pt_html_duration(out, info->duration_ms);
    fputs("</span></div>\n", out);
    if (info->error) {
        fputs("<p class=\"issue\"><strong>Run error</strong> &middot; ", out);
        escape_markup(out, info->error);
        if (info->error_path) {
            fputs(" <code>", out);
            escape_markup(out, info->error_path);
            fputs("</code>", out);
        }
        fputs("</p>\n", out);
    }
    fputs("</header>\n", out);
}

static int pt_html_write(pt_html_report *report, const char *path, const pt_html_summary *info) {
    FILE *out = pt_open_path(path, "wb");
    int ok = 1;
    if (!out) return 0;
    pt_html_header(out, info);
    if (info->failed) {
        fputs("<section><h2>Failures</h2><ul>\n", out);
        ok = copy_spool(out, report->failures);
        fputs("</ul></section>\n", out);
    }
    if (report->open_suite) {
        fputs("</ul></details>\n", report->suites);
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
