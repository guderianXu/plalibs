#ifndef PLATEST_REPORT_MARKUP_H
#define PLATEST_REPORT_MARKUP_H

#include <stdio.h>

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

#endif
