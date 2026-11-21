#ifndef PLATEST_WINDOWS_ARGS_H
#define PLATEST_WINDOWS_ARGS_H
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#include <stdio.h>
#include <stdlib.h>

typedef int (*pt_arg_runner)(int, char **);

static inline int pt_with_utf8_args(int argc, wchar_t **argv, pt_arg_runner run) {
    char **utf8;
    int i, status = 2;
    if (argc <= 0 || !argv || (size_t)argc >= (size_t)-1 / sizeof(*utf8)) return 2;
    utf8 = (char **)calloc((size_t)argc + 1, sizeof(*utf8));
    if (!utf8) return 2;
    for (i = 0; i < argc; ++i) {
        int count;
        if (!argv[i]) break;
        count = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1, NULL, 0, NULL, NULL);
        if (count <= 0) break;
        utf8[i] = (char *)malloc((size_t)count);
        if (!utf8[i] || !WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1,
                                              utf8[i], count, NULL, NULL)) break;
    }
    if (i == argc) status = run(argc, utf8);
    else fputs("platest: cannot decode Windows command line as UTF-8\n", stderr);
    for (i = 0; i < argc; ++i) free(utf8[i]);
    free(utf8);
    return status;
}

static inline int pt_windows_main(pt_arg_runner run) {
    int argc, status;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) {
        fputs("platest: cannot read Windows command line\n", stderr);
        return 2;
    }
    status = pt_with_utf8_args(argc, argv, run);
    LocalFree(argv);
    return status;
}
#endif
#endif
