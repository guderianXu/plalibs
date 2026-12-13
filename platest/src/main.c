#include <platest/platest.h>
#include "windows_args.h"

int main(int argc, char **argv) {
#ifdef _WIN32
    (void)argc;
    (void)argv;
    return pt_windows_main(pt_run_all);
#else
    return pt_run_all(argc, argv);
#endif
}
