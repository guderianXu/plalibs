#ifndef PLATEST_BENCHMARK_BRIDGE_H
#define PLATEST_BENCHMARK_BRIDGE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Internal link between the C runner and optional C++ benchmark target. */
void pt_bind_benchmark_runner(int (*runner)(int, char **));
int pt_match_name(const char *pattern, const char *value);

#ifdef __cplusplus
}
#endif
#endif
