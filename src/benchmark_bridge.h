#ifndef PLATEST_BENCHMARK_BRIDGE_H
#define PLATEST_BENCHMARK_BRIDGE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Internal link between the C runner and optional C++ benchmark target. */
void pt_bind_benchmark_runner(int (*runner)(int, char **));
int pt_match_name(const char *pattern, const char *value);

/* Active only during one synchronous benchmark body. The sink copies the
 * transient diagnostic strings and must return without throwing. */
typedef void (*pt_benchmark_diagnostic_sink)(void *, const char *, int, const char *, int);
void pt_begin_benchmark_assertions(pt_benchmark_diagnostic_sink sink, void *data);
const char *pt_benchmark_skip_reason(void);
/* Detach the sink, clear context scopes, and return whether recording failed. */
int pt_end_benchmark_assertions(void);

#ifdef __cplusplus
}
#endif
#endif
