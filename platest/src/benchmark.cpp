#include <platest/benchmark.hpp>
#include "benchmark_bridge.h"
#include "report_markup.h"
#include "report_path.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <thread>
#include <utility>

namespace platest {
namespace {

using Registration = detail::BenchmarkRegistration;
Registration *registry = nullptr;
constexpr std::size_t max_warmup = 1000;
constexpr std::size_t max_iterations = 10000000;
constexpr std::size_t max_samples = 10000;
constexpr std::size_t max_run_samples = 100000;
constexpr std::size_t max_diagnostics = 128;

struct Skip {
    std::string reason;
};

struct SampleBudgetExceeded : std::runtime_error {
    SampleBudgetExceeded()
        : std::runtime_error("Benchmark run exceeds 100000 recorded samples. Narrow the filter or reduce samples") {}
};

enum class Status { Valid, Failed, Skipped };

struct Diagnostic {
    std::string file;
    int line;
    std::string message;
    bool context;
};

struct Result {
    std::string name, reason;
    BenchmarkConfig config;
    const char *clock = nullptr;
    Status status = Status::Failed;
    std::map<std::string, std::string> parameters;
    std::string input_fingerprint;
    std::vector<Diagnostic> diagnostics;
    bool diagnostics_truncated = false;
    std::vector<double> batch_ns;
    std::uint64_t items = 0;
    double median = 0, minimum = 0, maximum = 0, throughput = 0;
};

struct Options {
    BenchmarkConfig config;
    detail::BenchmarkOverrides overrides;
    std::map<std::string, std::string> metadata;
    const char *filter = "*";
    const char *title = "PlaTest benchmarks";
    const char *html = nullptr;
    const char *json = nullptr;
    bool list = false;
    bool help = false;
};

const char *status_text(Status status) {
    switch (status) {
    case Status::Valid: return "valid";
    case Status::Failed: return "failed";
    case Status::Skipped: return "skipped";
    }
    return "failed";
}

bool flag_value(const char *arg, const char *prefix, const char *&value) {
    const auto length = std::strlen(prefix);
    if (std::strncmp(arg, prefix, length) != 0) return false;
    value = arg + length;
    if (!*value) throw std::invalid_argument(std::string("Missing value for ") + prefix);
    return true;
}

std::size_t count_value(const char *arg, std::size_t min, std::size_t max) {
    std::size_t total = 0;
    for (const char *p = arg; *p; ++p) {
        if (*p < '0' || *p > '9' || total > max / 10) {
            throw std::invalid_argument("Invalid benchmark count");
        }
        total = total * 10 + static_cast<std::size_t>(*p - '0');
        if (total > max) throw std::invalid_argument("Benchmark count exceeds its limit");
    }
    if (total < min) throw std::invalid_argument("Benchmark count must be positive");
    return total;
}

Options parse_options(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        const char *value = nullptr;
        if (std::strcmp(arg, "--pt_benchmark") == 0) continue;
        if (std::strcmp(arg, "--pt_list_tests") == 0) options.list = true;
        else if (std::strcmp(arg, "--help") == 0) options.help = true;
        else if (flag_value(arg, "--pt_filter=", value)) options.filter = value;
        else if (flag_value(arg, "--pt_report_title=", value)) options.title = value;
        else if (flag_value(arg, "--pt_html=", value)) options.html = value;
        else if (flag_value(arg, "--pt_bench_json=", value)) options.json = value;
        else if (flag_value(arg, "--pt_bench_warmup=", value)) {
            options.config.warmup_batches = count_value(value, 0, max_warmup);
            options.overrides.warmup_batches = true;
        } else if (flag_value(arg, "--pt_bench_iterations=", value)) {
            options.config.iterations_per_sample = count_value(value, 1, max_iterations);
            options.overrides.iterations_per_sample = true;
        } else if (flag_value(arg, "--pt_bench_samples=", value)) {
            options.config.samples = count_value(value, 1, max_samples);
            options.overrides.samples = true;
        } else if (flag_value(arg, "--pt_bench_meta=", value)) {
            const auto *separator = std::strchr(value, '=');
            if (!separator || separator == value || !separator[1])
                throw std::invalid_argument("Benchmark metadata requires KEY=VALUE");
            const std::string key(value, separator);
            if (key.compare(0, 7, "runner.") == 0)
                throw std::invalid_argument("Benchmark metadata keys starting with runner. are reserved");
            options.metadata[key] = separator + 1;
        } else throw std::invalid_argument(std::string("Unknown benchmark argument: ") + arg);
    }
    return options;
}

void print_help() {
    std::puts("PlaTest benchmark mode (--pt_benchmark)\n"
              "  --pt_filter=GLOB             Match Suite.name or Suite.name.instance\n"
              "  --pt_list_tests              List matching benchmark names without executing\n"
              "  --pt_bench_warmup=N          Warmup batches, 0..1000 (default 2)\n"
              "  --pt_bench_iterations=N      Operations per batch, 1..10000000 (default 100)\n"
              "  --pt_bench_samples=N         Measured batches, 1..10000 (default 9)\n"
              "  --pt_bench_meta=KEY=VALUE    Add run metadata to both reports (repeatable)\n"
              "  --pt_html=PATH               Write a native HTML benchmark report\n"
              "  --pt_bench_json=PATH          Write versioned JSON and raw batch durations\n"
              "  --pt_report_title=TITLE      Set the report heading");
}

void add_runner_metadata(Options &options) {
    options.metadata["runner.platest_version"] = PT_VERSION;
    const auto record = [&options](const char *key, const char *value) {
        if (*value) options.metadata[key] = value;
    };
    record("runner.build_config", PLATEST_BENCHMARK_BUILD_CONFIG);
    record("runner.compiler", PLATEST_BENCHMARK_COMPILER);
    record("runner.target_system", PLATEST_BENCHMARK_TARGET_SYSTEM);
    record("runner.target_processor", PLATEST_BENCHMARK_TARGET_PROCESSOR);
    const auto logical_cpus = std::thread::hardware_concurrency();
    if (logical_cpus) options.metadata["runner.logical_cpus"] = std::to_string(logical_cpus);
}

std::vector<const Registration *> select_cases(const char *filter) {
    std::vector<const Registration *> definitions;
    for (auto *entry = registry; entry; entry = entry->next) definitions.push_back(entry);
    std::sort(definitions.begin(), definitions.end(), [](const Registration *a, const Registration *b) {
        return std::strcmp(a->name, b->name) < 0;
    });
    for (std::size_t i = 1; i < definitions.size(); ++i) {
        if (std::strcmp(definitions[i - 1]->name, definitions[i]->name) == 0)
            throw std::invalid_argument(std::string("Duplicate benchmark name: ") + definitions[i]->name);
    }
    definitions.erase(std::remove_if(definitions.begin(), definitions.end(), [filter](const Registration *entry) {
        return !pt_match_name(filter, entry->name);
    }), definitions.end());
    return definitions;
}

void json_string(std::ostream &out, const std::string &value) {
    const char digits[] = "0123456789abcdef";
    out.put('"');
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
        else if (c < 32) out << "\\u00" << digits[c >> 4] << digits[c & 15];
        else out.put(static_cast<char>(c));
    }
    out.put('"');
}

void json_config(std::ostream &out, const BenchmarkConfig &config) {
    out << "{\"warmup_batches\":" << config.warmup_batches
        << ",\"iterations_per_sample\":" << config.iterations_per_sample
        << ",\"samples\":" << config.samples << '}';
}

void json_metadata(std::ostream &out, const std::map<std::string, std::string> &metadata) {
    out.put('{');
    bool first = true;
    for (const auto &entry : metadata) {
        if (!first) out.put(',');
        first = false;
        json_string(out, entry.first);
        out.put(':');
        json_string(out, entry.second);
    }
    out.put('}');
}

bool write_json(const Options &options, const std::vector<Result> &results, const char *outcome) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "{\"schema_version\":2,\"mode\":\"benchmark\",\"outcome\":";
    json_string(out, outcome);
    out << ",\"title\":";
    json_string(out, options.title);
    out << ",\"filter\":";
    json_string(out, options.filter);
    out << ",\"config\":";
    json_config(out, options.config);
    out << ",\"metadata\":";
    json_metadata(out, options.metadata);
    out << ",\"benchmarks\":[";
    bool first = true;
    for (const auto &result : results) {
        if (!first) out << ',';
        first = false;
        out << "\n{\"name\":";
        json_string(out, result.name);
        out << ",\"status\":";
        json_string(out, status_text(result.status));
        out << ",\"reason\":";
        json_string(out, result.reason);
        out << ",\"config\":";
        json_config(out, result.config);
        out << ",\"clock\":";
        if (result.clock) json_string(out, result.clock);
        else out << "null";
        out << ",\"parameters\":";
        json_metadata(out, result.parameters);
        out << ",\"input_fingerprint\":";
        if (result.input_fingerprint.empty()) out << "null";
        else json_string(out, result.input_fingerprint);
        out << ",\"diagnostics\":[";
        bool first_diagnostic = true;
        for (const auto &diagnostic : result.diagnostics) {
            if (!first_diagnostic) out.put(',');
            first_diagnostic = false;
            out << "{\"file\":";
            json_string(out, diagnostic.file);
            out << ",\"line\":" << diagnostic.line << ",\"message\":";
            json_string(out, diagnostic.message);
            out << ",\"kind\":\"" << (diagnostic.context ? "context" : "assertion") << "\"}";
        }
        out << "],\"diagnostics_truncated\":" << (result.diagnostics_truncated ? "true" : "false")
            << ",\"sample_count\":" << result.batch_ns.size() << ",\"batch_ns\":[";
        for (std::size_t i = 0; i < result.batch_ns.size(); ++i) {
            if (i) out << ',';
            out << result.batch_ns[i];
        }
        out << "],\"items_per_iteration\":" << result.items << ",\"statistics\":";
        if (result.status == Status::Valid) {
            out << "{\"unit\":\"ns/op\",\"median\":" << result.median
                << ",\"min\":" << result.minimum << ",\"max\":" << result.maximum << '}';
        } else out << "null";
        out << ",\"throughput_items_per_second\":";
        if (result.status == Status::Valid && result.items) out << result.throughput;
        else out << "null";
        out << '}';
    }
    out << "\n]}\n";
    if (!out) return false;
    const auto text = out.str();
    FILE *file = pt_open_path(options.json, "wb");
    if (!file) return false;
    const bool written = std::fwrite(text.data(), 1, text.size(), file) == text.size();
    return std::fclose(file) == 0 && written;
}

void html_value(FILE *out, double number) {
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(6) << number;
    std::fputs(text.str().c_str(), out);
}

void html_result(FILE *out, const Result &result) {
    std::fputs("<article><h3>", out);
    escape_markup(out, result.name.c_str());
    std::fputs("</h3><p class=\"status ", out);
    std::fputs(status_text(result.status), out);
    std::fputs("\">", out);
    std::fputs(result.status == Status::Valid ? "Valid" : result.status == Status::Failed ? "Failed" : "Skipped", out);
    if (!result.reason.empty()) {
        std::fputs(" &middot; ", out);
        escape_markup(out, result.reason.c_str());
    }
    std::fputs("</p><p>", out);
    for (const auto &p : result.parameters) {
        escape_markup(out, p.first.c_str());
        std::fputs(" = ", out);
        escape_markup(out, p.second.c_str());
        std::fputs(" &middot; ", out);
    }
    std::fprintf(out, "%zu samples", result.batch_ns.size());
    if (result.clock) std::fprintf(out, " &middot; %s clock", result.clock);
    std::fprintf(out, " &middot; %zu warmup batches &middot; %zu iterations per sample &middot; %zu requested samples</p>",
                 result.config.warmup_batches, result.config.iterations_per_sample, result.config.samples);
    if (!result.input_fingerprint.empty()) {
        std::fputs("<p>Input fingerprint <code>", out);
        escape_markup(out, result.input_fingerprint.c_str());
        std::fputs("</code></p>", out);
    }
    if (!result.diagnostics.empty() || result.diagnostics_truncated) {
        std::fputs("<details open><summary>Validation diagnostics</summary><pre>", out);
        for (const auto &diagnostic : result.diagnostics) {
            if (diagnostic.context) std::fputs("  context ", out);
            escape_markup(out, diagnostic.file.c_str());
            std::fprintf(out, ":%d: ", diagnostic.line);
            escape_markup(out, diagnostic.message.c_str());
            std::fputc('\n', out);
        }
        if (result.diagnostics_truncated) std::fputs("Additional diagnostics were omitted.\n", out);
        std::fputs("</pre></details>", out);
    }
    if (result.status == Status::Valid) {
        std::fputs("<dl><div><dt>Median (ns/op)</dt><dd>", out);
        html_value(out, result.median);
        std::fputs("</dd></div><div><dt>Range (ns/op)</dt><dd>", out);
        html_value(out, result.minimum);
        std::fputs(" &ndash; ", out);
        html_value(out, result.maximum);
        std::fputs("</dd></div>", out);
        if (result.items) {
            std::fputs("<div><dt>Throughput (items/s)</dt><dd>", out);
            html_value(out, result.throughput);
            std::fputs("</dd></div>", out);
        }
        std::fputs("</dl>", out);
    }
    if (!result.batch_ns.empty()) {
        std::fputs(result.status == Status::Valid
                   ? "<details><summary>Raw samples (ns per batch)</summary><ol>"
                   : "<details><summary>Unvalidated raw samples (ns per batch)</summary><ol>", out);
        for (const auto sample : result.batch_ns) {
            std::fputs("<li>", out);
            html_value(out, sample);
            std::fputs("</li>", out);
        }
        std::fputs("</ol></details>", out);
    }
    std::fputs("</article>\n", out);
}

bool write_html(const Options &options, const std::vector<Result> &results, const char *error) {
    // Own the stream while formatting. If allocation fails, it still closes.
    struct Stream {
        FILE *file;
        ~Stream() { if (file) std::fclose(file); }
    } stream{pt_open_path(options.html, "wb")};
    auto *out = stream.file;
    if (!out) return false;
    std::fputs("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
               "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>", out);
    escape_markup(out, options.title);
    std::fputs("</title><style>"
               ":root{font:16px/1.5 system-ui,sans-serif;color:#152b30;background:#f0f6f5}"
               "main{max-width:64rem;margin:auto;padding:1.5rem}h1{font-size:1.5rem}h3{font-size:1rem}"
               "h1,h2,h3,p,dl{margin:.4rem 0;overflow-wrap:anywhere}"
               "article{background:white;padding:1rem;margin:.75rem 0;border:1px solid #d8e5e4}"
               "dl{display:flex;flex-wrap:wrap;gap:.5rem 2rem}dt{font-size:.875rem}"
               "dd{margin:0;font-size:1.625rem;font-variant-numeric:tabular-nums}"
               ".status{font-weight:650}.failed{color:#a52b43}.valid{color:#07655e}"
               "summary{cursor:pointer}ol{font-variant-numeric:tabular-nums}"
               "pre{white-space:pre-wrap;overflow-wrap:anywhere}"
               "</style></head><body><main><header><h1>", out);
    escape_markup(out, options.title);
    std::fputs("</h1>", out);
    std::size_t valid = 0, failed = 0, skipped = 0;
    for (const auto &result : results) {
        if (result.status == Status::Valid) ++valid;
        else if (result.status == Status::Failed) ++failed;
        else ++skipped;
    }
    if (error) {
        std::fputs("<p class=\"status failed\">Run error &middot; ", out);
        escape_markup(out, error);
        std::fputs("</p>", out);
    } else {
        const char *status = failed ? "Benchmark failures" : valid ? "Measurements completed" : "All benchmarks skipped";
        std::fprintf(out, "<p class=\"status%s\">%s</p>", failed ? " failed" : "", status);
    }
    std::fprintf(out, "<dl><div><dt>Valid</dt><dd>%zu</dd></div><div><dt>Failed</dt><dd>%zu</dd></div>"
                      "<div><dt>Skipped</dt><dd>%zu</dd></div></dl>"
                      "<p>Run defaults &middot; %zu warmup batches &middot; %zu iterations per sample &middot; %zu requested samples</p>"
                      "<p>Filter <code>",
                 valid, failed, skipped, options.config.warmup_batches,
                 options.config.iterations_per_sample, options.config.samples);
    escape_markup(out, options.filter);
    std::fputs("</code></p><details><summary>Run metadata</summary><ul>", out);
    for (const auto &entry : options.metadata) {
        std::fputs("<li>", out);
        escape_markup(out, entry.first.c_str());
        std::fputs(" = ", out);
        escape_markup(out, entry.second.c_str());
        std::fputs("</li>", out);
    }
    std::fputs("</ul></details></header><section><h2>Benchmarks</h2>", out);
    for (const auto status : {Status::Failed, Status::Valid, Status::Skipped})
        for (const auto &result : results)
            if (result.status == status) html_result(out, result);
    std::fputs("</section></main></body></html>\n", out);
    const bool written = !std::ferror(out);
    stream.file = nullptr;
    return std::fclose(out) == 0 && written;
}

} // namespace

namespace detail {
class BenchmarkAssertions {
public:
    explicit BenchmarkAssertions(Result &result) {
        pt_begin_benchmark_assertions(&record, &result);
    }

    ~BenchmarkAssertions() {
        if (active_) pt_end_benchmark_assertions();
    }

    bool finish() noexcept {
        active_ = false;
        return pt_end_benchmark_assertions() != 0;
    }

private:
    static void record(void *data, const char *file, int line, const char *message, int context) noexcept {
        auto &result = *static_cast<Result *>(data);
        if (result.diagnostics_truncated || result.diagnostics.size() == max_diagnostics) {
            result.diagnostics_truncated = true;
            return;
        }
        try {
            result.diagnostics.push_back({file, line, message, context != 0});
        } catch (...) {
            // The failure count survives even if copying the diagnostic fails.
            result.diagnostics_truncated = true;
        }
    }

    bool active_ = true;
};

struct BenchmarkAccess {
    static Result run(const Registration &entry, const Options &options, std::size_t sample_budget) {
        BenchmarkState state(options.config, options.overrides, sample_budget);
        Result result;
        result.name = entry.name;
        BenchmarkAssertions assertions(result);
        try {
            entry.body(state);
            if (!pt_has_failure() && !pt_is_skipped()) summarize(state, result);
        } catch (const SampleBudgetExceeded &) {
            throw;
        } catch (const abort_test &) {
            // PT_ASSERT/FAIL/SKIP already recorded the outcome and diagnostics.
        } catch (const Skip &skip) {
            result.status = Status::Skipped;
            result.reason = skip.reason;
        } catch (const std::exception &error) {
            result.reason = error.what();
        } catch (...) {
            result.reason = "Unknown exception in benchmark";
        }
        if (pt_has_failure()) {
            if (result.status == Status::Skipped || result.reason.empty())
                result.reason = "Benchmark validation failed";
            result.status = Status::Failed;
        } else if (pt_is_skipped() && result.reason.empty()) {
            result.status = Status::Skipped;
            result.reason = pt_benchmark_skip_reason();
        }
        if (assertions.finish()) {
            result.status = Status::Failed;
            result.reason = "Could not record benchmark validation context";
        }
        if (result.status == Status::Failed && result.reason.empty())
            result.reason = "Benchmark execution aborted";
        result.config = state.config_;
        result.clock = state.source_;
        result.parameters = std::move(state.parameters_);
        result.input_fingerprint = std::move(state.input_fingerprint_);
        result.batch_ns = std::move(state.samples_);
        result.items = state.items_;
        return result;
    }

private:
    static void summarize(const BenchmarkState &state, Result &result) {
        const auto &config = state.config_;
        if (state.samples_.size() != config.samples)
            throw std::runtime_error("Benchmark body did not complete a measurement");
        auto sorted = state.samples_;
        std::sort(sorted.begin(), sorted.end());
        const auto middle = sorted.size() / 2;
        const double median = sorted.size() % 2 ? sorted[middle]
            : sorted[middle - 1] + (sorted[middle] - sorted[middle - 1]) / 2;
        result.median = median / config.iterations_per_sample;
        result.minimum = sorted.front() / config.iterations_per_sample;
        result.maximum = sorted.back() / config.iterations_per_sample;
        result.throughput = state.items_ ? 1e9 * static_cast<double>(state.items_) / result.median : 0;
        if (!std::isfinite(result.throughput)) throw std::runtime_error("Throughput exceeds numeric range");
        result.status = Status::Valid;
    }
};

static int run_benchmarks(int argc, char **argv) noexcept {
    try {
        auto options = parse_options(argc, argv);
        if (options.help) { print_help(); return 0; }
        const auto selected = select_cases(options.filter);
        if (options.list) {
            for (const auto *entry : selected) std::puts(entry->name);
            if (!selected.empty()) return 0;
            throw std::invalid_argument("No benchmarks matched");
        }
        add_runner_metadata(options);
        if (options.json && options.html && pt_compare_paths(options.json, options.html) != PT_PATH_DISTINCT)
            throw std::invalid_argument("HTML and JSON must target different files");
        std::vector<Result> results;
        results.reserve(selected.size());
        int status = selected.empty() ? 2 : 0;
        std::size_t remaining_samples = max_run_samples;
        for (const auto *entry : selected) {
            results.push_back(BenchmarkAccess::run(*entry, options, remaining_samples));
            const auto &result = results.back();
            remaining_samples -= result.batch_ns.size();
            std::printf("[ BENCHMARK %s ] %s (%zu samples)", status_text(result.status),
                        result.name.c_str(), result.batch_ns.size());
            if (result.status == Status::Valid) std::printf(", %.6g ns/op", result.median);
            if (!result.reason.empty()) std::printf(", %s", result.reason.c_str());
            std::putchar('\n');
            if (result.status == Status::Failed) status = 1;
        }
        const char *error = selected.empty() ? "No benchmarks matched" : nullptr;
        if (options.json && options.html && pt_compare_paths(options.json, options.html) != PT_PATH_DISTINCT)
            throw std::runtime_error("Benchmark changed the report paths. HTML and JSON must target different files");
        if (options.json && !write_json(options, results, status == 2 ? "run_error" : status == 1 ? "failed" : "completed")) {
            error = "Could not write benchmark JSON";
            status = 2;
        }
        if (options.html && options.json && pt_compare_paths(options.json, options.html) != PT_PATH_DISTINCT)
            throw std::runtime_error("Could not verify separate HTML and JSON report paths");
        if (options.html && !write_html(options, results, error))
            throw std::runtime_error("Could not write benchmark HTML");
        if (error) std::fprintf(stderr, "platest: %s\n", error);
        return status;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "platest: %s\n", error.what());
    } catch (...) {
        std::fputs("platest: benchmark runner error\n", stderr);
    }
    return 2;
}

BenchmarkRegistration::BenchmarkRegistration(const char *name, Body body) noexcept
    : name(name), body(body), next(registry) {
    registry = this;
    pt_bind_benchmark_runner(&run_benchmarks);
}

void consume_address(const volatile void *value) noexcept {
    // A volatile function-pointer call leaves the representation observable
    // even when the compiler optimizes across translation units.
    static void (*volatile sink)(const volatile void *) = [](const volatile void *) {};
    sink(value);
}
} // namespace detail

bool BenchmarkState::begin_measurement(const char *source) {
    if (source_) throw std::logic_error("Only one measurement is allowed per benchmark");
    if (pt_has_failure() || pt_is_skipped()) return false;
    if (config_.samples > sample_budget_) throw SampleBudgetExceeded();
    source_ = source;
    samples_.reserve(config_.samples);
    return true;
}

void BenchmarkState::configure(const BenchmarkConfig &defaults) {
    if (source_) throw std::logic_error("Cannot configure benchmark sampling after measurement starts");
    if (defaults.warmup_batches > max_warmup ||
        !defaults.iterations_per_sample || defaults.iterations_per_sample > max_iterations ||
        !defaults.samples || defaults.samples > max_samples)
        throw std::invalid_argument("Invalid benchmark sampling configuration");
    if (!overrides_.warmup_batches) config_.warmup_batches = defaults.warmup_batches;
    if (!overrides_.iterations_per_sample) config_.iterations_per_sample = defaults.iterations_per_sample;
    if (!overrides_.samples) config_.samples = defaults.samples;
}

void BenchmarkState::parameter(const std::string &name, const std::string &value) {
    if (name.empty()) throw std::invalid_argument("Benchmark parameter name is empty");
    parameters_[name] = value;
}

[[noreturn]] void BenchmarkState::skip(const std::string &reason) {
    throw Skip{reason.empty() ? "Skipped by benchmark" : reason};
}
} // namespace platest
