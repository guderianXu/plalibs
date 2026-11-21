#ifndef PLATEST_BENCHMARK_HPP
#define PLATEST_BENCHMARK_HPP

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace platest {

/** Fixed work for one invocation. Warmup and measured samples both use
 * iterations_per_sample operations. Only measured samples enter reports. */
struct BenchmarkConfig {
    std::size_t warmup_batches = 2;
    std::size_t iterations_per_sample = 100;
    std::size_t samples = 9;
};

namespace detail {
struct BenchmarkAccess;
void consume_address(const volatile void *value) noexcept;
}

/** Per-invocation state passed to a benchmark body. Use on the runner thread.
 * Call one measurement method. Setup before that call and scope cleanup after
 * it are outside the timer. Thrown errors fail the case and keep prior samples. */
class BenchmarkState {
public:
    BenchmarkState(const BenchmarkState &) = delete;
    BenchmarkState &operator=(const BenchmarkState &) = delete;

    /** Inspect the chosen settings without starting a measurement. */
    const BenchmarkConfig &config() const noexcept { return config_; }

    /** Set report metadata for this invocation, replacing a previous value
     * of the same name. Names must be nonempty. Does not change filtering. */
    void parameter(const std::string &name, const std::string &value);

    /** Set the number of items processed by one operation. Zero omits
     * throughput. A positive value reports items/s based on median time. */
    void items_per_iteration(std::uint64_t items) noexcept { items_ = items; }

    /** Mark this invocation skipped and unwind the body with normal C++ cleanup.
     * Supply a reason such as an unavailable backend. */
    [[noreturn]] void skip(const std::string &reason);

    /** Make a completed value visible to an opaque consumer. Pass the result
     * itself, or the relevant data rather than a pointer to an unused buffer.
     * The compiler barrier is inside the timer. */
    template<class T> static void consume(const T &value) noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
        __asm__ __volatile__("" : : "m"(value) : "memory");
#else
        detail::consume_address(std::addressof(value));
#endif
    }

    /** Measure one wall-clock interval per batch. operation() executes once
     * per iteration. Callers verify results and clean up outside this method. */
    template<class Operation> void measure(Operation &&operation) {
        measure(operation, [] {});
    }

    /** Measure a batch and invoke complete() before stopping its clock.
     * For async work, complete() must wait for every operation in the batch.
     * The completion wait is included. Both callbacks also run during warmup. */
    template<class Operation, class Complete>
    void measure(Operation &&operation, Complete &&complete) {
        run_batches("wall", [&] {
            const auto start = Clock::now();
            for (std::size_t i = 0; i < config_.iterations_per_sample; ++i) operation();
            complete();
            return since(start);
        });
    }

    /** Reset before and verify or clean up after every operation. Only operation()
     * is measured. Each sample is the sum of the operation intervals divided
     * by the batch size. This incurs a clock read pair for each iteration. */
    template<class Prepare, class Operation, class Verify>
    void measure_each(Prepare &&prepare, Operation &&operation, Verify &&verify) {
        run_batches("wall", [&] {
            double elapsed = 0;
            for (std::size_t i = 0; i < config_.iterations_per_sample; ++i) {
                prepare();
                const auto start = Clock::now();
                operation();
                elapsed += since(start);
                verify();
            }
            return elapsed;
        });
    }

    /** Execute one batch through batch(iterations_per_sample) and record its
     * device duration in nanoseconds. The callback waits for completion and
     * returns the full batch duration, including on warmup. Nonfinite or
     * nonpositive measured durations fail the case. */
    template<class Batch> void measure_device(Batch &&batch) {
        run_batches("device", [&] { return static_cast<double>(batch(config_.iterations_per_sample)); });
    }

private:
    friend struct detail::BenchmarkAccess;
    using Clock = std::chrono::steady_clock;
    explicit BenchmarkState(BenchmarkConfig config) : config_(config) {}
    static double since(Clock::time_point start) {
        return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    }

    template<class Batch> void run_batches(const char *source, Batch &&batch) {
        if (source_) throw std::logic_error("Only one measurement is allowed per benchmark");
        source_ = source;
        samples_.reserve(config_.samples);
        for (std::size_t i = 0; i < config_.warmup_batches; ++i) batch();
        for (std::size_t i = 0; i < config_.samples; ++i) {
            const double duration = batch();
            const double per_iteration = duration / config_.iterations_per_sample;
            if (!std::isfinite(per_iteration) || per_iteration <= 0)
                throw std::runtime_error("Invalid sample duration. Increase the batch size or check the device clock");
            samples_.push_back(duration);
        }
    }

    BenchmarkConfig config_;
    const char *source_ = nullptr;
    std::uint64_t items_ = 0;
    std::map<std::string, std::string> parameters_;
    std::vector<double> samples_;
};

namespace detail {
/** Process-lifetime registration used by the declaration macros. Names and
 * callables have static storage. Registration does not execute the body. */
struct BenchmarkRegistration {
    using Body = void (*)(BenchmarkState &);
    BenchmarkRegistration(const char *name, Body body) noexcept;
    const char *name;
    Body body;
    BenchmarkRegistration *next;
};
}
} // namespace platest

/** Declare a C++ benchmark selected by Suite.name in explicit benchmark mode. */
#define PT_BENCHMARK(suite, name) \
    static void pt_benchmark_##suite##_##name(::platest::BenchmarkState &); \
    static ::platest::detail::BenchmarkRegistration pt_benchmark_reg_##suite##_##name( \
        #suite "." #name, &pt_benchmark_##suite##_##name); \
    static void pt_benchmark_##suite##_##name(::platest::BenchmarkState &state)

/** Declare a distinct Suite.name.instance, with its own body and results. */
#define PT_BENCHMARK_INSTANCE(suite, name, instance) \
    static void pt_benchmark_##suite##_##name##_##instance(::platest::BenchmarkState &); \
    static ::platest::detail::BenchmarkRegistration pt_benchmark_reg_##suite##_##name##_##instance( \
        #suite "." #name "." #instance, &pt_benchmark_##suite##_##name##_##instance); \
    static void pt_benchmark_##suite##_##name##_##instance(::platest::BenchmarkState &state)

#endif
