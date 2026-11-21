#include <platest/benchmark.hpp>
#include <limits>
#include <thread>

PT_TEST(ordinary, unaffected) { PT_EXPECT_TRUE(true); }

PT_BENCHMARK(Probe, device_samples) {
    const auto &config = state.config();
    if (config.warmup_batches != 2 || config.iterations_per_sample != 4 || config.samples != 4)
        throw std::runtime_error("Unexpected acceptance settings");
    const double batches[] = {7, 8, 800, 400, 1600, 1200};
    std::size_t calls = 0;
    state.items_per_iteration(4);
    state.parameter("backend", "fake <&> device");
    state.measure_device([&](std::size_t iterations) {
        if (iterations != 4 || calls >= sizeof(batches) / sizeof(batches[0]))
            throw std::runtime_error("Wrong batch size or count");
        return batches[calls++];
    });
    if (calls != 6) throw std::runtime_error("Warmup/sample count mismatch");
}

PT_BENCHMARK(Probe, completion) {
    std::size_t submitted = 0, finished = 0, waits = 0;
    state.measure([&] { ++submitted; }, [&] {
        if (submitted - finished != state.config().iterations_per_sample)
            throw std::runtime_error("Completion did not follow a full batch");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        finished = submitted;
        ++waits;
    });
    if (waits != state.config().warmup_batches + state.config().samples)
        throw std::runtime_error("Unexpected completion count");
}

PT_BENCHMARK(Probe, reset_boundary) {
    using Clock = std::chrono::steady_clock;
    Clock::time_point prepared;
    double envelope = 0;
    int generation = 0;
    std::size_t verified = 0;
    std::vector<double> envelopes;
    state.measure_each(
        [&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            generation = 1;
            prepared = Clock::now();
        },
        [&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            ++generation;
            state.consume(generation);
        },
        [&] {
            envelope += std::chrono::duration<double, std::nano>(Clock::now() - prepared).count();
            if (generation != 2) throw std::runtime_error("Missing reset");
            generation = 0;
            if (++verified % state.config().iterations_per_sample == 0) {
                envelopes.push_back(envelope);
                envelope = 0;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        });
    for (std::size_t i = 0; i < envelopes.size(); ++i)
        state.parameter("envelope_ns_" + std::to_string(i), std::to_string(envelopes[i]));
}

PT_BENCHMARK(Probe, skipped) { state.skip("Device unavailable"); }

PT_BENCHMARK(Probe, failed) {
    std::size_t calls = 0;
    state.measure_device([&](std::size_t) {
        return calls++ == 0 ? 100.0 : std::numeric_limits<double>::quiet_NaN();
    });
}

PT_BENCHMARK(Validation, after_measure) {
    state.items_per_iteration(3);
    state.measure_device([](std::size_t) { return 100.0; });
    PT_SCOPED_TRACE("verification <&> context");
    PT_EXPECT_EQ(123, 456);
    PT_EXPECT_TRUE(false);
}

PT_BENCHMARK(Validation, fatal_in_verify) {
    int checks = 0;
    state.measure_each(
        [] {},
        [] { std::this_thread::sleep_for(std::chrono::milliseconds(1)); },
        [&] { PT_ASSERT_EQ(1, ++checks); });
}

PT_BENCHMARK(Validation, z_skip_macro) {
    PT_EXPECT_EQ(std::size_t{0}, pt_failure_count());
    PT_SKIP("Skipped using ordinary macros");
    state.measure_device([](std::size_t) { return 100.0; });
}

namespace {
void configured_device(platest::BenchmarkState &state, std::size_t iterations, std::size_t samples) {
    platest::BenchmarkConfig config;
    config.warmup_batches = 1;
    config.iterations_per_sample = iterations;
    config.samples = samples;
    state.configure(config);
    state.input_fingerprint("synthetic:<&>=" + std::to_string(iterations));
    std::size_t calls = 0;
    state.measure_device([&](std::size_t batch_size) {
        ++calls;
        PT_EXPECT_EQ(state.config().iterations_per_sample, batch_size);
        return static_cast<double>(batch_size) * 10;
    });
    PT_EXPECT_EQ(state.config().warmup_batches + state.config().samples, calls);
}
}

PT_BENCHMARK_INSTANCE(Config, device, fast) { configured_device(state, 8, 3); }
PT_BENCHMARK_INSTANCE(Config, device, long) { configured_device(state, 1, 2); }

PT_BENCHMARK(Config, invalid) {
    auto config = state.config();
    config.samples = 0;
    state.configure(config);
}
