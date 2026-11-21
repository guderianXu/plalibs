#include <platest/benchmark.hpp>
#include <platest/platest.hpp>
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
