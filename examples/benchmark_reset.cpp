#include <platest/benchmark.hpp>
#include <algorithm>
#include <numeric>
#include <vector>

PT_BENCHMARK(Example, sort_reset) {
    std::vector<int> input(1024);
    std::iota(input.rbegin(), input.rend(), 0);
    std::vector<int> working(input.size());
    state.parameter("items", std::to_string(input.size()));
    state.parameter("backend", "cpu");
    state.parameter("threads", "1");
    state.items_per_iteration(input.size());
    std::size_t resets = 0, checks = 0;
    state.measure_each(
        [&] { std::copy(input.begin(), input.end(), working.begin()); ++resets; },
        [&] { std::sort(working.begin(), working.end()); },
        [&] {
            if (!std::is_sorted(working.begin(), working.end()))
                throw std::runtime_error("Sort verification failed");
            ++checks;
        });
    const auto &config = state.config();
    const auto expected = (config.warmup_batches + config.samples) * config.iterations_per_sample;
    if (resets != expected || checks != expected)
        throw std::runtime_error("Unexpected reset or verification count");
}
