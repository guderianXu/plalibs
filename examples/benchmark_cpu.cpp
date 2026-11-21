#include <platest/benchmark.hpp>
#include <numeric>
#include <vector>

namespace {
void sum_items(platest::BenchmarkState &state, std::size_t count) {
    std::vector<std::uint32_t> input(count);
    std::iota(input.begin(), input.end(), 1);
    state.parameter("items", std::to_string(count));
    state.parameter("backend", "cpu");
    state.parameter("threads", "1");
    state.items_per_iteration(count);
    std::uint64_t sum = 0;
    state.measure([&] {
        sum = std::accumulate(input.begin(), input.end(), std::uint64_t{0});
        state.consume(sum);
    });
    if (sum != std::uint64_t(count) * (count + 1) / 2)
        throw std::runtime_error("Unexpected sum");
}
}

PT_BENCHMARK_INSTANCE(Example, sum_items, small) { sum_items(state, 1024); }
PT_BENCHMARK_INSTANCE(Example, sum_items, large) { sum_items(state, 10000); }
