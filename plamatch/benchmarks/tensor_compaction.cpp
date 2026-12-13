#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "tensor_diagnostics.h"

namespace plamatch::benchmark_detail
{
    namespace
    {
        namespace pm = plamatrix;

        pm::Tensor topkCompact(const pm::Tensor& mask)
        {
            const auto options = mask.options().dtype(pm::kInt64);
            const auto count = mask.sum().item<pm::Index>();
            if (count == 0)
                return pm::empty({0}, options);
            const auto rows = pm::arange(mask.numel(), options);
            if (count == mask.numel())
                return rows;
            return std::get<0>(pm::where(mask, rows, mask.numel()).topk(count, 0, false, true));
        }

        template <class Function>
        void measure(const char* algorithm,
                     const pm::Tensor& mask,
                     int pattern,
                     const std::vector<pm::Index>& expected,
                     int iterations,
                     Function function)
        {
            const auto actual = function().cpu();
            if (actual.numel() != static_cast<pm::Index>(expected.size()))
                throw std::runtime_error("Compaction count differs from scalar oracle");
            for (std::size_t i = 0; i < expected.size(); ++i)
                if (actual.data_ptr<pm::Index>()[i] != expected[i])
                    throw std::runtime_error("Compaction row order differs from scalar oracle");
            for (int i = 0; i < 3; ++i)
                static_cast<void>(function().cpu());
            const auto start = std::chrono::steady_clock::now();
            pm::Tensor result;
            for (int i = 0; i < iterations; ++i)
                result = function();
            const auto host = result.cpu();
            const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
            std::cout << algorithm << ',' << mask.numel() << ',' << expected.size() << ',' << pattern << ','
                      << iterations << ',' << elapsed.count() / iterations << '\n';
        }
    } // namespace

    void runCompaction(pm::Device device, int iterations)
    {
        std::cout << std::fixed << std::setprecision(6)
                  << "algorithm,count,selected,pattern,iterations,wall_ms_per_call\n";
        for (const pm::Index count : {0, 1, 2, 7, 32, 127, 128, 129, 256, 512, 1024})
        {
            for (int pattern = 0; pattern < 4; ++pattern)
            {
                std::vector<std::uint8_t> data(static_cast<std::size_t>(count + 4), 0);
                std::vector<pm::Index> expected;
                for (pm::Index i = 0; i < count; ++i)
                {
                    const bool selected = pattern == 1 || (pattern == 2 && i % 2 == 0) || (pattern == 3 && i % 17 == 1);
                    data[i + 2] = selected;
                    if (selected)
                        expected.push_back(i);
                }
                // Deliberately keep a nonzero offset on the selected device.
                const auto mask =
                    pm::from_blob(data.data(), {count + 4}, pm::TensorOptions().dtype(pm::kBool).device(pm::kCPU))
                        .to(device)
                        .narrow(0, 2, count);
                measure("nonzero",
                        mask,
                        pattern,
                        expected,
                        iterations,
                        [&]
                        {
                            const auto rows = mask.nonzero();
                            return rows.view({rows.numel()});
                        });
                measure("topk", mask, pattern, expected, iterations, [&] { return topkCompact(mask); });
                measure(
                    "production", mask, pattern, expected, iterations, [&] { return tensor_detail::compact(mask); });
            }
        }
        std::cerr << "Compaction scalar counts/order and offset views passed\n";
    }
} // namespace plamatch::benchmark_detail
