#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>

#include "tensor_diagnostics.h"

namespace plamatch::benchmark_detail
{
    namespace
    {
        namespace pm = plamatrix;
        pm::Tensor histogram(const pm::Tensor& index, const pm::Tensor& votes, pm::Index bins, int method)
        {
            const auto rows = index.size(0), length = index.size(1);
            auto output = pm::zeros({rows, bins}, votes.options());
            if (method == 0)
                output.scatter_add_(1, index, votes);
            else if (method == 1)
            {
                // Contiguous, consecutive tiles retain exact per-bin source order.
                // This probes PlaMatrix's existing 512..1024 sorted-scatter path.
                for (pm::Index begin = 0; begin < length; begin += 1024)
                {
                    const auto count = std::min<pm::Index>(1024, length - begin);
                    output.scatter_add_(
                        1, index.narrow(1, begin, count).contiguous(), votes.narrow(1, begin, count).contiguous());
                }
            }
            else
            {
                // An exact alternative expressed with existing public APIs.
                // Bound each expanded buffer to four million samples.
                const auto block = std::max<pm::Index>(1, std::min<pm::Index>(bins, 4194304 / (rows * length)));
                const auto all_bins = pm::arange(bins, index.options());
                for (pm::Index begin = 0; begin < bins; begin += block)
                {
                    const auto count = std::min(block, bins - begin);
                    const auto mask =
                        index.view({rows, 1, length}).eq(all_bins.narrow(0, begin, count).view({1, count, 1}));
                    const auto terms = pm::where(mask, votes.view({rows, 1, length}), 0);
                    output.narrow(1, begin, count).copy_(pm::ordered_sum(terms, 2));
                }
            }
            return output;
        }

        void compare(pm::Device device, pm::Index rows, pm::Index length, pm::Index bins, int iterations)
        {
            std::mt19937 rng(947);
            std::vector<pm::Index> addresses(static_cast<std::size_t>(rows * length));
            std::vector<float> values(addresses.size()), expected(static_cast<std::size_t>(rows * bins), 0);
            for (pm::Index row = 0; row < rows; ++row)
                for (pm::Index col = 0; col < length; ++col)
                {
                    const auto i = row * length + col;
                    addresses[i] = rng() % bins;
                    values[i] = col % 5 == 0 ? 0.0F : float(int(rng() % 2001) - 1000) / 997.0F;
                    // Force a scalar Float32 rounding after every addition.
                    volatile float rounded = expected[row * bins + addresses[i]] + values[i];
                    expected[row * bins + addresses[i]] = rounded;
                }
            const auto cpu = pm::TensorOptions().device(pm::kCPU);
            const auto index = pm::from_blob(addresses.data(), {rows, length}, cpu.dtype(pm::kInt64)).to(device);
            const auto votes = pm::from_blob(values.data(), {rows, length}, cpu.dtype(pm::kFloat32)).to(device);
            const char* names[] = {"scatter", "consecutive_1024", "ordered_bins"};
            for (int method = 0; method < 3; ++method)
            {
                const auto reference = histogram(index, votes, bins, method).cpu();
                if (std::memcmp(reference.data_ptr<float>(), expected.data(), expected.size() * sizeof(float)) != 0)
                    throw std::runtime_error("Histogram differs from signed scalar ordered oracle");
                const auto begin = std::chrono::steady_clock::now();
                pm::Tensor output;
                for (int iteration = 0; iteration < iterations; ++iteration)
                    output = histogram(index, votes, bins, method);
                output.synchronize();
                const auto ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
                std::cout << names[method] << ',' << rows << ',' << length << ',' << bins << ',' << iterations << ','
                          << ms / iterations << std::endl;
            }
        }
    } // namespace

    void runHistogram(plamatrix::Device device, int iterations)
    {
        std::cout << std::fixed << std::setprecision(6) << "method,rows,length,bins,iterations,wall_ms\n";
        for (const pm::Index length : {625, 961, 1681, 6889})
            compare(device, 64, length, 36, iterations);
        for (const pm::Index length : {8192, 32768, 80000})
            compare(device, 8, length, 128, iterations);
        compare(device, 64, 8192, 128, iterations);
        std::cerr << "Signed ordered histogram alternatives passed independent Float32 oracle\n";
    }
} // namespace plamatch::benchmark_detail
