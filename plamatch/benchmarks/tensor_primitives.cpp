#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <plamatrix/nn/functional.h>

#include "tensor_diagnostics.h"

namespace plamatch::benchmark_detail
{
    namespace
    {
        namespace pm = plamatrix;

        // Retain the pre-ordered_sum public-operation composition as a measured reference.
        pm::Tensor streamingGaussian(const pm::Tensor& image, double sigma)
        {
            const int radius = static_cast<int>(4 * sigma + 1);
            std::vector<float> kernel(radius + 1);
            const float variance = static_cast<float>(sigma * sigma);
            double sum = -1;
            for (int k = 0; k <= radius; ++k)
            {
                kernel[k] = static_cast<float>(std::exp(-0.5 * k * k / variance));
                sum += static_cast<double>(kernel[k] * 2);
            }
            for (auto& weight : kernel)
                weight = static_cast<float>(weight / sum);
            auto result = image;
            namespace F = pm::nn::functional;
            for (int axis = 1; axis >= 0; --axis)
            {
                const auto padded = F::pad(result.view({1, 1, image.size(0), image.size(1)}),
                                           F::PadFuncOptions(axis == 1 ? std::vector<pm::Index>{radius, radius, 0, 0}
                                                                       : std::vector<pm::Index>{0, 0, radius, radius})
                                               .mode(pm::kReplicate))
                                        .select(0, 0)
                                        .select(0, 0);
                auto value = result * kernel[0];
                for (int k = 1; k <= radius; ++k)
                    value = value + (padded.narrow(axis, radius - k, image.size(axis)) +
                                     padded.narrow(axis, radius + k, image.size(axis))) *
                                        kernel[k];
                result = std::move(value);
            }
            return result;
        }

        template <class Function>
        void measure(const char* operation, pm::Index rows, pm::Index columns, int iterations, Function function)
        {
            for (int i = 0; i < 3; ++i)
                static_cast<void>(function().cpu());
            const auto start = std::chrono::steady_clock::now();
            pm::Tensor result;
            for (int i = 0; i < iterations; ++i)
                result = function();
            // Public readback is the completion boundary, including for a future
            // asynchronous PlaMatrix. Amortize one readback over the timed block.
            const auto host = result.cpu();
            const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
            std::cout << operation << ',' << rows << ',' << columns << ',' << iterations << ','
                      << elapsed.count() / iterations << '\n';
            if (host.numel() == 0)
                throw std::runtime_error("Primitive benchmark unexpectedly returned an empty tensor");
        }

        void scatter(pm::Device device, pm::Index samples, pm::Index bins, int iterations)
        {
            constexpr pm::Index batch = 8;
            std::vector<pm::Index> ids(batch * samples);
            std::vector<float> votes(batch * samples), expected(batch * bins, 0);
            for (pm::Index row = 0; row < batch; ++row)
                for (pm::Index j = 0; j < samples; ++j)
                {
                    const auto bin = (j * 7 + row) % bins;
                    ids[row * samples + j] = bin;
                    votes[row * samples + j] = float(j % 7 + 1) / 64;
                    expected[row * bins + bin] += votes[row * samples + j];
                }
            const auto cpu = pm::TensorOptions().device(pm::kCPU);
            const auto index = pm::from_blob(ids.data(), {batch, samples}, cpu.dtype(pm::kInt64)).to(device);
            const auto source = pm::from_blob(votes.data(), {batch, samples}, cpu.dtype(pm::kFloat32)).to(device);
            const auto run = [&]
            {
                auto result = pm::zeros({batch, bins}, source.options());
                result.scatter_add_(1, index, source);
                return result;
            };
            const auto actual = run().cpu();
            for (std::size_t i = 0; i < expected.size(); ++i)
                if (actual.data_ptr<float>()[i] != expected[i])
                    throw std::runtime_error("scatter_add_ differs from exact power-of-two scalar oracle");
            measure(bins == 36 ? "scatter36" : "scatter128", batch, samples, iterations, run);
        }
    } // namespace

    void runPrimitives(pm::Device device, int iterations)
    {
        const auto cpu = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        std::cout << std::fixed << std::setprecision(6) << "operation,rows,columns,iterations,wall_ms_per_call\n";
        for (const pm::Index count : {32, 128, 1024, 16384})
        {
            std::vector<float> values(static_cast<std::size_t>(count));
            std::iota(values.begin(), values.end(), 0.0F);
            const auto a = pm::from_blob(values.data(), {count}, cpu).to(device), b = a.clone();
            const auto ids = pm::arange(count, a.options().dtype(pm::kInt64));
            const auto added = (a + b).cpu(), multiplied = (a * b).cpu(), selected = a.index_select(0, ids).cpu();
            const auto integral = a.to(pm::kInt64).cpu();
            for (pm::Index i = 0; i < count; ++i)
                if (added.data_ptr<float>()[i] != values[i] + values[i] ||
                    multiplied.data_ptr<float>()[i] != values[i] * values[i] ||
                    selected.data_ptr<float>()[i] != values[i] || integral.data_ptr<pm::Index>()[i] != i)
                    throw std::runtime_error("Arithmetic/cast/index scalar oracle failed");
            // Exact binary fractions keep every partial sum representable, so the
            // oracle accepts either sequential or parallel accumulation order.
            std::vector<float> reduction_values(static_cast<std::size_t>(count));
            for (pm::Index i = 0; i < count; ++i)
                reduction_values[i] = float(i % 8 + 1) / 8;
            const auto reduction_input = pm::from_blob(reduction_values.data(), {count}, cpu).to(device);
            const auto expected_sum = static_cast<float>(double(count) * 9 / 16);
            if (reduction_input.sum().item<float>() != expected_sum || a.min().item<float>() != 0 ||
                a.max().item<float>() != float(count - 1))
                throw std::runtime_error("Reduction scalar oracle failed");
            measure("add", 1, count, iterations, [&] { return a + b; });
            measure("multiply", 1, count, iterations, [&] { return a * b; });
            measure("cast_int64", 1, count, iterations, [&] { return a.to(pm::kInt64); });
            measure("index_select", 1, count, iterations, [&] { return a.index_select(0, ids); });
            measure("sum", 1, count, iterations, [&] { return a.sum(); });
            measure("topk2", 1, count, iterations, [&] { return std::get<0>(a.topk(2, 0, false, true)); });
            const auto [minimum, locations] = a.topk(2, 0, false, true);
            const auto host = locations.cpu();
            if (host.data_ptr<pm::Index>()[0] != 0 || host.data_ptr<pm::Index>()[1] != 1)
                throw std::runtime_error("topk2 index oracle failed");
            const auto mask = a.gt(count / 2);
            measure("compact", 1, count, iterations, [&] { return a.masked_select(mask); });
            measure("compact_arange",
                    1,
                    count,
                    iterations,
                    [&] { return pm::arange(count, mask.options().dtype(pm::kInt64)).masked_select(mask); });
            measure("compact_nonzero",
                    1,
                    count,
                    iterations,
                    [&]
                    {
                        const auto locations = mask.nonzero();
                        return locations.view({locations.numel()});
                    });
            const auto nonzero_locations = mask.nonzero().cpu();
            if (nonzero_locations.size(0) != count / 2 - 1)
                throw std::runtime_error("Nonzero count oracle failed");
            for (pm::Index i = 0; i < nonzero_locations.size(0); ++i)
                if (nonzero_locations.data_ptr<pm::Index>()[i] != count / 2 + 1 + i)
                    throw std::runtime_error("Nonzero identity oracle failed");
        }
        for (const pm::Index samples : {1024, 8192})
            for (const pm::Index bins : {36, 128})
                scatter(device, samples, bins, iterations);
        for (const pm::Index count : {65536, 262144})
        {
            const auto ids = pm::arange(count, cpu.dtype(pm::kInt64).device(device));
            const auto values = ids.to(pm::kFloat32);
            if (ids.min().item<pm::Index>() != 0 || ids.max().item<pm::Index>() != count - 1)
                throw std::runtime_error("Large index bounds oracle failed");
            measure("bounds_minmax", 1, count, iterations, [&] { return pm::stack({ids.min(), ids.max()}, 0); });
            measure("index_select_large", 1, count, iterations, [&] { return values.index_select(0, ids); });
        }
        std::array<pm::Index, 3> values{2, 48, 50};
        const auto input = pm::from_blob(values.data(), {1, 3}, cpu.dtype(pm::kInt64)).to(device);
        if (!input.select(1, 2).ge(5).item<bool>() || !input.select(1, 2).clone().ge(5).item<bool>())
            throw std::runtime_error("Nonzero-offset singleton comparison failed");
        std::cerr << "Primitive scalar oracles and nonzero-offset view passed\n";
    }
    void runGaussian(pm::Device device, int iterations)
    {
        const auto cpu = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        std::cout << std::fixed << std::setprecision(6) << "operation,rows,columns,iterations,wall_ms_per_call\n";
        for (const pm::Index size : {40, 80, 128, 160, 256})
        {
            std::vector<float> pixels(static_cast<std::size_t>(size * size));
            for (std::size_t i = 0; i < pixels.size(); ++i)
                pixels[i] = float((i * 173) % 4096) / 4096;
            const auto image = pm::from_blob(pixels.data(), {size, size}, cpu).to(device);
            for (const double sigma : {0.8, 1.23, 1.52, 1.95, 3.1})
            {
                const auto old_blur = streamingGaussian(image, sigma).cpu();
                const auto ordered = tensor_detail::gaussianBlur(image, sigma, {}, false).cpu();
                const auto new_blur = tensor_detail::gaussianBlur(image, sigma, {}).cpu();
                for (std::size_t i = 0; i < pixels.size(); ++i)
                {
                    if (old_blur.data_ptr<float>()[i] != ordered.data_ptr<float>()[i])
                        throw std::runtime_error("Ordered Gaussian differs from the public-operation reference");
                    if (!std::isfinite(new_blur.data_ptr<float>()[i]) ||
                        std::abs(old_blur.data_ptr<float>()[i] - new_blur.data_ptr<float>()[i]) >= 2e-6F)
                        throw std::runtime_error("Batched Gaussian exceeds Float32 streaming tolerance");
                }
                const auto suffix = "_sigma" + std::to_string(sigma);
                measure(("gaussian_streaming" + suffix).c_str(),
                        size,
                        size,
                        iterations,
                        [&] { return streamingGaussian(image, sigma); });
                measure(("gaussian_ordered" + suffix).c_str(),
                        size,
                        size,
                        iterations,
                        [&] { return tensor_detail::gaussianBlur(image, sigma, {}, false); });
                measure(("gaussian_auto" + suffix).c_str(),
                        size,
                        size,
                        iterations,
                        [&] { return tensor_detail::gaussianBlur(image, sigma, {}); });
            }
        }
        std::cerr << "Gaussian streaming/batched Float32 tolerance comparisons passed\n";
    }

    void runLargeGaussian(pm::Device device, int iterations)
    {
        const auto options = pm::TensorOptions().device(device).dtype(pm::kFloat32);
        std::cout << std::fixed << std::setprecision(6) << "operation,rows,columns,iterations,wall_ms_per_call\n";
        for (const pm::Index size : {1024, 2048, 4096})
        {
            const auto image = pm::arange(size * size, options).remainder(4096) / 4096;
            const auto matrix = image.view({size, size});
            for (const double sigma : {1.52, 3.1})
            {
                const auto reference = tensor_detail::gaussianBlur(matrix, sigma, {}, false, 1024 * 1024).cpu();
                for (const pm::Index budget : {512 * 1024, 1024 * 1024, 2 * 1024 * 1024, 4 * 1024 * 1024})
                {
                    const auto result = tensor_detail::gaussianBlur(matrix, sigma, {}, false, budget).cpu();
                    if (std::memcmp(reference.data_ptr<float>(),
                                    result.data_ptr<float>(),
                                    static_cast<std::size_t>(result.numel()) * sizeof(float)) != 0)
                        throw std::runtime_error("Gaussian tile size changes Float32 outputs");
                    const auto name = "gaussian_sigma" + std::to_string(sigma) + "_budget" + std::to_string(budget);
                    measure(name.c_str(),
                            size,
                            size,
                            iterations,
                            [&] { return tensor_detail::gaussianBlur(matrix, sigma, {}, false, budget); });
                }
            }
        }
        std::cerr << "Large Gaussian tile budgets preserve identical outputs\n";
    }
} // namespace plamatch::benchmark_detail
