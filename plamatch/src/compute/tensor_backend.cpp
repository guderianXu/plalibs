#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

#include <plamatrix/nn/functional.h>

#include "tensor_backend.h"
#include "tensor_transfer.h"
#include "tensor_constants.h"

#if __has_include(<plamatrix/tensor/ops/image_filters.h>)
#include <plamatrix/tensor/ops/image_filters.h>
#define PLAMATCH_HAS_IMAGE_FILTERS
#endif

namespace plamatch::tensor_detail
{
    pm::Device resolveDevice(const ExecutionOptions& execution)
    {
        detail::checkCancelled(execution);
        if (execution.execution == Execution::Cpu)
        {
            return {pm::kCPU};
        }
        const auto device = pm::defaultDevice(pm::kFloat32);
        if (execution.execution == Execution::PlaMatrixGpu && device.is_cpu())
        {
            throw std::runtime_error("PlaMatrix GPU requested, but no enabled GPU device supports Float32");
        }
        // All stages also require integer indices and packed descriptors on the same device.
        for (const auto dtype : {pm::kInt64, pm::kUInt8, pm::kBool})
        {
            if (!pm::isAvailable(device, dtype))
            {
                throw std::runtime_error("PlaMatrix device lacks required index/byte/bool support");
            }
        }
        return device;
    }

    std::string deviceName(pm::Device device)
    {
        const char* name = "unknown";
        switch (device.type())
        {
        case pm::kCPU:
            name = "cpu";
            break;
        case pm::kCUDA:
            name = "cuda";
            break;
        case pm::kOpenCL:
            name = "opencl";
            break;
        case pm::kVulkan:
            name = "vulkan";
            break;
        default:
            throw std::logic_error("PlaMatrix returned an unresolved device");
        }
        return std::string("plamatrix:") + name + ':' + std::to_string(device.index());
    }

    std::string executionName(const ExecutionOptions& execution)
    {
        return execution.execution == Execution::Cpu ? "cpu" : deviceName(resolveDevice(execution));
    }

    pm::Tensor upload(const GrayImage& image, pm::Device device)
    {
        return transfer(pm::from_blob(const_cast<float*>(image.gray.data()),
                                      {static_cast<pm::Index>(image.height), static_cast<pm::Index>(image.width)},
                                      pm::TensorOptions().dtype(pm::kFloat32).device(pm::kCPU)),
                        device);
    }

    GrayImage downloadImage(const pm::Tensor& image)
    {
        const auto host = image.contiguous().cpu();
        GrayImage result{static_cast<std::size_t>(image.size(1)), static_cast<std::size_t>(image.size(0)), {}};
        result.gray.resize(static_cast<std::size_t>(image.numel()));
        std::memcpy(result.gray.data(), host.data_ptr<float>(), result.gray.size() * sizeof(float));
        return result;
    }

    pm::Tensor gaussianBlur(const pm::Tensor& image,
                            double sigma,
                            const ExecutionOptions& execution,
                            bool batch_small_images,
                            pm::Index tile_sample_budget)
    {
        namespace F = pm::nn::functional;
        if (!std::isfinite(sigma) || sigma <= 0 || sigma > 100)
        {
            throw std::invalid_argument("Gaussian sigma must be in (0,100]");
        }
        const int radius = static_cast<int>(4 * sigma + 1);
        if (tile_sample_budget != 0 && tile_sample_budget < radius)
            throw std::invalid_argument("Gaussian tile budget must hold at least one radius");
        std::vector<float> kernel(static_cast<std::size_t>(radius + 1));
        const float variance = static_cast<float>(sigma * sigma);
        double sum = -1;
        for (int i = 0; i <= radius; ++i)
        {
            kernel[i] = static_cast<float>(std::exp(-0.5 * i * i / variance));
            sum += static_cast<double>(kernel[i] * 2);
        }
        for (auto& value : kernel)
        {
            value = static_cast<float>(value / sum);
        }
#ifdef PLAMATCH_HAS_IMAGE_FILTERS
        if (!batch_small_images && image.is_cuda() && image.dtype() == pm::kFloat32 &&
            radius <= 32 && tile_sample_budget == 0)
        {
            detail::checkCancelled(execution);
            return pm::symmetric_filter2d(image, std::vector<double>(kernel.begin(), kernel.end()));
        }
#endif
        // HCT requires center-first, increasing-radius accumulation.
        // SIFT permits the small Float32 rounding differences of a parallel sum.
        const bool batched = batch_small_images && image.device().type() == pm::kCUDA &&
                             image.dtype() == pm::kFloat32 && radius >= 5 && radius <= 32 && image.numel() <= 16384;
        const int first_pair = batched ? 0 : 1;
        const auto constants = TensorConstants::get(
            "gaussian-" + std::to_string(std::bit_cast<std::uint64_t>(sigma)) + '-' + std::to_string(first_pair),
            image.device(),
            [&]
            {
                std::vector<pm::Index> left(radius + 1 - first_pair), right(radius + 1 - first_pair);
                for (int k = first_pair; k <= radius; ++k)
                {
                    left[k - first_pair] = radius - k;
                    right[k - first_pair] = radius + k;
                }
                const auto cpu = pm::TensorOptions().device(pm::kCPU);
                const auto pairs = radius + 1 - first_pair;
                // The center is gathered twice. Halving its normal coefficient and
                // doubling normalized image samples are exact powers-of-two scalings.
                if (batched)
                    kernel[0] *= 0.5F;
                return std::vector<pm::Tensor>{
                    pm::from_blob(left.data(), {pairs}, cpu.dtype(pm::kInt64)).to(image.device(), false, true),
                    pm::from_blob(right.data(), {pairs}, cpu.dtype(pm::kInt64)).to(image.device(), false, true),
                    pm::from_blob(kernel.data() + first_pair, {pairs}, cpu.dtype(pm::kFloat32))
                        .to(image.device(), false, true)};
            });
        const auto left_indices = constants[0], right_indices = constants[1], weights = constants[2];
        auto result = image;
        for (int axis = 1; axis >= 0; --axis)
        {
            detail::checkCancelled(execution);
            const auto padded = F::pad(result.view({1, 1, image.size(0), image.size(1)}),
                                       F::PadFuncOptions(axis == 1 ? std::vector<pm::Index>{radius, radius, 0, 0}
                                                                   : std::vector<pm::Index>{0, 0, radius, radius})
                                           .mode(pm::kReplicate))
                                    .select(0, 0)
                                    .select(0, 0);
            if (batched)
            {
                const auto windows = padded.unfold(axis, 2 * radius + 1, 1);
                const auto pairs = windows.index_select(2, left_indices) + windows.index_select(2, right_indices);
                // The reduction API may accumulate these pairs in parallel.
                // CUDA measurements favor this at <=128*128 pixels and radius>=5.
                // Each expanded buffer has at most 16384*33 Float32 elements.
                result = (pairs * weights).sum(2);
                continue;
            }
            // Bound each expanded Float32 buffer to 8 MiB on CUDA (4 MiB on
            // CPU). A larger 16 MiB probe loses throughput on the measured large
            // images. Each pixel retains the original fold order.
            const pm::Index max_tile_samples =
                tile_sample_budget ? tile_sample_budget : (image.is_cuda() ? 2 * 1024 * 1024 : 1024 * 1024);
            const auto tile_width = std::min(image.size(1), max_tile_samples / radius);
            const auto tile_height = std::max<pm::Index>(1, max_tile_samples / (tile_width * radius));
            const auto windows = padded.unfold(axis, 2 * radius + 1, 1);
            auto value = pm::empty(result.sizes(), result.options());
            for (pm::Index row = 0; row < image.size(0); row += tile_height)
            {
                const auto rows = std::min(tile_height, image.size(0) - row);
                for (pm::Index col = 0; col < image.size(1); col += tile_width)
                {
                    detail::checkCancelled(execution);
                    const auto cols = std::min(tile_width, image.size(1) - col);
                    const auto tile = windows.narrow(0, row, rows).narrow(1, col, cols);
                    const auto terms =
                        (tile.index_select(2, left_indices) + tile.index_select(2, right_indices)) * weights;
                    const auto initial = result.narrow(0, row, rows).narrow(1, col, cols) * kernel[0];
                    value.narrow(0, row, rows).narrow(1, col, cols).copy_(pm::ordered_sum(terms, 2, initial));
                }
            }
            result = std::move(value);
        }
        return result;
    }

    pm::Tensor decimate(const pm::Tensor& image, int factor)
    {
        return image.slice(0, 0, image.size(0), factor).slice(1, 0, image.size(1), factor).contiguous();
    }

    pm::Tensor upsampleHighest(const pm::Tensor& image)
    {
        const auto h = image.size(0), w = image.size(1);
        const auto options = image.options().dtype(pm::kInt64);
        const auto x = pm::arange(2 * w - 1, options), y = pm::arange(2 * h - 1, options);
        const auto x0 = x.bitwise_right_shift(1), y0 = y.bitwise_right_shift(1);
        const auto fx = x.bitwise_and(1).to(pm::kFloat32).view({1, 2 * w - 1}) * 0.5;
        const auto fy = y.bitwise_and(1).to(pm::kFloat32).view({2 * h - 1, 1}) * 0.5;
        const auto upper = image.index_select(0, y0), lower = image.index_select(0, (y0 + 1).clamp(0, h - 1));
        return (1 - fy) *
                   ((1 - fx) * upper.index_select(1, x0) + fx * upper.index_select(1, (x0 + 1).clamp(0, w - 1))) +
               fy * ((1 - fx) * lower.index_select(1, x0) + fx * lower.index_select(1, (x0 + 1).clamp(0, w - 1)));
    }

    pm::Tensor laplacian(const pm::Tensor& image, float sigma)
    {
        const auto h = image.size(0), w = image.size(1);
        auto result = pm::zeros(image.sizes(), image.options());
        auto middle = image.narrow(0, 1, h - 2).narrow(1, 1, w - 2);
        const auto value =
            (middle * 4 - image.narrow(0, 1, h - 2).narrow(1, 0, w - 2) -
             image.narrow(0, 1, h - 2).narrow(1, 2, w - 2) - image.narrow(0, 0, h - 2).narrow(1, 1, w - 2) -
             image.narrow(0, 2, h - 2).narrow(1, 1, w - 2)) *
            (sigma * sigma);
        result.narrow(0, 1, h - 2).narrow(1, 1, w - 2).copy_(value);
        return result;
    }
} // namespace plamatch::tensor_detail
