#pragma once

#include <chrono>

#include "tensor_backend.h"

namespace plamatch::tensor_detail
{
    // Optional, thread-local benchmark observer. Only public input/output copies
    // are counted; internal validation/status transfers require a GPU trace.
    struct TransferMetrics
    {
        double uploadMs = 0;
        double downloadMs = 0;
        std::size_t uploadBytes = 0;
        std::size_t downloadBytes = 0;
    };
    inline thread_local TransferMetrics* transferMetrics = nullptr;

    inline pm::Tensor transfer(const pm::Tensor& input, pm::Device device, bool copy = false)
    {
        if (!transferMetrics)
            return input.to(device, false, copy);
        const auto begin = std::chrono::steady_clock::now();
        auto result = input.to(device, false, copy);
        if (transferMetrics && input.device() != device)
        {
            const auto elapsed =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
            std::size_t width = 0;
            switch (input.dtype())
            {
            case pm::kFloat32:
            case pm::kInt32:
                width = 4;
                break;
            case pm::kFloat64:
            case pm::kInt64:
                width = 8;
                break;
            case pm::kUInt8:
            case pm::kBool:
                width = 1;
                break;
            default:
                throw std::logic_error("Unsupported boundary profiling dtype");
            }
            const auto bytes = static_cast<std::size_t>(input.numel()) * width;
            if (device.is_cpu())
            {
                transferMetrics->downloadMs += elapsed;
                transferMetrics->downloadBytes += bytes;
            }
            else
            {
                transferMetrics->uploadMs += elapsed;
                transferMetrics->uploadBytes += bytes;
            }
        }
        return result;
    }
} // namespace plamatch::tensor_detail
