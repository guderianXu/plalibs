#pragma once

#include <cstdint>
#include <memory>

#include "plamatrix/tensor/tensor.h"

namespace plamatrix::v1
{
    /// Temporarily raise the private Tensor pool release threshold, without allocating.
    /// Overlapping scopes use the maximum. On exit, excess unused pages become
    /// eligible for release at the next synchronization. No effect without a pool.
    /// Non-CUDA devices throw invalid_argument. A CUDA device must be available.
    class PLAMATRIX_API ScopedCudaRetention
    {
    public:
        ScopedCudaRetention(Device device, std::uint64_t bytes);
        ~ScopedCudaRetention() noexcept;
        ScopedCudaRetention(const ScopedCudaRetention&) = delete;
        ScopedCudaRetention& operator=(const ScopedCudaRetention&) = delete;

    private:
        struct Lease;
        std::unique_ptr<Lease> _lease;
    };
}
