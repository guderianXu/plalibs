#pragma once

#include "placv/gpu.h"

#if PLACV_WITH_CUDA
#include <plamatrix/tensor.h>
#endif

namespace placv::detail
{
    struct GpuStorage
    {
        ImageInfo info;
        int device = -1;
#if PLACV_WITH_CUDA
        plamatrix::v1::Tensor tensor;
#endif
    };
    struct GpuAccess
    {
        static const GpuStorage& get(const GpuImage& image)
        {
            if (image.empty())
            {
                throw ArgumentError("GPU operation requires a nonempty GpuImage");
            }
            return *image._storage;
        }
        static GpuStorage& get(GpuImage& image)
        {
            return const_cast<GpuStorage&>(get(static_cast<const GpuImage&>(image)));
        }
        static void set(GpuImage& image, std::unique_ptr<GpuStorage> storage)
        {
            image._storage = std::move(storage);
        }
    };
} // namespace placv::detail
