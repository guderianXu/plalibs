#pragma once

#include <plamatrix/tensor.h>

#include "placv/gpu.h"

namespace placv
{
    /// Share a nonempty, single-band Float32 CUDA image as [height, width] without copying.
    /// Throws ArgumentError for other layouts. No normalization, migration or pending work.
    /// The Tensor retains storage after image destruction. Writes through either alias are visible
    /// to the other, including same-layout destination reuse. Never race a reader with a writer.
    [[nodiscard]] plamatrix::Tensor shareGrayTensor(GpuImage& source);
} // namespace placv
