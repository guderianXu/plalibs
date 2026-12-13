#pragma once

#include <optional>

#include "placv/core/image_info.h"

namespace placv
{
    enum class ThresholdMode
    {
        Binary,
        BinaryInverse,
        Truncate,
        ToZero,
        ToZeroInverse
    };
    enum class Interpolation
    {
        Nearest,
        Linear
    };
    enum class BorderMode
    {
        Replicate,
        Reflect101,
        Constant
    };

    struct AddWeightedOptions
    {
        double alpha = 1.0;
        double beta = 1.0;
        double gamma = 0.0;
    };

    struct WarpOptions
    {
        Interpolation interpolation = Interpolation::Linear;
        BorderMode border = BorderMode::Constant;
        double borderValue = 0.0;
    };

    struct SobelOptions
    {
        // Unspecified: Float32 for owning results, destination type for ImageView outputs.
        // Explicit type must be Float32/64 and match an existing destination view.
        std::optional<PixelType> outputType;
        double scale = 1.0;
        double delta = 0.0;
        BorderMode border = BorderMode::Reflect101;
    };
} // namespace placv
