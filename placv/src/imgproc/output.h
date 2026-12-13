#pragma once

#include <initializer_list>

#include "detail.h"

namespace placv::detail
{
    template <typename Operation>
    void
    writeImage(Image& destination, ImageInfo info, std::initializer_list<ConstImageView> inputs, Operation operation)
    {
        info.validate();
        for (const ConstImageView input : inputs)
        {
            validate(input);
            disjoint(input, destination.view());
        }
        if (!destination.empty() && destination.info() == info)
        {
            operation(destination.view());
            destination.setMetadata({});
        }
        else
        {
            Image replacement(info);
            operation(replacement.view());
            destination.swap(replacement);
        }
    }
    void validateKernel(std::size_t size);
    void
    separableFilter(ConstImageView source, ImageView destination, std::span<const double> kernel, BorderMode border);
    // Attempts a numerically equivalent, bounded-kernel running mean; false requests convolution.
    bool meanRunningFilter(ConstImageView source, ImageView destination, std::size_t kernel_size, BorderMode border);
    // Caller validates UInt8/UInt16 single-band layouts, disjoint storage and options.
    void adaptiveFilter(ConstImageView source, ImageView destination, std::size_t block_size,
                        double offset, AdaptiveMethod method, double maximum, ThresholdMode mode);
    void validateHistogram(ConstImageView source);
    void validateBinaryMode(ThresholdMode mode);
} // namespace placv::detail
