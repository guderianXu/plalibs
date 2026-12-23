#pragma once

#include "plamatch/features.h"
#include "plamatch/image.h"

namespace plamatch::detail
{
    GrayImage gaussianBlur(const GrayImage& image, double sigma, const ExecutionOptions& execution = {},
                           std::vector<float>* scratch = nullptr);
    GrayImage decimate(const GrayImage& image, int factor);
    GrayImage upsampleHighest(const GrayImage& image);
    float sampleBilinear(const GrayImage& image, double x, double y);
} // namespace plamatch::detail
