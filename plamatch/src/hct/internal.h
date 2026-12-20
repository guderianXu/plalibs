#pragma once

#include <array>
#include <limits>
#include <type_traits>

#include "../common.h"
#include "../image_ops.h"
#include "plamatch/hct.h"

namespace plamatch::hct_detail
{
    void validateExtraction(std::size_t width, std::size_t height, const HctOptions& options);
    using Image = GrayImage;
    using Descriptor = BinaryDescriptor;
    constexpr float kPi = 3.1415927410125732F;
    constexpr int kIntervals = 3;
    constexpr int kGaussianLevels = 5;
    constexpr int kOctaves = 6;
    constexpr float kSigma0 = 1.6F;
    constexpr float kScaleStep = 1.2599210498948732F;

    struct Candidate
    {
        float x = 0, y = 0, scale = 1, response = 0;
        int octave = 0, level = 0, laplacian_sign = 1;
    };

    struct Row
    {
        float x = 0, y = 0, scale = 1, response = 0, orientation = 0;
        int octave = 0, level = 0, laplacian_sign = 1;
        std::size_t detector_id = 0;
        Descriptor descriptor{};
    };

    struct Octave
    {
        std::array<Image, kGaussianLevels> gaussian;
        std::array<Image, kGaussianLevels> log;
    };

    Image laplacian_response(const Image& image, float sigma, bool parallel_rows = false);
    std::vector<Candidate> detect_candidates(const std::vector<Octave>& pyramid, const ExecutionOptions& execution);
    std::vector<float> orientation_peaks(const Image& image, float x, float y, float scale);
    Descriptor make_mldb_descriptor(const Image& image, float x, float y, float scale, float orientation);
} // namespace plamatch::hct_detail
