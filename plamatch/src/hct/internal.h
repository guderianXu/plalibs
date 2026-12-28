#pragma once

#include <array>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>

#include "../common.h"
#include "../image_ops.h"
#include "plamatch/hct.h"

namespace plamatch::hct_detail
{
    void validateExtraction(std::size_t width, std::size_t height, const HctOptions& options);
    using Image = detail::GrayView;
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
    };

    // A layer is consumed only after convolution or decimation has written
    // every pixel. Do not clear a full image before overwriting it in parallel.
    struct GaussianLevel
    {
        std::size_t width = 0, height = 0;
        // Aliasing ownership keeps the pyramid alive when octaves move.
        std::shared_ptr<float[]> storage;

        GaussianLevel() = default;
        GaussianLevel(std::size_t w, std::size_t h) : width(w), height(h),
            storage(std::make_shared_for_overwrite<float[]>(detail::checkedProduct(w, h))) {}

        GaussianLevel(std::size_t w, std::size_t h, const std::shared_ptr<float[]>& arena, std::size_t offset)
            : width(w), height(h), storage(arena, arena.get() + offset) {}

        std::span<float> pixels() { return {storage.get(), width * height}; }
        operator Image() const { return {width, height, {storage.get(), width * height}}; }
    };

    struct Octave
    {
        std::array<GaussianLevel, kGaussianLevels> gaussian;
    };

    std::vector<Octave> buildPyramid(const GrayImage& image, const HctOptions& options,
                                     std::vector<Candidate>& candidates, const detail::CpuExtractionJob* job = nullptr);

    struct GaussianBand
    {
        // All five views cover the same rows. Refinement uses full-octave coordinates.
        std::array<Image, kGaussianLevels> gaussian;
        int firstRow, fullHeight;
    };

    void detectBand(const GaussianBand& band, const std::array<float, kGaussianLevels>& sigmas,
                    int index, const HctOptions& options, std::vector<Candidate>& lower, std::vector<Candidate>& upper,
                    std::vector<float>& scratch, detail::CpuTeam team = {});

    void detect_candidates(const Octave& octave, const std::array<float, kGaussianLevels>& sigmas,
                           int index, const HctOptions& options, std::vector<Candidate>& result);
    struct OrientationPeaks
    {
        std::array<float, 10> angles{};
        std::size_t count = 0;

        const float* begin() const { return angles.data(); }
        const float* end() const { return begin() + count; }
    };

    unsigned gradientBin(float gx, float gy);
    OrientationPeaks orientation_peaks(const Image& image, float x, float y, float scale);
    std::vector<Row> assignOrientations(std::span<const Octave> pyramid, std::span<const Candidate> candidates,
                                        float source_scale, const ExecutionOptions& execution,
                                        detail::CpuTeam team = {});
    // The stable spatial and polarity passes keep each detector's variants together.
    void describeRows(std::span<const Octave> pyramid, std::span<const Candidate> candidates,
                      std::span<const Row> rows, HctFeatures& result, const ExecutionOptions& execution,
                      detail::CpuTeam team = {});
    Descriptor make_mldb_descriptor(const Image& image, float x, float y, float scale, float orientation);
} // namespace plamatch::hct_detail
