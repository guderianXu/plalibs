#pragma once

#include <numbers>

#include "../common.h"
#include "../image_ops.h"
#include "../pyramid_workspace.h"
#include "plamatch/sift.h"

namespace plamatch::sift_detail
{
    void validateExtraction(std::size_t width, std::size_t height, const SiftOptions& options);
    struct Candidate
    {
        double x = 0, y = 0, scale = 1, response = 0;
        int level = 0;
    };
    struct Detection
    {
        Candidate point;
        double factor;
        std::size_t id, layer;
    };

    struct Pyramid
    {
        std::shared_ptr<detail::PyramidWorkspace> workspace;
        std::vector<detail::GrayView> layers;
        std::vector<Detection> points;
    };

    Pyramid buildPyramid(const GrayImage& image, const SiftOptions& options, const GrayImage* mask,
                         const detail::CpuExtractionJob& job);
    constexpr std::size_t bandHeight = 2048;
    constexpr int refineIterations = 5, maxStep = 10, border = 5;
    constexpr int refinementTravel = (refineIterations - 1) * maxStep;
    constexpr int detectionHalo = refinementTravel + border;

    struct Band
    {
        std::span<const detail::GrayView> layers;
        int origin;
        static constexpr int left = 0;
        std::size_t width() const { return layers.front().width; }
        std::size_t height() const { return layers.front().height; }
        const float* row(int level, int y) const { return layers[level].gray.data() + y * width(); }
        const detail::GrayView& operator[](std::size_t l) const { return layers[l]; }
    };

    // Blocks are merged by refined coordinates before detector IDs are assigned.
    using Detections = std::vector<std::vector<Candidate>>;
    void detectBand(Band g, std::size_t first, std::size_t end, const SiftOptions& options,
                    detail::CpuTeam team, Detections& detections);
    std::vector<Candidate> mergeDetections(const Detections& detections, std::size_t height = 0, std::size_t levels = 0);

    // A strict peak in the 36-bin circular histogram excludes both neighbours.
    struct Peaks
    {
        std::array<double, 18> angles;
        std::size_t count = 0;
    };
    Peaks orientations(const detail::GrayView& image, const Candidate& point);
    void describe(const detail::GrayView& image, const Candidate& point, std::span<const Keypoint> angles,
                  bool root, std::span<SiftDescriptor> out);
} // namespace plamatch::sift_detail
