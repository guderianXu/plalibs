#pragma once

#include <span>

#include "cpu_schedule.h"

#include "plamatch/features.h"
#include "plamatch/image.h"

namespace plamatch::detail
{
    // libstdc++ launches a new thread for each std::async task. Give it
    // larger stripes to amortize thread creation across the five layers.
#if defined(__GLIBCXX__)
    inline constexpr std::size_t scaleSpaceGrain = 192 * 1024;
#else
    inline constexpr std::size_t scaleSpaceGrain = 64 * 1024;
#endif

    struct GrayView
    {
        std::size_t width, height;
        std::span<const float> gray;

        float at(std::size_t x, std::size_t y) const { return gray[y * width + x]; }
        GrayView(const GrayImage& image) : width(image.width), height(image.height), gray(image.gray) {}
        GrayView(std::size_t w, std::size_t h, std::span<const float> data) : width(w), height(h), gray(data) {}
    };

    void validateGrayLayout(const GrayImage& image);
    std::vector<float> gaussianKernel(double sigma);
    // Source, scratch and destination must be distinct. Both passes fully
    // overwrite their output, in the same tap order as the scalar reference.
    // The output spans whole rows starting at firstRow in the source image.
    void gaussianBlurRows(GrayView image, std::span<const float> kernel, const ExecutionOptions& execution,
                          std::vector<float>& scratch, std::span<float> output, std::size_t firstRow = 0,
                          CpuTeam team = {});
    GrayImage gaussianBlur(const GrayImage& image, double sigma, const ExecutionOptions& execution = {},
                           std::vector<float>* scratch = nullptr);
    GrayImage decimate(const GrayImage& image, int factor);
    GrayImage upsampleHighest(const GrayImage& image);
    float sampleBilinear(const GrayImage& image, double x, double y);
} // namespace plamatch::detail
