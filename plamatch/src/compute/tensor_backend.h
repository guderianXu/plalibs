#pragma once

#include <array>
#include <string>
#include <vector>

#include <plamatrix/tensor.h>

#include "../common.h"
#include "plamatch/image.h"

namespace plamatch::tensor_detail
{
    namespace pm = plamatrix;
    using Seed = std::array<int, 3>; // level, y, x; ordered as the CPU scan.

    pm::Device resolveDevice(const ExecutionOptions& execution);
    std::string deviceName(pm::Device device);
    std::string executionName(const ExecutionOptions& execution);
    pm::Tensor upload(const GrayImage& image, pm::Device device);
    void checkPixels(const pm::Tensor& input);
    GrayImage downloadImage(const pm::Tensor& image);
    pm::Tensor gaussianBlur(const pm::Tensor& image,
                            double sigma,
                            const ExecutionOptions& execution,
                            bool batch_small_images = true,
                            pm::Index tile_sample_budget = 0);
    pm::Tensor decimate(const pm::Tensor& image, int factor);
    pm::Tensor upsampleHighest(const pm::Tensor& image);
    pm::Tensor laplacian(const pm::Tensor& image, float sigma);
    std::vector<Seed> siftSeeds(const pm::Tensor& volume, int intervals, double threshold);
    std::vector<Seed> hctSeeds(const pm::Tensor& volume, const ExecutionOptions& execution);

    struct DeviceNearest
    {
        pm::Tensor indices;
        pm::Tensor distances;
    };
#if defined(PLAMATRIX_TENSOR_DISTANCE_API)
    DeviceNearest finishNearest(pm::TensorBatchJob& job, DeviceNearest* reverse, const ExecutionOptions& execution);
#endif
    pm::Tensor hammingLookup(pm::Device device, bool packed);
    DeviceNearest nearestDevice(const pm::Tensor& query, const pm::Tensor& target, bool binary,
                                const ExecutionOptions& execution, DeviceNearest* reverse = nullptr,
                                const pm::Tensor* popcounts = nullptr);
} // namespace plamatch::tensor_detail
