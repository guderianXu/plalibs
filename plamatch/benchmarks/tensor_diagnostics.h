#pragma once

#include <filesystem>

#include "../src/compute/tensor_features.h"

namespace plamatch::benchmark_detail
{
    struct DiagnosticOptions
    {
        int iterations = 20;
        int size = 96;
        ExecutionOptions execution;
        std::filesystem::path outputDir = "build/tmp/tensor-diagnostics";
        bool writeSnapshots = false;
    };

    void runStability(const DiagnosticOptions& options);
    void runPrimitives(plamatrix::Device device, int iterations);
    void runGaussian(plamatrix::Device device, int iterations);
    void runCompaction(plamatrix::Device device, int iterations);
    void runHistogram(plamatrix::Device device, int iterations);
    void runLargeGaussian(plamatrix::Device device, int iterations);
} // namespace plamatch::benchmark_detail
