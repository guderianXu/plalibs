#include <iostream>
#include <stdexcept>
#include <string>

#include "tensor_diagnostics.h"

int main(int argc, char** argv)
{
    try
    {
        std::cout << std::unitbuf;
        plamatch::benchmark_detail::DiagnosticOptions options;
        options.execution.execution = plamatch::Execution::PlaMatrixGpu;
        std::string mode = "stability";
        bool require_cuda = false;
        for (int i = 1; i < argc; ++i)
        {
            const std::string flag = argv[i];
            if (flag == "--help")
            {
                std::cout << "plamatch_tensor_diagnostics [--mode "
                             "stability|primitives|gaussian|gaussian-large|compaction|histogram] "
                             "[--iterations 1..1000] "
                             "[--size 32..256] [--execution cpu|auto|gpu] [--require-cuda] [--snapshot] [--output-dir "
                             "path]\n";
                return 0;
            }
            if (flag == "--require-cuda")
            {
                require_cuda = true;
                continue;
            }
            if (flag == "--snapshot")
            {
                options.writeSnapshots = true;
                continue;
            }
            if (++i == argc)
                throw std::invalid_argument("Missing value for " + flag);
            const std::string value = argv[i];
            if (flag == "--mode")
                mode = value;
            else if (flag == "--output-dir")
                options.outputDir = value;
            else if (flag == "--size" || flag == "--iterations")
            {
                std::size_t used = 0;
                const int number = std::stoi(value, &used);
                if (used != value.size())
                    throw std::invalid_argument("Invalid integer: " + value);
                (flag == "--size" ? options.size : options.iterations) = number;
            }
            else if (flag == "--execution")
            {
                if (value == "cpu")
                    options.execution.execution = plamatch::Execution::Cpu;
                else if (value == "auto")
                    options.execution.execution = plamatch::Execution::PlaMatrixAuto;
                else if (value == "gpu")
                    options.execution.execution = plamatch::Execution::PlaMatrixGpu;
                else
                    throw std::invalid_argument("Unknown execution: " + value);
            }
            else
                throw std::invalid_argument("Unknown argument: " + flag);
        }
        if (options.iterations < 1 || options.iterations > 1000 || options.size < 32 || options.size > 256)
            throw std::invalid_argument("Require iterations in 1..1000 and size in 32..256");
        const auto device = plamatch::tensor_detail::resolveDevice(options.execution);
        if (require_cuda && device.type() != plamatrix::kCUDA)
            throw std::runtime_error("CUDA diagnostics requested but PlaMatrix selected another device");
        std::cerr << "Diagnostics device=" << plamatch::tensor_detail::deviceName(device) << '\n';
        if (mode == "stability")
            plamatch::benchmark_detail::runStability(options);
        else if (mode == "primitives")
            plamatch::benchmark_detail::runPrimitives(device, options.iterations);
        else if (mode == "gaussian")
            plamatch::benchmark_detail::runGaussian(device, options.iterations);
        else if (mode == "compaction")
            plamatch::benchmark_detail::runCompaction(device, options.iterations);
        else if (mode == "histogram")
            plamatch::benchmark_detail::runHistogram(device, options.iterations);
        else if (mode == "gaussian-large")
            plamatch::benchmark_detail::runLargeGaussian(device, options.iterations);
        else
            throw std::invalid_argument("Unknown mode: " + mode);
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
