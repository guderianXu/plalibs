#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#include <plamatch/hct.h>
#include <plamatch/sift.h>

#include "synthetic_image.h"
#if defined(PLAMATCH_BENCHMARK_TENSOR)
#include "../src/compute/tensor_transfer.h"
#endif

namespace
{
    using namespace plamatch;
    using Clock = std::chrono::steady_clock;

    template<class F>
    void measure(const std::string& name, const auto& a, const auto& b, int dx, int dy,
                 int repeat, std::ostream& rows, F match)
    {
        for (int run = 0; run <= repeat; ++run)
        {
            std::size_t uploaded = 0;
#if defined(PLAMATCH_BENCHMARK_TENSOR)
            tensor_detail::TransferMetrics metrics;
            struct Observe
            {
                ~Observe() { tensor_detail::transferMetrics = nullptr; }
            } observer;
            tensor_detail::transferMetrics = &metrics;
#endif
            const auto start = Clock::now();
            const auto result = match();
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
#if defined(PLAMATCH_BENCHMARK_TENSOR)
            uploaded = metrics.uploadBytes;
#endif
            std::size_t correct = 0;
            for (const auto& m : result.matches)
            {
                const auto& p = a.keypoints[m.first];
                const auto& q = b.keypoints[m.second];
                correct += std::hypot(q.x - p.x - dx, q.y - p.y - dy) < 0.75;
                if (run == repeat)
                    rows << name << ',' << m.first << ',' << m.second << ',' << m.firstDescriptor << ','
                         << m.secondDescriptor << ',' << m.distance << ',' << m.ratio << '\n';
            }
            std::cout << name << ',' << run << ',' << a.keypoints.size() << ',' << b.keypoints.size()
                      << ',' << ms << ',' << result.matches.size() << ',' << correct << ',' << uploaded << std::endl;
        }
    }
}

int main(int argc, char** argv)
{
    try
    {
        if (argc != 4)
            throw std::invalid_argument("usage: plamatch_matching_benchmark sift|sift-gpu|hct-gpu REPEAT ROWS.csv");
        const std::string mode = argv[1];
        const int repeat = std::stoi(argv[2]);
        if ((mode != "sift" && mode != "sift-gpu" && mode != "hct-gpu") || repeat < 1)
            throw std::invalid_argument("invalid benchmark mode or repeat count");
        std::ofstream rows(argv[3]);
        rows.exceptions(std::ios::badbit | std::ios::failbit);
        rows << std::setprecision(17) << "case,first,second,descriptor1,descriptor2,distance,ratio\n";
        std::cout << "case,run,rows_a,rows_b,ms,matches,correct,input_bytes\n" << std::fixed << std::setprecision(3);
        const auto image = benchmark_detail::scene(mode == "sift" ? 1024 : 512);
        const auto shifted = benchmark_detail::translated(image);
        auto noisy = shifted;
        std::mt19937 rng(917);
        for (auto& value : noisy.gray)
            value = std::clamp(value + (int(rng() % 101) - 50) * 0.001F, 0.0F, 1.0F);
        MatchOptions options;
        if (mode == "sift-gpu")
        {
            options.execution.execution = Execution::PlaMatrixGpu;
            const auto a = extractSift(image), b = extractSift(shifted), c = extractSift(noisy);
            measure("AB", a, b, 3, 2, repeat, rows, [&] { return matchSift(a, b, options); });
            measure("AC", a, c, 3, 2, repeat, rows, [&] { return matchSift(a, c, options); });
            measure("BC", b, c, 0, 0, repeat, rows, [&] { return matchSift(b, c, options); });
        }
        else if (mode == "sift")
        {
            const auto a = extractSift(image), b = extractSift(shifted), c = extractSift(noisy);
            for (auto checks : {0, 256, 512})
            {
                options.siftChecks = checks;
                const auto suffix = std::to_string(checks);
                measure("clean" + suffix, a, b, 3, 2, repeat, rows, [&] { return matchSift(a, b, options); });
                measure("noisy" + suffix, a, c, 3, 2, repeat, rows, [&] { return matchSift(a, c, options); });
            }
        }
        else
        {
            options.execution.execution = Execution::PlaMatrixGpu;
            HctOptions h;
            h.maxKeypoints = 2000;
            HctIndex a(extractHct(image, h)), b(extractHct(shifted, h)), c(extractHct(noisy, h));
            const auto pair = [&](const char* name, const HctIndex& x, const HctIndex& y, int dx, int dy)
            {
                measure(name, x.features(), y.features(), dx, dy, repeat, rows,
                        [&] { return matchHct(x, y, options); });
            };
            pair("AB", a, b, 3, 2);
            pair("AC", a, c, 3, 2);
            pair("BC", b, c, 0, 0);
            std::cerr << "index uploads: " << a.deviceUploadCount() << ',' << b.deviceUploadCount()
                      << ',' << c.deviceUploadCount() << '\n';
        }
        rows.close();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
