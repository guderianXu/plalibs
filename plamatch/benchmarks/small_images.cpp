#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

#include <plamatch/hct.h>
#include <plamatch/sift.h>

#include "synthetic_image.h"

namespace
{
    using plamatch::benchmark_detail::scene;
    using plamatch::benchmark_detail::translated;
    using Clock = std::chrono::steady_clock;

    double milliseconds(Clock::time_point begin)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    }

    template <class Features>
    void report(const char* algorithm,
                int size,
                int run,
                const Features& a,
                const Features& b,
                const plamatch::MatchResult& result,
                double extract_a,
                double extract_b,
                double match)
    {
        std::size_t correct = 0;
        for (const auto& pair : result.matches)
        {
            const auto& p = a.keypoints[pair.first];
            const auto& q = b.keypoints[pair.second];
            correct += std::hypot(q.x - p.x - 3, q.y - p.y - 2) < 0.75;
        }
        std::cout << algorithm << ',' << size << ',' << run << ',' << a.execution.substr(0, a.execution.find(' '))
                  << ',' << extract_a << ',' << extract_b << ',' << match << ',' << a.keypoints.size() << ','
                  << b.keypoints.size() << ',' << result.matches.size() << ',' << correct << ','
                  << result.directionalCount << ',' << result.beforeLocalFilter << std::endl;
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        int size = 160, repeat = 3;
        plamatch::ExecutionOptions execution;
        for (int i = 1; i < argc; ++i)
        {
            const std::string flag = argv[i];
            if (flag == "--help")
            {
                std::cout << "plamatch_benchmark [--size 32..1024] [--repeat 1..100] "
                             "[--execution cpu|auto|gpu]\n"
                             "CSV: run 0 is cold; runs 1..repeat are warm. Fixed seed, +3/+2 pixel translation.\n";
                return 0;
            }
            if (++i == argc)
                throw std::invalid_argument("Missing value for " + flag);
            const std::string value = argv[i];
            if (flag == "--size" || flag == "--repeat")
            {
                std::size_t used = 0;
                const int number = std::stoi(value, &used);
                if (used != value.size())
                    throw std::invalid_argument("Invalid integer: " + value);
                (flag == "--size" ? size : repeat) = number;
            }
            else if (flag == "--execution")
            {
                if (value == "cpu")
                    execution.execution = plamatch::Execution::Cpu;
                else if (value == "auto")
                    execution.execution = plamatch::Execution::PlaMatrixAuto;
                else if (value == "gpu")
                    execution.execution = plamatch::Execution::PlaMatrixGpu;
                else
                    throw std::invalid_argument("Unknown execution: " + value);
            }
            else
                throw std::invalid_argument("Unknown argument: " + flag);
        }
        if (size < 32 || size > 1024 || repeat < 1 || repeat > 100)
            throw std::invalid_argument("Require size in 32..1024 and repeat in 1..100");
        const auto image = scene(size), shifted = translated(image);
        plamatch::HctOptions hct;
        plamatch::SiftOptions sift;
        plamatch::MatchOptions match;
        hct.execution = sift.execution = match.execution = execution;
        std::cout << std::fixed << std::setprecision(3)
                  << "algorithm,size,run,device,extract_a_ms,extract_b_ms,match_ms,features_a,features_b,matches,"
                     "correct,directional,before_local\n";
        for (int run = 0; run <= repeat; ++run)
        {
            auto begin = Clock::now();
            const auto a = plamatch::extractHct(image, hct);
            const auto extract_a = milliseconds(begin);
            begin = Clock::now();
            const auto b = plamatch::extractHct(shifted, hct);
            const auto extract_b = milliseconds(begin);
            begin = Clock::now();
            const plamatch::HctIndex first(a), second(b);
            const auto result = plamatch::matchHct(first, second, match);
            const auto matching = milliseconds(begin);
            report("hct", size, run, a, b, result, extract_a, extract_b, matching);

            begin = Clock::now();
            const auto c = plamatch::extractSift(image, sift);
            const auto sift_a = milliseconds(begin);
            begin = Clock::now();
            const auto d = plamatch::extractSift(shifted, sift);
            const auto sift_b = milliseconds(begin);
            begin = Clock::now();
            const auto sift_result = plamatch::matchSift(c, d, match);
            report("sift", size, run, c, d, sift_result, sift_a, sift_b, milliseconds(begin));
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
