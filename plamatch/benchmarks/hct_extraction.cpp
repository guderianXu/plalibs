#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>

#include <plamatch/hct.h>
#include "synthetic_image.h"

using namespace plamatch;

namespace
{
    std::size_t dump(std::ostream& out, const HctFeatures& f)
    {
        std::set<std::size_t> ids;
        for (std::size_t i = 0; i < f.keypoints.size(); ++i)
        {
            const auto& p = f.keypoints[i];
            ids.insert(p.detectorId);
            out << p.x << ',' << p.y << ',' << p.scale << ',' << p.orientation << ',' << p.response
                << ',' << p.polarity << ',' << p.detectorId << ',' << p.sourceId << ',';
            for (auto byte : f.descriptors[i])
                out << std::hex << std::setw(2) << std::setfill('0') << int(byte);
            out << std::dec << '\n';
        }
        return ids.size();
    }
}

int main(int argc, char** argv)
{
    try
    {
        if (argc != 5)
            throw std::invalid_argument("usage: plamatch_hct_extraction cpu|gpu REPEATS THRESHOLD OUTPUT");
        const std::string mode = argv[1];
        const int repeats = std::stoi(argv[2]);
        if ((mode != "gpu" && mode != "cpu") || repeats < 1)
            throw std::invalid_argument("invalid mode or repeat count");
        HctOptions options;
        options.execution.execution = mode == "gpu" ? Execution::PlaMatrixGpu : Execution::Cpu;
        options.contrastThreshold = std::stof(argv[3]);
        std::ofstream out(argv[4]);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << std::setprecision(17);
        const auto a = benchmark_detail::scene(512);
        const auto b = benchmark_detail::translated(a);
        auto noisy = b;
        std::mt19937 rng(917);
        for (auto& x : noisy.gray)
            x = std::clamp(x + (int(rng() % 101) - 50) * 0.001F, 0.0F, 1.0F);
        std::cout << "case,run,a_ms,b_ms,a_rows,b_rows,a_points,b_points,correct,matches\n";
        for (const std::string scene : {"default", "quota", "noise"})
        {
            options.maxKeypoints = scene == "quota" ? 500 : 40000;
            const auto& target = scene == "noise" ? noisy : b;
            for (int run = 0; run <= repeats; ++run)
            {
                using Clock = std::chrono::steady_clock;
                const auto t0 = Clock::now();
                auto x = extractHct(a, options);
                const auto t1 = Clock::now();
                auto y = extractHct(target, options);
                const auto t2 = Clock::now();
                const auto ms = [](auto dt) { return std::chrono::duration<double, std::milli>(dt).count(); };
                std::cout << scene << ',' << run << ',' << ms(t1-t0) << ',' << ms(t2-t1) << ','
                          << x.keypoints.size() << ',' << y.keypoints.size();
                if (run == repeats)
                {
                    out << scene << "\nA\n";
                    const auto nx = dump(out, x);
                    out << "B\n";
                    const auto ny = dump(out, y);
                    HctIndex first(std::move(x)), second(std::move(y));
                    const auto matches = matchHct(first, second);
                    std::size_t correct = 0;
                    for (const auto& m : matches.matches)
                    {
                        const auto& p = first.features().keypoints[m.first];
                        const auto& q = second.features().keypoints[m.second];
                        correct += std::hypot(q.x - p.x - 3, q.y - p.y - 2) < 0.75;
                        out << m.first << ',' << m.second << ',' << m.firstDescriptor << ',' << m.secondDescriptor
                            << ',' << m.distance << ',' << m.ratio << '\n';
                    }
                    std::cout << ',' << nx << ',' << ny << ',' << correct << ',' << matches.matches.size();
                }
                else
                    std::cout << ",,,,";
                std::cout << std::endl;
            }
        }
        out.close();
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
