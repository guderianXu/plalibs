#include <chrono>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

#include <plamatch/hct.h>
#include "../src/compute/tensor_timing.h"
#include "scale_fixture.h"
#include "synthetic_image.h"

int main(int argc, char** argv)
{
    using namespace plamatch;
    namespace td = tensor_detail;
    using td::Stage;
    using Clock = std::chrono::steady_clock;
    try
    {
        if (argc < 3 || argc > 4)
            throw std::invalid_argument("usage: plamatch_hct_profile cpu|gpu REPEATS [SIZE]");
        const std::string mode = argv[1];
        const int repeat = std::stoi(argv[2]);
        const int size = argc == 4 ? std::stoi(argv[3]) : 0;
        if ((mode != "cpu" && mode != "gpu") || repeat < 1 || repeat > 100 ||
            (argc == 4 && (size < 64 || size > 4096)))
            throw std::invalid_argument("invalid mode, repeat count or size");
        HctOptions opts;
        opts.execution.execution = mode == "cpu" ? Execution::Cpu : Execution::PlaMatrixGpu;
        std::cout << "mode,size,run,total_ms,gaussian_ms,log_ms,detect_ms,orient_ms,mldb_ms,selection_ms,"
                     "points,rows,hash,shift_points,shift_rows,shift_hash,correct,matches,match_hash\n";
        for (int n : {512, 1024, 2048, 4096})
        {
            if (size) n = size;
            const auto image = scale_fixture::scene(n);
            std::uint64_t reference = 0;
            for (int run = 0; run <= repeat; ++run)
            {
                td::StageTimes times{};
                td::synchronizeStages = mode == "gpu";
                td::stageTimes = &times;
                const auto f = extractHct(image, opts);
                td::stageTimes = nullptr;
                td::synchronizeStages = false;
                const auto start = Clock::now();
                const auto plain = extractHct(image, opts);
                const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                scale_fixture::Hash hash, check;
                hash.features(f);
                check.features(plain);
                if (run == 0) reference = hash.value;
                if (reference != hash.value || reference != check.value || times.front() <= 0)
                    throw std::runtime_error("inconsistent extraction or missing timing observer");
                std::set<std::size_t> ids;
                for (const auto& p : f.keypoints) ids.insert(p.detectorId);
                const auto t = [&](Stage s) { return times[static_cast<std::size_t>(s)]; };
                std::cout << mode << ',' << n << ',' << run << ',' << ms << ',' << t(Stage::Pyramid) << ','
                          << t(Stage::Laplacian) << ',' << t(Stage::Seeds) + t(Stage::Refine) << ','
                          << t(Stage::Orient) << ',' << t(Stage::Describe) << ',' << t(Stage::Selection)
                          << ',' << ids.size() << ',' << f.keypoints.size() << ',' << hash.value;
                if (run == repeat)
                {
                    const auto shifted = extractHct(benchmark_detail::translated(image), opts);
                    scale_fixture::Hash second, pairs;
                    second.features(shifted);
                    ids.clear();
                    for (const auto& p : shifted.keypoints) ids.insert(p.detectorId);
                    const auto result = matchHct(HctIndex(f), HctIndex(shifted));
                    std::size_t correct = 0;
                    for (const auto& m : result.matches)
                    {
                        const auto& a = f.keypoints[m.first];
                        const auto& b = shifted.keypoints[m.second];
                        correct += std::hypot(b.x - a.x - 3, b.y - a.y - 2) < 0.75;
                        pairs.add(m.first);
                        pairs.add(m.second);
                        pairs.add(m.firstDescriptor);
                        pairs.add(m.secondDescriptor);
                        pairs.add(m.distance);
                        pairs.add(m.ratio);
                    }
                    std::cout << ',' << ids.size() << ',' << shifted.keypoints.size() << ',' << second.value
                              << ',' << correct << ',' << result.matches.size() << ',' << pairs.value;
                }
                else std::cout << ",,,,,,";
                std::cout << std::endl;
            }
            if (size) break;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
