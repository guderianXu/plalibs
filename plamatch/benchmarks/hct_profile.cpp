#include <chrono>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

#include <plamatch/hct.h>
#if defined(PLAMATCH_BENCHMARK_TENSOR) && __has_include(<plamatrix/tensor/cuda_memory.h>)
#include <plamatrix/tensor/cuda_memory.h>
#define PLAMATCH_PROFILE_CUDA_MEMORY
#endif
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
            throw std::invalid_argument("usage: plamatch_hct_profile cpu|gpu|gpu-match REPEATS [SIZE]");
        const std::string mode = argv[1];
        const int repeat = std::stoi(argv[2]);
        const int size = argc == 4 ? std::stoi(argv[3]) : 0;
        const int maxSize = mode == "cpu" ? 8192 : 4096;
        if ((mode != "cpu" && mode != "gpu" && mode != "gpu-match") || repeat < 1 || repeat > 100 ||
            (argc == 4 && (size < 64 || size > maxSize)))
            throw std::invalid_argument("invalid mode, repeat count or size");
        HctOptions opts;
        opts.execution.execution = mode == "cpu" ? Execution::Cpu : Execution::PlaMatrixGpu;
        MatchOptions matching;
        if (mode == "gpu-match")
            matching.execution = opts.execution;
#ifdef PLAMATCH_PROFILE_CUDA_MEMORY
        const auto device = mode == "cpu" ? plamatrix::Device(plamatrix::kCPU)
                                          : plamatrix::defaultDevice(plamatrix::kFloat32);
#endif
        std::cout << "mode,size,run,total_ms,gaussian_ms,log_ms,detect_ms,orient_ms,mldb_ms,selection_ms,"
                     "points,rows,hash,shift_points,shift_rows,shift_hash,correct,matches,match_hash,"
                     "export_ms,cuda_peak_active_bytes,cuda_allocations,cuda_end_active_bytes,input_check_ms,upload_ms,"
                     "match_ms,search_ms,local_ms,before_local,laplacian_detect_ms\n";
        for (int n : {512, 1024, 2048, 4096})
        {
            if (size) n = size;
            const auto image = scale_fixture::scene(n);
            std::uint64_t reference = 0;
            for (int run = 0; run <= repeat; ++run)
            {
                td::StageTimes times{};
                td::synchronizeStages = mode != "cpu";
                td::stageTimes = &times;
                const auto f = extractHct(image, opts);
                td::stageTimes = nullptr;
                td::synchronizeStages = false;
#ifdef PLAMATCH_PROFILE_CUDA_MEMORY
                const auto before = device.is_cuda() ? plamatrix::cudaMemoryStats(device) : plamatrix::CudaMemoryStats{};
#endif
                const auto start = Clock::now();
                const auto plain = extractHct(image, opts);
                const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
#ifdef PLAMATCH_PROFILE_CUDA_MEMORY
                // Snapshot before extracting the second image or running either matcher.
                const auto after = device.is_cuda() ? plamatrix::cudaMemoryStats(device) : plamatrix::CudaMemoryStats{};
#endif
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
                double match_ms = 0;
                std::size_t before_local = 0;
                if (run == repeat)
                {
                    const auto shifted = extractHct(benchmark_detail::translated(image), opts);
                    scale_fixture::Hash second, pairs;
                    second.features(shifted);
                    ids.clear();
                    for (const auto& p : shifted.keypoints) ids.insert(p.detectorId);
                    td::stageTimes = &times;
                    const auto match_start = Clock::now();
                    const auto result = matchHct(HctIndex(f), HctIndex(shifted), matching);
                    match_ms = std::chrono::duration<double, std::milli>(Clock::now() - match_start).count();
                    td::stageTimes = nullptr;
                    before_local = result.beforeLocalFilter;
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
                std::cout << ',' << t(Stage::Export);
#ifdef PLAMATCH_PROFILE_CUDA_MEMORY
                if (device.is_cuda())
                {
                    // A process-wide peak is attributable to one size only in single-size mode.
                    std::cout << ',';
                    if (size) std::cout << after.peakActiveBytes;
                    std::cout << ',' << after.allocations - before.allocations << ',' << after.activeBytes;
                }
                else
#endif
                    std::cout << ",,,";
                std::cout << ',' << t(Stage::InputCheck) << ',' << t(Stage::Upload);
                if (run == repeat)
                    std::cout << ',' << match_ms << ',' << t(Stage::Search) << ',' << t(Stage::Local)
                              << ',' << before_local;
                else std::cout << ",,,,";
                std::cout << ',' << t(Stage::Laplacian) + t(Stage::Seeds) + t(Stage::Refine) +
                                         t(Stage::LaplacianDetect) << std::endl;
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
