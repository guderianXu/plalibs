#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <sys/resource.h>
#endif

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <plamatch/sift.h>
#include "../src/compute/tensor_timing.h"
#include "scale_fixture.h"
#include "synthetic_image.h"

namespace
{
    using namespace plamatch;
    using Clock = std::chrono::steady_clock;

    struct ObserveStages
    {
        tensor_detail::StageTimes* previous = tensor_detail::stageTimes;
        explicit ObserveStages(tensor_detail::StageTimes* times) { tensor_detail::stageTimes = times; }
        ~ObserveStages() { tensor_detail::stageTimes = previous; }
    };

    std::filesystem::path utf8Path(const std::string& name)
    {
        return std::filesystem::path(std::u8string(name.begin(), name.end()));
    }

    double peakMiB()
    {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS counters{};
        if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
            return counters.PeakWorkingSetSize / 1048576.;
#elif defined(__linux__)
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0) return usage.ru_maxrss / 1024.;
#endif
        return -1;
    }

    double elapsed(Clock::time_point start)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    // One detector may contribute several orientation rows. The first
    // retained row is the canonical source even when the quota cuts a group.
    std::size_t detectorCount(const SiftFeatures& features)
    {
        std::size_t count = 0;
        for (std::size_t i = 0; i < features.keypoints.size(); ++i)
            count += features.keypoints[i].sourceId == i;
        return count;
    }

    void benchmark(int argc, char** argv)
    {
        SiftOptions extraction;
        MatchOptions matching;
        bool stages = false, stepped = false;
        int size = 1024, workers = 1, count = 2, repeat = 3, matchRuns = 1;
        std::vector<std::string> paths;
        std::string correspondences;
        for (int i = 1; i < argc; ++i)
        {
            const std::string key = argv[i];
            if (key == "--root") extraction.rootSift = true;
            else if (key == "--stages") stages = true;
            else if (key == "--step") stepped = true;
            else if (key == "--correspondences" && i + 1 < argc) correspondences = argv[++i];
            else if (key == "--input" && i + 1 < argc) paths.emplace_back(argv[++i]);
            else if (key == "--workers" && i + 1 < argc) workers = std::stoi(argv[++i]);
            else if (key == "--images" && i + 1 < argc) count = std::stoi(argv[++i]);
            else if (key == "--size" && i + 1 < argc) size = std::stoi(argv[++i]);
            else if (key == "--repeat" && i + 1 < argc) repeat = std::stoi(argv[++i]);
            else if (key == "--matches" && i + 1 < argc) matchRuns = std::stoi(argv[++i]);
            else if (key == "--limit" && i + 1 < argc) extraction.maxKeypoints = std::stoull(argv[++i]);
            else if (key == "--checks" && i + 1 < argc) matching.siftChecks = std::stoull(argv[++i]);
            else throw std::invalid_argument("unknown or incomplete option " + key);
        }
        if (!paths.empty()) count = static_cast<int>(paths.size());
        if (size < 64 || size > 8192 || workers < 1 || workers > count || count < 2 || count > 64 || count % 2 ||
            repeat < 0 || repeat > 100 || matchRuns < 1 || matchRuns > 100)
            throw std::invalid_argument("size 64..8192, workers 1..images, even images 2..64, repeat 0..100, matches 1..100");
        if (!correspondences.empty() && count != 2)
            throw std::invalid_argument("--correspondences requires exactly one pair");
        std::vector<GrayImage> inputs;
        inputs.reserve(count);
        if (paths.empty())
        {
            inputs.push_back(scale_fixture::scene(size));
            while (static_cast<int>(inputs.size()) < count)
                inputs.push_back(benchmark_detail::translated(inputs.back()));
        }
        else
            for (const auto& path : paths) inputs.push_back(loadGrayImage(utf8Path(path)));

        std::cout << std::fixed << std::setprecision(6)
                  << "algorithm,width,height,images,workers,limit,checks,run,batch_ms,images_s,ms_per_image,peak_mib,"
                     "features_a,features_b,rows,feature_hash,match_ms,matches,correct,match_hash,"
                     "detectors_a,detectors_b,detectors";
        if (stages) std::cout << ",scale_ms,select_ms,orient_ms,describe_ms";
        std::cout << std::endl;
        std::uint64_t previousFeatures = 0, previousMatches = 0;
        for (int run = 0; run <= repeat; ++run)
        {
            // compare_sift_cpu.py can interleave two warm processes on a
            // busy machine. Both processes load their inputs before timing.
            if (stepped && std::cin.get() != '\n')
                throw std::runtime_error("--step expects one newline per run");
            std::vector<SiftFeatures> results(count);
            std::vector<tensor_detail::StageTimes> timings(stages ? workers : 0);
            const auto extract = [&](int worker)
            {
                const ObserveStages observer(stages ? &timings[worker] : nullptr);
                for (int i = worker; i < count; i += workers) results[i] = extractSift(inputs[i], extraction);
            };
            std::vector<std::future<void>> jobs;
            const auto start = Clock::now();
            for (int w = 1; w < workers; ++w) jobs.emplace_back(std::async(std::launch::async, extract, w));
            extract(0);
            for (auto& job : jobs) job.get();
            const auto ms = elapsed(start);
            const auto peak = peakMiB();
            scale_fixture::Hash features;
            std::size_t rows = 0, detectors = 0;
            for (const auto& f : results)
            {
                features.features(f);
                rows += f.keypoints.size();
                detectors += detectorCount(f);
            }
            if (run && features.value != previousFeatures) throw std::runtime_error("non-repeatable features");
            previousFeatures = features.value;
            std::size_t matches = 0, correct = 0;
            double matchMs = 0;
            for (int trial = 0; trial < matchRuns; ++trial)
            {
                matches = correct = 0;
                scale_fixture::Hash hash;
                for (int i = 0; i < count; i += 2)
                {
                    const auto& a = results[i];
                    const auto& b = results[i + 1];
                    const auto begin = Clock::now();
                    const auto m = matchSift(a, b, matching);
                    matchMs += elapsed(begin);
                    hash.add(m.directionalCount);
                    hash.add(m.beforeLocalFilter);
                    hash.add(m.matches.size());
                    matches += m.matches.size();
                    std::ofstream dump;
                    const bool write = !correspondences.empty() && run == repeat && trial == matchRuns - 1;
                    if (write)
                    {
                        dump.exceptions(std::ios::badbit | std::ios::failbit);
                        dump.open(utf8Path(correspondences));
                        dump << "x1,y1,x2,y2,distance,ratio\n" << std::setprecision(17);
                    }
                    for (const auto& p : m.matches)
                    {
                        const auto& x = a.keypoints[p.first];
                        const auto& y = b.keypoints[p.second];
                        if (write) dump << x.x << ',' << x.y << ',' << y.x << ',' << y.y << ','
                                        << p.distance << ',' << p.ratio << '\n';
                        if (paths.empty()) correct += std::hypot(y.x - x.x - 3, y.y - x.y - 2) < 0.75;
                        hash.add(p.first); hash.add(p.second);
                        hash.add(p.firstDescriptor); hash.add(p.secondDescriptor);
                        hash.add(p.distance); hash.add(p.ratio);
                    }
                    if (write) dump.close();
                }
                if ((run || trial) && hash.value != previousMatches) throw std::runtime_error("non-repeatable matches");
                previousMatches = hash.value;
            }
            std::cout << (extraction.rootSift ? "rootsift" : "sift") << ',' << inputs[0].width << ',' << inputs[0].height
                      << ',' << count << ',' << workers << ',' << extraction.maxKeypoints << ',' << matching.siftChecks
                      << ',' << run << ',' << ms << ',' << 1000 * count / ms << ',' << ms / count << ',' << peak << ','
                      << results[0].keypoints.size() << ',' << results[1].keypoints.size() << ',' << rows << ','
                      << features.value << ',' << 2 * matchMs / (count * matchRuns) << ',' << matches << ','
                      << (paths.empty() ? std::to_string(correct) : "NA") << ',' << previousMatches << ','
                      << detectorCount(results[0]) << ',' << detectorCount(results[1]) << ',' << detectors;
            if (stages)
            {
                // Per-image stage latency. Concurrent callers overlap, so these
                // values cannot be added to obtain elapsed batch time.
                using tensor_detail::Stage;
                const auto mean = [&](Stage stage)
                {
                    double sum = 0;
                    for (const auto& times : timings) sum += times[static_cast<std::size_t>(stage)];
                    return sum / count;
                };
                // Fused tiles overlap convolution and detection within a worker.
                std::cout << ',' << mean(Stage::Pyramid) + mean(Stage::Seeds) << ',' << mean(Stage::Selection)
                          << ',' << mean(Stage::Orient) << ',' << mean(Stage::Describe);
            }
            std::cout << std::endl;
        }
    }
}

int main(int argc, char** argv)
{
    try { benchmark(argc, argv); }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
