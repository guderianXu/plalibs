#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <latch>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <plamatch/hct.h>
#include "scale_fixture.h"
#include "synthetic_image.h"

using namespace plamatch;
using Clock = std::chrono::steady_clock;

namespace
{
    struct Memory
    {
        double resident = 0, peak = 0, privateMiB = 0;
        std::uint64_t faults = 0;
    };

    Memory memory()
    {
        constexpr double MiB = 1048576.;
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS_EX m{};
        m.cb = sizeof(m);
        if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&m), sizeof(m)))
            return {m.WorkingSetSize / MiB, m.PeakWorkingSetSize / MiB, m.PrivateUsage / MiB, m.PageFaultCount};
#elif defined(__linux__)
        struct rusage stats{};
        std::uint64_t virt = 0, resident = 0;
        if (getrusage(RUSAGE_SELF, &stats) == 0 && (std::ifstream("/proc/self/statm") >> virt >> resident))
            return {resident * sysconf(_SC_PAGESIZE) / MiB, stats.ru_maxrss / 1024., 0,
                    std::uint64_t(stats.ru_minflt + stats.ru_majflt)};
#endif
        return {};
    }

    // Estimate concurrent load over a batch using OS process and host CPU times.
    // A value below zero marks an unavailable counter.
    struct CpuTime
    {
        std::uint64_t process = 0, busy = 0, total = 0;
    };

    CpuTime cpuTime()
    {
#ifdef _WIN32
        FILETIME created, exited, kernel, user, idle, sysKernel, sysUser;
        if (GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user) &&
            GetSystemTimes(&idle, &sysKernel, &sysUser))
        {
            const auto ticks = [](FILETIME t)
            {
                return (std::uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime;
            };
            const auto total = ticks(sysKernel) + ticks(sysUser);
            return {ticks(kernel) + ticks(user), total - ticks(idle), total};
        }
#endif
        return {};
    }

    double backgroundLoad(CpuTime first, CpuTime last)
    {
        if (last.total <= first.total || last.busy < first.busy || last.process < first.process) return -1;
        const auto background = double(last.busy - first.busy) - double(last.process - first.process);
        return std::clamp(100 * background / double(last.total - first.total), 0., 100.);
    }

    struct Options
    {
        int size = 1024, workers = 2, count = 8, repeat = 2;
        bool pairs = false;
        std::vector<std::string> paths;
    };

    Options parse(int argc, char** argv)
    {
        Options o;
        for (int i = 1; i < argc; ++i)
        {
            const std::string key = argv[i];
            if (key == "--pairs") o.pairs = true;
            else if (key == "--size" && i + 1 < argc) o.size = std::stoi(argv[++i]);
            else if (key == "--workers" && i + 1 < argc) o.workers = std::stoi(argv[++i]);
            else if (key == "--images" && i + 1 < argc) o.count = std::stoi(argv[++i]);
            else if (key == "--repeat" && i + 1 < argc) o.repeat = std::stoi(argv[++i]);
            else if (key == "--input" && i + 1 < argc) o.paths.emplace_back(argv[++i]);
            else throw std::invalid_argument("unknown or incomplete option " + key);
        }
        if (!o.paths.empty()) o.count = static_cast<int>(o.paths.size());
        if (o.size < 64 || o.size > 8192 || o.workers < 1 || o.workers > o.count || o.count > 64 ||
            o.repeat < 1 || o.repeat > 100 || (o.pairs && o.count % 2))
            throw std::invalid_argument("use size 64..8192, workers 1..images, images 1..64 (even for pairs), repeat 1..100");
        return o;
    }

    std::vector<GrayImage> inputs(const Options& o)
    {
        std::vector<GrayImage> images;
        images.reserve(o.count);
        if (!o.paths.empty())
        {
            for (const auto& path : o.paths) images.push_back(loadGrayImage(path));
        }
        else
        {
            images.push_back(scale_fixture::scene(o.size));
            while (images.size() < std::size_t(o.count))
                images.push_back(benchmark_detail::translated(images.back()));
        }
        return images;
    }

    // One input and one output slot per image. Callers persist across cold and warm batches.
    struct Batch
    {
        std::vector<HctFeatures> results;
        std::vector<double> latency;
        const std::vector<GrayImage>& images;
        std::vector<std::exception_ptr> errors;
        std::barrier<> start, done;
        std::latch ready;
        std::vector<std::jthread> workers;
        bool finish = false;

        Batch(const std::vector<GrayImage>& frames, int n)
            : results(frames.size()), latency(frames.size()), images(frames), errors(n),
              start(n + 1), done(n + 1), ready(n)
        {
            workers.reserve(n);
            try
            {
                for (int w = 0; w < n; ++w)
                    workers.emplace_back([this, w, n]
                    {
                        ready.count_down();
                        for (;;)
                        {
                            start.arrive_and_wait();
                            if (finish) return;
                            try
                            {
                                for (std::size_t i = w; i < images.size(); i += n)
                                {
                                    const auto begin = Clock::now();
                                    results[i] = extractHct(images[i]);
                                    latency[i] = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
                                }
                            }
                            catch (...) { errors[w] = std::current_exception(); }
                            done.arrive_and_wait();
                        }
                    });
            }
            catch (...)
            {
                for (int missing = static_cast<int>(workers.size()); missing < n; ++missing)
                    start.arrive_and_drop();
                stop();
                throw;
            }
            ready.wait();
        }

        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

        void stop()
        {
            finish = true;
            start.arrive_and_wait();
            workers.clear();
        }

        ~Batch() { stop(); }

        double run()
        {
            for (auto& r : results) r = {};
            std::fill(errors.begin(), errors.end(), nullptr);
            const auto begin = Clock::now();
            start.arrive_and_wait();
            done.arrive_and_wait();
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            for (const auto& e : errors) if (e) std::rethrow_exception(e);
            return ms;
        }
    };

    void benchmark(const Options& o)
    {
        const auto frames = inputs(o);
        Batch batch(frames, o.workers);
        const auto base = memory();
        std::vector<std::uint64_t> reference;
        std::cout << std::fixed << std::setprecision(6)
                  << "size,workers,images,run,batch_ms,images_s,mean_call_ms,max_call_ms,base_mib,peak_mib,"
                     "resident_mib,base_private_mib,private_mib,faults,background_pct,rows,feature_hash,first_hash,last_hash,"
                     "matches,correct,match_hash,match_ms\n";
        for (int run = 0; run <= o.repeat; ++run)
        {
            const auto before = memory();
            const auto t0 = cpuTime();
            const auto ms = batch.run();
            const auto background = backgroundLoad(t0, cpuTime());
            const auto after = memory();
            std::vector<std::uint64_t> signatures;
            scale_fixture::Hash all;
            std::size_t rows = 0;
            for (const auto& f : batch.results)
            {
                scale_fixture::Hash h;
                h.features(f);
                signatures.push_back(h.value);
                all.add(h.value);
                rows += f.keypoints.size();
            }
            if (run == 0) reference = signatures;
            if (signatures != reference) throw std::runtime_error("non-repeatable features");
            const auto& elapsed = batch.latency;
            std::cout << (o.paths.empty() ? o.size : 0) << ',' << o.workers << ',' << frames.size() << ',' << run
                      << ',' << ms << ',' << 1000 * frames.size() / ms
                      << ',' << std::accumulate(elapsed.begin(), elapsed.end(), 0.) / frames.size()
                      << ',' << *std::max_element(elapsed.begin(), elapsed.end()) << ',' << base.resident
                      << ',' << after.peak << ',' << after.resident << ',' << base.privateMiB << ',' << after.privateMiB
                      << ',' << after.faults - before.faults << ',' << background << ',' << rows << ',' << all.value << ','
                      << signatures.front() << ',' << signatures.back();
            if (o.pairs && run == o.repeat)
            {
                scale_fixture::Hash matchHash;
                std::size_t matches = 0, correct = 0;
                double matchMs = 0;
                for (std::size_t i = 0; i < frames.size(); i += 2)
                {
                    const auto& a = batch.results[i];
                    const auto& b = batch.results[i + 1];
                    auto begin = Clock::now();
                    const auto m = matchHct(HctIndex(a), HctIndex(b));
                    matchMs += std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
                    matches += m.matches.size();
                    matchHash.add(m.matches.size());
                    for (const auto& p : m.matches)
                    {
                        const auto& x = a.keypoints[p.first];
                        const auto& y = b.keypoints[p.second];
                        if (o.paths.empty()) correct += std::hypot(y.x - x.x - 3, y.y - x.y - 2) < 0.75;
                        matchHash.add(p.first); matchHash.add(p.second);
                        matchHash.add(p.firstDescriptor); matchHash.add(p.secondDescriptor);
                        matchHash.add(p.distance); matchHash.add(p.ratio);
                    }
                }
                std::cout << ',' << matches << ',' << (o.paths.empty() ? std::to_string(correct) : "NA")
                          << ',' << matchHash.value << ',' << matchMs;
            }
            else std::cout << ",,,,";
            std::cout << '\n';
        }
    }
}

int main(int argc, char** argv)
{
    try
    {
        benchmark(parse(argc, argv));
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
