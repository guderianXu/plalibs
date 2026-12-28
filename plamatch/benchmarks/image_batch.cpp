// One process per batch gives independent peak working sets. Timing starts
// before opening the first file and ends before hashing or exporting results.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <sys/resource.h>
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <plamatch/sift.h>
#include "scale_fixture.h"

namespace
{
    using namespace plamatch;
    using Clock = std::chrono::steady_clock;
    using Path = std::filesystem::path;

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

    double ms(Clock::time_point start, Clock::time_point end)
    {
        return std::chrono::duration<double, std::milli>(end - start).count();
    }

    template<class T>
    T number(const Path& arg)
    {
        const auto text = arg.string();
        T result{};
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, result);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(result))
            throw std::invalid_argument("invalid number " + text);
        return result;
    }

    struct Options
    {
        std::vector<Path> files;
        ImageBatchOptions batch;
        SiftOptions sift;
        std::size_t workers = 0;
        std::size_t matchRuns = 1;
        bool stream = false, shift = false;
        double dx = 0, dy = 0;
        Path dump;
    };

    Options parse(std::span<const Path> args)
    {
        Options o;
        for (std::size_t i = 1; i < args.size(); ++i)
        {
            const auto& key = args[i];
            const auto take = [&]() -> const Path&
            {
                if (++i == args.size()) throw std::invalid_argument("missing option value");
                return args[i];
            };
            if (key == "--input") o.files.push_back(take());
            else if (key == "--list")
            {
                const auto& path = take();
                std::ifstream list(path);
                if (!list) throw std::runtime_error("cannot open UTF-8 image list");
                std::string line;
                while (std::getline(list, line))
                {
                    if (line.starts_with("\xef\xbb\xbf")) line.erase(0, 3);
                    if (line.ends_with('\r')) line.pop_back();
                    if (line.empty()) continue;
                    o.files.push_back(path.parent_path() / Path(std::u8string(line.begin(), line.end())));
                }
                if (list.bad()) throw std::runtime_error("cannot read image list");
            }
            else if (key == "--readers") o.batch.workers = number<std::size_t>(take());
            else if (key == "--workers") o.workers = number<std::size_t>(take());
            else if (key == "--matches") o.matchRuns = number<std::size_t>(take());
            else if (key == "--stream") o.stream = true;
            else if (key == "--root") o.sift.rootSift = true;
            else if (key == "--correspondences") o.dump = take();
            else if (key == "--shift")
            {
                o.shift = true;
                o.dx = number<double>(take());
                o.dy = number<double>(take());
            }
            else throw std::invalid_argument("unknown option " + key.string());
        }
        if (o.files.empty() || o.files.size() % 2 || o.matchRuns < 1 || o.matchRuns > 100)
            throw std::invalid_argument("provide pairs of paths via --input or --list and 1..100 match runs");
        if (o.workers > o.files.size() || (o.stream && o.workers))
            throw std::invalid_argument("--workers applies to staged extraction only and cannot exceed image count");
        if (!o.stream && !o.workers) o.workers = 2;
        return o;
    }

    void run(const Options& o)
    {
        const auto n = o.files.size();
        std::vector<SiftFeatures> features(n);
        std::vector<MatchResult> pairs(n / 2);
        std::vector<GrayImage> images;
        double readPeak = -1;
        const auto start = Clock::now();
        auto loaded = start;
        if (o.stream)
        {
            forEachGrayImage(o.files, [&](std::size_t i, const GrayImage& gray)
            {
                features[i] = extractSift(gray, o.sift);
            }, o.batch);
        }
        else
        {
            images = loadGrayImages(o.files, o.batch);
            loaded = Clock::now();
            readPeak = peakMiB();
            const auto extract = [&](std::size_t w)
            {
                for (auto i = w; i < n; i += o.workers) features[i] = extractSift(images[i], o.sift);
            };
            std::vector<std::future<void>> tasks;
            for (std::size_t w = 1; w < o.workers; ++w) tasks.emplace_back(std::async(std::launch::async, extract, w));
            extract(0);
            for (auto& task : tasks) task.get();
        }
        const auto ready = Clock::now();
        const auto match = [&]
        {
            for (std::size_t i = 0; i < pairs.size(); ++i)
                pairs[i] = matchSift(features[2 * i], features[2 * i + 1]);
        };
        match();
        const auto done = Clock::now();
        const auto peak = peakMiB();

        // Further trials use the same descriptors and are excluded from end-to-end time.
        const auto repeated = Clock::now();
        for (std::size_t r = 1; r < o.matchRuns; ++r) match();
        const auto average = (ms(ready, done) + ms(repeated, Clock::now())) / (o.matchRuns * pairs.size());
        scale_fixture::Hash featureHash, matchHash;
        std::vector<std::size_t> counts(n);
        std::size_t rows = 0, detectors = 0, matches = 0, strict = 0, inliers = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto& f = features[i];
            featureHash.features(f);
            rows += f.keypoints.size();
            for (std::size_t j = 0; j < f.keypoints.size(); ++j) counts[i] += f.keypoints[j].sourceId == j;
            detectors += counts[i];
        }
        std::ofstream dump;
        if (!o.dump.empty())
        {
            dump.exceptions(std::ios::badbit | std::ios::failbit);
            dump.open(o.dump);
            dump << "pair,x1,y1,x2,y2,distance,ratio\n" << std::setprecision(17);
        }
        for (std::size_t i = 0; i < pairs.size(); ++i)
        {
            const auto& m = pairs[i];
            matchHash.add(m.directionalCount);
            matchHash.add(m.beforeLocalFilter);
            matchHash.add(m.matches.size());
            matches += m.matches.size();
            for (const auto& p : m.matches)
            {
                const auto& a = features[2 * i].keypoints[p.first];
                const auto& b = features[2 * i + 1].keypoints[p.second];
                if (o.shift)
                {
                    const auto error = std::hypot(b.x - a.x - o.dx, b.y - a.y - o.dy);
                    strict += error < 0.75;
                    inliers += error <= 2;
                }
                if (dump.is_open())
                    dump << i << ',' << a.x << ',' << a.y << ',' << b.x << ',' << b.y << ',' << p.distance << ','
                         << p.ratio << '\n';
                matchHash.add(p.first);
                matchHash.add(p.second);
                matchHash.add(p.firstDescriptor);
                matchHash.add(p.secondDescriptor);
                matchHash.add(p.distance);
                matchHash.add(p.ratio);
            }
        }
        if (dump.is_open()) dump.close();
        std::cout << "algorithm,mode,width,height,images,readers,workers,read_ms,extract_ms,read_peak_mib,"
                     "ready_ms,match_ms,total_ms,peak_mib,match_runs,mean_match_ms,detectors_a,detectors_b,"
                     "detectors,rows_a,rows_b,rows,matches,correct075,correct2,feature_hash,match_hash\n"
                  << std::fixed << std::setprecision(6) << (o.sift.rootSift ? "rootsift" : "sift") << ','
                  << (o.stream ? "stream" : "staged") << ',' << features[0].width << ',' << features[0].height << ','
                  << n << ',' << o.batch.workers << ',' << o.workers << ',';
        if (o.stream) std::cout << "NA,NA,NA,";
        else std::cout << ms(start, loaded) << ',' << ms(loaded, ready) << ',' << readPeak << ',';
        std::cout << ms(start, ready) << ',' << ms(ready, done) / pairs.size() << ',' << ms(start, done) << ','
                  << peak << ',' << o.matchRuns << ',' << average << ',' << counts[0] << ',' << counts[1] << ','
                  << detectors << ',' << features[0].keypoints.size() << ',' << features[1].keypoints.size() << ','
                  << rows << ',' << matches << ',';
        if (o.shift) std::cout << strict << ',' << inliers << ',';
        else std::cout << "NA,NA,";
        std::cout << featureHash.value << ',' << matchHash.value << '\n';
    }
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv)
#else
int main(int argc, char** argv)
#endif
{
    try
    {
        run(parse(std::vector<Path>(argv, argv + argc)));
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "PlaMatch: " << e.what() << '\n';
        return 1;
    }
}
