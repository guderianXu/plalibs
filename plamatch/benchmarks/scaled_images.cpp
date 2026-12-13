#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <plamatch/hct.h>
#include <plamatch/sift.h>

#include "../src/compute/tensor_transfer.h"
#include "synthetic_image.h"

namespace
{
    namespace td = plamatch::tensor_detail;
    using Clock = std::chrono::steady_clock;
    double elapsed(Clock::time_point begin)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    }

    // A separate scalable fixture: bounded Gaussian support, O(pixel count).
    // It deliberately does not change the existing small-image golden fixture.
    plamatch::GrayImage scene(int size)
    {
        plamatch::GrayImage image{
            std::size_t(size), std::size_t(size), std::vector<float>(std::size_t(size) * size, 0.1F)};
        std::mt19937 rng(513);
        const int blobs = std::max(16, size * size / 400);
        for (int i = 0; i < blobs; ++i)
        {
            const int cx = 20 + rng() % (size - 40), cy = 20 + rng() % (size - 40);
            const double sigma = 1.2 + (rng() % 35) / 10.0;
            const int radius = static_cast<int>(std::ceil(8 * sigma));
            for (int y = std::max(0, cy - radius); y <= std::min(size - 1, cy + radius); ++y)
                for (int x = std::max(0, cx - radius); x <= std::min(size - 1, cx + radius); ++x)
                    image.at(x, y) += static_cast<float>(
                        0.5 * std::exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * sigma * sigma)));
        }
        for (auto& value : image.gray)
            value = std::min(1.0F, value);
        return image;
    }

    struct Hash
    {
        std::uint64_t value = 14695981039346656037ULL;
        template <class T> void add(T input)
        {
            const auto bytes = std::bit_cast<std::array<std::uint8_t, sizeof(T)>>(input);
            for (const auto byte : bytes)
            {
                value ^= byte;
                value *= 1099511628211ULL;
            }
        }
        template <class Features> void features(const Features& input)
        {
            add(input.width);
            add(input.height);
            add(input.keypoints.size());
            for (std::size_t i = 0; i < input.keypoints.size(); ++i)
            {
                const auto& p = input.keypoints[i];
                add(p.x);
                add(p.y);
                add(p.scale);
                add(p.orientation);
                add(p.response);
                add(p.detectorId);
                add(p.sourceId);
                add(p.polarity);
                for (auto element : input.descriptors[i])
                    add(element);
            }
        }
    };

    template <class Options, class Extract, class Match>
    void run(const char* name,
             const plamatch::GrayImage& image,
             const plamatch::GrayImage& second,
             const Options& options,
             int repeat,
             bool synthetic,
             double decode_ms,
             Extract extract,
             Match match)
    {
        std::uint64_t expected = 0;
        for (int iteration = 0; iteration <= repeat; ++iteration)
        {
            td::TransferMetrics metrics;
            struct Observe
            {
                explicit Observe(td::TransferMetrics& value)
                {
                    td::transferMetrics = &value;
                }
                ~Observe()
                {
                    td::transferMetrics = nullptr;
                }
            } observer(metrics);
            const auto begin = Clock::now();
            auto stage = begin;
            const auto a = extract(image, options);
            const double first_ms = elapsed(stage);
            stage = Clock::now();
            const auto b = extract(second, options);
            const double second_ms = elapsed(stage);
            stage = Clock::now();
            const auto result = match(a, b);
            const double match_ms = elapsed(stage), pair_ms = elapsed(begin);
            Hash hash;
            hash.features(a);
            hash.features(b);
            hash.add(result.directionalCount);
            hash.add(result.beforeLocalFilter);
            hash.add(result.matches.size());
            std::size_t correct = 0;
            for (const auto& pair : result.matches)
            {
                hash.add(pair.first);
                hash.add(pair.second);
                hash.add(pair.distance);
                const auto& p = a.keypoints[pair.first];
                const auto& q = b.keypoints[pair.second];
                correct += std::hypot(q.x - p.x - 3, q.y - p.y - 2) < 0.75;
            }
            if (iteration && hash.value != expected)
                throw std::runtime_error(std::string(name) + " repeated features/matches differ");
            expected = hash.value;
            std::cout << name << ',' << image.width << ',' << image.height << ',' << second.width << ','
                      << second.height << ',' << iteration << ',' << a.execution.substr(0, a.execution.find(' ')) << ','
                      << options.maxKeypoints << ',' << first_ms << ',' << second_ms << ',' << match_ms << ','
                      << pair_ms << ',' << 2000 / pair_ms << ',' << metrics.uploadMs << ',' << metrics.downloadMs << ','
                      << metrics.uploadBytes << ',' << metrics.downloadBytes << ',' << decode_ms << ','
                      << a.keypoints.size() << ',' << b.keypoints.size() << ',' << result.matches.size() << ',';
            if (synthetic)
                std::cout << correct;
            else
                std::cout << "NA";
            std::cout << ',' << std::hex << hash.value << std::dec << std::endl;
        }
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        int size = 1024, repeat = 2;
        std::size_t limit = 4000;
        std::string algorithm = "both", first_path, second_path;
        plamatch::ExecutionOptions execution;
        execution.execution = plamatch::Execution::PlaMatrixGpu;
        for (int i = 1; i < argc; ++i)
        {
            const std::string flag = argv[i];
            if (flag == "--help")
            {
                std::cout << "plamatch_scale_benchmark [--size 64..4096] [--repeat 0..100] "
                             "[--algorithm hct|sift|both] [--max-keypoints 1..40000] [--execution cpu|gpu] "
                             "[--first image --second image]\n"
                             "Defaults: size=1024, repeat=2, max-keypoints=4000, execution=gpu.\n"
                             "Native-size real pairs use PlaMatch decoders. No resizing. Run 0 includes device "
                             "initialization.\n"
                             "Later runs measure sequential extraction of two images + matching; decode is reported "
                             "separately.\n"
                             "Boundary transfer times are inclusive API wall times, not isolated GPU DMA or internal "
                             "transfers.\n";
                return 0;
            }
            if (++i == argc)
                throw std::invalid_argument("Missing value for " + flag);
            const std::string value = argv[i];
            if (flag == "--algorithm")
                algorithm = value;
            else if (flag == "--first")
                first_path = value;
            else if (flag == "--second")
                second_path = value;
            else if (flag == "--execution")
            {
                if (value == "cpu")
                    execution.execution = plamatch::Execution::Cpu;
                else if (value != "gpu")
                    throw std::invalid_argument("Require execution cpu or gpu");
            }
            else if (flag == "--size" || flag == "--repeat" || flag == "--max-keypoints")
            {
                std::size_t used = 0;
                const auto number = std::stoi(value, &used);
                if (used != value.size())
                    throw std::invalid_argument("Invalid integer: " + value);
                if (flag == "--size")
                    size = number;
                else if (flag == "--repeat")
                    repeat = number;
                else
                {
                    if (number < 1 || number > 40000)
                        throw std::invalid_argument("Require max-keypoints 1..40000");
                    limit = static_cast<std::size_t>(number);
                }
            }
            else
                throw std::invalid_argument("Unknown argument: " + flag);
        }
        if (size < 64 || size > 4096 || repeat < 0 || repeat > 100)
            throw std::invalid_argument("Require size 64..4096 and repeat 0..100");
        if (algorithm != "both" && algorithm != "hct" && algorithm != "sift")
            throw std::invalid_argument("Require algorithm hct, sift or both");
        if (first_path.empty() != second_path.empty())
            throw std::invalid_argument("Supply both --first and --second");
        const auto begin = Clock::now();
        const auto first =
            first_path.empty() ? scene(size) : plamatch::loadGrayImage(std::filesystem::u8path(first_path));
        const auto second = second_path.empty() ? plamatch::benchmark_detail::translated(first)
                                                : plamatch::loadGrayImage(std::filesystem::u8path(second_path));
        const auto decode_ms = elapsed(begin);
        std::cout << std::fixed << std::setprecision(6)
                  << "algorithm,width_a,height_a,width_b,height_b,run,device,max_keypoints,extract_a_ms,extract_b_ms,"
                     "match_ms,pair_ms,images_per_second,upload_api_ms,download_api_ms,upload_bytes,download_bytes,"
                     "decode_or_generate_ms,features_a,features_b,matches,translation_correct,checksum\n";
        plamatch::MatchOptions matching;
        matching.execution = execution;
        if (algorithm != "sift")
        {
            plamatch::HctOptions options;
            options.execution = execution;
            options.maxKeypoints = limit;
            run(
                "hct",
                first,
                second,
                options,
                repeat,
                first_path.empty(),
                decode_ms,
                [](const auto& image, const auto& opts) { return plamatch::extractHct(image, opts); },
                [&](const auto& a, const auto& b)
                {
                    const plamatch::HctIndex first_index(a), second_index(b);
                    return plamatch::matchHct(first_index, second_index, matching);
                });
        }
        if (algorithm != "hct")
        {
            plamatch::SiftOptions options;
            options.execution = execution;
            options.maxKeypoints = limit;
            run(
                "sift",
                first,
                second,
                options,
                repeat,
                first_path.empty(),
                decode_ms,
                [](const auto& image, const auto& opts) { return plamatch::extractSift(image, opts); },
                [&](const auto& a, const auto& b) { return plamatch::matchSift(a, b, matching); });
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
