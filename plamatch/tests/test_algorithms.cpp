#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <plamatch/hct.h>
#include <plamatch/sift.h>
#include "../src/image_ops.h"
#include "../src/hct/internal.h"
#include "../src/hct/index.h"

namespace
{
    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }
    void mustThrow(const std::function<void()>& operation)
    {
        bool threw = false;
        try
        {
            operation();
        }
        catch (const std::exception&)
        {
            threw = true;
        }
        require(threw, "expected an explicit error");
    }

    plamatch::GrayImage scene()
    {
        plamatch::GrayImage image{256, 256, std::vector<float>(256 * 256, 0.1F)};
        std::mt19937 rng(72891);
        for (int blob = 0; blob < 190; ++blob)
        {
            const int cx = 8 + rng() % 240, cy = 8 + rng() % 240;
            const double sigma = 1.5 + (rng() % 600) / 100.0, amplitude = 0.1 + (rng() % 500) / 1000.0;
            for (int y = std::max(0, cy - 24); y < std::min(256, cy + 25); ++y)
            {
                for (int x = std::max(0, cx - 24); x < std::min(256, cx + 25); ++x)
                {
                    image.at(x, y) += static_cast<float>(
                        amplitude * std::exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * sigma * sigma)));
                }
            }
        }
        for (auto& value : image.gray)
        {
            value = std::min(1.0F, value);
        }
        return image;
    }

    plamatch::GrayImage translated(const plamatch::GrayImage& image)
    {
        auto output = image;
        std::fill(output.gray.begin(), output.gray.end(), 0.1F);
        for (std::size_t y = 0; y + 8 < image.height; ++y)
        {
            for (std::size_t x = 0; x + 12 < image.width; ++x)
            {
                output.at(x + 12, y + 8) = image.at(x, y);
            }
        }
        return output;
    }

    void imageValidation()
    {
        plamatch::GrayImage invalid{2, 2, {0, 0, 0}};
        mustThrow([&] { invalid.validate(); });
        invalid.gray.push_back(std::numeric_limits<float>::quiet_NaN());
        mustThrow([&] { invalid.validate(); });
        plamatch::Image rgb{1, 1, {255, 0, 0}};
        require(std::abs(plamatch::toGray(rgb).gray[0] - 0.299F) < 1e-6, "RGB channel order");
        const std::vector<std::uint8_t> png{137, 80, 78, 71, 13, 10, 26, 10,  0,   0,   0,  13,  73,  72,  68, 82,  0,
                                            0,   0,  1,  0,  0,  0,  1,  8,   2,   0,   0,  0,   144, 119, 83, 222, 0,
                                            0,   0,  6,  73, 68, 65, 84, 120, 156, 99,  96, 248, 254, 36,  85, 123, 30,
                                            0,   0,  0,  6,  73, 68, 65, 84,  14,  0,   2,  224, 1,   230, 89, 101, 22,
                                            151, 0,  0,  0,  0,  73, 69, 78,  68,  174, 66, 96,  130};
        const auto decoded = plamatch::decodeImage(png);
        require(decoded.width == 1 && decoded.height == 1 && decoded.rgb.size() == 3, "in-memory PNG decode");
        plamatch::DecodeOptions limits;
        limits.maxPixels = 0;
        mustThrow([&] { plamatch::decodeImage(png, limits); });
        limits = {};
        limits.maxInputBytes = 1;
        mustThrow([&] { plamatch::decodeImage(png, limits); });
        limits = {};
        limits.maxWorkingBytes = 1;
        mustThrow([&] { plamatch::decodeImage(png, limits); });
    }

    void hctTest()
    {
        const auto image = scene(), moved = translated(image);
        plamatch::HctOptions extraction;
        extraction.maxKeypoints = 600;
        const auto a = plamatch::extractHct(image, extraction), b = plamatch::extractHct(moved, extraction);
        require(a.keypoints.size() > 20, "HCT must detect structured blobs");
        require(a.keypoints.size() <= 600, "HCT feature quota");
        for (const auto& row : a.descriptors)
        {
            require((row[62] & 0xFC) == 0 && row[63] == 0, "498-bit padding");
        }
        plamatch::HctIndex x(a), y(b), repeated(a);
        auto self = plamatch::matchHct(x, repeated);
        require(self.matches.size() > 20, "HCT identity correspondences");
        const auto result = plamatch::matchHct(x, y);
        std::size_t correct = 0;
        for (const auto& match : result.matches)
        {
            const auto& p = a.keypoints[match.first];
            const auto& q = b.keypoints[match.second];
            correct += std::hypot(q.x - p.x - 12, q.y - p.y - 8) < 1.0;
        }
        std::cout << "HCT features=" << a.keypoints.size() << " translated=" << result.matches.size()
                  << " correct=" << correct << '\n';
        require(correct >= 15 && correct >= 0.85 * result.matches.size(), "HCT translation precision");
        plamatch::GrayImage mask{256, 256, std::vector<float>(256 * 256, 0)};
        require(plamatch::extractHct(image, extraction, &mask).keypoints.empty(), "HCT zero mask");
        auto gpu = extraction;
        gpu.execution.execution = plamatch::Execution::PlaMatrixGpu;
#if !defined(PLAMATCH_TEST_PLAMATRIX)
        mustThrow([&] { plamatch::extractHct(image, gpu); });
#endif
        auto bad = a;
        bad.descriptors[0][63] = 1;
        mustThrow([&] { plamatch::HctIndex index(bad); });
        const auto desc = plamatch::computeMldb(image, 128, 128, 2, 0);
        require(plamatch::hammingDistance(desc, desc) == 0, "Hamming identity");
        plamatch::BinaryDescriptor one{};
        one[0] = 7;
        require(plamatch::hammingDistance({}, one) == 3, "Hamming known distance");
        one.fill(255);
        require(plamatch::hammingDistance({}, one) == 512, "Hamming counts every bit of a raw descriptor");
    }

    void siftTest()
    {
        const auto image = scene(), moved = translated(image);
        plamatch::SiftOptions extraction;
        extraction.maxKeypoints = 600;
        const auto a = plamatch::extractSift(image, extraction), b = plamatch::extractSift(moved, extraction);
        require(a.keypoints.size() > 25, "SIFT must detect structured blobs");
        for (const auto& row : a.descriptors)
        {
            double squared = 0;
            for (const auto v : row)
            {
                squared += double(v) * v;
            }
            require(std::abs(squared - 1) < 1e-5, "SIFT L2 normalization");
        }
        const auto result = plamatch::matchSift(a, b);
        std::size_t correct = 0;
        for (const auto& match : result.matches)
        {
            const auto& p = a.keypoints[match.first];
            const auto& q = b.keypoints[match.second];
            correct += std::hypot(q.x - p.x - 12, q.y - p.y - 8) < 1.0;
        }
        std::cout << "SIFT features=" << a.keypoints.size() << " translated=" << result.matches.size()
                  << " correct=" << correct << '\n';
        require(correct >= 20 && correct >= 0.85 * result.matches.size(), "SIFT translation precision");
        auto rotated = image;
        for (std::size_t y = 0; y < 256; ++y)
        {
            for (std::size_t x = 0; x < 256; ++x)
            {
                rotated.at(255 - y, x) = image.at(x, y);
            }
        }
        const auto rotation_features = plamatch::extractSift(rotated, extraction);
        const auto rotation_matches = plamatch::matchSift(a, rotation_features);
        correct = 0;
        for (const auto& match : rotation_matches.matches)
        {
            const auto& p = a.keypoints[match.first];
            const auto& q = rotation_features.keypoints[match.second];
            correct += std::hypot(q.x - (255 - p.y), q.y - p.x) < 1.0;
        }
        std::cout << "SIFT rotated=" << rotation_matches.matches.size() << " correct=" << correct << '\n';
        require(correct >= 20 && correct >= 0.85 * rotation_matches.matches.size(), "SIFT rotation precision");
        plamatch::GrayImage half{128, 128, std::vector<float>(128 * 128)};
        for (std::size_t y = 0; y < 128; ++y)
        {
            for (std::size_t x = 0; x < 128; ++x)
            {
                half.at(x, y) = image.at(2 * x, 2 * y);
            }
        }
        const auto scale_features = plamatch::extractSift(half, extraction);
        const auto scale_matches = plamatch::matchSift(a, scale_features);
        correct = 0;
        for (const auto& match : scale_matches.matches)
        {
            const auto& p = a.keypoints[match.first];
            const auto& q = scale_features.keypoints[match.second];
            correct += std::hypot(2 * q.x - p.x, 2 * q.y - p.y) < 2.0;
        }
        std::cout << "SIFT scaled=" << scale_matches.matches.size() << " correct=" << correct << '\n';
        require(correct >= 10 && correct >= 0.8 * scale_matches.matches.size(), "SIFT scale precision");
        extraction.rootSift = true;
        const auto root = plamatch::extractSift(image, extraction);
        mustThrow([&] { plamatch::matchSift(a, root); });
        plamatch::GrayImage mask{256, 256, std::vector<float>(256 * 256, 0)};
        require(plamatch::extractSift(image, extraction, &mask).keypoints.empty(), "SIFT zero mask");
        std::stop_source stop;
        stop.request_stop();
        extraction.execution.cancellation = stop.get_token();
        mustThrow([&] { plamatch::extractSift(image, extraction); });
#if defined(PLAMATCH_TEST_PLAMATRIX)
        plamatch::MatchOptions matrix_options;
        matrix_options.execution.execution = plamatch::Execution::PlaMatrixAuto;
        const auto matrix_result = plamatch::matchSift(a, b, matrix_options);
        require(matrix_result.matches.size() == result.matches.size(), "PlaMatrix matching count");
        for (std::size_t i = 0; i < result.matches.size(); ++i)
        {
            require(matrix_result.matches[i].first == result.matches[i].first &&
                        matrix_result.matches[i].second == result.matches[i].second,
                    "PlaMatrix matching identities");
        }
#endif
    }

    void emptyAndRatio()
    {
        plamatch::SiftFeatures a{8, 8, false, {}, {}}, b = a;
        require(plamatch::matchSift(a, b).matches.empty(), "empty SIFT result");
        plamatch::MatchOptions options;
        options.ratio = 1;
        mustThrow([&] { plamatch::matchSift(a, b, options); });
        options.ratio = 0.8F;
        options.execution.execution = plamatch::Execution::PlaMatrixGpu;
#if !defined(PLAMATCH_TEST_PLAMATRIX)
        mustThrow([&] { plamatch::matchSift(a, b, options); });
#endif
        plamatch::HctIndex x(plamatch::HctFeatures{8, 8, {}, {}});
        require(plamatch::matchHct(x, x).matches.empty(), "empty HCT result");
        plamatch::GrayImage flat{64, 64, std::vector<float>(64 * 64, 0.5F)};
        require(plamatch::extractSift(flat).keypoints.empty(), "constant SIFT image");
        require(plamatch::extractHct(flat).keypoints.empty(), "constant HCT image");
    }

    void hctBlurAgreement()
    {
        std::vector<float> scratch;
        std::mt19937 random(513);
        for (const auto [width, height] : {std::pair<std::size_t, std::size_t>{129, 35}, {32, 35}, {7, 35},
                                           {63, 35}, {64, 64}, {65, 33}, {255, 131}, {256, 129},
                                           {1, 1}, {71, 2}, {1, 83}, {1025, 777}})
        {
            plamatch::GrayImage image{width, height, std::vector<float>(width * height)};
            for (auto& value : image.gray)
                value = float(int(random() % 2048) - 1024) / 1024;
            for (double sigma : {1.1, 1.25, 1.6, 1.85, 2.45})
            {
                const auto reference = plamatch::detail::gaussianBlur(image, sigma);
                const auto batched = plamatch::detail::gaussianBlur(image, sigma, {}, &scratch);
                require(batched.gray.size() == reference.gray.size() &&
                            std::memcmp(batched.gray.data(), reference.gray.data(), reference.gray.size() * sizeof(float)) == 0,
                        "HCT Gaussian border or summation order changed");
                if (height >= 512)
                    require(scratch.size() < image.gray.size() / 2, "HCT blur retained a full-size intermediate");
            }
        }
    }

    void hctResponseStripes()
    {
        using namespace plamatch::hct_detail;
        constexpr std::size_t width = 1025, height = 1027;
        Octave octave;
        for (auto& plane : octave.gaussian)
        {
            plane = {width, height};
            std::fill_n(plane.storage.get(), width * height, 0.f);
        }
        // Cover both depth tiles, both signs, and both sides of row partitions.
        const std::array<int, 8> ys{127, 130, 255, 258, 511, 514, 767, 770};
        for (int level : {1, 3})
            for (std::size_t i = 0; i < ys.size(); ++i)
                octave.gaussian[level].pixels()[ys[i] * width + 100 * level + 20 * (i % 2)] = i % 2 ? -1.f : 1.f;
        const std::array<float, kGaussianLevels> sigmas{1, 1, 1, 1, 1};
        std::vector<Candidate> result;
        detect_candidates(octave, sigmas, 2, {}, result);
        require(result.size() == ys.size() * 2, "HCT stripe lost or duplicated a Laplacian winner");
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            const auto& p = result[i];
            const int level = i < ys.size() ? 1 : 3;
            require(p.level == level && p.octave == 2 && p.laplacian_sign == (i % 2 ? -1 : 1) &&
                        p.response == 12 && p.x == 100 * level + 20 * (i % 2) + 0.5f &&
                        p.y == ys[i % ys.size()] + 0.5f, "HCT stripe order, response or global coordinate changed");
        }
        std::stop_source stop;
        stop.request_stop();
        plamatch::HctOptions cancelled;
        cancelled.execution.cancellation = stop.get_token();
        mustThrow([&] { detect_candidates(octave, sigmas, 2, cancelled, result); });
    }

    void hctLocalTies()
    {
        plamatch::HctFeatures a{4096, 4096, {}, {}}, b = a;
        std::vector<plamatch::Match> matches;
        const auto center = [](std::size_t id)
        {
            return plamatch::Keypoint{double(id % 8 * 512), double(id / 8 * 512)};
        };
        // Each cluster has eight equal coordinates. One row moves to the next cluster,
        // leaving only itself in the intersection of its two neighborhoods.
        for (std::size_t i = 0; i < 512; ++i)
        {
            a.keypoints.push_back(center(i / 8));
            b.keypoints.push_back(center((i / 8 + (i % 8 == 7)) % 64));
            matches.push_back({i, i});
        }
        const auto result = plamatch::hct_detail::filterLocal(a, b, matches, {});
        require(result.size() == 448, "HCT fifth-distance ties or radius cutoff changed");
        for (std::size_t i = 0; i < result.size(); ++i)
            require(result[i].first == i + i / 7, "HCT local filtering changed stable row order");
        for (std::size_t count : {9, 8, 7})
        {
            matches.resize(count);
            const auto kept = plamatch::hct_detail::filterLocal(a, a, matches, {});
            require(kept.size() == (count <= 7 ? 0 : 8), "HCT short neighborhood length");
        }
    }

    void maskedQuota(plamatch::Execution mode)
    {
        const auto image = scene();
        auto mask = image;
        for (std::size_t i = 0; i < mask.gray.size(); ++i)
            mask.gray[i] = i % image.width < 64 ? 1.0F : 0.0F;
        plamatch::HctOptions options;
        options.execution.execution = mode;
        options.maxKeypoints = 24;
        const auto features = plamatch::extractHct(image, options, &mask);
        require(features.keypoints.size() == 24, "masked-out HCT candidates must not consume quota");
        for (const auto& point : features.keypoints)
            require(point.x < 64, "HCT center outside mask");
        options.maxKeypoints = 0;
        const auto all = plamatch::extractHct(image, options);
        require(!all.keypoints.empty(), "nonempty contrast fixture");
        const auto strongest = std::max_element(all.keypoints.begin(), all.keypoints.end(),
            [](const auto& a, const auto& b) { return a.response < b.response; });
        options.contrastThreshold = static_cast<float>(strongest->response);
        const auto filtered = plamatch::extractHct(image, options);
        require(!filtered.keypoints.empty() && filtered.keypoints.size() < all.keypoints.size(),
                "inclusive HCT response threshold");
        for (const auto& p : filtered.keypoints)
            require(p.response >= options.contrastThreshold, "weak HCT response passed threshold");
        options.contrastThreshold = 100;
        require(plamatch::extractHct(image, options).keypoints.empty(), "reject all HCT responses");
        for (float invalid : {-1.0F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
        {
            options.contrastThreshold = invalid;
            mustThrow([&] { plamatch::extractHct(image, options); });
        }
    }

    void matchIdentity(plamatch::Execution mode)
    {
        using namespace plamatch;
        MatchOptions options;
        options.localConsistency = false;
        options.execution.execution = mode;
        HctFeatures a{32, 32, {{8, 8, 1, 0, 1, 7, 0}, {8, 8, 1, 1, 1, 7, 0}}, {{}, {}}};
        a.descriptors[1][0] = 255;
        auto b = a;
        b.descriptors[0][0] = 3;
        const auto result = matchHct(HctIndex(a), HctIndex(b), options);
        require(result.matches.size() == 1, "HCT detector pair merged");
        const auto& best = result.matches.front();
        require(best.first == 0 && best.second == 0 && best.firstDescriptor == 1 &&
                    best.secondDescriptor == 1 && best.distance == 0 && best.ratio == 0,
                "HCT best orientation must preserve actual descriptor rows");

        SiftFeatures s{32, 32, false, a.keypoints, {{}, {}}};
        s.descriptors[0][0] = 1;
        s.descriptors[1][1] = 1;
        auto t = s;
        t.descriptors[0][0] = 0.875F;
        const auto raw = matchSift(s, t, options);
        require(raw.matches.size() == 2 && raw.matches[1].firstDescriptor == 1 &&
                    raw.matches[1].secondDescriptor == 1 &&
                    std::abs(raw.matches[0].ratio - 0.125 / std::sqrt(2.0)) < 1e-6,
                "SIFT descriptor IDs and Euclidean ratio");
        const auto unique = uniqueDetectorMatches(s.keypoints, t.keypoints, raw.matches);
        require(unique.size() == 1 && unique[0].firstDescriptor == 1, "best SIFT orientation");
        s.descriptors[1] = s.descriptors[0];
        require(matchSift(s, t, options).matches.empty(), "reverse tie fails mutual ratio");
        options.mutual = false;
        require(matchSift(s, t, options).matches.size() == 2, "one-way SIFT keeps forward rows");
    }

    void hctRatioBoundary()
    {
        plamatch::HctFeatures a{32, 32, {{8, 8, 1, 0, 1, 0, 0, 1}, {20, 20, 1, 0, 1, 1, 1, 1}}, {{}, {}}};
        auto b = a;
        a.descriptors[1].fill(255);
        a.descriptors[1][62] = 3;
        a.descriptors[1][63] = 0;
        b.descriptors[0][0] = 15;
        b.descriptors[1][0] = 31;
        plamatch::HctIndex x(a), y(b);
        plamatch::MatchOptions options;
        options.localConsistency = false;
        require(plamatch::matchHct(x, y, options).matches.empty(),
                "HCT strict 4 < 0.8*5 boundary and colliding reverse targets");
        options.ratio = 0.9F;
        require(plamatch::matchHct(x, y, options).matches.size() == 1, "HCT configurable ratio gate");
        b.descriptors[1] = b.descriptors[0];
        plamatch::HctIndex duplicates(b);
        require(plamatch::matchHct(x, duplicates, options).matches.empty(), "HCT repeated descriptors are ambiguous");
#if defined(PLAMATCH_TEST_PLAMATRIX)
        options.execution.execution = plamatch::Execution::PlaMatrixAuto;
        require(plamatch::matchHct(x, duplicates, options).matches.empty(), "Matrix HCT ambiguity gate");
        require(plamatch::matchHct(x, y, options).matches.size() == 1, "Matrix HCT ratio and target uniqueness");
#endif
    }

    void hctMatrix()
    {
        plamatch::HctIndex empty(plamatch::HctFeatures{32, 32, {}, {}});
        plamatch::MatchOptions options;
        options.execution.execution = plamatch::Execution::PlaMatrixGpu;
#if !defined(PLAMATCH_TEST_PLAMATRIX)
        mustThrow([&] { plamatch::matchHct(empty, empty, options); });
#endif
        options.execution.execution = plamatch::Execution::PlaMatrixAuto;
        constexpr std::size_t count = 1030;
        plamatch::HctFeatures a{64, 64, {}, {}}, b = a;
        std::mt19937 rng(731);
        for (std::size_t i = 0; i < count; ++i)
        {
            a.keypoints.push_back({float(i % 64), float(i / 64), 1, 0, 1, i, i, i % 2 ? 1 : -1});
            plamatch::BinaryDescriptor descriptor;
            for (auto& value : descriptor)
            {
                value = static_cast<std::uint8_t>(rng());
            }
            descriptor[62] &= 3;
            descriptor[63] = 0;
            a.descriptors.push_back(descriptor);
        }
        b = a;
        for (std::size_t i = 0; i < count; ++i)
        {
            b.descriptors[(i + 2) % count] = a.descriptors[i];
            b.descriptors[(i + 2) % count][0] ^= 1;
        }
        // Independent exhaustive integer oracle, including both polarities and block boundaries.
        std::vector<std::size_t> oracle(count);
        std::vector<unsigned> runnerUp(count, 999);
        for (std::size_t i = 0; i < count; ++i)
        {
            unsigned best = 999;
            for (std::size_t j = i % 2; j < count; j += 2)
            {
                const auto distance = plamatch::hammingDistance(a.descriptors[i], b.descriptors[j]);
                if (distance < best)
                {
                    runnerUp[i] = best;
                    best = distance;
                    oracle[i] = j;
                }
                else if (distance < runnerUp[i])
                    runnerUp[i] = distance;
            }
            require(best == 1 && oracle[i] == (i + 2) % count, "HCT planted exhaustive oracle");
        }
        const plamatch::HctIndex x(a), y(b);
        // Each polarity is smaller than the CPU search budget. All neighbors
        // must agree with exhaustive search, even when two callers build the same trees.
        plamatch::MatchOptions cpu;
        cpu.localConsistency = false;
        const auto check = [&]
        {
            const auto result = plamatch::matchHct(x, y, cpu);
            require(result.directionalCount == count * 2 && result.matches.size() == count, "CPU HCT two directions");
            for (std::size_t i = 0; i < count; ++i)
            {
                const auto& m = result.matches[i];
                require(m.first == i && m.second == oracle[i] && m.firstDescriptor == i &&
                            m.secondDescriptor == m.second && m.distance == 1 && m.ratio == 1.0 / runnerUp[i],
                        "CPU HCT ordered nearest and second-nearest distances");
            }
        };
        auto other = std::async(std::launch::async, check);
        check();
        other.get();
        a.descriptors[count - 2] = a.descriptors[0];
        const plamatch::HctIndex collisions(a);
        const auto shared = plamatch::matchHct(collisions, y, cpu);
        require(shared.directionalCount == 2 * (count - 2) && shared.matches.size() == count - 2,
                "CPU HCT target uniqueness must include queries in other partitions");
        b.descriptors[0] = b.descriptors[2];
        const auto tied = plamatch::matchHct(collisions, plamatch::HctIndex(b), cpu);
        require(tied.directionalCount == 2 * (count - 2) && tied.matches.size() == count - 2,
                "CPU HCT rejects duplicates across worker boundaries");
#if defined(PLAMATCH_TEST_PLAMATRIX)
        options.localConsistency = false;
        const auto result = plamatch::matchHct(x, y, options);
        require(result.matches.size() == count, "Matrix HCT cross-block count");
        for (const auto& match : result.matches)
        {
            require(match.second == oracle[match.first] && match.distance == 1, "Matrix HCT integer oracle");
        }
        require(result.execution.starts_with("plamatrix:") && result.execution.find("unreported") == std::string::npos,
                "PlaMatrix reports resolved HCT matching device");
        std::cout << "PlaMatrix HCT matches=" << result.matches.size() << " exact Hamming oracle passed\n";
#else
        mustThrow([&] { plamatch::matchHct(empty, empty, options); });
#endif
    }

    void largeSift()
    {
        using namespace plamatch;
        SiftFeatures a{32, 32, false, {}, {}};
        std::mt19937 rng(615);
        for (std::size_t i = 0; i < 769; ++i)
        {
            a.keypoints.push_back({1, 1, 1, 0, 1, i, i});
            auto& descriptor = a.descriptors.emplace_back();
            for (auto& x : descriptor)
                x = float(rng() % 1024) / 8192;
        }
        auto b = a;
        std::reverse(b.descriptors.begin(), b.descriptors.end());
        MatchOptions opts;
        const auto exact = matchSift(a, b, opts);
        require(exact.matches.size() == a.keypoints.size(), "all exact reverse permutation rows");
        for (auto checks : {64U, 769U})
        {
            opts.siftChecks = checks;
            const auto indexed = matchSift(a, b, opts);
            require(indexed.matches.size() == exact.matches.size(), "indexed identical descriptor recall");
            for (std::size_t i = 0; i < indexed.matches.size(); ++i)
            {
                const auto& m = indexed.matches[i];
                require(m.first == i && m.second == a.keypoints.size() - i - 1 && m.distance == 0 && m.ratio == 0,
                        "indexed permutation identity");
            }
        }
        opts.siftChecks = 1;
        mustThrow([&] { matchSift(a, b, opts); });
        opts.siftChecks = 64;
        opts.execution.execution = Execution::PlaMatrixAuto;
        mustThrow([&] { matchSift(a, b, opts); });
        opts.execution.execution = Execution::Cpu;
        a.descriptors.back() = a.descriptors.front();
        for (auto checks : {0U, 64U})
        {
            opts.siftChecks = checks;
            opts.mutual = true;
            require(matchSift(a, b, opts).matches.size() == 767, "reverse tie across partitions");
            opts.mutual = false;
            require(matchSift(a, b, opts).matches.size() == 769, "forward-only permutation");
        }
    }

    void nativeGray()
    {
        const std::vector<std::uint8_t> encoded{
            'P', '5', '\n', '2', ' ', '1', '\n', '6', '5', '5', '3', '5', '\n', 1, 247, 1, 248};
        const auto image = plamatch::decodeGrayImage(encoded);
        require(image.gray[0] < image.gray[1] && std::abs(image.gray[0] - 503.0F / 65535) < 1e-8F,
                "16-bit native grayscale precision");
        const auto preview = plamatch::decodeImage(encoded);
        require(preview.rgb[0] == preview.rgb[3], "RGB8 preview intentionally quantized");
        plamatch::DecodeOptions limit;
        limit.maxWorkingBytes = 13;
        mustThrow([&] { plamatch::decodeGrayImage(encoded, limit); });
        limit = {};
        limit.maxInputBytes = 3;
        mustThrow([&] { plamatch::decodeGrayImage(encoded, limit); });
    }
} // namespace

int main()
{
    try
    {
        imageValidation();
        hctBlurAgreement();
        hctResponseStripes();
        hctLocalTies();
        maskedQuota(plamatch::Execution::Cpu);
        matchIdentity(plamatch::Execution::Cpu);
#if defined(PLAMATCH_TEST_PLAMATRIX)
        maskedQuota(plamatch::Execution::PlaMatrixAuto);
        matchIdentity(plamatch::Execution::PlaMatrixAuto);
#endif
        emptyAndRatio();
        hctRatioBoundary();
        hctMatrix();
        nativeGray();
        hctTest();
        siftTest();
        largeSift();
        std::cout << "All algorithm contracts passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
