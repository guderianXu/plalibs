#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <placv/tensor.h>
#include <plamatch/tensor.h>

namespace
{
    constexpr int WIDTH = 257, HEIGHT = 193;
    constexpr int DX = 5, DY = 3;

    void require(bool condition, const char* message)
    {
        if (!condition) throw std::runtime_error(message);
    }

    struct Features
    {
        plamatch::HctFeatures hct;
        plamatch::SiftFeatures sift;
    };

    Features extract(placv::GpuImage& image, bool resident)
    {
        plamatch::HctOptions h;
        plamatch::SiftOptions s;
        h.execution.execution = s.execution.execution = plamatch::Execution::PlaMatrixGpu;
        if (resident)
        {
            const auto pixels = placv::shareGrayTensor(image);
            require(pixels.device().index() == image.deviceIndex(), "device index changed");
            return {plamatch::extractHctTensor(pixels, h), plamatch::extractSiftTensor(pixels, s)};
        }
        const auto cpu = placv::download(image);
        const auto data = cpu.samples<float>();
        const plamatch::GrayImage host{cpu.width(), cpu.height(), {data.begin(), data.end()}};
        return {plamatch::extractHct(host, h), plamatch::extractSift(host, s)};
    }

    template <class F> void compareFeatures(const F& a, const F& b)
    {
        require(a.width == b.width && a.height == b.height && a.execution == b.execution &&
                    a.descriptors == b.descriptors && a.keypoints.size() == b.keypoints.size(),
                "feature count, descriptors or device changed");
        for (std::size_t i = 0; i < a.keypoints.size(); ++i)
        {
            const auto& p = a.keypoints[i];
            const auto& q = b.keypoints[i];
            require(p.x == q.x && p.y == q.y && p.scale == q.scale && p.orientation == q.orientation &&
                        p.response == q.response && p.detectorId == q.detectorId && p.sourceId == q.sourceId &&
                        p.polarity == q.polarity,
                    "keypoint changed");
        }
    }

    void compareMatches(const plamatch::MatchResult& a, const plamatch::MatchResult& b)
    {
        require(a.execution == b.execution && a.directionalCount == b.directionalCount &&
                    a.beforeLocalFilter == b.beforeLocalFilter && a.matches.size() == b.matches.size(),
                "matching counts or device changed");
        for (std::size_t i = 0; i < a.matches.size(); ++i)
        {
            const auto& p = a.matches[i];
            const auto& q = b.matches[i];
            require(p.first == q.first && p.second == q.second && p.firstDescriptor == q.firstDescriptor &&
                        p.secondDescriptor == q.secondDescriptor && p.distance == q.distance && p.ratio == q.ratio,
                    "matching rows changed");
        }
    }

    struct Run
    {
        Features a, b;
        plamatch::MatchResult hct, sift;
    };

    Run run(placv::GpuImage& first, placv::GpuImage& second, bool resident)
    {
        auto a = extract(first, resident), b = extract(second, resident);
        plamatch::MatchOptions options;
        options.execution.execution = plamatch::Execution::PlaMatrixGpu;
        auto hct = plamatch::matchHct(plamatch::HctIndex(a.hct), plamatch::HctIndex(b.hct), options);
        auto sift = plamatch::matchSift(a.sift, b.sift, options);
        const auto device = "plamatrix:cuda:" + std::to_string(first.deviceIndex()) + " (";
        for (const auto* name : {&a.hct.execution, &a.sift.execution, &b.hct.execution, &b.sift.execution,
                                 &hct.execution, &sift.execution})
            require(name->starts_with(device), "expected CUDA extraction and matching on the input device");
        const auto verify = [&](const char* label, const auto& x, const auto& y, const auto& result)
        {
            std::size_t correct = 0;
            for (const auto& m : result.matches)
            {
                const auto& p = x.keypoints.at(m.first);
                const auto& q = y.keypoints.at(m.second);
                correct += std::hypot(q.x - p.x - DX, q.y - p.y - DY) < 1;
            }
            std::cout << (resident ? "resident " : "host ") << label << " features=" << x.keypoints.size()
                      << "," << y.keypoints.size() << " matches=" << result.matches.size()
                      << " correct=" << correct << " " << result.execution << '\n';
            require(correct >= 5 && correct * 2 > result.matches.size(), "insufficient known-shift matches");
        };
        verify("HCT", a.hct, b.hct, hct);
        verify("SIFT", a.sift, b.sift, sift);
        return {std::move(a), std::move(b), std::move(hct), std::move(sift)};
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        require(placv::gpuAvailable(), "PlaCV CUDA device 0 required");
        placv::Image a(WIDTH, HEIGHT, placv::pixelTypeOf<std::uint16_t>());
        placv::Image b(WIDTH, HEIGHT, placv::pixelTypeOf<std::uint16_t>());
        auto x = a.samples<std::uint16_t>(), y = b.samples<std::uint16_t>();
        std::mt19937 rng(42);
        for (auto& v : x) v = static_cast<std::uint16_t>(rng());
        std::fill(y.begin(), y.end(), 0);
        for (int row = 0; row < HEIGHT - DY; ++row)
            std::copy_n(x.begin() + row * WIDTH, WIDTH - DX, y.begin() + (row + DY) * WIDTH + DX);
        const auto prepare = [](const placv::Image& source)
        {
            auto normalized = placv::convertTo(placv::upload(source), placv::PixelType::Float32, 1.0 / 65535);
            return placv::gaussianBlur(normalized, 3, 0.7);
        };
        auto first = prepare(a), second = prepare(b);
        if (argc == 2)
        {
            const std::string_view mode(argv[1]);
            require(mode == "--host" || mode == "--resident", "expected --host or --resident");
            run(first, second, mode == "--resident");
            return 0;
        }
        const auto host = run(first, second, false);
        const auto resident = run(first, second, true);
        compareFeatures(host.a.hct, resident.a.hct);
        compareFeatures(host.b.hct, resident.b.hct);
        compareFeatures(host.a.sift, resident.a.sift);
        compareFeatures(host.b.sift, resident.b.sift);
        compareMatches(host.hct, resident.hct);
        compareMatches(host.sift, resident.sift);
        std::cout << "All keypoints, descriptors and matching rows agree exactly\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
