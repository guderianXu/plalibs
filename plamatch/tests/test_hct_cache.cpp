#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "../src/gaussian_cache.h"
#include "../src/hct/internal.h"

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace
{
    using namespace plamatch;
    using namespace plamatch::hct_detail;

    void require(bool ok, const char* reason)
    {
        if (!ok) throw std::logic_error(reason);
    }

    void grayRange()
    {
        constexpr float infinity = std::numeric_limits<float>::infinity();
        for (std::size_t width : {1, 15, 16, 17, 31, 32, 33, 65, 257})
        {
            GrayImage image{width, 1, std::vector<float>(width)};
            for (const float valid : {-0.f, 0.f, std::numeric_limits<float>::denorm_min(), 0.5f, 1.f})
            {
                std::fill(image.gray.begin(), image.gray.end(), valid);
                image.validate();
            }
            for (auto& value : image.gray)
            {
                for (const float invalid : {-0.001f, std::nextafter(1.f, 2.f), infinity, -infinity,
                                            std::numeric_limits<float>::quiet_NaN()})
                {
                    value = invalid;
                    try
                    {
                        image.validate();
                        throw std::logic_error("invalid grayscale sample accepted");
                    }
                    catch (const std::invalid_argument&) {}
                }
                value = 0.25f;
            }
        }
    }

    void gradientBins()
    {
        const auto check = [](float x, float y)
        {
            const float angle = static_cast<float>(std::atan2(double(y), double(x)) + double(kPi));
            const auto bin = static_cast<unsigned>(angle * 5.729578f + 0.5f);
            require(gradientBin(x, y) == (bin >= 36 ? 0 : bin), "orientation bin changed");
        };
        for (float signX : {-1.f, 1.f})
            for (float signY : {-1.f, 1.f})
            {
                check(signX * 0.f, signY * 0.f);
                for (const float scale : {1.f, 0.03125f, 1.e-20f, 1.e-38f})
                    for (int i = 0; i <= 4096; ++i)
                    {
                        const float a = i / 4096.f;
                        check(signX * scale * (1.f - a), signY * scale * a);
                    }
            }
        // Exercise both sides of every 10-degree bin boundary, including wraparound.
        for (int edge = 0; edge < 36; ++edge)
            for (int step = -1024; step <= 1024; ++step)
            {
                const double radians = (edge + 0.5) * (std::acos(-1.) / 18.) + step * 1.e-7;
                check(float(std::cos(radians)), float(std::sin(radians)));
            }
    }

    // Independent row-major sampling and bit-at-a-time packing for all three grids.
    BinaryDescriptor reference(const GrayImage& image, float x, float y, float scale, float angle)
    {
        const int border = int(scale + 0.5f);
        const auto sine = float(std::sin(double(angle))), cosine = float(std::cos(double(angle)));
        const float zoom = 1.1f * scale;
        BinaryDescriptor result{};
        int bit = 0;
        const auto grid = [&](int side, const auto& selected)
        {
            const int step = (19 + side) / side;
            std::vector<std::array<float, 3>> sums(selected.size());
            for (std::size_t i = 0; i < selected.size(); ++i)
            {
                const int top = (selected[i] / side) * step - 10;
                const int left = (selected[i] % side) * step - 10;
                for (int v = top; v < top + step; ++v)
                    for (int u = left; u < left + step; ++u)
                    {
                        const int px = std::clamp(int((float(u) * cosine - float(v) * sine) * zoom + x),
                                                  border, int(image.width) - 1 - border);
                        const int py = std::clamp(int((float(u) * sine + float(v) * cosine) * zoom + y),
                                                  border, int(image.height) - 1 - border);
                        const float dx = image.at(px + border, py) - image.at(px - border, py);
                        const float dy = image.at(px, py + border) - image.at(px, py - border);
                        sums[i][0] += image.at(px, py);
                        sums[i][1] += cosine * dx + sine * dy;
                        sums[i][2] += cosine * dy - sine * dx;
                    }
            }
            for (int k = 0; k < 3; ++k)
                for (std::size_t i = 0; i < sums.size(); ++i)
                    for (std::size_t j = i + 1; j < sums.size(); ++j, ++bit)
                        if (sums[i][k] > sums[j][k]) result[bit / 8] |= std::uint8_t(1u << (bit % 8));
        };
        grid(3, std::array{0, 2, 4, 6, 8});
        grid(5, std::array{1, 3, 5, 9, 12, 15, 19, 21, 23});
        grid(5, std::array{0, 2, 4, 6, 7, 8, 10, 11, 13, 14, 16, 17, 18, 20, 22, 24});
        require(bit == 498, "wrong descriptor length");
        return result;
    }

    void descriptorBytes()
    {
        std::mt19937 rng(517);
        GrayImage image{253, 217, std::vector<float>(253 * 217)};
        for (auto& pixel : image.gray) pixel = float(rng() % 65536) / 65536.f;
        for (float scale : {0.49f, 0.5f, 1.f, 1.499f, 1.5f, 2.3f, 4.f, 5.75f, 21.6f})
        {
            const float guard = 16.f * scale + float(int(scale + 0.5f)) + 2.f;
            for (int i = 0; i < 100; ++i)
            {
                const float angle = (int(rng() % 65535) - 32767) * 0.00013f;
                const float y = i % 4 ? 100.25f : float(rng() % image.height) + 0.5f;
                for (float x : {0.5f, 252.5f, 123.125f, guard, std::nextafter(guard, 0.f), 253.f - guard})
                {
                    if (x < 0 || x >= image.width) continue;
                    const auto got = make_mldb_descriptor(image, x, y, scale, angle);
                    require(got == reference(image, x, y, scale, angle), "rotated MLDB bytes changed");
                }
            }
        }
    }

    void largeGaussian()
    {
        // An odd stride covers all 16 float alignments, including partial stores.
        constexpr std::size_t width = 4099, height = 2400, start = 3, block = 65;
        GrayImage image{width, height + 6, std::vector<float>(width * (height + 6))};
        for (std::size_t i = 0; i < image.gray.size(); ++i) image.gray[i] = float(i * 97 % 541) / 541.f;
        std::vector<float> scratch, band(block * width), full(width * height + 2, -1.f);
        const auto kernel = detail::gaussianKernel(2.453);
        detail::gaussianBlurRows(image, kernel, {}, scratch, std::span(full).subspan(1, width * height), start);
        require(full.front() == -1.f && full.back() == -1.f, "Gaussian store outside output span");
        for (std::size_t y = 0; y < height; y += block)
        {
            const auto count = width * std::min(block, height - y);
            detail::gaussianBlurRows(image, kernel, {}, scratch, std::span(band).first(count), start + y);
            require(std::memcmp(band.data(), full.data() + 1 + y * width, count * sizeof(float)) == 0,
                    "large Gaussian output differs from small band");
        }
    }

#if defined(_WIN32)
    void workerAffinity()
    {
        const auto affinity = []() -> DWORD_PTR
        {
            GROUP_AFFINITY info{};
            require(GetThreadGroupAffinity(GetCurrentThread(), &info), "cannot read thread affinity");
            return info.Mask;
        };
        const auto caller = affinity();
        std::async(std::launch::async, [&]
        {
            const auto before = affinity();
            const auto policy = detail::gaussianCachePolicy(8 * 1024 * 1024);
            try
            {
                const detail::GaussianWorkerScope placement(policy);
                const auto mask = affinity();
                require(mask == before || (mask == policy.workerMask && !(mask & ~before)), "unexpected CPU mask");
                throw std::runtime_error("unwind");
            }
            catch (const std::runtime_error&) {}
            require(affinity() == before, "CPU affinity not restored on exception");
            if (policy.workerMask && before == policy.systemMask)
            {
                // An embedding application can reserve a worker on the other CCD.
                const auto other = before & ~policy.workerMask;
                const auto one = other & (~other + 1);
                const auto saved = SetThreadAffinityMask(GetCurrentThread(), one);
                require(saved != 0, "cannot restrict worker to one logical processor");
                DWORD_PTR inside;
                {
                    const detail::GaussianWorkerScope placement(policy);
                    inside = affinity();
                }
                const auto after = SetThreadAffinityMask(GetCurrentThread(), saved);
                require(inside == one && after == one, "restricted worker affinity changed");
            }
        }).get();
        require(affinity() == caller, "caller affinity changed");
    }
#endif
}

int main()
{
    try
    {
        grayRange();
        gradientBins();
        descriptorBytes();
        largeGaussian();
#if defined(_WIN32)
        workerAffinity();
#endif
        std::cout << "CPU cache paths and descriptor equivalence passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
