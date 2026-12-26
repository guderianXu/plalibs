#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>

#include "../src/hct/internal.h"

namespace
{
    using namespace plamatch;
    using namespace plamatch::hct_detail;

    void require(bool ok, const char* message)
    {
        if (!ok) throw std::runtime_error(message);
    }

    void checkPlateaus()
    {
        // Exercise both ends of a vector and its overlap with the next one.
        // A plateau straddling two blocks is rejected.
        constexpr std::size_t w = 160, h = 100;
        Octave octave;
        for (auto& plane : octave.gaussian) plane = GaussianLevel(w, h);
        const std::array<float, kGaussianLevels> sigmas{1, 1, 1, 1, 1};
        for (int sign : {-1, 1})
            for (int x : {28, 30, 42, 44, 62, 98, 100, 110})
                for (int axis = 0; axis < 3; ++axis)
                    for (int crosses = 0; crosses < 2; ++crosses)
                    {
                        for (auto& plane : octave.gaussian) std::fill_n(plane.storage.get(), w * h, 0.f);
                        const int col = x + (axis == 0 ? crosses : 0);
                        const int row = 46 + (axis == 1 ? crosses : 0);
                        const int level = axis == 2 ? 1 + crosses : 3;
                        octave.gaussian[level].pixels()[row * w + col] = float(sign);
                        octave.gaussian[level + (axis == 2)].pixels()[(row + (axis == 1)) * w + col + (axis == 0)] =
                            float(sign);
                        std::vector<Candidate> found;
                        detect_candidates(octave, sigmas, 2, {}, found);
                        if (crosses)
                        {
                            require(found.empty(), "equal neighbour outside 2x2x2 block must reject the winner");
                            continue;
                        }
                        require(found.size() == 1, "in-block plateau must retain one winner");
                        const auto& p = found.front();
                        require(p.level == level && p.octave == 2 && p.laplacian_sign == sign &&
                                    p.x == x + (axis == 0 ? 1.f : .5f) && p.y == (axis == 1 ? 47.f : 46.5f) &&
                                    p.response == (axis == 2 ? 13.5f : 10.5f),
                                "plateau order, position or response changed");
                    }
    }

    void checkPartialRows()
    {
        std::mt19937 rng(9031);
        GrayImage image{193, 161, std::vector<float>(193 * 161)};
        for (auto& value : image.gray) value = (rng() % 1024) / 1024.f;
        std::vector<float> scratch, result(image.gray.size() + 2, -1.f);
        for (const auto sigma : {1.26, 2.4, 5.05})
        {
            const auto kernel = detail::gaussianKernel(sigma);
            const auto reference = detail::gaussianBlur(image, sigma);
            std::fill(result.begin(), result.end(), -1.f);
            std::size_t start = 0;
            for (std::size_t end : {1, 9, 40, 111, 160, 161})
            {
                auto output = std::span(result).subspan(1 + start * image.width, (end - start) * image.width);
                detail::gaussianBlurRows(image, kernel, {}, scratch, output, start);
                require(result[1 + end * image.width] == -1.f, "Gaussian band overran its last row");
                start = end;
            }
            require(result.front() == -1.f &&
                        !std::memcmp(reference.gray.data(), result.data() + 1, image.gray.size() * sizeof(float)),
                    "partial Gaussian convolution introduced a seam");
        }
        for (const auto [first, length] : {std::pair{0, 192}, {161, 193}, {160, 386}, {162, 193}})
        {
            try
            {
                detail::gaussianBlurRows(image, detail::gaussianKernel(1.5), {}, scratch,
                                         std::span(result).first(length), first);
                throw std::logic_error("accepted invalid Gaussian band");
            }
            catch (const std::invalid_argument&) {}
        }
    }

    // Rebuild a full, separately allocated octave at a time. Check every retained
    // pixel after all later octaves have already overwritten their temporary planes.
    void checkPyramid(std::size_t w, std::size_t h, int downscale)
    {
        GrayImage input{w, h, std::vector<float>(w * h)};
        std::mt19937 rng(513);
        for (auto& v : input.gray) v = float(rng() % 65536) / 65536;
        HctOptions options;
        options.downscale = downscale;
        options.contrastThreshold = 0.005f;
        std::vector<Candidate> found, expected;
        const auto pyramid = buildPyramid(input, options, found);
        auto image = downscale == 0 ? detail::upsampleHighest(input) : detail::decimate(input, downscale);
        std::vector<float> scratch;
        const double inherited = downscale == 0 ? 1.0 : 0.5;
        auto base = detail::gaussianBlur(image, std::sqrt(double(kSigma0) * kSigma0 - inherited * inherited), {}, &scratch);
        std::array<float, kGaussianLevels> sigma{};
        sigma[0] = kSigma0;
        for (int l = 1; l < kGaussianLevels; ++l) sigma[l] = sigma[l - 1] * kScaleStep;
        std::size_t i = 0;
        for (; i < kOctaves && base.width >= 32 && base.height >= 32; ++i)
        {
            require(i < pyramid.size(), "missing octave");
            const auto& actual = pyramid[i].gaussian;
            require(!actual.front().storage && !actual.back().storage, "transient Gaussian level escaped");
            Octave ref;
            GrayImage level = base;
            for (int l = 0; l < kGaussianLevels; ++l)
            {
                if (l)
                {
                    const float variance = sigma[l] * sigma[l] - sigma[l - 1] * sigma[l - 1];
                    level = detail::gaussianBlur(level, std::sqrt(variance), {}, &scratch);
                }
                ref.gaussian[l] = GaussianLevel(level.width, level.height);
                std::copy(level.gray.begin(), level.gray.end(), ref.gaussian[l].storage.get());
                if (l >= 1 && l <= kIntervals)
                    require(actual[l].width == level.width && actual[l].height == level.height &&
                                !std::memcmp(actual[l].storage.get(), level.gray.data(), level.gray.size() * sizeof(float)),
                            "retained Gaussian layer differs from full-image reference");
                if (l == kIntervals) base = detail::decimate(level, 2);
            }
            detect_candidates(ref, sigma, int(i), options, expected);
        }
        require(i == pyramid.size() && !found.empty() && found.size() == expected.size(), "pyramid count changed");
        for (std::size_t j = 0; j < found.size(); ++j)
        {
            const auto& a = found[j];
            const auto& b = expected[j];
            require(a.x == b.x && a.y == b.y && a.scale == b.scale && a.response == b.response &&
                        a.level == b.level && a.octave == b.octave && a.laplacian_sign == b.laplacian_sign,
                    "candidate changed at a band or octave boundary");
        }
    }
}

int main()
{
    try
    {
        checkPlateaus();
        checkPartialRows();
        checkPyramid(1024, 2048, 1);
        checkPyramid(1025, 2049, 1);
        checkPyramid(193, 203, 0);
        checkPyramid(515, 417, 2);
        std::cout << "HCT Gaussian scale space and Laplacian winners passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
