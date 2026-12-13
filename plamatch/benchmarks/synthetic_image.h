#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include <plamatch/image.h>

namespace plamatch::benchmark_detail
{
    inline GrayImage scene(int size)
    {
        GrayImage image{std::size_t(size), std::size_t(size), std::vector<float>(size * size, 0.1F)};
        std::mt19937 rng(513);
        const int margin = std::min(20, size / 4);
        const int blobs = std::max(16, size * size * 65 / (160 * 160));
        for (int i = 0; i < blobs; ++i)
        {
            const int cx = margin + rng() % (size - 2 * margin), cy = margin + rng() % (size - 2 * margin);
            const double sigma = 1.2 + (rng() % 35) / 10.0;
            for (int y = 0; y < size; ++y)
                for (int x = 0; x < size; ++x)
                    image.at(x, y) += static_cast<float>(
                        0.5 * std::exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * sigma * sigma)));
        }
        for (auto& value : image.gray)
            value = std::min(1.0F, value);
        return image;
    }

    inline GrayImage translated(const GrayImage& image)
    {
        auto result = image;
        std::fill(result.gray.begin(), result.gray.end(), 0.1F);
        for (std::size_t y = 2; y < image.height; ++y)
            for (std::size_t x = 3; x < image.width; ++x)
                result.at(x, y) = image.at(x - 3, y - 2);
        return result;
    }
} // namespace plamatch::benchmark_detail
