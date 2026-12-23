#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <plamatch/image.h>

namespace plamatch::scale_fixture
{
    // A separate scalable fixture: bounded Gaussian support, O(pixel count).
    // It deliberately does not change the existing small-image golden fixture.
    inline plamatch::GrayImage scene(int size)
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
}
