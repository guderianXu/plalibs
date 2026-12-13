// Adapted from PlaScan PlaMatch-HCT CPU source; see docs/ALGORITHM_REVIEW.md.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "internal.h"

namespace plamatch::hct_detail
{
    std::vector<float> orientation_peaks(const Image& image, float x, float y, float scale)
    {
        std::array<float, 36> histogram{};
        const float sigma = 1.5F * scale;
        const int radius = std::min(20, static_cast<int>(3.0F * sigma + 0.5F));
        const int center_x = static_cast<int>(x);
        const int center_y = static_cast<int>(y);
        if (center_x <= radius || center_y <= radius || center_x + radius + 1 >= static_cast<int>(image.width) ||
            center_y + radius + 1 >= static_cast<int>(image.height))
            return {};
        std::vector<float> weights(static_cast<std::size_t>(2 * radius + 1));
        const float inverse_weight_variance = 1.0F / (sigma * (sigma + sigma));
        for (int i = -radius; i <= radius; ++i)
        {
            // 0x26E7A66--0x26E7AAA forms the exponent with float mulss, calls the
            // double exp entry point, then rounds the result back to float.
            const float exponent = static_cast<float>(i * -i) * inverse_weight_variance;
            weights[static_cast<std::size_t>(i + radius)] = static_cast<float>(std::exp(static_cast<double>(exponent)));
        }
        for (int dy = -radius; dy <= radius; ++dy)
        {
            for (int dx = -radius; dx <= radius; ++dx)
            {
                if (dx * dx + dy * dy > radius * radius)
                    continue;
                const int px = std::clamp(center_x + dx, 1, static_cast<int>(image.width) - 2);
                const int py = std::clamp(center_y + dy, 1, static_cast<int>(image.height) - 2);
                const float gx = image.at(static_cast<std::size_t>(px + 1), static_cast<std::size_t>(py)) -
                                 image.at(static_cast<std::size_t>(px - 1), static_cast<std::size_t>(py));
                const float gy = image.at(static_cast<std::size_t>(px), static_cast<std::size_t>(py - 1)) -
                                 image.at(static_cast<std::size_t>(px), static_cast<std::size_t>(py + 1));
                const float magnitude = std::sqrt(gx * gx + gy * gy);
                // The target promotes the two float gradients to double for
                // atan2, adds the double pi constant, and only then rounds to
                // float before histogram binning.
                const float angle = static_cast<float>(std::atan2(static_cast<double>(gy), static_cast<double>(gx)) +
                                                       static_cast<double>(kPi));
                unsigned bin = static_cast<unsigned>(angle * 5.729578F + 0.5F);
                if (bin >= 36)
                    bin = 0;
                histogram[bin] += weights[static_cast<std::size_t>(dx + radius)] *
                                  weights[static_cast<std::size_t>(dy + radius)] * magnitude;
            }
        }
        for (int pass = 0; pass < 2; ++pass)
        {
            const auto previous = histogram;
            for (std::size_t i = 0; i < histogram.size(); ++i)
                histogram[i] = previous[(i + 35) % 36] * 0.25F + previous[i] * 0.5F + previous[(i + 1) % 36] * 0.25F;
        }
        const float threshold = *std::max_element(histogram.begin(), histogram.end()) * 0.8F;
        std::vector<float> result;
        result.reserve(10);
        for (int bin = 0; bin < 36 && result.size() < 10; ++bin)
        {
            const float left = histogram[static_cast<std::size_t>((bin + 35) % 36)];
            const float center = histogram[static_cast<std::size_t>(bin)];
            const float right = histogram[static_cast<std::size_t>((bin + 1) % 36)];
            if (center <= left || center <= right || center < threshold)
                continue;
            float refined = static_cast<float>(bin) + 0.5F * (left - right) / (left + right - 2.0F * center);
            if (refined < 0.0F)
                refined += 36.0F;
            if (refined >= 36.0F)
                refined -= 36.0F;
            result.push_back(refined * 0.17453292F - kPi);
        }
        return result;
    }

    void compare_cells(const std::vector<std::array<float, 3>>& values, Descriptor& descriptor, int& bit)
    {
        for (int channel = 0; channel < 3; ++channel)
        {
            for (std::size_t first = 0; first < values.size(); ++first)
            {
                for (std::size_t second = first + 1; second < values.size(); ++second, ++bit)
                {
                    if (values[first][static_cast<std::size_t>(channel)] >
                        values[second][static_cast<std::size_t>(channel)])
                        descriptor[static_cast<std::size_t>(bit >> 3)] |= static_cast<std::uint8_t>(1U << (bit & 7));
                }
            }
        }
    }

    void describe_level(const Image& image,
                        float x,
                        float y,
                        float scale,
                        float orientation,
                        int grid,
                        const std::vector<int>& selected,
                        Descriptor& descriptor,
                        int& bit)
    {
        constexpr int channels = 3;
        constexpr int radius = 10;
        constexpr float scale_multiplier = 1.1F;
        const int cell_size = (grid + 2 * radius - 1) / grid;
        const int border = static_cast<int>(scale + 0.5F);
        const int maximum_x = static_cast<int>(image.width) - 1 - border;
        const int maximum_y = static_cast<int>(image.height) - 1 - border;
        // 0x26E6810 calls the double-precision sincos entry point with the float
        // angle promoted to double, then rounds both results back to float.  A
        // direct sinf/cosf call changes a few integer sampling coordinates exactly
        // at cell boundaries.
        const float sine = static_cast<float>(std::sin(static_cast<double>(orientation)));
        const float cosine = static_cast<float>(std::cos(static_cast<double>(orientation)));
        const float sampling_scale = scale_multiplier * scale;
        std::vector<std::array<float, channels>> values(selected.size());
        for (std::size_t index = 0; index < selected.size(); ++index)
        {
            const int cell = selected[index];
            const int row_start = cell_size * (cell / grid) - radius;
            const int column_start = cell_size * (cell % grid) - radius;
            std::array<float, channels> sum{};
            for (int row = row_start; row < row_start + cell_size; ++row)
            {
                for (int column = column_start; column < column_start + cell_size; ++column)
                {
                    int py = static_cast<int>(
                        ((static_cast<float>(column) * sine + static_cast<float>(row) * cosine) * sampling_scale) + y);
                    int px = static_cast<int>(
                        ((static_cast<float>(column) * cosine - static_cast<float>(row) * sine) * sampling_scale) + x);
                    py = std::clamp(py, border, maximum_y);
                    px = std::clamp(px, border, maximum_x);
                    const float center = image.at(static_cast<std::size_t>(px), static_cast<std::size_t>(py));
                    const float dx = image.at(static_cast<std::size_t>(px + border), static_cast<std::size_t>(py)) -
                                     image.at(static_cast<std::size_t>(px - border), static_cast<std::size_t>(py));
                    const float dy = image.at(static_cast<std::size_t>(px), static_cast<std::size_t>(py + border)) -
                                     image.at(static_cast<std::size_t>(px), static_cast<std::size_t>(py - border));
                    sum[0] += center;
                    sum[1] += cosine * dx + sine * dy;
                    sum[2] += cosine * dy - sine * dx;
                }
            }
            values[index] = sum;
        }
        compare_cells(values, descriptor, bit);
    }

    Descriptor make_mldb_descriptor(const Image& image, float x, float y, float scale, float orientation)
    {
        static const std::vector<int> level0{0, 2, 4, 6, 8};
        static const std::vector<int> level1{1, 3, 5, 9, 12, 15, 19, 21, 23};
        static const std::vector<int> level2{0, 2, 4, 6, 7, 8, 10, 11, 13, 14, 16, 17, 18, 20, 22, 24};
        Descriptor result{};
        int bit = 0;
        describe_level(image, x, y, scale, orientation, 3, level0, result, bit);
        describe_level(image, x, y, scale, orientation, 5, level1, result, bit);
        describe_level(image, x, y, scale, orientation, 5, level2, result, bit);
        return result;
    }

} // namespace plamatch::hct_detail
