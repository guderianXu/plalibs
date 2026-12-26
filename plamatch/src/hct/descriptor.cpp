// Adapted from PlaScan PlaMatch-HCT CPU source; see docs/ALGORITHM_REVIEW.md.
#include <algorithm>
#include <cmath>
#include <cstddef>

#include "internal.h"

namespace plamatch::hct_detail
{
    OrientationPeaks orientation_peaks(const Image& image, float x, float y, float scale)
    {
        std::array<float, 36> histogram{};
        const float sigma = 1.5F * scale;
        constexpr int max_radius = 20;
        const int radius = std::min(max_radius, static_cast<int>(3.0F * sigma + 0.5F));
        const int center_x = static_cast<int>(x);
        const int center_y = static_cast<int>(y);
        if (center_x <= radius || center_y <= radius || center_x + radius + 1 >= static_cast<int>(image.width) ||
            center_y + radius + 1 >= static_cast<int>(image.height))
            return {};
        std::array<float, 2 * max_radius + 1> weights;
        const float inverse_weight_variance = 1.0F / (sigma * (sigma + sigma));
        for (int i = 0; i <= radius; ++i)
        {
            // Keep the original float exponent and double exp rounding. The two
            // offsets have identical integer squares.
            const float exponent = static_cast<float>(i * -i) * inverse_weight_variance;
            weights[radius - i] = weights[radius + i] = static_cast<float>(std::exp(static_cast<double>(exponent)));
        }
        const auto stride = static_cast<std::ptrdiff_t>(image.width);
        for (int dy = -radius; dy <= radius; ++dy)
        {
            // The guard above covers the entire disk and the central differences.
            const auto* line = image.gray.data() + (center_y + dy) * stride + center_x;
            const int half_width = static_cast<int>(std::sqrt(static_cast<float>(radius * radius - dy * dy)));
            const float weight_y = weights[radius + dy];
            for (int dx = -half_width; dx <= half_width; ++dx)
            {
                const auto* pixel = line + dx;
                const float gx = pixel[1] - pixel[-1];
                const float gy = pixel[-stride] - pixel[stride];
                const float magnitude = std::sqrt(gx * gx + gy * gy);
                // Promote the gradients for atan2 and round only after adding pi.
                const float angle = static_cast<float>(std::atan2(static_cast<double>(gy), static_cast<double>(gx)) +
                                                       static_cast<double>(kPi));
                unsigned bin = static_cast<unsigned>(angle * 5.729578F + 0.5F);
                if (bin >= 36)
                    bin = 0;
                histogram[bin] += weights[radius + dx] * weight_y * magnitude;
            }
        }
        for (int pass = 0; pass < 2; ++pass)
        {
            const auto previous = histogram;
            for (std::size_t i = 0; i < histogram.size(); ++i)
                histogram[i] = previous[(i + 35) % 36] * 0.25F + previous[i] * 0.5F + previous[(i + 1) % 36] * 0.25F;
        }
        const float threshold = *std::max_element(histogram.begin(), histogram.end()) * 0.8F;
        OrientationPeaks result;
        for (int bin = 0; bin < 36 && result.count < result.angles.size(); ++bin)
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
            result.angles[result.count++] = refined * 0.17453292F - kPi;
        }
        return result;
    }

    namespace
    {
        using Cell = std::array<float, 3>;

        template<std::size_t N>
        void compareCells(const std::array<Cell, N>& values, Descriptor& descriptor, int& bit)
        {
            for (std::size_t channel = 0; channel < 3; ++channel)
                for (std::size_t first = 0; first < N; ++first)
                    for (std::size_t second = first + 1; second < N; ++second, ++bit)
                    {
                        const unsigned greater = values[first][channel] > values[second][channel];
                        descriptor[bit >> 3] |= static_cast<std::uint8_t>(greater << (bit & 7));
                    }
        }

        template<int Grid, std::size_t N>
        void describeLevel(const Image& image, float x, float y, float scale, float sine, float cosine,
                           const std::array<int, N>& selected, Descriptor& descriptor, int& bit)
        {
            constexpr int radius = 10;
            constexpr int cell_size = (Grid + 2 * radius - 1) / Grid;
            const int border = static_cast<int>(scale + 0.5F);
            const int maximum_x = static_cast<int>(image.width) - 1 - border;
            const int maximum_y = static_cast<int>(image.height) - 1 - border;
            const auto vertical = static_cast<std::ptrdiff_t>(image.width) * border;
            const float sampling_scale = 1.1F * scale;
            std::array<Cell, N> values;
            for (std::size_t index = 0; index < N; ++index)
            {
                const int cell = selected[index];
                const int row_start = cell_size * (cell / Grid) - radius;
                const int column_start = cell_size * (cell % Grid) - radius;
                Cell sum{};
                for (int row = row_start; row < row_start + cell_size; ++row)
                {
                    const float row_sine = static_cast<float>(row) * sine;
                    const float row_cosine = static_cast<float>(row) * cosine;
                    for (int column = column_start; column < column_start + cell_size; ++column)
                    {
                        int py = static_cast<int>((static_cast<float>(column) * sine + row_cosine) * sampling_scale + y);
                        int px = static_cast<int>((static_cast<float>(column) * cosine - row_sine) * sampling_scale + x);
                        py = std::clamp(py, border, maximum_y);
                        px = std::clamp(px, border, maximum_x);
                        const auto* p = image.gray.data() + static_cast<std::size_t>(py) * image.width + px;
                        const float dx = p[border] - p[-border];
                        const float dy = p[vertical] - p[-vertical];
                        sum[0] += p[0];
                        sum[1] += cosine * dx + sine * dy;
                        sum[2] += cosine * dy - sine * dx;
                    }
                }
                values[index] = sum;
            }
            compareCells(values, descriptor, bit);
        }
    } // namespace

    Descriptor make_mldb_descriptor(const Image& image, float x, float y, float scale, float orientation)
    {
        constexpr std::array level0{0, 2, 4, 6, 8};
        constexpr std::array level1{1, 3, 5, 9, 12, 15, 19, 21, 23};
        constexpr std::array level2{0, 2, 4, 6, 7, 8, 10, 11, 13, 14, 16, 17, 18, 20, 22, 24};
        // Use the same double sin/cos rounded to float for all three grids. Direct
        // sinf/cosf can move samples across integer pixel boundaries.
        const float sine = static_cast<float>(std::sin(static_cast<double>(orientation)));
        const float cosine = static_cast<float>(std::cos(static_cast<double>(orientation)));
        Descriptor result{};
        int bit = 0;
        describeLevel<3>(image, x, y, scale, sine, cosine, level0, result, bit);
        describeLevel<5>(image, x, y, scale, sine, cosine, level1, result, bit);
        describeLevel<5>(image, x, y, scale, sine, cosine, level2, result, bit);
        return result;
    }
} // namespace plamatch::hct_detail
