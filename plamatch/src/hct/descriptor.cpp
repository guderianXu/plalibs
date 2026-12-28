// Adapted from PlaScan PlaMatch-HCT CPU source; see docs/ALGORITHM_REVIEW.md.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "internal.h"

namespace plamatch::hct_detail
{
    namespace
    {
        unsigned exactGradientBin(float gx, float gy)
        {
            const float angle = static_cast<float>(std::atan2(static_cast<double>(gy), static_cast<double>(gx)) +
                                                   static_cast<double>(kPi));
            const unsigned bin = static_cast<unsigned>(angle * 5.729578F + 0.5F);
            return bin >= 36 ? 0 : bin;
        }

        // |gy| / (|gx| + |gy|) is monotonic in each quadrant. Mark the bucket
        // containing each bin edge and its two neighbours for the exact path.
        // This leaves room for float rounding both in the ratio and in atan2 + pi.
        constexpr unsigned divisions = 1024;
        constexpr std::uint8_t ambiguous = 255;
        constexpr auto gradientBins = []
        {
            // floor(1024 * sin(t) / (cos(t) + sin(t))), t = 5, 15, ... 85 degrees.
            constexpr unsigned boundaries[] = {82, 216, 325, 421, 512, 602, 698, 807, 941};
            std::array<std::array<std::uint8_t, divisions + 1>, 4> table{};
            for (unsigned i = 0; i <= divisions; ++i)
            {
                unsigned q = 0;
                bool edge = false;
                for (unsigned j : boundaries)
                {
                    q += i > j;
                    edge |= i + 1 >= j && i <= j + 1;
                }
                table[0][i] = static_cast<std::uint8_t>(edge ? ambiguous : 18 + q);
                table[1][i] = static_cast<std::uint8_t>(edge ? ambiguous : 18 - q);
                table[2][i] = static_cast<std::uint8_t>(edge ? ambiguous : (36 - q) % 36);
                table[3][i] = static_cast<std::uint8_t>(edge ? ambiguous : q);
            }
            return table;
        }();

        constexpr int maxRadius = 20;
        constexpr auto diskWidths = []
        {
            std::array<std::array<std::uint8_t, maxRadius + 1>, maxRadius + 1> widths{};
            for (int r = 0; r <= maxRadius; ++r)
            {
                int x = r;
                for (int y = 0; y <= r; ++y)
                {
                    while (x * x + y * y > r * r) --x;
                    widths[r][y] = static_cast<std::uint8_t>(x);
                }
            }
            return widths;
        }();
    } // namespace

    unsigned gradientBin(float gx, float gy)
    {
        const float ay = std::abs(gy);
        const float sum = std::abs(gx) + ay;
        // Valid grayscale images have gradients in [-1, 1]. Avoid dividing by
        // zero or indexing the table with a non-normal or oversized argument.
        if (!(sum >= std::numeric_limits<float>::min() && sum <= 4.f)) return exactGradientBin(gx, gy);
        const auto index = static_cast<unsigned>(ay * divisions / sum);
        const unsigned quadrant = 2u * (gx < 0.f) + (gy < 0.f);
        const unsigned bin = gradientBins[quadrant][index];
        return bin == ambiguous ? exactGradientBin(gx, gy) : bin;
    }

    OrientationPeaks orientation_peaks(const Image& image, float x, float y, float scale)
    {
        std::array<float, 36> histogram{};
        const float sigma = 1.5F * scale;
        const int radius = std::min(maxRadius, static_cast<int>(3.0F * sigma + 0.5F));
        const int center_x = static_cast<int>(x);
        const int center_y = static_cast<int>(y);
        if (center_x <= radius || center_y <= radius || center_x + radius + 1 >= static_cast<int>(image.width) ||
            center_y + radius + 1 >= static_cast<int>(image.height))
            return {};
        std::array<float, 2 * maxRadius + 1> weights;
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
            const int half_width = diskWidths[radius][std::abs(dy)];
            const float weight_y = weights[radius + dy];
            for (int dx = -half_width; dx <= half_width; ++dx)
            {
                const auto* pixel = line + dx;
                const float gx = pixel[1] - pixel[-1];
                const float gy = pixel[-stride] - pixel[stride];
                const float magnitude = std::sqrt(gx * gx + gy * gy);
                const unsigned bin = gradientBin(gx, gy);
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
            // Keep the partial byte shared by consecutive grids. A row adds
            // at most 15 bits, leaving at most 22 live bits before flushing.
            static_assert(N <= 16);
            unsigned pending = descriptor[bit >> 3];
            int used = bit & 7;
            int byte = bit >> 3;
            for (std::size_t channel = 0; channel < 3; ++channel)
            {
                for (std::size_t first = 0; first + 1 < N; ++first)
                {
                    const float a = values[first][channel];
                    unsigned mask = 0;
                    for (std::size_t second = first + 1; second < N; ++second)
                        mask |= unsigned(a > values[second][channel]) << (second - first - 1);
                    pending |= mask << used;
                    used += static_cast<int>(N - first - 1);
                    while (used >= 8)
                    {
                        descriptor[byte++] = static_cast<std::uint8_t>(pending);
                        pending >>= 8;
                        used -= 8;
                    }
                }
            }
            if (used) descriptor[byte] = static_cast<std::uint8_t>(pending);
            bit += static_cast<int>(3 * N * (N - 1) / 2);
        }

        // The 3x3 and both 5x5 grids share the same 21 possible offsets.
        // Cache the products, keeping the original order of float operations.
        struct Rotation
        {
            std::array<float, 21> sines, cosines;
            float sine, cosine;

            explicit Rotation(float orientation)
                : sine(static_cast<float>(std::sin(static_cast<double>(orientation)))),
                  cosine(static_cast<float>(std::cos(static_cast<double>(orientation))))
            {
                for (int t = -10; t <= 10; ++t)
                {
                    sines[t + 10] = static_cast<float>(t) * sine;
                    cosines[t + 10] = static_cast<float>(t) * cosine;
                }
            }
        };

        template<bool Clamp, int Grid, std::size_t N>
        void describeLevel(const Image& image, float x, float y, float scale, const Rotation& rotation,
                           const std::array<int, N>& selected, Descriptor& descriptor, int& bit)
        {
            constexpr int radius = 10;
            constexpr int cell_size = (Grid + 2 * radius - 1) / Grid;
            const int border = static_cast<int>(scale + 0.5F);
            const int maximum_x = static_cast<int>(image.width) - 1 - border;
            const int maximum_y = static_cast<int>(image.height) - 1 - border;
            const auto vertical = static_cast<std::ptrdiff_t>(image.width) * border;
            const float sampling_scale = 1.1F * scale;
            const float sine = rotation.sine, cosine = rotation.cosine;
            std::array<Cell, N> values;
            for (std::size_t index = 0; index < N; ++index)
            {
                const int cell = selected[index];
                const int row_start = cell_size * (cell / Grid) - radius;
                const int column_start = cell_size * (cell % Grid) - radius;
                Cell sum{};
                for (int row = row_start; row < row_start + cell_size; ++row)
                {
                    const float row_sine = rotation.sines[row + radius];
                    const float row_cosine = rotation.cosines[row + radius];
                    for (int column = column_start; column < column_start + cell_size; ++column)
                    {
                        int py = static_cast<int>((rotation.sines[column + radius] + row_cosine) * sampling_scale + y);
                        int px = static_cast<int>((rotation.cosines[column + radius] - row_sine) * sampling_scale + x);
                        if constexpr (Clamp)
                        {
                            py = std::clamp(py, border, maximum_y);
                            px = std::clamp(px, border, maximum_x);
                        }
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
        const Rotation rotation(orientation);
        Descriptor result{};
        int bit = 0;
        const auto sample = [&]<bool Clamp>()
        {
            describeLevel<Clamp, 3>(image, x, y, scale, rotation, level0, result, bit);
            describeLevel<Clamp, 5>(image, x, y, scale, rotation, level1, result, bit);
            describeLevel<Clamp, 5>(image, x, y, scale, rotation, level2, result, bit);
        };
        // 1.1 * hypot(10, 10) < 16. Include the gradient step and slack for
        // rounding before omitting per-sample clamps anywhere in the patch.
        const float guard = 16.f * scale + static_cast<float>(static_cast<int>(scale + 0.5f)) + 2.f;
        if (x >= guard && y >= guard && x + guard < float(image.width) && y + guard < float(image.height))
            sample.operator()<false>();
        else
            sample.operator()<true>();
        return result;
    }
} // namespace plamatch::hct_detail
