#include <algorithm>
#include <cmath>
#include <numeric>

#include "internal.h"

namespace plamatch::sift_detail
{
    namespace
    {
        constexpr double tau = 2 * std::numbers::pi;
        bool gradient(const GrayImage& image, int x, int y, double& magnitude, double& angle)
        {
            if (x < 1 || y < 1 || x + 1 >= static_cast<int>(image.width) || y + 1 >= static_cast<int>(image.height))
            {
                return false;
            }
            const double dx = image.at(x + 1, y) - image.at(x - 1, y), dy = image.at(x, y + 1) - image.at(x, y - 1);
            magnitude = std::hypot(dx, dy);
            angle = std::atan2(dy, dx);
            return true;
        }
    } // namespace

    std::vector<double> orientations(const GrayImage& image, const Candidate& point)
    {
        std::array<double, 36> histogram{};
        const double sigma = 1.5 * point.scale;
        const int radius = static_cast<int>(std::round(3 * sigma));
        const int cx = static_cast<int>(std::round(point.x)), cy = static_cast<int>(std::round(point.y));
        for (int dy = -radius; dy <= radius; ++dy)
        {
            for (int dx = -radius; dx <= radius; ++dx)
            {
                double magnitude, angle;
                if (!gradient(image, cx + dx, cy + dy, magnitude, angle))
                {
                    continue;
                }
                const auto bin = static_cast<int>(std::round(36 * (angle + std::numbers::pi) / tau)) % 36;
                histogram[bin] += magnitude * std::exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
            }
        }
        for (int pass = 0; pass < 6; ++pass)
        {
            const auto previous = histogram;
            for (std::size_t bin = 0; bin < 36; ++bin)
            {
                histogram[bin] = (previous[(bin + 35) % 36] + previous[bin] + previous[(bin + 1) % 36]) / 3;
            }
        }
        const auto threshold = 0.8 * *std::max_element(histogram.begin(), histogram.end());
        std::vector<double> angles;
        for (int bin = 0; bin < 36; ++bin)
        {
            const auto left = histogram[(bin + 35) % 36], center = histogram[bin], right = histogram[(bin + 1) % 36];
            if (center > 0 && center >= threshold && center > left && center > right)
            {
                const auto offset = 0.5 * (left - right) / (left - 2 * center + right);
                angles.push_back((bin + offset) * tau / 36 - std::numbers::pi);
            }
        }
        return angles;
    }

    SiftDescriptor describe(const GrayImage& image, const Candidate& point, double angle, bool root)
    {
        std::array<double, 128> histogram{};
        const double cell = 3 * point.scale, cosine = std::cos(angle), sine = std::sin(angle);
        const int radius = static_cast<int>(std::round(cell * std::sqrt(2.0) * 2.5));
        const int cx = static_cast<int>(std::round(point.x)), cy = static_cast<int>(std::round(point.y));
        for (int dy = -radius; dy <= radius; ++dy)
        {
            for (int dx = -radius; dx <= radius; ++dx)
            {
                const double rx = (cosine * (cx + dx - point.x) + sine * (cy + dy - point.y)) / cell;
                const double ry = (-sine * (cx + dx - point.x) + cosine * (cy + dy - point.y)) / cell;
                const double xb = rx + 1.5, yb = ry + 1.5;
                if (xb <= -1 || xb >= 4 || yb <= -1 || yb >= 4)
                {
                    continue;
                }
                double magnitude, orientation;
                if (!gradient(image, cx + dx, cy + dy, magnitude, orientation))
                {
                    continue;
                }
                double ob = (orientation - angle) * 8 / tau;
                ob -= std::floor(ob / 8) * 8;
                magnitude *= std::exp(-(rx * rx + ry * ry) / 8);
                const int xi = static_cast<int>(std::floor(xb)), yi = static_cast<int>(std::floor(yb)),
                          oi = static_cast<int>(std::floor(ob));
                for (int j = 0; j < 2; ++j)
                {
                    if (yi + j < 0 || yi + j >= 4)
                    {
                        continue;
                    }
                    const double wy = j ? yb - yi : 1 - (yb - yi);
                    for (int i = 0; i < 2; ++i)
                    {
                        if (xi + i < 0 || xi + i >= 4)
                        {
                            continue;
                        }
                        const double wx = i ? xb - xi : 1 - (xb - xi);
                        for (int o = 0; o < 2; ++o)
                        {
                            const double wo = o ? ob - oi : 1 - (ob - oi);
                            histogram[((yi + j) * 4 + xi + i) * 8 + (oi + o) % 8] += magnitude * wx * wy * wo;
                        }
                    }
                }
            }
        }
        const auto normalize = [&]
        {
            double squared = 0;
            for (const auto value : histogram)
            {
                squared += value * value;
            }
            if (squared > 0)
            {
                for (auto& value : histogram)
                {
                    value /= std::sqrt(squared);
                }
            }
        };
        normalize();
        for (auto& value : histogram)
        {
            value = std::min(value, 0.2);
        }
        normalize();
        if (root)
        {
            const auto sum = std::accumulate(histogram.begin(), histogram.end(), 0.0);
            if (sum > 0)
            {
                for (auto& value : histogram)
                {
                    value = std::sqrt(value / sum);
                }
            }
        }
        SiftDescriptor result{};
        std::transform(
            histogram.begin(), histogram.end(), result.begin(), [](double value) { return static_cast<float>(value); });
        return result;
    }
} // namespace plamatch::sift_detail
