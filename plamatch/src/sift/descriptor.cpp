#include <algorithm>
#include <cmath>
#include <numeric>

#include "internal.h"

namespace plamatch::sift_detail
{
    namespace
    {
        constexpr double tau = 2 * std::numbers::pi;
        double length(double dx, double dy)
        {
#if defined(_MSC_VER) && !defined(__clang__)
            // Both inputs are differences of unit-range floats. Their squares
            // and the sum stay in the normal double range (or are zero).
            return std::sqrt(dx * dx + dy * dy);
#else
            return std::hypot(dx, dy);
#endif
        }

        int orientationBin(double x, double y)
        {
            // In the first octant, tan(5, 15, 25, 35, 45 degrees)
            // separates the nearest 10-degree bins. Use the original
            // expression around each boundary, including exact diagonals.
            constexpr double edges[]{-1., 0.08748866352592401, 0.2679491924311227,
                                     0.4663076581549986, 0.7002075382097097, 1.};
            const double ax = std::abs(x), ay = std::abs(y);
            const double q = std::min(ax, ay) / std::max(ax, ay);
            const int k = (q > edges[1]) + (q > edges[2]) + (q > edges[3]) + (q > edges[4]);
            if (q - edges[k] <= 1e-12 || edges[k + 1] - q <= 1e-12)
                return static_cast<int>(std::round(36 * (std::atan2(y, x) + std::numbers::pi) / tau)) % 36;
            int bin = ax < ay ? 9 - k : k;
            if (x < 0) bin = 18 - bin;
            return (18 + (y < 0 ? -bin : bin)) % 36;
        }
    } // namespace

    Peaks orientations(const detail::GrayView& image, const Candidate& point)
    {
        std::array<double, 36> histogram{};
        const double sigma = 1.5 * point.scale;
        const int radius = static_cast<int>(std::round(3 * sigma));
        const int cx = static_cast<int>(std::round(point.x)), cy = static_cast<int>(std::round(point.y));
        const auto lastX = std::min(radius, static_cast<int>(image.width) - 2 - cx);
        const auto bottom = std::min(radius, static_cast<int>(image.height) - 2 - cy);
        // Equal squared radii have exactly the same weight. Populate the
        // table lazily, retaining the original division and accumulation order.
        std::array<double, 512> weights;
        std::fill_n(weights.begin(), std::min(2 * radius * radius + 1, static_cast<int>(weights.size())), 0.);
        for (int dy = std::max(-radius, 1 - cy); dy <= bottom; ++dy)
        {
            for (int dx = std::max(-radius, 1 - cx); dx <= lastX; ++dx)
            {
                const int x = cx + dx, y = cy + dy;
                const double gx = image.at(x + 1, y) - image.at(x - 1, y);
                const double gy = image.at(x, y + 1) - image.at(x, y - 1);
                if (gx == 0 && gy == 0) continue;
                const auto bin = orientationBin(gx, gy);
                const int squared = dx * dx + dy * dy;
                double uncached = 0;
                auto& weight = squared < static_cast<int>(weights.size()) ? weights[squared] : uncached;
                if (!weight) weight = std::exp(-squared / (2 * sigma * sigma));
                histogram[bin] += length(gx, gy) * weight;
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
        Peaks peaks{};
        for (int bin = 0; bin < 36; ++bin)
        {
            const auto left = histogram[(bin + 35) % 36], center = histogram[bin], right = histogram[(bin + 1) % 36];
            if (center > 0 && center >= threshold && center > left && center > right)
            {
                const auto offset = 0.5 * (left - right) / (left - 2 * center + right);
                peaks.angles[peaks.count++] = (bin + offset) * tau / 36 - std::numbers::pi;
            }
        }
        return peaks;
    }

    namespace
    {
        // The border cells absorb interpolation contributions outside the
        // 4x4 spatial window. Only the centre cells participate in normalization.
        using Histogram = std::array<double, 6 * 6 * 8>;

        SiftDescriptor normalizeDescriptor(const Histogram& padded, bool root)
        {
            std::array<double, 128> histogram;
            for (int i = 0; i < 4; ++i)
                std::copy_n(padded.data() + ((i + 1) * 6 + 1) * 8, 32, histogram.data() + 32 * i);
            const auto normalize = [&]
            {
                double squared = 0;
                for (const auto value : histogram)
                {
                    squared += value * value;
                }
                if (squared > 0)
                {
                    const double norm = std::sqrt(squared);
                    for (auto& value : histogram) value /= norm;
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

        void vote(Histogram& padded, double angle, double rx, double ry, double xb, double yb,
                  double magnitude, double orientation)
        {
            double ob = (orientation - angle) * 8 / tau;
            if (ob < 0) ob += 8;
            else if (ob >= 8) ob -= 8;
            magnitude *= std::exp(-(rx * rx + ry * ry) / 8);
            const int xi = xb < 0 ? -1 : static_cast<int>(xb);
            const int yi = yb < 0 ? -1 : static_cast<int>(yb);
            const int oi = static_cast<int>(ob);
            const double wx = xb - xi, wy = yb - yi, wo = ob - oi;
            auto* bins = padded.data() + ((yi + 1) * 6 + xi + 1) * 8;
            const auto add = [&](int offset, double weight)
            {
                bins[offset + (oi & 7)] += weight * (1 - wo);
                bins[offset + ((oi + 1) & 7)] += weight * wo;
            };
            const auto left = magnitude * (1 - wx), right = magnitude * wx;
            add(0, left * (1 - wy));
            add(8, right * (1 - wy));
            add(48, left * wy);
            add(56, right * wy);
        }

        // Process a pair of angles in raster order. Each histogram keeps
        // its original addition order and the shared pixels need just one
        // gradient. Single-angle detections compile to a single window.
        template<std::size_t Count>
        void describeGroup(const detail::GrayView& image, const Candidate& point, const Keypoint* points,
                           bool root, SiftDescriptor* out)
        {
            Histogram bins[Count]{};
            struct Rotation { double cosine, sine, offsetX, offsetY; };
            Rotation rotations[Count];
            for (std::size_t i = 0; i < Count; ++i)
            {
                rotations[i].cosine = std::cos(points[i].orientation);
                rotations[i].sine = std::sin(points[i].orientation);
            }
            const double cell = 3 * point.scale;
            const int radius = static_cast<int>(std::round(cell * std::sqrt(2.0) * 2.5));
            const int cx = static_cast<int>(std::round(point.x)), cy = static_cast<int>(std::round(point.y));
            const auto endX = std::min(cx + radius, static_cast<int>(image.width) - 2);
            const auto endY = std::min(cy + radius, static_cast<int>(image.height) - 2);
            for (int y = std::max(cy - radius, 1); y <= endY; ++y)
            {
                for (auto& r : rotations)
                {
                    r.offsetX = r.sine * (y - point.y);
                    r.offsetY = r.cosine * (y - point.y);
                }
                for (int x = std::max(cx - radius, 1); x <= endX; ++x)
                {
                    double magnitude = -1, direction = 0;
                    for (std::size_t i = 0; i < Count; ++i)
                    {
                        const auto& r = rotations[i];
                        const auto rx = (r.cosine * (x - point.x) + r.offsetX) / cell;
                        const auto ry = (-r.sine * (x - point.x) + r.offsetY) / cell;
                        const double xb = rx + 1.5, yb = ry + 1.5;
                        if (xb <= -1 || xb >= 4 || yb <= -1 || yb >= 4) continue;
                        if (magnitude < 0)
                        {
                            const double gx = image.at(x + 1, y) - image.at(x - 1, y);
                            const double gy = image.at(x, y + 1) - image.at(x, y - 1);
                            magnitude = length(gx, gy);
                            direction = std::atan2(gy, gx);
                        }
                        vote(bins[i], points[i].orientation, rx, ry, xb, yb, magnitude, direction);
                    }
                }
            }
            for (std::size_t i = 0; i < Count; ++i) out[i] = normalizeDescriptor(bins[i], root);
        }
    } // namespace

    void describe(const detail::GrayView& image, const Candidate& point, std::span<const Keypoint> angles,
                  bool root, std::span<SiftDescriptor> out)
    {
        std::size_t i = 0;
        for (; i + 1 < angles.size(); i += 2)
            describeGroup<2>(image, point, angles.data() + i, root, out.data() + i);
        if (i < angles.size()) describeGroup<1>(image, point, angles.data() + i, root, out.data() + i);
    }
} // namespace plamatch::sift_detail
