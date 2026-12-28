#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>

#include "../src/sift/internal.h"

namespace
{
    using namespace plamatch;
    namespace sd = sift_detail;
    constexpr double pi = std::numbers::pi, tau = 2 * pi;

    // Scalar reference: evaluate every gradient, keep all boundary checks and
    // accumulate each orientation independently in the original raster order.
    template<class F>
    void visit(const GrayImage& a, const sd::Candidate& p, int r, const F& apply)
    {
        const int cx = int(std::round(p.x)), cy = int(std::round(p.y));
        for (int y = std::max(1, cy - r); y <= std::min(int(a.height) - 2, cy + r); ++y)
            for (int x = std::max(1, cx - r); x <= std::min(int(a.width) - 2, cx + r); ++x)
            {
                const double u = a.at(x + 1, y) - a.at(x - 1, y);
                const double v = a.at(x, y + 1) - a.at(x, y - 1);
                apply(x, y, std::hypot(u, v), std::atan2(v, u));
            }
    }

    std::vector<double> orientations(const GrayImage& a, const sd::Candidate& p)
    {
        std::array<double, 36> h{};
        const double sigma = 1.5 * p.scale;
        visit(a, p, int(std::round(3 * sigma)), [&](int x, int y, double m, double angle)
        {
            const int dx = x - int(std::round(p.x)), dy = y - int(std::round(p.y));
            h[int(std::round(36 * (angle + pi) / tau)) % 36] +=
                m * std::exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
        });
        for (int pass = 0; pass < 6; ++pass)
        {
            const auto prev = h;
            for (int j = 0; j < 36; ++j) h[j] = (prev[(j + 35) % 36] + prev[j] + prev[(j + 1) % 36]) / 3;
        }
        std::vector<double> angles;
        const auto threshold = 0.8 * *std::max_element(h.begin(), h.end());
        for (int j = 0; j < 36; ++j)
        {
            const double l = h[(j + 35) % 36], m = h[j], r = h[(j + 1) % 36];
            if (m > 0 && m >= threshold && m > l && m > r)
                angles.push_back((j + 0.5 * (l - r) / (l - 2 * m + r)) * tau / 36 - pi);
        }
        return angles;
    }

    SiftDescriptor descriptor(const GrayImage& a, const sd::Candidate& p, double angle, bool root)
    {
        const double c = std::cos(angle), s = std::sin(angle), cell = 3 * p.scale;
        std::array<double, 128> h{};
        visit(a, p, int(std::round(cell * std::sqrt(2.) * 2.5)), [&](int x, int y, double m, double dir)
        {
            const double u = (c * (x - p.x) + s * (y - p.y)) / cell;
            const double v = (-s * (x - p.x) + c * (y - p.y)) / cell;
            const double xb = u + 1.5, yb = v + 1.5;
            if (xb <= -1 || xb >= 4 || yb <= -1 || yb >= 4) return;
            double ob = (dir - angle) * 8 / tau;
            ob -= std::floor(ob / 8) * 8;
            m *= std::exp(-(u * u + v * v) / 8);
            const int ix = int(std::floor(xb)), iy = int(std::floor(yb)), io = int(std::floor(ob));
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 2; ++i)
                    for (int k = 0; k < 2; ++k)
                    {
                        if (ix + i < 0 || ix + i >= 4 || iy + j < 0 || iy + j >= 4) continue;
                        const double wx = i ? xb - ix : 1 - (xb - ix);
                        const double wy = j ? yb - iy : 1 - (yb - iy);
                        const double wo = k ? ob - io : 1 - (ob - io);
                        h[((iy + j) * 4 + ix + i) * 8 + (io + k) % 8] += m * wx * wy * wo;
                    }
        });
        for (int pass = 0; pass < 2; ++pass)
        {
            double sum = 0;
            for (double v : h) sum += v * v;
            if (sum > 0) for (double& v : h) v /= std::sqrt(sum);
            if (!pass) for (double& v : h) v = std::min(v, 0.2);
        }
        const double sum = std::accumulate(h.begin(), h.end(), 0.);
        SiftDescriptor out{};
        for (std::size_t i = 0; i < h.size(); ++i)
            out[i] = static_cast<float>(root && sum > 0 ? std::sqrt(h[i] / sum) : h[i]);
        return out;
    }

    void check(const GrayImage& a, const sd::Candidate& p)
    {
        auto expected = orientations(a, p);
        auto peaks = sd::orientations(a, p);
        if (expected.size() != peaks.count || !std::equal(expected.begin(), expected.end(), peaks.angles.begin()))
            throw std::runtime_error("SIFT peak angle changed");
        // Also exercise a partial last group, a zero-vector window and both
        // sides of the circular seam regardless of the number of actual peaks.
        expected.insert(expected.end(), {-pi - 0.04, -pi, -pi / 2, 0., pi / 4, pi - 0.04});
        std::vector<Keypoint> rows(expected.size());
        std::vector<SiftDescriptor> out(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i].orientation = expected[i];
        for (bool root : {false, true})
        {
            sd::describe(a, p, rows, root, out);
            for (std::size_t i = 0; i < rows.size(); ++i)
                if (descriptor(a, p, expected[i], root) != out[i])
                    throw std::runtime_error("SIFT histogram vote or normalization changed");
        }
    }
}

int main()
{
    try
    {
        GrayImage a{111, 105, std::vector<float>(111 * 105)};
        check(a, {54.5, 51.2, 2.0});
        std::mt19937 random(150);
        for (float& x : a.gray) x = float(random() % 100000) / 100000;
        for (double scale : {0.8, 1.5, 2.05, 3.55, 4.8, 11.31})
        {
            check(a, {53.9, 51.2, scale});
            check(a, {4.51, 99.43, scale});
            check(a, {105.12, 5., scale});
        }
        // All half-bin boundaries, including exactly equal absolute gradients.
        for (int k = 0; k < 36; ++k)
        {
            const double angle = (k + 0.5) * tau / 36 - pi;
            for (int y = 0; y < int(a.height); ++y)
                for (int x = 0; x < int(a.width); ++x)
                    a.at(x, y) = float(0.5 + (std::cos(angle) * x + std::sin(angle) * y) / 512.);
            check(a, {55.25, 51.99, 2.35});
        }
        std::cout << "Exact SIFT and RootSIFT angle and histogram checks passed\n";
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
