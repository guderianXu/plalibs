#include "p3p.hpp"
#include "../geometry/real_roots.hpp"
#include "plasfm/components/sim3_fit.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace plasfm::registration::detail
{
namespace
{

double dot(const placamera::Vector3& a, const placamera::Vector3& b)
{
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

double distanceSquared(const CalibratedObservation& a, const CalibratedObservation& b)
{
    double sum = 0.0;
    for (std::size_t i = 0; i < 3; ++i)
    {
        const double d = a.measurement->point.position[i] - b.measurement->point.position[i];
        sum += d * d;
    }
    return sum;
}

} // namespace

std::vector<placamera::Pose> solveP3P(std::array<CalibratedObservation, 3> sample)
{
    // Use the longest object-space edge as the denominator of the two
    // distance ratios. Repeated points and collinear triangles cannot fix R.
    if (distanceSquared(sample[0], sample[2]) > distanceSquared(sample[0], sample[1]))
        std::swap(sample[1], sample[2]);
    if (distanceSquared(sample[1], sample[2]) > distanceSquared(sample[0], sample[1]))
        std::swap(sample[0], sample[2]);
    const double edge = distanceSquared(sample[0], sample[1]);
    if (!(edge > 0.0) || !std::isfinite(edge))
        return {};
    const double b = distanceSquared(sample[0], sample[2]) / edge;
    const double c = distanceSquared(sample[1], sample[2]) / edge;
    const double along = (1.0 + b - c) * 0.5;
    if (!(b - along * along > 1.0e-12))
        return {};

    const double u = dot(sample[0].bearing, sample[1].bearing);
    const double v = dot(sample[0].bearing, sample[2].bearing);
    const double w = dot(sample[1].bearing, sample[2].bearing);
    if (std::max({u, v, w}) >= 1.0 - 1.0e-8)
        return {};

    // With unit rays and range ratios x = r1/r0, y = r2/r0 the three
    // cosine laws give D = 1 - 2ux + x^2, y^2 - 2vy + 1 - bD = 0
    // and L(x)y = N(x). Eliminate y without dividing by a small L.
    const std::array<double, 3> n{1.0 + c - b, -2.0 * u * (c - b), c - b - 1.0};
    const std::array<double, 2> l{2.0 * v, -2.0 * w};
    const std::array<double, 3> constant{1.0 - b, 2.0 * u * b, -b};
    std::vector<double> quartic(5, 0.0);
    for (std::size_t i = 0; i < n.size(); ++i)
    {
        for (std::size_t j = 0; j < n.size(); ++j)
            quartic[i + j] += n[i] * n[j];
        for (std::size_t j = 0; j < l.size(); ++j)
        {
            quartic[i + j] -= 2.0 * v * n[i] * l[j];
            for (std::size_t k = 0; k < l.size(); ++k)
                quartic[i + j + k] += constant[i] * l[j] * l[k];
        }
    }

    std::vector<placamera::Pose> poses;
    for (double x : geometry::detail::realRoots(std::move(quartic)))
    {
        const double d = 1.0 - 2.0 * u * x + x * x;
        const double discriminant = v * v - 1.0 + b * d;
        if (!(x > 0.0 && d > 0.0 && discriminant >= -1.0e-12))
            continue;
        const double delta = std::sqrt(std::max(0.0, discriminant));
        for (double y : {v - delta, v + delta})
        {
            if (!(y > 0.0) || std::abs(x * x + y * y - 2.0 * w * x * y - c * d) > 1.0e-6 * d)
                continue;
            const double r = std::sqrt(edge / d);
            const std::array<double, 3> ranges{r, x * r, y * r};
            std::vector<components::SimilarityCorrespondence> pairs;
            pairs.reserve(3);
            for (std::size_t i = 0; i < 3; ++i)
            {
                auto local = sample[i].bearing;
                for (double& entry : local)
                    entry *= ranges[i];
                const auto& observation = *sample[i].measurement;
                pairs.push_back({observation.trackId, local, observation.point.position});
            }
            // Recover camera-to-world orientation and origin. A valid
            // distance solution must already be metric in the current gauge.
            const auto fit = components::fitSimilarity(pairs);
            if (!fit.succeeded || std::abs(fit.transform.scale - 1.0) > 1.0e-5)
                continue;
            try
            {
                poses.push_back(placamera::Pose::create(sample[0].measurement->point.frame,
                    fit.transform.translation, fit.transform.rotation));
            }
            catch (const placamera::CameraValidationError& error)
            {
                if (error.code() != placamera::CameraErrorCode::InvalidPose)
                    throw;
            }
        }
    }
    return poses;
}

} // namespace plasfm::registration::detail
