#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

#include "common.h"
#include "geometry_fit.h"

namespace plamatch
{
    namespace
    {
        using namespace geometry_detail;

        bool validCamera(const std::optional<CameraIntrinsics>& camera)
        {
            return camera && camera->fx > 0 && camera->fy > 0 && std::isfinite(camera->fx) &&
                   std::isfinite(camera->fy) && std::isfinite(camera->cx) && std::isfinite(camera->cy);
        }

        std::size_t validate(const GeometryOptions& options)
        {
            if (!(options.threshold > 0 && std::isfinite(options.threshold * options.threshold)) ||
                !(options.confidence > 0 && options.confidence < 1) || !options.maxIterations)
                throw std::invalid_argument("invalid RANSAC threshold, confidence or iteration limit");
            switch (options.model)
            {
            case GeometryModel::Homography:
                return 4;
            case GeometryModel::Essential:
                if (!validCamera(options.firstCamera) || !validCamera(options.secondCamera))
                    throw std::invalid_argument("essential matrix requires two valid camera intrinsics");
                return 8;
            case GeometryModel::Fundamental:
                return 8;
            default:
                throw std::invalid_argument("unknown geometry model");
            }
        }

        struct Consensus
        {
            Matrix matrix{};
            std::vector<std::size_t> rows;
            double cost = 0;
        };

        bool improve(std::span<const Pair> points, std::span<const std::size_t> sample,
                     const GeometryOptions& options, Consensus& best)
        {
            const auto model = fit(points, sample, options);
            if (!model)
                return false;
            Consensus candidate;
            candidate.matrix = model->matrix;
            const double limit = options.threshold * options.threshold;
            for (std::size_t i = 0; i < points.size(); ++i)
            {
                const auto error = squaredError(model->pixelMatrix, points[i], options.model);
                if (error <= limit)
                {
                    candidate.rows.push_back(i);
                    candidate.cost += error;
                }
                if (candidate.rows.size() + points.size() - i - 1 < best.rows.size())
                    return false;
            }
            if (candidate.rows.size() < best.rows.size() ||
                (candidate.rows.size() == best.rows.size() && candidate.cost >= best.cost))
                return false;
            best = std::move(candidate);
            return true;
        }

        // Partial Fisher-Yates sampling without replacement; pool order is irrelevant.
        std::span<const std::size_t> draw(std::vector<std::size_t>& pool, std::size_t count, std::mt19937& rng)
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                std::uniform_int_distribution<std::size_t> pick(i, pool.size() - 1);
                std::swap(pool[i], pool[pick(rng)]);
            }
            return {pool.data(), count};
        }

        void optimize(std::span<const Pair> points, const GeometryOptions& options, std::size_t minimum,
                      Consensus& best, std::mt19937& rng)
        {
            auto pool = best.rows;
            if (pool.size() > 2 * minimum)
            {
                for (int i = 0; i < 4; ++i)
                    improve(points, draw(pool, 2 * minimum, rng), options, best);
            }
            for (int i = 0; i < 4; ++i)
                if (!improve(points, best.rows, options, best))
                    break;
        }

        // Exact probability for a draw without replacement from the current consensus.
        std::size_t iterationLimit(std::size_t count, std::size_t support, std::size_t minimum,
                                   const GeometryOptions& options)
        {
            if (support == count)
                return 1;
            double probability = 1;
            for (std::size_t i = 0; i < minimum; ++i)
                probability *= double(support - i) / double(count - i);
            const double required = std::ceil(std::log1p(-options.confidence) / std::log1p(-probability));
            if (required >= double(options.maxIterations))
                return options.maxIterations;
            return std::max<std::size_t>(1, static_cast<std::size_t>(required));
        }
    }

    GeometryResult verifyGeometry(std::span<const Keypoint> first, std::span<const Keypoint> second,
                                  std::span<const Match> matches, const GeometryOptions& options)
    {
        const ExecutionOptions execution{Execution::Cpu, options.cancellation};
        detail::checkCancelled(execution);
        const auto minimum = validate(options);
        const auto indices = detail::uniqueDetectorIndices(first, second, matches);
        GeometryResult result;
        result.candidateCount = indices.size();
        std::vector<geometry_detail::Pair> points;
        points.reserve(indices.size());
        for (const auto index : indices)
        {
            const auto& m = matches[index];
            const auto& a = first[m.first];
            const auto& b = second[m.second];
            if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(b.x) || !std::isfinite(b.y))
                throw std::invalid_argument("non-finite coordinates in geometry input");
            points.push_back({{a.x, a.y}, {b.x, b.y}});
        }
        const auto required = std::max(minimum, options.minInliers);
        if (points.size() < required)
            return result;

        std::mt19937 rng(options.seed);
        std::vector<std::size_t> pool(points.size());
        std::iota(pool.begin(), pool.end(), std::size_t{0});
        Consensus best;
        std::size_t limit = options.maxIterations;
        while (result.iterations < limit)
        {
            detail::checkCancelled(execution);
            ++result.iterations;
            if (!improve(points, draw(pool, minimum, rng), options, best) || best.rows.size() < minimum)
                continue;
            if (options.localOptimization && best.rows.size() > minimum)
                optimize(points, options, minimum, best, rng);
            limit = iterationLimit(points.size(), best.rows.size(), minimum, options);
        }
        if (best.rows.size() < required)
            return result;
        result.success = true;
        result.matrix = best.matrix;
        for (auto row : best.rows)
        {
            result.inputIndices.push_back(indices[row]);
            result.inliers.push_back(matches[indices[row]]);
        }
        return result;
    }
} // namespace plamatch
