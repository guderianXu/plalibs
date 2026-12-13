#include <algorithm>
#include <array>
#include <cmath>

#include "internal.h"

namespace plamatch::sift_detail
{
    namespace
    {
        bool solve(double matrix[3][3], const double gradient[3], std::array<double, 3>& offset)
        {
            double augmented[3][4]{};
            for (int row = 0; row < 3; ++row)
            {
                for (int col = 0; col < 3; ++col)
                {
                    augmented[row][col] = matrix[row][col];
                }
                augmented[row][3] = -gradient[row];
            }
            for (int col = 0; col < 3; ++col)
            {
                int pivot = col;
                for (int row = col + 1; row < 3; ++row)
                {
                    if (std::abs(augmented[row][col]) > std::abs(augmented[pivot][col]))
                    {
                        pivot = row;
                    }
                }
                if (std::abs(augmented[pivot][col]) < 1e-12)
                {
                    return false;
                }
                for (int k = col; k < 4; ++k)
                {
                    std::swap(augmented[pivot][k], augmented[col][k]);
                }
                const double diagonal = augmented[col][col];
                for (int k = col; k < 4; ++k)
                {
                    augmented[col][k] /= diagonal;
                }
                for (int row = 0; row < 3; ++row)
                {
                    if (row == col)
                    {
                        continue;
                    }
                    const double factor = augmented[row][col];
                    for (int k = col; k < 4; ++k)
                    {
                        augmented[row][k] -= factor * augmented[col][k];
                    }
                }
            }
            for (int i = 0; i < 3; ++i)
            {
                offset[i] = augmented[i][3];
            }
            return true;
        }

        bool refine(
            const std::vector<GrayImage>& dog, int x, int y, int level, const SiftOptions& options, Candidate& output)
        {
            std::array<double, 3> offset{};
            double gradient[3]{}, hessian[3][3]{};
            bool converged = false;
            const int width = static_cast<int>(dog[0].width), height = static_cast<int>(dog[0].height);
            for (int iteration = 0; iteration < 5; ++iteration)
            {
                if (x < 5 || y < 5 || x >= width - 5 || y >= height - 5 || level < 1 || level > options.intervals)
                {
                    return false;
                }
                const auto value = [&](int dx, int dy, int dl) { return double(dog[level + dl].at(x + dx, y + dy)); };
                const auto center = value(0, 0, 0);
                gradient[0] = (value(1, 0, 0) - value(-1, 0, 0)) * 0.5;
                gradient[1] = (value(0, 1, 0) - value(0, -1, 0)) * 0.5;
                gradient[2] = (value(0, 0, 1) - value(0, 0, -1)) * 0.5;
                hessian[0][0] = value(1, 0, 0) + value(-1, 0, 0) - 2 * center;
                hessian[1][1] = value(0, 1, 0) + value(0, -1, 0) - 2 * center;
                hessian[2][2] = value(0, 0, 1) + value(0, 0, -1) - 2 * center;
                hessian[0][1] = hessian[1][0] =
                    (value(1, 1, 0) - value(-1, 1, 0) - value(1, -1, 0) + value(-1, -1, 0)) * 0.25;
                hessian[0][2] = hessian[2][0] =
                    (value(1, 0, 1) - value(-1, 0, 1) - value(1, 0, -1) + value(-1, 0, -1)) * 0.25;
                hessian[1][2] = hessian[2][1] =
                    (value(0, 1, 1) - value(0, -1, 1) - value(0, 1, -1) + value(0, -1, -1)) * 0.25;
                if (!solve(hessian, gradient, offset))
                {
                    return false;
                }
                if (std::all_of(offset.begin(), offset.end(), [](double v) { return std::abs(v) < 0.5; }))
                {
                    converged = true;
                    break;
                }
                if (std::any_of(
                        offset.begin(), offset.end(), [](double v) { return !std::isfinite(v) || std::abs(v) > 10; }))
                {
                    return false;
                }
                x += static_cast<int>(std::round(offset[0]));
                y += static_cast<int>(std::round(offset[1]));
                level += static_cast<int>(std::round(offset[2]));
            }
            if (!converged)
            {
                return false;
            }
            const double contrast = dog[level].at(x, y) +
                                    0.5 * (gradient[0] * offset[0] + gradient[1] * offset[1] + gradient[2] * offset[2]);
            const auto det = hessian[0][0] * hessian[1][1] - hessian[0][1] * hessian[0][1];
            const auto trace = hessian[0][0] + hessian[1][1];
            if (std::abs(contrast) * options.intervals < options.contrastThreshold || det <= 0 ||
                trace * trace * options.edgeThreshold >= det * std::pow(options.edgeThreshold + 1, 2))
            {
                return false;
            }
            output = {x + offset[0],
                      y + offset[1],
                      options.sigma * std::exp2((level + offset[2]) / options.intervals),
                      std::abs(contrast),
                      level};
            return true;
        }
    } // namespace

    std::vector<Candidate> detect(const std::vector<GrayImage>& gaussian, const SiftOptions& options)
    {
        std::vector<GrayImage> dog;
        for (std::size_t level = 1; level < gaussian.size(); ++level)
        {
            GrayImage difference{gaussian[0].width, gaussian[0].height, std::vector<float>(gaussian[0].gray.size())};
            for (std::size_t i = 0; i < difference.gray.size(); ++i)
            {
                difference.gray[i] = gaussian[level].gray[i] - gaussian[level - 1].gray[i];
            }
            dog.push_back(std::move(difference));
        }
        std::vector<Candidate> result;
        for (int level = 1; level <= options.intervals; ++level)
        {
            for (int y = 5; y < static_cast<int>(dog[0].height) - 5; ++y)
            {
                detail::checkCancelled(options.execution);
                for (int x = 5; x < static_cast<int>(dog[0].width) - 5; ++x)
                {
                    const float value = dog[level].at(x, y);
                    if (std::abs(value) < 0.5 * options.contrastThreshold / options.intervals)
                    {
                        continue;
                    }
                    bool extremum = true;
                    for (int dl = -1; dl <= 1 && extremum; ++dl)
                    {
                        for (int dy = -1; dy <= 1 && extremum; ++dy)
                        {
                            for (int dx = -1; dx <= 1; ++dx)
                            {
                                if (dl == 0 && dy == 0 && dx == 0)
                                {
                                    continue;
                                }
                                const auto other = dog[level + dl].at(x + dx, y + dy);
                                if (value > 0 ? value <= other : value >= other)
                                {
                                    extremum = false;
                                    break;
                                }
                            }
                        }
                    }
                    Candidate candidate;
                    if (extremum && refine(dog, x, y, level, options, candidate))
                    {
                        result.push_back(candidate);
                    }
                }
            }
        }
        std::sort(result.begin(),
                  result.end(),
                  [](const Candidate& a, const Candidate& b)
                  {
                      if (a.level != b.level)
                      {
                          return a.level < b.level;
                      }
                      return a.y == b.y ? a.x < b.x : a.y < b.y;
                  });
        result.erase(
            std::unique(result.begin(),
                        result.end(),
                        [](const Candidate& a, const Candidate& b)
                        { return a.level == b.level && std::abs(a.x - b.x) < 1e-4 && std::abs(a.y - b.y) < 1e-4; }),
            result.end());
        return result;
    }
} // namespace plamatch::sift_detail
