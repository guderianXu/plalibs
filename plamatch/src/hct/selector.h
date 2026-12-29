#pragma once
#include <algorithm>
#include <cmath>

#include "internal.h"
namespace plamatch::hct_detail
{
    // Equal rank does not imply equal descriptor. Use one explicit partition
    // order on every platform when orientation is omitted from the ranking.
    template <typename Iterator, typename Less>
    void rankPositions(Iterator first, Iterator end, const Less& less, int budget)
    {
        if (end - first <= 16 || budget == 0)
        {
            std::stable_sort(first, end, less);
            return;
        }
        const auto a = first + 1, b = first + (end - first) / 2, c = end - 1;
        const auto pivot = less(*a, *b)
            ? (less(*b, *c) ? b : (less(*a, *c) ? c : a))
            : (less(*a, *c) ? a : (less(*b, *c) ? c : b));
        std::iter_swap(first, pivot);
        auto left = first + 1, right = end - 1;
        for (;;)
        {
            while (less(*left, *first)) ++left;
            while (less(*first, *right)) --right;
            if (left >= right)
                break;
            std::iter_swap(left++, right--);
        }
        rankPositions(first, left, less, budget - 1);
        rankPositions(left, end, less, budget - 1);
    }

    template <typename Point, typename Geometry>
    std::vector<Point> spatial_select_exact(const std::vector<Point>& points,
                                            std::size_t response_quota,
                                            std::size_t scale_quota,
                                            std::size_t width,
                                            std::size_t height,
                                            Geometry geometry, bool rankByPosition = false)
    {
        const std::size_t limit = response_quota + scale_quota;
        if (limit == 0 || points.size() <= limit)
            return points;

        // sub_26843C0: floor(sqrt(limit / 8)), with a minimum of one.  The
        // following guard is literal from sub_2687810 (normally a no-op after the
        // floor conversion).  Thus 40,000 points use 70x70 cells and the generic
        // 2,048-point stream uses 16x16 cells.
        std::size_t side =
            std::max<std::size_t>(1, static_cast<std::size_t>(std::sqrt(static_cast<double>(limit) * 0.125)));
        while (side * side > limit)
            side >>= 1;
        const std::size_t cell_count = side * side;

        struct RankedPoint
        {
            float primary = 0.0F;
            float secondary = 0.0F;
            std::size_t index = 0;
        };
        std::vector<std::vector<RankedPoint>> response_bins(cell_count);
        std::vector<std::vector<RankedPoint>> scale_bins(scale_quota && response_quota ? cell_count : 0);
        // In the single-quota Guided passes, only build and rank the active bins.
        auto& scale_ranks = response_quota ? scale_bins : response_bins;
        for (std::size_t index = 0; index < points.size(); ++index)
        {
            const auto [x, y, scale, response] = geometry(points[index]);
            // sub_2685190 performs every operation in binary32 and truncates the
            // final quotient toward zero.
            const int cell_x =
                static_cast<int>((static_cast<float>(x) * static_cast<float>(side)) / static_cast<float>(width));
            const int cell_y =
                static_cast<int>((static_cast<float>(y) * static_cast<float>(side)) / static_cast<float>(height));
            if (cell_x < 0 || cell_y < 0 || cell_x >= static_cast<int>(side) || cell_y >= static_cast<int>(side))
                continue;
            const std::size_t cell = static_cast<std::size_t>(cell_y) * side + static_cast<std::size_t>(cell_x);
            if (response_quota) response_bins[cell].push_back({response, scale, index});
            if (scale_quota) scale_ranks[cell].push_back({scale, response, index});
        }
        const auto rank_less = [&](const RankedPoint& left, const RankedPoint& right)
        {
            if (left.primary != right.primary)
                return left.primary < right.primary;
            if (left.secondary != right.secondary)
                return left.secondary < right.secondary;
            // sub_2689260 does not use the input position as its final tie break.
            // After the two 16-byte rank-record floats it dereferences the source
            // 36-byte keypoint and compares +32,+24,+28,+4,+0,+8,+12,+16,+20.
            // Using index here happened to replay a captured target input exactly,
            // but selected different direction rows as soon as GOMP permuted its
            // twenty orientation chunks.
            const Point& left_point = points[left.index];
            const Point& right_point = points[right.index];
            // Guided selection ranks position records after polarity partition.
            // Orientation variants of a detection have the same ranking key.
            if (rankByPosition)
            {
                if (left_point.x != right_point.x)
                    return left_point.x < right_point.x;
                return left_point.y < right_point.y;
            }
            const auto tie_less = [](const auto& a, const auto& b) -> int
            {
                if (a < b)
                    return -1;
                if (b < a)
                    return 1;
                return 0;
            };
            int order = tie_less(left_point.laplacian_sign > 0 ? 1 : 0, right_point.laplacian_sign > 0 ? 1 : 0);
            if (order != 0)
                return order < 0;
            order = tie_less(left_point.octave, right_point.octave);
            if (order != 0)
                return order < 0;
            order = tie_less(left_point.level, right_point.level);
            if (order != 0)
                return order < 0;
            order = tie_less(left_point.y, right_point.y);
            if (order != 0)
                return order < 0;
            order = tie_less(left_point.x, right_point.x);
            if (order != 0)
                return order < 0;
            // Selector record +8 is z and is zero for every photo keypoint.
            order = tie_less(left_point.scale, right_point.scale);
            if (order != 0)
                return order < 0;
            if constexpr (std::is_same_v<Point, Row>)
            {
                order = tie_less(left_point.orientation, right_point.orientation);
                if (order != 0)
                    return order < 0;
            }
            order = tie_less(left_point.response, right_point.response);
            if (order != 0)
                return order < 0;
            return false;
        };
        for (std::size_t cell = 0; cell < cell_count; ++cell)
        {
            const auto rank = [&](auto& bin)
            {
                if (rankByPosition)
                    rankPositions(bin.begin(), bin.end(), rank_less, 64);
                else
                    std::sort(bin.begin(), bin.end(), rank_less);
            };
            if (response_quota) rank(response_bins[cell]);
            if (scale_quota) rank(scale_ranks[cell]);
        }

        // sub_26846F0 water-fills one common per-cell cap, then assigns the
        // residual one-by-one in original cell order.
        std::vector<std::size_t> sorted_counts;
        sorted_counts.reserve(cell_count);
        for (const auto& bin : response_bins)
            sorted_counts.push_back(bin.size());
        std::sort(sorted_counts.begin(), sorted_counts.end());
        std::size_t cap = 0;
        std::size_t consumed = 0;
        for (std::size_t cell = 0; cell < cell_count; ++cell)
        {
            const std::size_t remaining = cell_count - cell;
            if (consumed + remaining * sorted_counts[cell] > limit)
            {
                cap = (limit - consumed) / remaining;
                break;
            }
            consumed += sorted_counts[cell];
            cap = sorted_counts[cell];
        }
        std::vector<std::size_t> quotas(cell_count, 0);
        std::size_t assigned = 0;
        for (std::size_t cell = 0; cell < cell_count; ++cell)
        {
            quotas[cell] = std::min(cap, response_bins[cell].size());
            assigned += quotas[cell];
        }
        for (std::size_t cell = 0; assigned < limit && cell < cell_count; ++cell)
        {
            if (quotas[cell] < response_bins[cell].size())
            {
                ++quotas[cell];
                ++assigned;
            }
        }

        std::vector<unsigned char> selected(points.size(), 0);
        const float response_fraction = static_cast<float>(response_quota) / static_cast<float>(limit);
        for (std::size_t cell = 0; cell < cell_count; ++cell)
        {
            const std::size_t response_count =
                static_cast<std::size_t>(static_cast<float>(quotas[cell]) * response_fraction);
            std::size_t remaining_response = response_count;
            for (auto it = response_bins[cell].rbegin(); it != response_bins[cell].rend() && remaining_response != 0;
                 ++it)
            {
                if (selected[it->index] == 0)
                {
                    selected[it->index] = 1;
                    --remaining_response;
                }
            }
            std::size_t remaining_scale = quotas[cell] - response_count;
            if (!remaining_scale) continue;
            for (auto it = scale_ranks[cell].rbegin(); it != scale_ranks[cell].rend() && remaining_scale != 0; ++it)
            {
                if (selected[it->index] == 0)
                {
                    selected[it->index] = 1;
                    --remaining_scale;
                }
            }
        }

        // sub_26CEE20 copies selected records in their original input order.
        std::vector<Point> result;
        result.reserve(std::min(limit, points.size()));
        for (std::size_t index = 0; index < points.size(); ++index)
            if (selected[index] != 0)
                result.push_back(points[index]);
        return result;
    }

} // namespace plamatch::hct_detail
