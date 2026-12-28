#pragma once

#include "internal.h"

namespace plamatch::sift_detail
{
    using Kernels = std::vector<std::vector<float>>;

    // A tile owns its seed rectangle, including points that refine outside it.
    // Gaussian rows are addressed by octave y, even when the buffer wraps.
    struct Tile
    {
        static constexpr int levels = 6, maxRadius = 16, maxDelay = 64;
        // X is local to the tile and needs the detector border. Y stays in
        // octave coordinates, so the outermost Hessian sample is just one
        // row beyond the maximum displacement.
        static constexpr int verticalHalo = refinementTravel + 1;
        static constexpr int shortHalo = 18;
        static constexpr std::size_t shortRows = 80, shortMargin = 64;
        static constexpr std::size_t compactRows = 128, maxRows = 2 * verticalHalo + maxDelay + 1;
        static constexpr int origin = 0;

        std::size_t columns, imageHeight, pitch;
        int left;
        float* storage;

        std::size_t width() const { return columns; }
        std::size_t height() const { return imageHeight; }
    };

    struct RefinementWindow
    {
        int begin, end;
        bool retry = false;
    };

    // Choose the depth once per tile, outside the extremum and refinement loops.
    template<std::size_t Depth>
    struct RollingTile : Tile
    {
        static constexpr int halo = Depth == shortRows ? shortHalo : verticalHalo;
        RefinementWindow* window = nullptr;

        bool covers(int x, int y, int seedY) const
        {
            if constexpr (Depth == shortRows)
            {
                if (x < window->begin || x >= window->end || y - seedY <= -halo || y - seedY >= halo)
                {
                    window->retry = true;
                    return false;
                }
            }
            return true;
        }

        float* row(int level, int y) const
        {
            return storage + (level * Depth + static_cast<std::size_t>(y) % Depth) * pitch;
        }
        void detectRow(int y, int begin, int end, const SiftOptions& options,
                       std::span<std::vector<Candidate>, 3> found) const;
    };

    struct TilePlan
    {
        std::size_t workers = 0, stride = 0, margin = 0, depth = 0;
        std::size_t space() const { return workers * stride; }
    };

    TilePlan planTiles(std::size_t w, std::size_t h, std::size_t budget, bool decimate, const Kernels& kernels);
    Detections detectTiles(TilePlan plan, detail::GrayView input, bool decimate, const Kernels& kernels,
                           const SiftOptions& options, detail::CpuTeam team, float* retained, float* temporary);
} // namespace plamatch::sift_detail
