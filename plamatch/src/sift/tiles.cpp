#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>

#include "tiles.h"
#include "../gaussian_row.h"
#include "../parallel_rows.h"

#if defined(PLAMATCH_X86_SIMD)
namespace plamatch::sift_detail
{
    namespace
    {
        // Only the horizontal taps read past a tile. One cache line on each
        // side covers the largest supported radius and keeps rows aligned.
        constexpr std::size_t tileWidth = 256, padding = Tile::maxRadius;

        std::size_t pitchFor(std::size_t margin)
        {
            return tileWidth + 2 * (margin + padding);
        }

        // Each level consumes one row from the preceding level per tick. Its
        // vertical pass trails the horizontal one by exactly its own radius.
        struct Filter
        {
            int radius, delay;
            const float* weights;
            // Two copies of the pointer table make the vertical window
            // contiguous even when the horizontal ring wraps.
            float* ring[2 * (2 * Tile::maxRadius + 1)];

            void horizontal(int y, std::size_t columns, float* input) const
            {
                const float* taps[2 * Tile::maxRadius + 1];
                taps[0] = input;
                for (int k = 1; k <= radius; ++k)
                {
                    taps[2 * k - 1] = input - k;
                    taps[2 * k] = input + k;
                }
                std::fill_n(input - radius, radius, input[0]);
                std::fill_n(input + columns, radius, input[columns - 1]);
                detail::convolveRow512<false>(columns, taps, weights, radius, ring[y % (2 * radius + 1)]);
            }

            void vertical(int y, int height, std::size_t columns, float* output) const
            {
                const auto* center = ring + (y + radius + 1) % (2 * radius + 1) + radius;
                const float* taps[2 * Tile::maxRadius + 1];
                taps[0] = center[0];
                for (int k = 1; k <= radius; ++k)
                {
                    taps[2 * k - 1] = center[-std::min(k, y)];
                    taps[2 * k] = center[std::min(k, height - 1 - y)];
                }
                detail::convolveRow512<false>(columns, taps, weights, radius, output);
            }
        };

        // The first octave visits every input pixel. Check the samples when
        // filling the first horizontal window, before the filter can use them.
        PLAMATCH_AVX512 void inputRow(const float* src, std::size_t width, float* dst)
        {
            const auto zero = _mm512_setzero_ps(), one = _mm512_set1_ps(1.f);
            __mmask16 valid = 0xffff;
            std::size_t x = 0;
            for (; x + 16 <= width; x += 16)
            {
                const auto v = _mm512_loadu_ps(src + x);
                valid &= _mm512_cmp_ps_mask(v, zero, _CMP_GE_OQ) & _mm512_cmp_ps_mask(v, one, _CMP_LE_OQ);
                _mm512_storeu_ps(dst + x, v);
            }
            if (x < width)
            {
                const auto mask = static_cast<__mmask16>((1U << (width - x)) - 1);
                const auto v = _mm512_maskz_loadu_ps(mask, src + x);
                valid &= _mm512_cmp_ps_mask(v, zero, _CMP_GE_OQ) & _mm512_cmp_ps_mask(v, one, _CMP_LE_OQ);
                _mm512_mask_storeu_ps(dst + x, mask, v);
            }
            if (valid != 0xffff) throw std::invalid_argument("grayscale values must be finite and in [0,1]");
        }

        // Orientations and descriptors will use these rows only after the
        // octave is complete. Stream full cache lines and leave the tile hot.
        PLAMATCH_AVX512 void retain(const float* src, std::size_t count, float* dst)
        {
            while (count && (reinterpret_cast<std::uintptr_t>(dst) & 63))
            {
                *dst++ = *src++;
                --count;
            }
            for (; count >= 16; count -= 16, src += 16, dst += 16)
                _mm512_stream_ps(dst, _mm512_loadu_ps(src));
            std::copy_n(src, count, dst);
        }

        struct Rectangle
        {
            std::size_t x, width;
            int first, end;
        };

        template<std::size_t Depth>
        void processTile(Rectangle core, const RollingTile<Depth>& tile, detail::GrayView input, bool decimate,
                         const Filter* filters, float* raw, float* retained, const SiftOptions& options,
                         std::span<std::vector<Candidate>, 3> found)
        {
            const auto w = decimate ? (input.width + 1) / 2 : input.width;
            const int h = static_cast<int>(tile.height());
            const auto left = core.x - tile.left;
            const auto step = decimate ? 2 : 1;
            const auto* src = input.gray.data() + step * tile.left;
            const auto startX = static_cast<int>(std::max<std::size_t>(border, core.x)) - tile.left;
            const auto endX = static_cast<int>(std::min(w - border, core.x + core.width)) - tile.left;
            const int startY = std::max(0, core.first - tile.halo);
            const int endY = std::min(h, core.end + tile.halo);
            const int delay = filters[Tile::levels - 1].delay;
            int seed = std::max(border, core.first);
            const int finish = std::min(h - border, core.end);

            // The first input rows warm the rings. Ticks beyond the bottom
            // drain pending vertical passes using the clamped last image row.
            for (int t = std::max(0, startY - delay); t < endY + delay; ++t)
            {
                detail::checkCancelled(options.execution);
                auto* line = decimate ? tile.row(0, t) : raw;
                if (t < h)
                {
                    const auto* row = src + step * t * input.width;
                    if (decimate)
                        for (std::size_t x = 0; x < tile.width(); ++x) line[x] = row[2 * x];
                    else
                        inputRow(row, tile.width(), line);
                }

                int y = t;
                for (int l = decimate ? 1 : 0; l < Tile::levels; ++l)
                {
                    const auto& filter = filters[l];
                    if (y < h) filter.horizontal(y, tile.width(), line);
                    y -= filter.radius;
                    // Earlier levels must supply the halo for every remaining pass.
                    if (y < 0 || y < startY - (delay - filter.delay)) break;
                    if (y >= h) continue;
                    line = tile.row(l, y);
                    filter.vertical(y, h, tile.width(), line);
                    if (l >= 1 && l <= 3 && y >= core.first && y < core.end)
                        retain(line + left, core.width, retained + ((l - 1) * tile.height() + y) * w + core.x);
                }

                // Do not refine a seed until the last level covers its entire window.
                if (seed < finish && t >= seed + delay + tile.halo)
                {
                    tile.detectRow(seed++, startX, endX, options, found);
                    if constexpr (Depth == Tile::shortRows)
                        if (tile.window->retry) return;
                }
            }
            // The true bottom edge may leave fewer than verticalHalo rows ahead.
            while (seed < finish) tile.detectRow(seed++, startX, endX, options, found);
        }
    } // namespace

    TilePlan planTiles(std::size_t w, std::size_t h, std::size_t budget, bool decimate, const Kernels& kernels)
    {
        if (kernels.size() != Tile::levels || w < 768 || h < 512 || w * h < 2 * 1024 * 1024 ||
            !detail::cpuFeatures().avx512)
            return {};
        std::size_t delay = 0, rows = 1; // one input row in addition to all horizontal rings
        for (std::size_t l = decimate ? 1 : 0; l < kernels.size(); ++l)
        {
            const auto radius = kernels[l].size() - 1;
            if (radius > Tile::maxRadius) return {};
            delay += radius;
            rows += 2 * radius + 1;
        }
        if (delay > Tile::maxDelay) return {};
        // Clamping at an artificial tile edge cannot affect any sampled pixel:
        // allow the sum of all radii in addition to the refinement halo.
        const auto margin = (delay + detectionHalo + 31) / 32 * 32;
        // At detection the newest level-0 row is ahead of the last level
        // by lag rows. The inclusive refinement window adds 2 * halo + 1.
        // For sigma 1.6 the total is 43 + 83 = 126 rows in every octave.
        const auto lag = delay - (decimate ? 0 : kernels[0].size() - 1);
        const auto required = lag + 2 * Tile::verticalHalo + 1;
        const auto depth = required <= Tile::compactRows ? Tile::compactRows : Tile::maxRows;
        const auto stride = (rows + Tile::levels * depth) * pitchFor(margin);
        const auto columns = (w + tileWidth - 1) / tileWidth;
        const auto workers = std::min<std::size_t>({16, std::thread::hardware_concurrency(),
                                                    columns * h / 256, budget / stride});
        return {workers, stride, margin, depth};
    }

    Detections detectTiles(TilePlan plan, detail::GrayView input, bool decimate, const Kernels& kernels,
                           const SiftOptions& options, detail::CpuTeam team, float* retained, float* temporary)
    {
        const auto w = decimate ? (input.width + 1) / 2 : input.width;
        const auto h = decimate ? (input.height + 1) / 2 : input.height;
        const auto pitch = pitchFor(plan.margin);
        const auto workers = std::min(team.limit, plan.workers);
        const auto columns = (w + tileWidth - 1) / tileWidth;
        // Keep tasks tall enough to amortize their halos, with extra tasks for
        // workers that finish early on asymmetric CCDs or unevenly textured images.
        const auto bands = std::min(h / 400, (2 * workers + columns - 1) / columns);
        std::atomic<std::size_t> next{0};
        Detections result(3 * workers);
        detail::parallelCpuRows(team, workers, workers, [&](std::size_t worker, std::size_t, std::size_t)
        {
            const detail::StreamFence fence{true};
            auto* buffer = temporary + worker * plan.stride;
            auto* ring = buffer + Tile::levels * plan.depth * pitch;
            Filter filters[Tile::levels];
            int delay = 0;
            for (int l = decimate ? 1 : 0; l < Tile::levels; ++l)
            {
                auto& filter = filters[l];
                filter.weights = kernels[l].data();
                filter.radius = static_cast<int>(kernels[l].size()) - 1;
                delay += filter.radius;
                filter.delay = delay;
                const auto rows = 2 * filter.radius + 1;
                for (int i = 0; i < rows; ++i) filter.ring[i + rows] = filter.ring[i] = ring + i * pitch;
                ring += rows * pitch;
            }
            std::array<std::vector<Candidate>, 3> found;
            const auto lag = delay - (decimate ? 0 : filters[0].radius);
            const bool shortWindow = lag + 2 * Tile::shortHalo + 1 <= static_cast<int>(Tile::shortRows) &&
                                     delay + border <= static_cast<int>(Tile::shortMargin);
            for (;;)
            {
                const auto task = next.fetch_add(1, std::memory_order_relaxed);
                if (task >= columns * bands) break;
                const auto x = task % columns * tileWidth, j = task / columns;
                const auto count = std::min(tileWidth, w - x);
                const Rectangle core{x, count, static_cast<int>(h * j / bands), static_cast<int>(h * (j + 1) / bands)};
                const auto makeTile = [&](std::size_t margin)
                {
                    const auto left = std::min(x, margin), right = std::min(w - x - count, margin);
                    return Tile{left + count + right, h, pitch, static_cast<int>(x - left), buffer + padding};
                };
                const auto process = [&](const auto& view)
                {
                    processTile(core, view, input, decimate, filters, ring + padding, retained, options, found);
                };
                if (shortWindow)
                {
                    // Only the actual image edges can be clamped. At an interior
                    // edge protect all taps plus the Hessian's adjacent pixel.
                    const auto small = makeTile(Tile::shortMargin);
                    const auto guard = std::max(delay + 1, border);
                    const int end = static_cast<int>(small.width());
                    RefinementWindow window{small.left ? guard : -refinementTravel,
                        small.left + end < static_cast<int>(w) ? end - guard : end + refinementTravel};
                    const std::size_t saved[]{found[0].size(), found[1].size(), found[2].size()};
                    process(RollingTile<Tile::shortRows>{small, &window});
                    if (!window.retry) continue;
                    // Replace all output of this tile. The full plan already
                    // reserved space for the full 40 pixels of possible travel.
                    for (std::size_t i = 0; i < found.size(); ++i) found[i].resize(saved[i]);
                }
                const auto tile = makeTile(plan.margin);
                if (plan.depth == Tile::compactRows) process(RollingTile<Tile::compactRows>{tile});
                else process(RollingTile<Tile::maxRows>{tile});
            }
            for (std::size_t i = 0; i < found.size(); ++i) result[i * workers + worker] = std::move(found[i]);
        });
        return result;
    }
} // namespace plamatch::sift_detail
#endif
