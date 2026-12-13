#include "output.h"

namespace placv
{
    namespace
    {
        std::size_t product(std::size_t left, std::size_t right)
        {
            if (right != 0 && left > SIZE_MAX / right)
            {
                throw ResourceError("CLAHE tile/table size overflows");
            }
            return left * right;
        }
        std::size_t paddedIndex(std::size_t position, std::size_t size)
        {
            if (position < size)
            {
                return position;
            }
            if (size == 1)
            {
                return 0;
            }
            if (size - 1 > SIZE_MAX / 2)
            {
                throw ResourceError("CLAHE reflected dimension overflows");
            }
            const std::size_t period = 2 * (size - 1);
            const std::size_t coordinate = position % period;
            return coordinate < size ? coordinate : period - coordinate;
        }
        void clipHistogram(std::vector<std::size_t>& counts, std::size_t area, double clip_limit)
        {
            if (clip_limit == 0 || clip_limit >= static_cast<double>(counts.size()))
            {
                return;
            }
            const double scaled = clip_limit / static_cast<double>(counts.size()) * static_cast<double>(area);
            const std::size_t limit =
                scaled >= static_cast<double>(area) ? area : std::max<std::size_t>(1, static_cast<std::size_t>(scaled));
            std::size_t excess = 0;
            for (std::size_t& count : counts)
            {
                if (count > limit)
                {
                    excess += count - limit;
                    count = limit;
                }
            }
            const std::size_t batch = excess / counts.size();
            std::size_t remainder = excess % counts.size();
            for (std::size_t& count : counts)
            {
                count += batch;
            }
            if (remainder != 0)
            {
                const std::size_t step = std::max<std::size_t>(counts.size() / remainder, 1);
                for (std::size_t i = 0; i < counts.size() && remainder != 0; i += step, --remainder)
                {
                    ++counts[i];
                }
            }
        }
    } // namespace

    void
    clahe(ConstImageView source, ImageView destination, double clip_limit, std::size_t tiles_x, std::size_t tiles_y)
    {
        detail::validateHistogram(source);
        detail::finite(clip_limit);
        if (clip_limit < 0 || tiles_x == 0 || tiles_y == 0)
        {
            throw ArgumentError("CLAHE requires nonnegative clipping and positive tile counts");
        }
        detail::validateDestination(destination, source.info());
        detail::disjoint(source, destination);
        const std::size_t tile_width = source.width() / tiles_x + (source.width() % tiles_x != 0 ? 1 : 0);
        const std::size_t tile_height = source.height() / tiles_y + (source.height() % tiles_y != 0 ? 1 : 0);
        static_cast<void>(product(tile_width, tiles_x));
        static_cast<void>(product(tile_height, tiles_y));
        const std::size_t area = product(tile_width, tile_height);
        const std::size_t bins = source.pixelType() == PixelType::UInt8 ? 256 : 65536;
        const std::size_t table_size = product(product(tiles_x, tiles_y), bins);
        std::vector<double> tables(table_size);
        std::vector<std::size_t> counts(bins);
        detail::dispatch(
            source.pixelType(),
            [&]<typename T>() -> void
            {
                for (std::size_t ty = 0; ty < tiles_y; ++ty)
                {
                    for (std::size_t tx = 0; tx < tiles_x; ++tx)
                    {
                        std::fill(counts.begin(), counts.end(), 0);
                        for (std::size_t y = 0; y < tile_height; ++y)
                        {
                            const std::size_t sy = paddedIndex(ty * tile_height + y, source.height());
                            const std::span<const T> row = source.row<T>(sy);
                            for (std::size_t x = 0; x < tile_width; ++x)
                            {
                                const std::size_t sx = paddedIndex(tx * tile_width + x, source.width());
                                ++counts[static_cast<std::size_t>(row[sx])];
                            }
                        }
                        clipHistogram(counts, area, clip_limit);
                        std::size_t prefix = 0;
                        const std::size_t base = (ty * tiles_x + tx) * bins;
                        for (std::size_t i = 0; i < bins; ++i)
                        {
                            prefix += counts[i];
                            tables[base + i] = static_cast<double>(
                                detail::cast<T>(static_cast<double>(prefix) * static_cast<double>(bins - 1) /
                                                static_cast<double>(area)));
                        }
                    }
                }
                for (std::size_t y = 0; y < source.height(); ++y)
                {
                    const double fy = std::clamp(static_cast<double>(y) / static_cast<double>(tile_height) - .5,
                                                 0.0,
                                                 static_cast<double>(tiles_y - 1));
                    const std::size_t top = static_cast<std::size_t>(fy);
                    const std::size_t bottom = std::min(top + 1, tiles_y - 1);
                    const double wy = fy - static_cast<double>(top);
                    const std::span<const T> input = source.row<T>(y);
                    std::span<T> output = destination.row<T>(y);
                    for (std::size_t x = 0; x < source.width(); ++x)
                    {
                        const double fx = std::clamp(static_cast<double>(x) / static_cast<double>(tile_width) - .5,
                                                     0.0,
                                                     static_cast<double>(tiles_x - 1));
                        const std::size_t left = static_cast<std::size_t>(fx);
                        const std::size_t right = std::min(left + 1, tiles_x - 1);
                        const double wx = fx - static_cast<double>(left);
                        const std::size_t value = static_cast<std::size_t>(input[x]);
                        const double a = std::lerp(tables[(top * tiles_x + left) * bins + value],
                                                   tables[(top * tiles_x + right) * bins + value],
                                                   wx);
                        const double b = std::lerp(tables[(bottom * tiles_x + left) * bins + value],
                                                   tables[(bottom * tiles_x + right) * bins + value],
                                                   wx);
                        output[x] = detail::cast<T>(std::lerp(a, b, wy));
                    }
                }
            });
    }
    void clahe(ConstImageView source, Image& destination, double clip_limit, std::size_t tiles_x, std::size_t tiles_y)
    {
        detail::writeImage(destination,
                           source.info(),
                           {source},
                           [&](ImageView output) -> void { clahe(source, output, clip_limit, tiles_x, tiles_y); });
    }
    Image clahe(ConstImageView source, double clip_limit, std::size_t tiles_x, std::size_t tiles_y)
    {
        Image output;
        clahe(source, output, clip_limit, tiles_x, tiles_y);
        return output;
    }
} // namespace placv
