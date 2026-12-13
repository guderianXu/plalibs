#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <system_error>

#include "detail/file.h"
#include "write_common.h"
#include "write_tiff_metadata.h"

namespace placv
{
    namespace
    {
        using detail::TiffTag;
        using detail::WriteSink;
        using Bytes = std::vector<std::uint8_t>;

        void append(Bytes& bytes, std::uint64_t value, unsigned width)
        {
            for (unsigned i = 0; i < width; ++i)
            {
                bytes.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
            }
        }

        // PackBits packets never cross a scanline. Encode short runs as literals.
        void packRow(std::span<const std::uint8_t> row, Bytes& out)
        {
            std::size_t x = 0;
            while (x < row.size())
            {
                const auto start = x;
                while (x < row.size() && x - start < 128 &&
                       !(x + 2 < row.size() && row[x] == row[x + 1] && row[x] == row[x + 2]))
                {
                    ++x;
                }
                if (x > start)
                {
                    out.push_back(static_cast<std::uint8_t>(x - start - 1));
                    out.insert(out.end(), row.data() + start, row.data() + x);
                }
                else
                {
                    while (x < row.size() && x - start < 128 && row[x] == row[start])
                    {
                        ++x;
                    }
                    out.push_back(static_cast<std::uint8_t>(257 - (x - start)));
                    out.push_back(row[start]);
                }
            }
        }

        ImageMetadata resizedMetadata(ImageMetadata metadata, double sx, double sy)
        {
            if (!metadata.geoTiff)
            {
                return metadata;
            }
            auto& geo = *metadata.geoTiff;
            const auto& keys = geo.keyDirectory;
            bool point = false;
            for (std::size_t i = 4; i + 3 < keys.size() && i / 4 <= keys[3]; i += 4)
            {
                if (keys[i] == 1025 && keys[i + 1] == 0)
                {
                    point = keys[i + 3] == 2;
                }
            }
            const double dx = point ? (sx - 1) / 2 : 0, dy = point ? (sy - 1) / 2 : 0;
            for (std::size_t i = 0; i < geo.modelTransformation.size(); i += 4)
            {
                auto& m = geo.modelTransformation;
                m[i + 3] += m[i] * dx + m[i + 1] * dy;
                m[i] *= sx;
                m[i + 1] *= sy;
            }
            if (!geo.modelPixelScale.empty())
            {
                geo.modelPixelScale[0] *= sx;
                geo.modelPixelScale[1] *= sy;
            }
            for (std::size_t i = 0; i < geo.modelTiepoints.size(); i += 6)
            {
                geo.modelTiepoints[i] = (geo.modelTiepoints[i] - dx) / sx;
                geo.modelTiepoints[i + 1] = (geo.modelTiepoints[i + 1] - dy) / sy;
            }
            if (!geo.rpcCoefficients.empty())
            {
                auto& rpc = geo.rpcCoefficients;
                rpc[2] = (rpc[2] + 0.5) / sy - 0.5;
                rpc[3] = (rpc[3] + 0.5) / sx - 0.5;
                rpc[7] /= sy;
                rpc[8] /= sx;
            }
            geo.validate();
            return metadata;
        }

        // BigTIFF stores fields of at most eight bytes inline, including single-tile tables.
        std::uint64_t writeDirectory(WriteSink& sink, std::vector<TiffTag>& tags, std::uint64_t previous)
        {
            std::sort(tags.begin(), tags.end(), [](const TiffTag& a, const TiffTag& b) { return a.id < b.id; });
            for (auto& tag : tags)
            {
                if (tag.data.size() > 8)
                {
                    sink.padTo(detail::addOffset(sink.position(), 7) & ~std::uint64_t{7});
                    tag.offset = sink.position();
                    sink.write(tag.data);
                }
            }
            sink.padTo(detail::addOffset(sink.position(), 7) & ~std::uint64_t{7});
            const auto offset = sink.position();
            sink.integer(tags.size(), 8, true);
            for (const auto& tag : tags)
            {
                sink.integer(tag.id, 2, true);
                sink.integer(tag.type, 2, true);
                sink.integer(tag.count, 8, true);
                if (tag.offset)
                {
                    sink.integer(tag.offset, 8, true);
                }
                else
                {
                    sink.write(tag.data);
                    sink.integer(0, static_cast<unsigned>(8 - tag.data.size()), true);
                }
            }
            const auto next = sink.position();
            sink.integer(0, 8, true);
            sink.linkDirectory(previous, offset);
            return next;
        }

        Size half(const ImageInfo& info)
        {
            return {info.width / 2 + info.width % 2, info.height / 2 + info.height % 2};
        }

        std::vector<TiffTag> levelTags(const ImageReader& source, Size size, std::size_t edge)
        {
            const auto& info = source.info();
            auto metadata = resizedMetadata(source.metadata(), double(info.width) / size.width,
                                            double(info.height) / size.height);
            auto tags = detail::tiffMetadataTags(metadata, true);
            auto scalar = [&](std::uint16_t id, std::uint64_t value, std::size_t count = 1, bool wide = false)
            {
                TiffTag tag{id, static_cast<std::uint16_t>(wide ? 4 : 3), count, {}};
                for (std::size_t i = 0; i < count; ++i)
                {
                    append(tag.data, value, wide ? 4 : 2);
                }
                tags.push_back(std::move(tag));
            };
            const auto type = info.pixelType;
            const bool floating = type == PixelType::Float32 || type == PixelType::Float64;
            const bool negative = type == PixelType::Int8 || type == PixelType::Int16 || type == PixelType::Int32;
            const bool rgb = info.colorModel == ColorModel::RGB || info.colorModel == ColorModel::RGBA ||
                             metadata.attributes.at("tiff.photometric") == "2";
            scalar(254, 1, 1, true);
            scalar(256, size.width, 1, true);
            scalar(257, size.height, 1, true);
            scalar(258, pixelTypeSize(type) * 8, info.bands);
            scalar(259, 32773);
            scalar(262, rgb ? 2 : metadata.attributes.at("tiff.photometric") == "0" ? 0 : 1);
            scalar(277, info.bands);
            scalar(284, 1);
            scalar(322, edge, 1, true);
            scalar(323, edge, 1, true);
            const auto extra = info.bands - (rgb ? 3 : 1);
            if (extra)
            {
                const auto alpha = metadata.attributes.find("tiff.alpha");
                scalar(338, alpha == metadata.attributes.end() ? 0 : alpha->second == "associated" ? 1 : 2, extra);
            }
            scalar(339, floating ? 3 : negative ? 2 : 1, info.bands);
            return tags;
        }

        // The source and destination are at most UINT32_MAX on either axis.
        std::size_t center(std::size_t x, std::size_t from, std::size_t to)
        {
            return static_cast<std::size_t>((std::uint64_t(x) * from + from / 2) / to);
        }

        bool writeLevel(WriteSink& sink, ImageReader& source, const TiffPyramidOptions& options,
                        std::uint64_t& link, double start, double span)
        {
            const auto& info = source.info();
            const auto size = half(info);
            const auto sample = pixelTypeSize(info.pixelType);
            const auto pixel = sample * info.bands;
            std::size_t edge = 256;
            while (edge > 16 && pixel * edge * edge > (4U << 20))
            {
                edge /= 2;
            }
            const auto tileBytes = detail::checkedProduct(pixel, edge * edge);
            const auto count = detail::checkedProduct((size.width - 1) / edge + 1, (size.height - 1) / edge + 1);
            if (tileBytes > options.readOptions.maxWorkingBytes / 4 || count > options.readOptions.maxHeaderBytes / 32)
            {
                throw ImageWriteError(IoErrorCode::ResourceLimit, sink.path(), "Pyramid tile/table exceeds budget");
            }
            Bytes tile(tileBytes), packed, offsets, counts;
            Image window;
            for (std::size_t y = 0; y < size.height; y += edge)
            {
                for (std::size_t x = 0; x < size.width; x += edge)
                {
                    if (options.progress && !options.progress(start + span * (offsets.size() / 8) / count))
                    {
                        return false;
                    }
                    const auto w = std::min(edge, size.width - x), h = std::min(edge, size.height - y);
                    const auto left = center(x, info.width, size.width), top = center(y, info.height, size.height);
                    const auto right = center(x + w - 1, info.width, size.width);
                    const auto bottom = center(y + h - 1, info.height, size.height);
                    source.readWindow(window, {left, top, right - left + 1, bottom - top + 1});
                    std::fill(tile.begin(), tile.end(), 0);
                    for (std::size_t row = 0; row < h; ++row)
                    {
                        const auto sy = center(y + row, info.height, size.height) - top;
                        const auto* line = window.bytes().data() + sy * window.info().rowBytes();
                        for (std::size_t col = 0; col < w; ++col)
                        {
                            const auto sx = center(x + col, info.width, size.width) - left;
                            std::memcpy(tile.data() + (row * edge + col) * pixel, line + sx * pixel, pixel);
                        }
                    }
                    detail::nativeEndian(std::as_writable_bytes(std::span(tile)), sample, ByteOrder::LittleEndian);
                    packed.clear();
                    for (std::size_t row = 0; row < edge; ++row)
                    {
                        packRow(std::span(tile).subspan(row * edge * pixel, edge * pixel), packed);
                    }
                    append(offsets, sink.position(), 8);
                    append(counts, packed.size(), 8);
                    sink.write(packed);
                }
            }
            auto tags = levelTags(source, size, edge);
            tags.push_back({324, 16, count, std::move(offsets)});
            tags.push_back({325, 16, count, std::move(counts)});
            link = writeDirectory(sink, tags, link);
            return true;
        }

        struct Staging
        {
            std::filesystem::path directory;
            ~Staging()
            {
                std::error_code ignored;
                std::filesystem::remove(directory / "levels.tif", ignored);
                std::filesystem::remove(directory, ignored);
            }
        };
    } // namespace

    bool buildTiffPyramid(const std::filesystem::path& source, const std::filesystem::path& destination,
                          const TiffPyramidOptions& options)
    {
        if (!options.maxLastEdge || options.readOptions.tiffOverview || options.readOptions.raw)
        {
            throw ArgumentError("Pyramid requires a base TIFF and a positive last edge");
        }
        try
        {
            auto dir = destination;
            dir += ".building";
            if (std::filesystem::exists(destination) || !std::filesystem::create_directory(dir))
            {
                throw ImageWriteError(IoErrorCode::OpenFailed, destination, "Pyramid destination already in use");
            }
            Staging staging{std::move(dir)};
            const auto path = staging.directory / "levels.tif";
            {
                // Release both streams before publishing or deleting the temporary file on Windows.
                ImageReader reader(source, options.readOptions);
                if (reader.metadata().format != "TIFF" && reader.metadata().format != "BigTIFF")
                {
                    throw ImageReadError(IoErrorCode::UnsupportedFormat, source, "Pyramid input must be TIFF");
                }
                if (reader.info().width > UINT32_MAX || reader.info().height > UINT32_MAX)
                {
                    throw ImageReadError(IoErrorCode::ResourceLimit, source, "Pyramid dimensions exceed 32 bits");
                }
                WriteSink sink(path);
                sink.text("II");
                sink.integer(43, 2, true);
                sink.integer(8, 2, true);
                sink.integer(0, 2, true);
                sink.integer(0, 8, true);
                std::uint64_t link = 8;
                auto read = options.readOptions;
                double remaining = 1;
                for (std::size_t level = 0;; ++level)
                {
                    const auto size = half(reader.info());
                    const bool last = std::max(size.width, size.height) <= options.maxLastEdge;
                    if (!writeLevel(sink, reader, options, link, 1 - remaining, last ? remaining : remaining * 0.75))
                    {
                        return false;
                    }
                    remaining *= 0.25;
                    read.tiffOverview = level;
                    reader = ImageReader(path, read);
                    if (reader.info().width != size.width || reader.info().height != size.height)
                    {
                        throw ImageWriteError(IoErrorCode::InvalidData, destination, "Pyramid verification failed");
                    }
                    if (last)
                    {
                        break;
                    }
                }
                sink.finish();
            }
            if (options.progress && !options.progress(1))
            {
                return false;
            }
            // Link publication is atomic and fails if a competing writer already published.
            std::filesystem::create_hard_link(path, destination);
            return true;
        }
        catch (const std::filesystem::filesystem_error& error)
        {
            throw ImageWriteError(IoErrorCode::IoError, destination, error.what());
        }
        catch (const std::bad_alloc&)
        {
            throw ImageWriteError(IoErrorCode::ResourceLimit, destination, "Pyramid memory allocation failed");
        }
    }
} // namespace placv
